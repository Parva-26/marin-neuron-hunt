"""Evaluate context-matched corpus lens enrichment across selected neuron poles."""
import argparse
import json
import re
from pathlib import Path

import duckdb
import numpy as np

DATASET = 'Station-house/marin-32b-neuron-atlas'
PREFIX = 'pilot/fineweb-10m-sparse'
SEED = 47
REVISION = '6402b9eb747e285b2809d0c51a1b1b8bc2da27a8'
NEURONS = {43: (22771,), 44: (12797, 10594), 49: (22962,)}


def matched_rates(ref_keys, ref_hits, case_keys):
    if not len(case_keys):
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=float)
    keys, inverse = np.unique(case_keys, return_inverse=True)
    ix = np.searchsorted(keys, ref_keys)
    safe = np.minimum(ix, len(keys) - 1)
    keep = (ix < len(keys)) & (keys[safe] == ref_keys)
    counts = np.bincount(ix[keep], minlength=len(keys))
    hits = np.bincount(ix[keep], weights=ref_hits[keep], minlength=len(keys))
    rates = np.divide(hits, counts, out=np.full(len(keys), np.nan), where=counts > 0)
    return counts[inverse], rates[inverse]


def context_keys(tok, positions, base, length):
    key = tok[positions].astype(np.int64)
    for offset in range(1, length):
        key += tok[positions - offset].astype(np.int64) * base**offset
    return key


def summarize(hits, expected, mask, docs, seed=None):
    n = int(mask.sum())
    if not n:
        return {'n': 0, 'documents': 0, 'hits': 0, 'observed_rate': None,
                'expected_rate': None, 'excess_rate': None}
    y = hits[mask].astype(float)
    p = expected[mask]
    if not np.isfinite(p).all():
        raise ValueError('Invalid supported reference rates')
    d, inv = np.unique(docs[mask], return_inverse=True)
    counts = np.bincount(inv)
    sums = np.bincount(inv, weights=y-p)
    hit_counts = np.bincount(inv, weights=y)
    result = {'n': n, 'documents': len(d), 'hits': int(y.sum()),
              'observed_rate': float(y.mean()), 'expected_rate': float(p.mean()),
              'excess_rate': float((y-p).mean()),
              'document_weighted_excess': float((sums/counts).mean()),
              'largest_document_fraction': float(counts.max()/n),
              'largest_document_hit_fraction': float(hit_counts.max()/y.sum()) if y.sum() else None}
    for name, j in [('most_positions', np.argmax(counts)), ('most_hits', np.argmax(hit_counts))]:
        result['omit_'+name] = {'doc_id': int(d[j]), 'n': int(n-counts[j]),
                               'excess_rate': float((sums.sum()-sums[j])/(n-counts[j])) if n > counts[j] else None}
    if seed is not None:
        result['conditional_document_bootstrap_95'] = None
        if len(d) >= 2:
            rng = np.random.default_rng(seed)
            values = []
            for lo in range(0, 10000, 256):
                sample = rng.integers(0, len(d), size=(min(256, 10000-lo), len(d)))
                values.extend(sums[sample].sum(axis=1)/counts[sample].sum(axis=1))
            result['conditional_document_bootstrap_95'] = np.quantile(values, [.025,.975]).tolist()
    return result


def evaluate(cases, reference, tok, doc, lens_ids, vocab_size, eligible_three, local_reference, magnitude, reference_median):
    hits = np.isin(tok[cases+1], lens_ids)
    ref_hits = np.isin(tok[reference+1], lens_ids)
    baseline = np.full(len(cases), ref_hits.mean())
    cdoc = doc[cases]
    n1,p1 = matched_rates(context_keys(tok,reference,vocab_size,1),ref_hits,
                         context_keys(tok,cases,vocab_size,1))
    n2,p2 = matched_rates(context_keys(tok,reference,vocab_size,2),ref_hits,
                         context_keys(tok,cases,vocab_size,2))
    out = {'heldout_firings': len(cases), 'heldout_documents': int(len(np.unique(cdoc))),
           'all_firings_hit_rate': float(hits.mean()) if len(hits) else None,
           'reference_positions': len(reference), 'support_sensitivity': {}}
    for minimum in (5,20,50,100):
        common = (n1 >= minimum) & (n2 >= minimum)
        out['support_sensitivity'][str(minimum)] = {
            'coverage': float(common.mean()) if len(common) else None,
            'unconditional': summarize(hits,baseline,common,cdoc),
            'current_token': summarize(hits,p1,common,cdoc),
            'two_token': summarize(hits,p2,common,cdoc,seed=4701 if minimum==20 else None)}
    common = (n1 >= 20) & (n2 >= 20)
    out['activation_strata'] = {'reference_tail_median': reference_median}
    if reference_median is not None:
        for name, mask in [('at_or_below_median', magnitude <= reference_median),
                           ('above_median', magnitude > reference_median)]:
            out['activation_strata'][name] = summarize(hits, p2, common & mask, cdoc)

    # A third context token requires a consecutive predecessor in the same document.
    ref3 = reference[eligible_three[reference]]
    case3 = eligible_three[cases]
    n3,p3 = matched_rates(context_keys(tok,ref3,vocab_size,3),np.isin(tok[ref3+1],lens_ids),
                         context_keys(tok,cases[case3],vocab_size,3))
    m3 = np.zeros(len(cases),dtype=bool)
    m3[case3] = n3 >= 20
    m3 &= (n1 >= 20) & (n2 >= 20)
    p3all = np.full(len(cases),np.nan)
    p3all[case3] = p3
    out['three_token_common_support'] = {
        'coverage': float(m3.mean()) if len(m3) else None,
        'two_token': summarize(hits,p2,m3,cdoc),
        'three_token': summarize(hits,p3all,m3,cdoc)}
    # Within-document references exclude recorded tail cases, not all true firings.
    # This is a descriptive topic/document sensitivity check, not held-out prediction.
    local_hits = np.isin(tok[local_reference+1],lens_ids)
    doc_base = vocab_size**2
    local_keys = doc[local_reference].astype(np.int64)*doc_base + context_keys(tok,local_reference,vocab_size,2)
    case_keys = cdoc.astype(np.int64)*doc_base + context_keys(tok,cases,vocab_size,2)
    nl,pl = matched_rates(local_keys,local_hits,case_keys)
    out['within_document_sensitivity'] = {}
    for minimum in (5,20):
        common = (nl >= minimum) & (n2 >= 20)
        out['within_document_sensitivity'][str(minimum)] = {
            'coverage': float(common.mean()) if len(common) else None,
            'external_two_token': summarize(hits,p2,common,cdoc),
            'within_document_two_token': summarize(hits,pl,common,cdoc)}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--revision', default=REVISION, help='Atlas commit SHA')
    parser.add_argument('--output', type=Path, default=Path(__file__).with_name('lens_context_evaluation_results.json'))
    args = parser.parse_args()
    revision = args.revision
    if not re.fullmatch(r'[0-9a-f]{40}', revision):
        raise ValueError('Unexpected dataset revision')
    base = f'hf://datasets/{DATASET}@{revision}/{PREFIX}'
    print('Dataset revision:', revision, flush=True)
    con = duckdb.connect()
    con.execute('INSTALL httpfs; LOAD httpfs;')
    print('Reading token metadata', flush=True)
    data = con.execute(f"""
        SELECT token_idx, doc_id, pos, token_id
        FROM read_parquet('{base}/summaries/tokens.parquet')
        ORDER BY token_idx
    """).fetchnumpy()
    for name, col in data.items():
        if np.ma.isMaskedArray(col) and np.ma.getmaskarray(col).any():
            raise ValueError(f'Null values in {name}')
    idx = np.asarray(data['token_idx'], dtype=np.int64)
    doc = np.asarray(data['doc_id'])
    pos = np.asarray(data['pos'], dtype=np.int32)
    tok = np.asarray(data['token_id'], dtype=np.int32)
    del data
    if len(idx) < 3 or np.any(np.diff(idx) <= 0) or np.any(tok < 0):
        raise ValueError('Invalid token index or token ID')
    adjacent = (np.diff(idx) == 1) & (doc[1:] == doc[:-1]) & (np.diff(pos) == 1)
    eligible = np.zeros(len(idx), dtype=bool)
    eligible[1:-1] = adjacent[:-1] & adjacent[1:]
    eligible_three = np.zeros(len(idx), dtype=bool)
    eligible_three[2:] = eligible[2:] & adjacent[:-1]
    docs = np.unique(doc)
    rng = np.random.default_rng(SEED)
    shuffled = rng.permutation(docs)
    reference_docs = shuffled[:len(docs) // 2]
    is_ref = np.isin(doc, reference_docs)
    # Reference positions represent the corpus, not verified non-firings.
    reference = np.flatnonzero(eligible & is_ref)
    if not len(reference):
        raise ValueError('No reference positions')
    print('Documents:', len(docs), 'reference:', len(reference_docs),
          'held-out:', len(docs) - len(reference_docs), flush=True)
    out = {'dataset': DATASET, 'revision': revision, 'prefix': PREFIX,
           'duckdb': duckdb.__version__, 'numpy': np.__version__, 'seed': SEED,
           'selected_neurons': {str(k): list(v) for k, v in NEURONS.items()},
           'support_thresholds': [5,20,50,100], 'n_documents': int(len(docs)),
           'activation_strata_definition': 'Signed tail magnitude split at the median of eligible recorded reference firings in each split',
           'bootstrap': {'resamples': 10000, 'seed': 4701, 'unit': 'held-out document',
                         'reference_rates': 'fixed'},
           'reference_population': 'all eligible positions in reference documents',
           'case_population': 'recorded sparse tail firings in held-out documents',
           'split_definition': 'original reference IDs below; reversed swaps reference and held-out documents',
           'reference_document_ids': [int(x) for x in sorted(reference_docs)],
           'n_eligible_positions': int(eligible.sum()), 'poles': {}}
    vocab_size = int(tok.max()) + 1
    if max(vocab_size**3, int(doc.max())*vocab_size**2+vocab_size**2) > np.iinfo(np.int64).max:
        raise ValueError('Context key exceeds int64 range')
    for layer, neurons in NEURONS.items():
        print(f'Reading layer {layer} activations and lens records', flush=True)
        neuron_ids = ','.join(map(str, neurons))
        stats = dict((n, (pq, nq)) for n, pq, nq in con.execute(f"""
            SELECT neuron, pos_q999, neg_q999
            FROM read_parquet('{base}/summaries/pole_stats.parquet')
            WHERE layer = {layer} AND neuron IN ({neuron_ids})
        """).fetchall())
        lens = dict((n, (top, bottom)) for n, top, bottom in con.execute(f"""
            SELECT neuron, top_ids, bottom_ids
            FROM read_parquet('{base}/summaries/logit_lens.parquet')
            WHERE layer = {layer} AND neuron IN ({neuron_ids})
        """).fetchall())
        sparse = con.execute(f"""
            SELECT token_idx, neuron, gate, up
            FROM read_parquet('{base}/sparse/layer={layer:02d}/sorted-00000.parquet')
            WHERE neuron IN ({neuron_ids})
        """).fetchnumpy()
        for name, col in sparse.items():
            if np.ma.isMaskedArray(col) and np.ma.getmaskarray(col).any():
                raise ValueError(f'Null sparse values in {name}')
        gate = np.asarray(sparse['gate'], dtype=np.float64)
        up = np.asarray(sparse['up'], dtype=np.float64)
        act = gate * np.exp(-np.logaddexp(0, -gate)) * up
        if not np.isfinite(act).all():
            raise ValueError('Nonfinite activations')
        for neuron in neurons:
            for sign in (-1, 1):
                threshold = float(stats[neuron][0 if sign == 1 else 1])
                lens_ids = np.asarray(lens[neuron][0 if sign == 1 else 1], dtype=np.int64)
                if (len(lens_ids) != 10 or len(np.unique(lens_ids)) != 10
                        or np.any(lens_ids < 0) or not np.isfinite(threshold) or threshold < 0):
                    raise ValueError('Invalid lens or threshold')
                if threshold == 0:
                    label = f'L{layer}-N{neuron}{"+" if sign == 1 else "-"}'
                    out['poles'][label] = {'threshold': threshold, 'lens_token_ids': lens_ids.tolist(),
                                           'status': 'zero tail threshold; not evaluated'}
                    continue
                tail = (sparse['neuron'] == neuron) & (sign * act >= threshold)
                firing_ids = np.asarray(sparse['token_idx'][tail], dtype=np.int64)
                amplitudes = sign * act[tail]
                if len(np.unique(firing_ids)) != len(firing_ids):
                    raise ValueError('Duplicate sparse firing positions')
                loc = np.searchsorted(idx, firing_ids)
                if np.any(loc >= len(idx)) or np.any(idx[loc] != firing_ids):
                    raise ValueError('Sparse firing does not join to token metadata')
                label = f'L{layer}-N{neuron}{"+" if sign == 1 else "-"}'
                result = {'threshold': threshold, 'lens_token_ids': lens_ids.tolist(),
                          'recorded_tail_firings': int(len(loc)), 'splits': {}}
                for split, ref_mask in [('original', is_ref), ('reversed', ~is_ref)]:
                    case_mask = eligible[loc] & ~ref_mask[loc]
                    order = np.argsort(loc[case_mask])
                    cases = loc[case_mask][order]
                    magnitudes = amplitudes[case_mask][order]
                    ref_amplitudes = amplitudes[eligible[loc] & ref_mask[loc]]
                    median = float(np.median(ref_amplitudes)) if len(ref_amplitudes) else None
                    ref = np.flatnonzero(eligible & ref_mask)
                    local = eligible & ~ref_mask & np.isin(doc, np.unique(doc[cases]))
                    local[loc] = False
                    result['splits'][split] = evaluate(cases, ref, tok, doc, lens_ids, vocab_size,
                                                       eligible_three, np.flatnonzero(local), magnitudes, median)
                    r = result['splits'][split]['support_sensitivity']['20']['two_token']
                    print(label, split, 'n=', r['n'], 'hits=', r['hits'],
                          'excess=', r['excess_rate'], flush=True)
                out['poles'][label] = result
    path = args.output
    path.write_text(json.dumps(out, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print('Saved:', path, flush=True)


if __name__ == '__main__':
    main()
