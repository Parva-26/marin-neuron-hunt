"""Verify reported summaries from archived results without checkpoint access."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
from extend_sampling import latent_metrics

def check(condition, message):
    if not condition:
        raise ValueError(message)

def close(a, b):
    if a is None or b is None:
        check(a is b, 'Undefined metric mismatch')
    else:
        np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-10)

def main():
    root = Path(__file__).resolve().parent
    p = gzip.decompress((root / 'pilot_results.json.gz').read_bytes())
    a = json.loads(p)
    d = json.loads(gzip.decompress((root / 'expanded_results.json.gz').read_bytes()))
    check(hashlib.sha256(p).hexdigest() == d['pilot_sha256'], 'Pilot hash mismatch')
    check(a['sha256'] == d['input_sha256'] and a['plan'] == d['pilot_plan'], 'Input provenance mismatch')
    for name, digest in d['source_sha256'].items():
        check(hashlib.sha256((root / name).read_bytes()).hexdigest() == digest, 'Source mismatch')
    ids, docs = d['token_ids'], np.asarray(d['document_ids'])
    check(len(ids) == len(set(ids)) == 192 and not set(ids) & set(a['token_ids']), 'Invalid token split')
    check(set(docs) == {0, 1, 2} and all(sum(docs == j) == 64 for j in range(3)), 'Invalid document counts')
    groups = d['variance_group_neuron_ids']
    check(sorted(sum(groups.values(), [])) == list(range(27648)), 'Invalid neuron partition')
    pc = a['latent_codes']['dense']
    pi, pv = np.asarray(pc['indices']), np.asarray(pc['values'])
    fi, fc = np.unique(pi[pv > 0], return_counts=True)
    check(fi[fc >= .9*len(pi)].tolist() == d['excluded_frequent_latents'], 'Exclusion mismatch')
    codes = d['latent_codes']
    ref = codes['dense']; ri, rv = np.asarray(ref['indices']), np.asarray(ref['values'])
    rows = {(r['condition'], r['document']): r for r in d['results']}
    check(len(rows) == len(d['results']) == 76 and len(codes) == 19, 'Incomplete results')
    for name, code in codes.items():
        i, v = np.asarray(code['indices']), np.asarray(code['values'])
        check(i.shape == v.shape == (192, 32) and np.all((i >= 0) & (i < 65536)) and np.isfinite(v).all() and np.all(v >= 0) and all(len(set(row)) == 32 for row in i), 'Invalid latent codes')
        for group, mask in [('pooled', np.ones(192, bool))] + [(str(j), docs == j) for j in range(3)]:
            r = rows[name, group]; e = r['error_totals']
            close(e['sae_squared_error']/e['target_centered_ss'], r['dense_target_fvu'])
            close(e['input_only_squared_error']/e['target_centered_ss'], r['input_only_fvu'])
            close(e['retained_energy']/e['target_energy'], r['raw_energy_retention'])
            for key in e:
                close(sum(g[key] for g in r['variance_groups'].values()), e[key])
            for g in r['variance_groups'].values():
                close(g['sae_squared_error']/g['target_centered_ss'], g['sae_fvu'])
                close(g['input_only_squared_error']/g['target_centered_ss'], g['input_only_fvu'])
            for ex in ([], d['excluded_frequent_latents']):
                met = latent_metrics(i[mask], v[mask], ri[mask], rv[mask], ex)
                for k in ('jaccard', 'cosine'):
                    if ex:
                        saved = r['excluding_frequent'][k]
                        close(met[k]['mean'], saved['mean']); check(met[k]['defined'] == saved['defined'], 'Defined count mismatch')
                        for aa, bb in zip(met[k]['per_token'], saved['per_token'], strict=True):
                            close(aa, bb)
                    else:
                        close(met[k]['mean'], r['mean_latent_' + k]); check(met[k]['defined'] == r[k + '_defined_tokens'], 'Defined count mismatch')
    with (root / 'expanded_summary.csv').open(newline='', encoding='utf-8') as f:
        records = list(csv.DictReader(f))
    check(len(records) == len(rows), 'CSV row count mismatch')
    seen = set()
    for record in records:
        key = (record['condition'], record['document'])
        check(key in rows and key not in seen, 'Invalid CSV row key')
        seen.add(key)
        r = rows[key]
        for field in ('tokens', 'raw_energy_retention', 'dense_target_fvu',
                      'input_only_fvu', 'median_neuron_r2', 'mean_latent_jaccard',
                      'mean_latent_cosine', 'cosine_without_frequent',
                      'jaccard_without_frequent'):
            target = (r['excluding_frequent'][field.split('_')[0]]['mean']
                      if field.endswith('_without_frequent') else r[field])
            close(float(record[field]) if record[field] else None, target)
    print('Verified provenance, disjoint token sets, neuron groups, 76 result rows and summary CSV.')

if __name__ == '__main__':
    main()
