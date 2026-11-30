"""Compare stored Marin logit-lens ranks with seven archived steering experiments."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from urllib.request import Request, urlopen

from transformers import AutoTokenizer

import duckdb
import yaml

REPO = 'https://raw.githubusercontent.com/Station-House/marin-neuron-hunt'
REPO_REV = '8b59654853b1607fc56237ca128bf8fbdba6525d'
MODEL_REPO = 'marin-community/marin-32b-base'
MODEL_REV = 'f19b346615212ff9a6d92c10861a9cdb100cbf97'
ATLAS_REPO = 'Station-house/marin-32b-neuron-atlas'
ATLAS_REV = '5784119fe3ae13952ac733de38efafa22d7369db'
LENS_PATH = 'pilot/fineweb-10m-sparse/summaries/logit_lens.parquet'
LENS_SHA256 = '7152097f01fa7790bb2493589a8579e572eb21c3eabbf3c500a995ed288c6705'
LENS_BYTES = 118835713
LENS = f'https://huggingface.co/datasets/{ATLAS_REPO}/resolve/main/{LENS_PATH}'
IDS = ('L42-N5277-003', 'L46-N25911-001', 'L48-N20456-003',
       'L48-N7738-001', 'L54-N9222-001', 'L57-N25368-001', 'L57-N5873-001')


def read_yaml(revision, path):
    url = f'{REPO}/{revision}/{path}'
    with urlopen(Request(url, headers={'User-Agent': 'Marin-lens-steering-pilot'}), timeout=60) as response:
        raw = response.read().decode('utf-8')
    return yaml.safe_load(raw)


def verify_lens_file(path):
    path = Path(path)
    if path.stat().st_size != LENS_BYTES:
        raise ValueError(f'Incorrect lens file size: {path.stat().st_size}; expected {LENS_BYTES}')
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    if digest.hexdigest() != LENS_SHA256:
        raise ValueError('Lens file SHA-256 does not match the published file')
    return path


def obtain_lens(local_path=None):
    if local_path is not None:
        return verify_lens_file(local_path), 'local_file'
    from huggingface_hub import hf_hub_download
    failures = []
    # The current file and its original upload have the same published SHA-256.
    for revision in ('main', ATLAS_REV):
        try:
            path = hf_hub_download(repo_id=ATLAS_REPO, repo_type='dataset',
                                   filename=LENS_PATH, revision=revision)
            return verify_lens_file(path), revision
        except Exception as exc:
            failures.append(f'{revision}: {type(exc).__name__}: {exc}')
    raise RuntimeError('Could not obtain the verified lens file.\n' + '\n'.join(failures)
                       + f'\nDownload {LENS} in a browser and run with --lens-file PATH.')


def ranked_tail(ids, vals, sign):
    if len(ids) != 10 or len(ids) != len(vals) or len(ids) != len(set(ids)):
        raise ValueError('Invalid lens tail')
    if not all(math.isfinite(float(v)) for v in vals):
        raise ValueError('Nonfinite lens value')
    return {int(t): (rank, float(v), sign * float(v))
            for rank, (t, v) in enumerate(sorted(zip(ids, vals), key=lambda p: (-sign * float(p[1]), int(p[0]))), 1)}


def target_record(token, tokenizer, tail, opposite):
    # Match runner/prompts.py:single_token, including leading spaces.
    ids = tokenizer(token, add_special_tokens=False)['input_ids']
    if len(ids) != 1:
        raise ValueError(f'Expected a single token: {token!r}, got {ids}')
    tid = int(ids[0])
    out = {'token': token, 'token_id': tid, 'tokenizer_text': tokenizer.convert_ids_to_tokens(tid)}
    if tid in tail:
        rank, raw, signed = tail[tid]
        out.update(status='in_raised_tail', raised_tail_rank=rank, raw_lens_value=raw, signed_lens_value=signed)
    elif tid in opposite:
        rank, raw, signed = opposite[tid]
        out.update(status='in_opposite_tail', opposite_tail_rank=rank, raw_lens_value=raw, signed_lens_value=-signed)
    else:
        out.update(status='not_in_stored_tails')
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().with_name('results.json'))
    parser.add_argument('--lens-file', type=Path, help='Use a local copy of the published lens Parquet file')
    args = parser.parse_args()
    experiments = []
    for rid in IDS:
        result = read_yaml(REPO_REV, f'results/{rid}.yaml')
        # Use the exact executed request, not a possibly edited current request.
        rev = result['request_commit']
        request = read_yaml(rev, f'requests/{rid}.yaml')
        if result['request'] != rid or result['type'] != 'steering' or request['type'] != 'steering':
            raise ValueError(f'Wrong request or result: {rid}')
        if request['side'] not in ('+', '-') or request.get('expect_down'):
            raise ValueError(f'Unexpected steering design: {rid}')
        layer, neuron = map(int, request['neuron'][1:].split('-N'))
        if rid.rsplit('-', 1)[0] != request['neuron']:
            raise ValueError(f'Neuron mismatch: {rid}')
        if result.get('model') != f'{MODEL_REPO}@{MODEL_REV}':
            raise ValueError(f'Model revision mismatch: {rid}')
        if not request.get('expect_up') or len(set(request['expect_up'])) != len(request['expect_up']):
            raise ValueError(f'Missing or duplicate target strings: {rid}')
        per = result['per_prompt']
        effects = [float(p['effect']) for p in per]
        summary = result['summary']
        if not effects or not all(math.isfinite(v) for v in effects):
            raise ValueError(f'Missing or nonfinite effects: {rid}')
        if not all(math.isfinite(float(summary[k])) for k in ('effect', 'baseline_p95', 'k', 'set_to')):
            raise ValueError(f'Nonfinite summary: {rid}')
        if float(summary['k']) != float(request.get('k', 4)) or float(summary['set_to']) * (1 if request['side'] == '+' else -1) <= 0:
            raise ValueError(f'Steering setting mismatch: {rid}')
        baseline = result.get('baseline_neurons', [])
        if len(baseline) != int(summary['baseline_n']) or len(set(baseline)) != len(baseline) or neuron in baseline:
            raise ValueError(f'Invalid random-neuron controls: {rid}')
        expected = 'confirmed' if summary['effect'] > 0 and summary['effect'] > summary['baseline_p95'] else 'refuted'
        if result['outcome'] != expected:
            raise ValueError(f'Outcome mismatch: {rid}')
        if [p['prompt'] for p in per] != request['prompts']:
            raise ValueError(f'Prompt mismatch: {rid}')
        if not math.isclose(sum(effects)/len(effects), float(summary['effect']), rel_tol=1e-6, abs_tol=1e-8):
            raise ValueError(f'Mean mismatch: {rid}')
        experiments.append((rid, layer, neuron, request, result, effects))
        print('Read archived experiment:', rid, flush=True)

    print('Loading pinned tokenizer (no model weights)', flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_REPO, revision=MODEL_REV, trust_remote_code=False)
    print('Obtaining the 119 MB lens summary and checking SHA-256', flush=True)
    lens_file, download_revision = obtain_lens(args.lens_file)
    print('Verified lens file; reading local Parquet (no model inference)', flush=True)
    con = duckdb.connect()
    pairs = sorted({(l, n) for _, l, n, *_ in experiments})
    where = ' OR '.join(f'(layer={l} AND neuron={n})' for l, n in pairs)
    rows = con.execute(f"SELECT layer, neuron, top_ids, top_vals, bottom_ids, bottom_vals FROM read_parquet(?) WHERE {where}", [str(lens_file)]).fetchall()
    con.close()
    lens = {(l, n): (ti, tv, bi, bv) for l, n, ti, tv, bi, bv in rows}
    if len(rows) != len(pairs) or set(lens) != set(pairs):
        raise ValueError('Missing or duplicate atlas rows')
    records = []
    for rid, l, n, req, res, effects in experiments:
        ti, tv, bi, bv = lens[l, n]
        positive = ranked_tail(ti, tv, 1)
        negative = ranked_tail(bi, bv, -1)
        if positive.keys() & negative.keys():
            raise ValueError(f'Overlapping stored lens tails: {rid}')
        raised, opposite = (positive, negative) if req['side'] == '+' else (negative, positive)
        targets = [target_record(t, tokenizer, raised, opposite) for t in req['expect_up']]
        if len({t['token_id'] for t in targets}) != len(targets):
            raise ValueError(f'Duplicate encoded target IDs: {rid}')
        s = res['summary']
        row = {'request': rid, 'neuron': req['neuron'], 'side': req['side'],
               'request_commit': res['request_commit'], 'runner_commit': res.get('runner_commit'),
               'model': res.get('model'), 'k': s['k'], 'set_to': s['set_to'],
               'outcome': res['outcome'], 'n_prompts': len(effects),
               'prompt_effects': [{'prompt': p['prompt'], 'effect_nats': float(p['effect'])} for p in res['per_prompt']],
               'positive_prompt_effects': sum(v > 0 for v in effects),
               'mean_effect_nats': s['effect'], 'baseline_p95_nats': s['baseline_p95'],
               'baseline_n': s['baseline_n'], 'raised_tail_size': len(raised),
               'opposite_tail_size': len(opposite), 'targets': targets}
        records.append(row)
        print(rid, 'stored raised-tail hits:', sum(t['status']=='in_raised_tail' for t in targets), '/', len(targets), '| effect:', round(s['effect'], 6), flush=True)
    out = {'repo_revision': REPO_REV, 'lens_original_upload_revision': ATLAS_REV,
           'atlas_prefix': 'pilot/fineweb-10m-sparse', 'lens_source': LENS,
           'lens_download_revision': download_revision, 'lens_sha256': LENS_SHA256,
           'lens_bytes': LENS_BYTES,
           'duckdb_version': duckdb.__version__,
           'scope': 'Seven search-discovered steering requests with lens-selected targets.',
           'model_revision': MODEL_REV,
           'n_experiments': len(records),
           'n_prompt_instances': sum(r['n_prompts'] for r in records),
           'n_distinct_prompt_strings': len({p['prompt'] for r in records for p in r['prompt_effects']}),
           'interpretation': 'Conditional agreement on selected targets; shared prompts and target selection limit generalization.',
           'rank_definition': 'Rank within stored promoted tail, ties ordered by token ID; unlisted tokens have no measured full-vocabulary rank.',
           'token_mapping': 'Pinned model tokenizer, add_special_tokens=False, as in runner/prompts.py. Tokenizer token strings retained for inspection.',
           'records': records}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    print('Saved:', args.output.resolve(), flush=True)


if __name__ == '__main__':
    main()
