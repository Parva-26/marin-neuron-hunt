"""Reproduce the supplementary analysis specified in Marin request PR #249."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
SOURCES = {
    'request': ('requests/L40-N10819-003.yaml', '77bec89ffe85585c3fcd0d5cfabe512dac26c0d0'),
    'ablation': ('results/L40-N10819-003.yaml', '7cc9c345ffbf0573fa1dabb9c09ef9fa5f84bc70'),
    'contrast': ('results/L40-N10819-002.yaml', 'e8f95dd116d3b60ea1909024fb633c1d621101bf'),
}
GROUPS = ['learned', 'advice received', 'ideas borrowed', 'inspiration', 'tips picked up', 'feedback received']
SEED = 10819
N_BOOT = 10000


def load(root):
    data = {}
    for key, (path, expected) in SOURCES.items():
        raw = (root / path).read_bytes().replace(b'\r\n', b'\n')
        blob = hashlib.sha1(f'blob {len(raw)}\0'.encode() + raw).hexdigest()
        if blob != expected:
            raise ValueError(f'Source revision differs: {path} ({blob})')
        data[key] = yaml.safe_load(raw)
    return data


def analyze(data):
    req, run, contrast = (data[k] for k in ('request', 'ablation', 'contrast'))
    if (req['neurons'] != ['L40-N10819'] or req['mode'] != 'zero'
            or req['metric'] != {'kind': 'next-token-logprob', 'token': ' each'}
            or req['predicted_effect'] != -0.05 or run['request'] != 'L40-N10819-003'
            or run['type'] != 'ablation' or contrast['request'] != 'L40-N10819-002'):
        raise ValueError('Unexpected experiment identity or metric')
    rows = run['per_prompt']
    if len(rows) != 24 or [r['prompt'] for r in rows] != req['prompts'] or len(set(req['prompts'])) != 24:
        raise ValueError('Prompt count, uniqueness or order mismatch')
    if any(r['token'] != 'Ġfrom' or len(r['clean_acts']) != 1 for r in rows):
        raise ValueError('Unexpected target token or activation dimensions')
    acts = np.array([r['clean_acts'][0] for r in rows], dtype=np.float64)
    clean = np.array([r['clean_metric'] for r in rows], dtype=np.float64)
    d = np.array([r['change'] for r in rows], dtype=np.float64)
    b = np.array(run['baseline_effects'], dtype=np.float64)
    sets = run['baseline_sets']
    if (b.shape != (100,) or len(sets) != 100 or any(len(s) != 1 or not s[0].startswith('L40-N') or s[0] == 'L40-N10819' for s in sets)
            or len({tuple(s) for s in sets}) != 100):
        raise ValueError('Expected 100 distinct same-layer singleton controls')
    if not all(np.isfinite(a).all() for a in (acts, clean, d, b)) or np.any(clean > 0) or np.any(clean+d > 0):
        raise ValueError('Nonfinite measurements or invalid log probability')
    threshold = float(contrast['atlas_stats']['pos_q99'])
    if not np.isclose(threshold, contrast['summary']['threshold'], rtol=0, atol=1e-12):
        raise ValueError('Atlas threshold mismatch')
    p = np.exp(clean)
    effect = float(d.mean())
    pred_p95 = float(np.quantile(-b, .95, method='linear'))
    opp_p95 = float(np.quantile(b, .95, method='linear'))
    s = run['summary']
    for key, val in [('effect', effect), ('baseline_mean', float(b.mean())), ('baseline_p95_in_predicted_direction', pred_p95), ('baseline_p95_in_opposite_direction', opp_p95)]:
        if not np.isclose(s[key], val, rtol=0, atol=1e-12):
            raise ValueError(f'Official summary mismatch: {key}')
    if s['baseline_n'] != len(b) or s['predicted_effect'] != req['predicted_effect'] or s['mode'] != 'zero' or s['metric'] != 'next-token-logprob':
        raise ValueError('Official summary metadata mismatch')
    beats = -effect > pred_p95
    magnitude = abs(effect) >= abs(req['predicted_effect']) / 2
    verdict = 'confirmed' if beats and magnitude else 'refuted' if effect > opp_p95 else 'inconclusive'
    if verdict != run['outcome'] or beats != s['beats_baseline'] or magnitude != s['at_least_half_predicted']:
        raise ValueError('Official verdict mismatch')
    grouped = d.reshape(6, 4)
    rng = np.random.Generator(np.random.PCG64(SEED))
    ix = rng.integers(0, 4, size=(N_BOOT, 6, 4))
    samples = grouped[np.arange(6)[None, :, None], ix].mean(axis=(1, 2))
    ci = np.quantile(samples, [.025, .975], method='linear')

    def subset(mask):
        return {'n': int(mask.sum()), 'mean_change': float(d[mask].mean()) if mask.any() else None}

    return {
        'source_git_blobs': {k: sha for k, (_, sha) in SOURCES.items()},
        'request': run['request'], 'model': run['model'], 'runner_commit': run['runner_commit'], 'request_commit': run['request_commit'],
        'official_verdict': verdict, 'n_prompts': len(rows), 'predicted_effect': req['predicted_effect'],
        'minimum_magnitude': abs(req['predicted_effect']) / 2, 'beats_baseline': bool(beats), 'meets_minimum_magnitude': bool(magnitude),
        'mean_change': effect, 'negative_changes': int((d < 0).sum()), 'zero_changes': int((d == 0).sum()), 'positive_changes': int((d > 0).sum()),
        'pos_q99': threshold, 'above_q99': subset(acts > threshold), 'at_or_below_q99': subset(acts <= threshold),
        'activation_by_construction': [{'name': name, 'above_q99': int((acts[i*4:(i+1)*4] > threshold).sum()), 'at_or_below_q99': int((acts[i*4:(i+1)*4] <= threshold).sum())} for i, name in enumerate(GROUPS)],
        'clean_probability': {'min': float(p.min()), 'max': float(p.max()), 'above_0_9': int((p > .9).sum()), 'above_0_9_subset': subset(p > .9), 'at_or_below_0_9_subset': subset(p <= .9)},
        'constructions': [{'name': name, 'n': 4, 'mean_change': float(grouped[i].mean()), 'leave_out_mean': float(np.delete(grouped, i, axis=0).mean())} for i, name in enumerate(GROUPS)],
        'bootstrap': {'seed': SEED, 'rng': 'NumPy PCG64', 'resamples': N_BOOT, 'percentile_method': 'linear', 'interval_95': ci.tolist()},
        'baseline': {'n': len(b), 'mean': float(b.mean()), 'min': float(b.min()), 'max': float(b.max()), 'p95_predicted_direction': pred_p95, 'p95_opposite_direction': opp_p95, 'more_negative_than_target': int((b < effect).sum()), 'equal_to_target': int((b == effect).sum())},
        'per_prompt': [{'index': i + 1, 'construction': GROUPS[i // 4], 'clean_activation': float(acts[i]), 'clean_logprob': float(clean[i]), 'clean_probability': float(p[i]), 'above_q99': bool(acts[i] > threshold), 'clean_probability_above_0_9': bool(p[i] > .9), 'change': float(d[i])} for i in range(24)],
    }


def serialize(result):
    def rounded(v):
        if isinstance(v, float):
            return float(f'{v:.12g}')
        if isinstance(v, list):
            return [rounded(x) for x in v]
        if isinstance(v, dict):
            return {k: rounded(x) for k, x in v.items()}
        return v
    return json.dumps(rounded(result), indent=2, allow_nan=False) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path, default=Path(__file__).with_name('results.json'))
    parser.add_argument('--check', action='store_true', help='Verify the committed JSON without overwriting it')
    args = parser.parse_args()
    result = serialize(analyze(load(args.root)))
    if args.check:
        # Compare parsed values to tolerate Windows newline conventions.
        if json.loads(args.output.read_text(encoding='utf-8')) != json.loads(result):
            raise SystemExit('Saved analysis differs from regenerated analysis')
        print('Analysis matches saved results; source revisions and official verdict verified.')
    else:
        args.output.write_text(result, encoding='utf-8')
        print(f'Wrote {args.output}')


if __name__ == '__main__':
    main()
