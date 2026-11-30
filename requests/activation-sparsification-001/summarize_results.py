"""Paired document bootstrap and prespecified experiment readouts."""
import argparse
import json
from pathlib import Path
import numpy as np
from run_experiment import COUNTS, STATIC_COUNTS, MANIFEST_SHA, CALIBRATION_SHA, MODEL, REVISION, SEEDS, WIDTH, LAYERS, load_manifest, conditions


def verdict(loss_bounds, gap_bounds):
    lo, hi = loss_bounds
    gl, gh = gap_bounds
    if hi <= 5 and gl > 5:
        return 'confirmed'
    if lo > 5 or gh <= 5:
        return 'refuted'
    return 'inconclusive'


def top1_preservation(agreement):
    if not np.isfinite(agreement) or not 0 <= agreement <= 1:
        raise ValueError('Invalid top-1 agreement')
    return agreement >= 0.95


def static_verdict(bounds, stable):
    lo, hi = bounds
    if not stable:
        return 'inconclusive'
    if lo >= -1 and hi <= 1:
        return 'comparable'
    if lo > 1:
        return 'dynamic_advantage'
    if hi < -1:
        return 'static_advantage'
    return 'inconclusive'


def document_influence(doc_ids, base, mag, rand):
    """Descriptive influence diagnostics using the same ratio-of-means estimands."""
    base, mag, rand = map(lambda x: np.asarray(x, dtype=np.float64), (base, mag, rand))
    if len(doc_ids) < 2 or base.shape != mag.shape or rand.shape != (3, len(doc_ids)) or base.shape != (len(doc_ids),):
        raise ValueError("Invalid influence inputs")
    random_mean = rand.mean(axis=0)
    def contrasts(mask):
        denominator = base[mask].sum()
        if denominator <= 0:
            return {"relative_loss_percent": None, "normalized_gap_percent": None}
        return {"relative_loss_percent": float(100 * (mag[mask].sum() - denominator) / denominator),
                "normalized_gap_percent": float(100 * (random_mean[mask] - mag[mask]).sum() / denominator)}
    per_document, loo = [], []
    for i, doc in enumerate(doc_ids):
        per_document.append({"doc_id": doc, "intact_loss": float(base[i]), "magnitude_loss": float(mag[i]),
                             "random_losses_by_seed": rand[:, i].tolist(),
                             "magnitude_minus_intact_nats": float(mag[i] - base[i]),
                             "random_minus_magnitude_nats": float(random_mean[i] - mag[i])})
        mask = np.arange(len(doc_ids)) != i
        loo.append({"omitted_doc_id": doc, **contrasts(mask)})
    low_loss = None
    if len(doc_ids) > 12:
        order = sorted(range(len(doc_ids)), key=lambda i: (base[i], doc_ids[i]))
        mask = np.ones(len(doc_ids), dtype=bool)
        mask[order[:12]] = False
        low_loss = {"omitted_doc_ids": [doc_ids[i] for i in order[:12]], **contrasts(mask)}
    return {"per_document": per_document, "leave_one_out": loo, "exclude_12_lowest_intact_loss": low_loss}


def summarize(result, manifest, resamples=10000):
    expected_meta = ('complete', 'evaluation', MANIFEST_SHA, CALIBRATION_SHA, MODEL, REVISION)
    keys = ('status', 'split', 'manifest_sha256', 'calibration_sha256', 'model', 'revision')
    if tuple(result.get(k) for k in keys) != expected_meta:
        raise ValueError('Expected complete evaluation results for both fixed manifests')
    rows = result['rows']
    if not rows or [r['doc_id'] for r in rows] != [r['doc_id'] for r in manifest['evaluation']]:
        raise ValueError('Evaluation document IDs or order differ')
    expected = {'baseline'} | {name for name, *_ in conditions()}
    metrics_set = {'loss', 'kl', 'agreement', 'loss_after_16', 'loss_after_32'}
    overlaps = result['overlaps']
    for k in STATIC_COUNTS:
        if len(overlaps[str(k)]) != LAYERS or any(type(v) is not int or not 0 <= v <= k for v in overlaps[str(k)]):
            raise ValueError('Invalid calibration overlap')
    stable = min(overlaps['4992']) >= 3994
    for row in rows:
        if set(row['conditions']) != expected or set(row['integrity']) != expected - {'baseline'}:
            raise ValueError('Missing or unexpected condition or integrity report')
        for report in row['integrity'].values():
            if report != {'layers': LAYERS, 'positions': LAYERS * 257}:
                raise ValueError('Incomplete intervention coverage')
        for metrics in row['conditions'].values():
            if set(metrics) != metrics_set or not all(np.isfinite(v) for v in metrics.values()) or any(metrics[k] < 0 for k in ('loss', 'loss_after_16', 'loss_after_32')) or not 0 <= metrics['agreement'] <= 1:
                raise ValueError('Invalid document metrics')
        if row['conditions']['baseline'] != row['conditions']['full_retention']:
            raise ValueError('Full-retention control differs')
    def values(name, metric='loss'):
        return np.array([r['conditions'][name][metric] for r in rows], dtype=np.float64)
    rng = np.random.default_rng(48)
    ix = rng.integers(0, len(rows), size=(resamples, len(rows)))
    def bounds(x):
        return np.quantile(x, [.05, .95]).tolist()
    def compare(k, metric='loss'):
        base = values('baseline', metric)
        b = base[ix].mean(axis=1)
        if np.any(b <= 0):
            raise ValueError('Relative loss undefined at zero baseline loss')
        mag = values(f'magnitude_{k}', metric)
        rand = np.stack([values(f'random_{k}_{s}', metric) for s in SEEDS])
        gap = rand.mean(axis=0) - mag
        delta = 100 * (mag.mean() / base.mean() - 1)
        normalized = 100 * gap[ix].mean(axis=1) / b
        return {'intact_loss': float(base.mean()), 'magnitude_loss': float(mag.mean()),
                'random_loss_by_seed': rand.mean(axis=1).tolist(), 'relative_loss_percent': float(delta),
                'relative_loss_one_sided_95_bounds': bounds(100 * (mag[ix].mean(axis=1) / b - 1)),
                'random_minus_magnitude_nats': float(gap.mean()), 'gap_nats_bounds': bounds(gap[ix].mean(axis=1)),
                'normalized_gap_percent': float(100 * gap.mean() / base.mean()), 'normalized_gap_bounds': bounds(normalized)}
    output = {'documents': len(rows), 'bootstrap_resamples': resamples, 'calibration_overlaps': overlaps,
              'calibration_stable': stable, 'post_training': result.get('post_training'), 'conditions': {}, 'retention_comparisons': {}}
    base = values('baseline')
    b = base[ix].mean(axis=1)
    if np.any(b <= 0):
        raise ValueError('Relative loss undefined at zero baseline loss')
    for name in sorted(expected):
        output['conditions'][name] = {key: float(values(name, key).mean()) for key in sorted(metrics_set)}
        output['conditions'][name]['metric_bounds_90'] = {key: bounds(values(name, key)[ix].mean(axis=1)) for key in sorted(metrics_set)}
        output['conditions'][name]['relative_loss_percent'] = float(100 * (values(name).mean() / base.mean() - 1))
        output['conditions'][name]['relative_loss_bounds'] = bounds(100 * (values(name)[ix].mean(axis=1) / b - 1))
    for k in COUNTS:
        output['retention_comparisons'][str(k)] = compare(k)
    p = output['retention_comparisons']['4992']
    output['precision_gate'] = result.get('precision_gate')
    output['bos_diagnostics'] = result.get('bos_diagnostics')
    output['document_influence'] = document_influence([r['doc_id'] for r in rows], base, values('magnitude_4992'),
                                                     np.stack([values(f'random_4992_{s}') for s in SEEDS]))
    output['primary_verdict'] = verdict(p['relative_loss_one_sided_95_bounds'], p['normalized_gap_bounds'])
    top1 = output['conditions']['magnitude_4992']
    output['top1_preservation'] = {'agreement': top1['agreement'],
                                   'agreement_interval_90': top1['metric_bounds_90']['agreement'],
                                   'descriptive_threshold': 0.95,
                                   'largely_preserved_argmax': top1_preservation(top1['agreement']),
                                   'forward_kl': top1['kl'],
                                   'forward_kl_interval_90': top1['metric_bounds_90']['kl']}
    output['early_target_sensitivity'] = {str(n): compare(4992, f'loss_after_{n}') for n in (16, 32)}
    output['static_comparisons'] = {}
    for k in STATIC_COUNTS:
        gap = values(f'static_{k}') - values(f'magnitude_{k}')
        interval = bounds(100 * gap[ix].mean(axis=1) / b)
        output['static_comparisons'][str(k)] = {'normalized_gap_percent': float(100 * gap.mean() / base.mean()), 'interval_90': interval, 'interpretation': static_verdict(interval, stable)}
    a = output['retention_comparisons']['2160']
    lo, hi = a['relative_loss_one_sided_95_bounds']
    point = a['relative_loss_percent']
    output['aggressive_prediction'] = {'point_estimate_percent': point, 'prediction_miss': not 3 <= point <= 25,
        'next_step': 'investigate_more_aggressive_retention' if hi <= 5 else 'prioritize_higher_retention' if lo > 5 else 'independent_evaluation',
        'investigate_layer_sensitivity': point > 25}
    point = p['relative_loss_percent']
    output['primary_prediction'] = {'predicted_relative_loss_percent': 4, 'subjective_80_interval_percent': [1, 12],
                                    'point_estimate_percent': point, 'prediction_miss': not 1 <= point <= 12}
    output['positive_control'] = {'pilot': result.get('positive_control'),
                                  'evaluation_relative_loss_percent': output['conditions']['random_1382_48']['relative_loss_percent'],
                                  'predicted_relative_loss_percent': 200}
    output['primary_follow_up'] = {'evaluate_additional_capabilities': output['primary_verdict'] == 'confirmed',
        'investigate_higher_retention': p['relative_loss_one_sided_95_bounds'][0] > 5,
        'verify_intervention_and_layer_sensitivity': p['normalized_gap_bounds'][1] <= 5,
        'independent_precision_study': p['relative_loss_one_sided_95_bounds'][0] <= 5 < p['relative_loss_one_sided_95_bounds'][1]}
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--results', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(summarize(json.loads(args.results.read_text(encoding='utf-8')), load_manifest(args.manifest)), indent=2, allow_nan=False))
