"""Measure reconstruction error against the zero-filled atlas-style top-64 input.

Re-encode this condition with the pinned checkpoint and cached inputs.
The original experiment archives and source files remain unchanged.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


def reconstruction_metrics(target, reconstruction):
    """Return pooled squared-error ratios with explicit denominators."""
    x = np.asarray(target, dtype=np.float64)
    r = np.asarray(reconstruction, dtype=np.float64)
    if x.ndim != 2 or x.shape != r.shape or len(x) == 0:
        raise ValueError('Invalid target/reconstruction shapes')
    if not np.isfinite(x).all() or not np.isfinite(r).all():
        raise ValueError('Nonfinite target or reconstruction')
    error = float(np.square(x - r).sum())
    centered = float(np.square(x - x.mean(axis=0)).sum())
    energy = float(np.square(x).sum())
    if not np.isfinite([error, centered, energy]).all():
        raise ValueError('Nonfinite error totals')
    return {
        'tokens': len(x),
        'squared_error': error,
        'target_centered_ss': centered,
        'target_energy': energy,
        'centered_fvu': error / centered if centered > 0 else None,
        'uncentered_error_ratio': error / energy if energy > 0 else None,
    }


def self_test():
    x = np.array([[1, 0], [3, 0]], dtype=np.float32)
    r = np.array([[0, 0], [2, 0]], dtype=np.float32)
    m = reconstruction_metrics(x, r)
    assert m['squared_error'] == 2 and m['centered_fvu'] == 1
    assert m['uncentered_error_ratio'] == 0.2
    assert reconstruction_metrics(x, x)['centered_fvu'] == 0
    assert reconstruction_metrics(np.ones((2, 2)), np.zeros((2, 2)))['centered_fvu'] is None
    assert reconstruction_metrics(np.zeros((2, 2)), np.zeros((2, 2)))['uncentered_error_ratio'] is None
    for bad in (np.array([[np.nan, 0], [3, 0]]), np.ones((3, 2))):
        try:
            reconstruction_metrics(x, bad)
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid reconstruction accepted')
    print('Metric self-tests passed.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, help='Original local directory containing pilot_results.json and hf_cache')
    parser.add_argument('--output', type=Path, help='New supplementary JSON file')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.root is None or args.output is None:
        parser.error('--root and --output are required')
    if args.output.exists():
        raise FileExistsError(args.output)

    import sae_sampling as base
    import extend_sampling as ext

    root = args.root.resolve()
    here = Path(__file__).resolve().parent
    pilot = ext.verify_pilot(root / 'pilot_results.json')
    archive = here / 'expanded_results.json.gz'
    payload = gzip.decompress(archive.read_bytes())
    data = json.loads(payload)
    base.require(data['pilot_sha256'] == ext.PILOT_SHA, 'Wrong pilot archive')
    base.require(data['input_sha256'] == pilot['sha256'] and data['pilot_plan'] == pilot['plan'], 'Input provenance mismatch')
    for name in ('sae_sampling.py', 'extend_sampling.py'):
        base.require(base.sha(here / name) == data['source_sha256'][name], 'Executed source hash mismatch: ' + name)
    paths = ext.cached_inputs(root, pilot)
    x, scale, ids, docs = ext.load_data(paths, pilot['token_ids'])
    base.require(ids.tolist() == data['token_ids'] and docs.tolist() == data['document_ids'], 'Archived token alignment mismatch')
    base.require(len(ids) == len(set(ids.tolist())) == 192
                 and set(docs.tolist()) == {0, 1, 2}
                 and all(np.count_nonzero(docs == j) == 64 for j in (0, 1, 2)),
                 'Invalid token set')
    y, selected = base.sparse(x, 64, 'normalized', scale)
    base.require(selected.shape == (192, 64) and all(len(set(row)) == 64 for row in selected), 'Invalid retention')
    w = base.Weights(paths[pilot['plan']['files'][0]['path']])
    base.require((w.n, w.d) == (base.LATENTS, base.WIDTH), 'Unexpected checkpoint dimensions')
    code = data['latent_codes']['atlas_style_64']
    i = np.asarray(code['indices'])
    v = np.asarray(code['values'], dtype=np.float32)
    base.require(i.shape == v.shape == (192, base.K) and np.issubdtype(i.dtype, np.integer), 'Invalid latent shape')
    base.require(np.all((i >= 0) & (i < w.n)) and all(len(set(row)) == base.K for row in i), 'Invalid latent indices')
    base.require(np.isfinite(v).all() and np.all(v >= 0), 'Invalid latent values')
    r = base.decode(w, i, v)
    rows = {row['document']: row for row in data['results'] if row['condition'] == 'atlas_style_64'}
    masks = [('pooled', np.ones(len(ids), bool))] + [(str(j), docs == j) for j in (0, 1, 2)]
    base.require(set(rows) == {label for label, _ in masks}, 'Missing archived rows')
    archived_results = []
    for label, mask in masks:
        dense = reconstruction_metrics(x[mask], r[mask])
        sparse = reconstruction_metrics(y[mask], r[mask])
        old = rows[label]
        # Allow small floating-point differences across BLAS implementations.
        np.testing.assert_allclose(dense['centered_fvu'], old['dense_target_fvu'], rtol=1e-5, atol=1e-7)
        np.testing.assert_allclose(dense['squared_error'], old['error_totals']['sae_squared_error'], rtol=1e-5, atol=1e-7)
        np.testing.assert_allclose(sparse['target_energy'] / dense['target_energy'], old['raw_energy_retention'], rtol=1e-5, atol=1e-7)
        archived_results.append({'document': label, 'dense_target': dense, 'sparse_target': sparse})

    print('Re-encoding atlas_style_64...', flush=True)
    ni, nv = base.encode(w, y, base.K)
    nr = base.decode(w, ni, nv)
    results = [{'document': label,
                'dense_target': reconstruction_metrics(x[mask], nr[mask]),
                'sparse_target': reconstruction_metrics(y[mask], nr[mask])}
               for label, mask in masks]
    for fresh, archived in zip(results, archived_results, strict=True):
        for target in ('dense_target', 'sparse_target'):
            np.testing.assert_allclose(fresh[target]['squared_error'],
                                       archived[target]['squared_error'],
                                       rtol=1e-5, atol=1e-7,
                                       err_msg=f"Fresh encoding differs for {fresh['document']}: {target}")

    result = {
        'condition': 'atlas_style_64',
        'input_convention': 'Raw signed activations at 64 coordinates selected by abs(activation)/atlas_scale; zero elsewhere',
        'input_source': 'Emulated atlas-style selection on pilot/fineweb-1m/deep, not original sparse records or the training validation split',
        'encoding': 'Fresh float32 encoding and decoding of atlas_style_64 using the pinned checkpoint',
        'metric_note': 'Centered FVU uses per-neuron sample means. Uncentered error ratio uses target energy, as in the trainer validation code. This calculation uses float32 reconstructions, not the original trainer bfloat16 validation.',
        'expanded_json_sha256': hashlib.sha256(payload).hexdigest(),
        'expanded_archive_sha256': base.sha(archive),
        'pilot_sha256': ext.PILOT_SHA,
        'input_sha256': data['input_sha256'],
        'source_sha256': data['source_sha256'],
        'supplement_source_sha256': base.sha(Path(__file__)),
        'numpy': np.__version__,
        'token_ids': ids.tolist(),
        'document_ids': docs.tolist(),
        'archive_checks': 'Dense-target FVU, squared error and retained energy agree for all four groups (rtol=1e-5, atol=1e-7).',
        'results': results,
        'archived_encoding_comparison': {
            'exact_index_row_fraction': float(np.mean(np.all(ni == i, axis=1))),
            'max_abs_reconstruction_difference': float(np.max(np.abs(nr.astype(np.float64) - r))),
            'squared_error_check': 'Fresh and archived reconstructions agree for both targets in all four groups (rtol=1e-5, atol=1e-7).',
            'results': archived_results,
        },
    }
    with args.output.open('x', encoding='utf-8', newline='\n') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')
    for row in results:
        m = row['sparse_target']
        centered = "undefined" if m['centered_fvu'] is None else f"{m['centered_fvu']:.8f}"
        uncentered = "undefined" if m['uncentered_error_ratio'] is None else f"{m['uncentered_error_ratio']:.8f}"
        print(f"{row['document']}: centered FVU={centered}, uncentered error ratio={uncentered}")
    print('Saved', args.output.resolve())


if __name__ == '__main__':
    main()
