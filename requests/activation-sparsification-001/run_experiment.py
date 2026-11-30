"""Run calibration, engineering pilot and fixed evaluation in one GPU allocation."""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import torch
import statistics
import subprocess
from sparsification import Calibration, mask_mlp, score

MODEL = 'marin-community/marin-32b-base'
REVISION = 'f19b346615212ff9a6d92c10861a9cdb100cbf97'
MANIFEST_SHA = '0f5d724d8720b92abaf5ddf7a682cd897c6b9ee6c4626f62357b6a1cd5cfe3a7'
CALIBRATION_SHA = 'b0c9eb6415770ee2f11f4422d3ff2934895cca213e4aa6b7c58ba6f93ba25d12'
WIDTH, LAYERS = 27648, 64
COUNTS = (13824, 6912, 4992, 3456, 2160, 1382)
STATIC_COUNTS = (4992, 2160)
SEEDS = (48, 49, 50)
POSITIVE_CONTROL = "random_1382_48"


def positive_control(rows):
    """Check the fixed positive control on the completed pilot."""
    if len(rows) != 8:
        raise ValueError("Positive control requires all eight pilot documents")
    baseline = math.fsum(r["conditions"]["baseline"]["loss"] for r in rows) / len(rows)
    control = math.fsum(r["conditions"][POSITIVE_CONTROL]["loss"] for r in rows) / len(rows)
    if not math.isfinite(baseline) or not math.isfinite(control) or baseline <= 0 or control < 0:
        raise ValueError("Invalid positive-control loss")
    return {"condition": POSITIVE_CONTROL, "intact_loss": baseline, "control_loss": control,
            "relative_loss_percent": 100 * (control / baseline - 1),
            "predicted_relative_loss_percent": 200, "passed": control > 1.05 * baseline}


def pilot_precision(rows):
    """Prospective variance gate for the fixed 4% loss prediction."""
    if len(rows) != 8:
        raise ValueError("Precision gate requires all eight pilot documents")
    base = [r["conditions"]["baseline"]["loss"] for r in rows]
    mag = [r["conditions"]["magnitude_4992"]["loss"] for r in rows]
    if any(not math.isfinite(v) or v < 0 for v in base + mag) or math.fsum(base) <= 0:
        raise ValueError("Invalid pilot losses for precision gate")
    mean_base = math.fsum(base) / len(base)
    s = statistics.stdev(100 * (m - 1.04 * b) / mean_base for b, m in zip(base, mag))
    if not math.isfinite(s):
        raise ValueError("Non-finite precision estimate")
    return {"documents": len(rows), "assumed_relative_increase_percent": 4,
            "normalized_paired_sd_pp": s, "maximum_sd_pp": 6.4, "passed": s <= 6.4}


def read_pinned(path, digest):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f'Manifest checksum mismatch: {path}')
    return json.loads(raw)


def validate_rows(rows):
    for key in ('doc_id', 'source_id', 'start_token_idx'):
        if len({r[key] for r in rows}) != len(rows):
            raise ValueError(f'Duplicate {key}')
    if len({tuple(r['token_ids']) for r in rows}) != len(rows):
        raise ValueError('Duplicate token sequence')
    for r in rows:
        ids = r['token_ids']
        if len(ids) != 257 or ids[0] != 128000 or any(type(i) is not int or not 0 <= i < 128256 for i in ids):
            raise ValueError('Invalid token sequence')
    ordered = sorted(rows, key=lambda r: hashlib.sha256(f"48:{r['doc_id']}".encode()).hexdigest())
    if rows != ordered:
        raise ValueError('Unexpected document ordering')


def load_manifest(path):
    data = read_pinned(path, MANIFEST_SHA)
    if (data['model'], data['model_revision']) != (MODEL, REVISION):
        raise ValueError('Unexpected model revision')
    if len(data['pilot']) != 8 or len(data['evaluation']) != 256:
        raise ValueError('Unexpected split sizes')
    validate_rows(data['pilot'] + data['evaluation'])
    return data


def load_calibration(path, manifest):
    data = read_pinned(path, CALIBRATION_SHA)
    if data['evaluation_manifest_sha256'] != MANIFEST_SHA or len(data['calibration']) != 32:
        raise ValueError('Invalid calibration manifest')
    for key in ('dataset', 'dataset_revision', 'prefix', 'model', 'model_revision', 'selection_seed', 'bos_token_id'):
        if data[key] != manifest[key]:
            raise ValueError(f'Calibration metadata mismatch: {key}')
    validate_rows(manifest['pilot'] + manifest['evaluation'] + data['calibration'])
    return data


def conditions(width=WIDTH, counts=COUNTS, static_counts=STATIC_COUNTS):
    yield 'full_retention', width, 'magnitude', None
    for k in counts:
        yield f'magnitude_{k}', k, 'magnitude', None
        for seed in SEEDS:
            yield f'random_{k}_{seed}', k, 'random', seed
    for k in static_counts:
        yield f'static_{k}', k, 'static', None


def ensure_time(deadline):
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError('Execution budget reached')


@torch.inference_mode()
def evaluate_document(model, row, device, width=WIDTH, counts=COUNTS, static_counts=STATIC_COUNTS,
                      rankings=None, deadline=None, pilot=False):
    ids = torch.tensor([row['token_ids']], dtype=torch.long, device=device)
    layers = model.model.layers

    def forward():
        ensure_time(deadline)
        logits = model(input_ids=ids, use_cache=False).logits
        if not bool(torch.isfinite(logits).all()):
            raise RuntimeError('Non-finite logits')
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        return logits

    def metrics(logits, baseline):
        return {k: float(v.item()) for k, v in score(logits, ids, baseline).items()}

    def masked_forward(k, method, seed):
        with mask_mlp(layers, k, method, doc_ids=[row['doc_id']], seed=seed, rankings=rankings,
                      thorough=pilot, expected_positions=tuple(ids.shape)) as report:
            logits = forward()
        return logits, report

    baseline = forward()
    result = {'baseline': metrics(baseline, baseline)}
    checks, diagnostics = {}, []
    for name, k, method, seed in conditions(width, counts, static_counts):
        logits, report = masked_forward(k, method, seed)
        if name == 'full_retention' and not torch.equal(logits, baseline):
            if not pilot:
                raise RuntimeError('Full-retention control changed logits')
            initial = float((logits.float() - baseline.float()).abs().max())
            del logits
            repeat_base = forward()
            logits, report = masked_forward(k, method, seed)
            diagnostic = {'initial_max_abs_difference': initial,
                          'repeat_max_abs_difference': float((logits.float() - repeat_base.float()).abs().max()),
                          'intact_repeat_exact': torch.equal(repeat_base, baseline)}
            diagnostics.append(diagnostic)
            if not diagnostic['intact_repeat_exact'] or not torch.equal(logits, repeat_base):
                raise RuntimeError(f'Full-retention diagnostic failed: {diagnostic}')
            del repeat_base
        result[name] = metrics(logits, baseline)
        checks[name] = report
        del logits
    return {'doc_id': row['doc_id'], 'conditions': result, 'integrity': checks, 'diagnostic_repeats': diagnostics}


def write_json(path, result):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


@torch.inference_mode()
def fit_rankings(model, data, device, deadline):
    calibration = Calibration(LAYERS, WIDTH, device)
    for i, row in enumerate(data['calibration']):
        ensure_time(deadline)
        ids = torch.tensor([row['token_ids']], dtype=torch.long, device=device)
        with calibration.collect(model.model.layers, i // 16, tuple(ids.shape)):
            # No language-model head is needed to collect MLP activations.
            model.model(input_ids=ids, use_cache=False)
        torch.cuda.synchronize(device)
    if not bool((calibration.positions == 4112).all()):
        raise RuntimeError('Unexpected calibration position count')
    if not bool((calibration.bos_positions == 16).all()):
        raise RuntimeError("Unexpected calibration BOS count")
    rankings, overlaps = calibration.finalize()
    return rankings, overlaps, calibration.bos_diagnostics()


def code_provenance():
    root = Path(__file__).resolve().parent
    files = ('run_experiment.py', 'sparsification.py', 'summarize_results.py', 'DESIGN.md')
    hashes = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in files if (root / name).is_file()}
    try:
        revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True,
                                           stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    return {'git_head': revision, 'file_sha256': hashes}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--calibration', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--max-seconds', type=int, default=7200, help='Total allocation budget, including model loading')
    args = p.parse_args()
    if not 0 < args.max_seconds <= 7200:
        p.error('Budget must be positive and at most 7200 seconds')
    if args.output_dir.exists():
        p.error('Output directory must not exist')
    start = time.monotonic()
    deadline = start + args.max_seconds
    manifest = load_manifest(args.manifest)
    calibration = load_calibration(args.calibration, manifest)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('A BF16-capable CUDA device is required')
    from transformers import AutoModelForCausalLM
    import transformers
    device = torch.device('cuda:0')
    args.output_dir.mkdir(parents=True)
    info = {'model': MODEL, 'revision': REVISION, 'manifest_sha256': MANIFEST_SHA,
            'calibration_sha256': CALIBRATION_SHA, 'torch': str(torch.__version__),
            'transformers': transformers.__version__, 'cuda': torch.version.cuda,
            'gpu': torch.cuda.get_device_name(device), 'status': 'running',
            'code_provenance': code_provenance(),
            'post_training': {'status': 'omitted', 'reason': 'No provenance-verified post-training manifest was pinned.'}}
    path = args.output_dir / 'run.json'
    write_json(path, info)
    try:
        load_start = time.monotonic()
        model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16,
                                                    device_map={'': 0}, attn_implementation='sdpa').eval()
        layers = model.model.layers
        if len(layers) != LAYERS or any(layer.mlp.down_proj.in_features != WIDTH for layer in layers):
            raise RuntimeError('Unexpected model architecture')
        if any(p.device != device or p.dtype != torch.bfloat16 for p in model.parameters()):
            raise RuntimeError('Model must reside on one CUDA device in BF16')
        info['load_seconds'] = time.monotonic() - load_start
        torch.cuda.reset_peak_memory_stats(device)
        cal_start = time.monotonic()
        rankings, overlaps, bos_diagnostics = fit_rankings(model, calibration, device, deadline)
        info['calibration_seconds'] = time.monotonic() - cal_start
        rank_path = args.output_dir / 'rankings.json'
        write_json(rank_path, {'rankings': rankings.cpu().tolist(), 'overlaps': overlaps, 'bos_diagnostics': bos_diagnostics})
        info.update(ranking_sha256=hashlib.sha256(rank_path.read_bytes()).hexdigest(), overlaps=overlaps, bos_diagnostics=bos_diagnostics)
        write_json(path, info)
        pilot_start = time.monotonic()
        pilot = {**info, 'split': 'pilot', 'status': 'running', 'rows': []}
        pilot_path = args.output_dir / 'pilot.json'
        write_json(pilot_path, pilot)
        try:
            for row in manifest['pilot']:
                pilot['rows'].append(evaluate_document(model, row, device, rankings=rankings, deadline=deadline, pilot=True))
                write_json(pilot_path, pilot)
            pilot['positive_control'] = positive_control(pilot['rows'])
            info['positive_control'] = pilot['positive_control']
            if not pilot['positive_control']['passed']:
                raise RuntimeError('Positive control did not exceed the prespecified 5% pilot loss threshold')
            try:
                pilot['precision_gate'] = pilot_precision(pilot['rows'])
            except ValueError as exc:
                pilot['precision_gate'] = {'passed': False, 'invalid': True, 'reason': str(exc)}
            info['precision_gate'] = pilot['precision_gate']
            if not pilot['precision_gate']['passed']:
                raise RuntimeError('Pilot precision gate failed or was invalid; no main evaluation or primary verdict')
            pilot['status'] = 'complete'
        except Exception as exc:
            pilot['status'] = 'failed'
            pilot['error'] = str(exc)
            raise
        finally:
            pilot['elapsed_seconds'] = time.monotonic() - pilot_start
            write_json(pilot_path, pilot)
        estimate = pilot['elapsed_seconds'] * 32 * 1.25
        remaining = min(5400, deadline - time.monotonic())
        info['budget_decision'] = {'projected_evaluation_seconds': estimate, 'available_seconds': remaining,
                                   'proceed': estimate <= remaining}
        write_json(path, info)
        if estimate > remaining:
            raise RuntimeError('Pilot extrapolation with 25% reserve exceeds remaining budget')
        evaluation = {**info, 'split': 'evaluation', 'status': 'running', 'rows': []}
        evaluation_path = args.output_dir / 'evaluation.json'
        evaluation_start = time.monotonic()
        eval_deadline = min(deadline, evaluation_start + 5400)
        try:
            for row in manifest['evaluation']:
                evaluation['rows'].append(evaluate_document(model, row, device, rankings=rankings, deadline=eval_deadline))
                write_json(evaluation_path, evaluation)
                print(f"{len(evaluation['rows'])}/256 evaluation documents", flush=True)
            ensure_time(eval_deadline)
            evaluation['status'] = 'complete'
        except Exception:
            evaluation['status'] = 'failed'
            raise
        finally:
            evaluation['elapsed_seconds'] = time.monotonic() - evaluation_start
            write_json(evaluation_path, evaluation)
        info['status'] = 'complete'
    except Exception as exc:
        info['status'] = 'failed'
        info['error'] = str(exc)
        raise
    finally:
        info['elapsed_seconds'] = time.monotonic() - start
        info['peak_allocated_bytes'] = torch.cuda.max_memory_allocated(device)
        info['peak_reserved_bytes'] = torch.cuda.max_memory_reserved(device)
        write_json(path, info)


if __name__ == '__main__':
    main()
