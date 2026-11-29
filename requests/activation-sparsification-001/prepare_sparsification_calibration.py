"""Select calibration passages independently of the fixed pilot and evaluation splits."""
import argparse
import hashlib
import json
from pathlib import Path

from prepare_sparsification_passages import DATASET, REVISION, PREFIX, MODEL, MODEL_REVISION, SEED, BOS, LENGTH, select

EVALUATION_SHA256 = '0f5d724d8720b92abaf5ddf7a682cd897c6b9ee6c4626f62357b6a1cd5cfe3a7'


def calibration_manifest(raw, rows, sources):
    if hashlib.sha256(raw).hexdigest() != EVALUATION_SHA256:
        raise ValueError('Fixed evaluation manifest checksum mismatch')
    original = json.loads(raw)
    counts, pilot, remaining = select(rows, sources, pilot_n=8, main_n=288)
    evaluation, calibration = remaining[:256], remaining[256:]
    if (counts, pilot, evaluation) != (original['counts'], original['pilot'], original['evaluation']):
        raise ValueError('Selection does not reproduce the fixed evaluation manifest')
    combined = pilot + evaluation + calibration
    for key in ('doc_id', 'source_id', 'start_token_idx'):
        values = [r[key] for r in combined]
        if any(v is None or v == '' for v in values) or len(set(values)) != len(values):
            raise ValueError(f'Missing or duplicate {key}')
    if len({tuple(r['token_ids']) for r in combined}) != 296:
        raise ValueError('Duplicate passage prefix')
    return {'task': 'task #48', 'dataset': DATASET, 'dataset_revision': REVISION,
            'prefix': PREFIX, 'model': MODEL, 'model_revision': MODEL_REVISION,
            'selection_seed': SEED, 'selection_order': 'SHA-256 of seed:doc_id, ascending',
            'eligible_entries_one_based': [265, 296], 'token_positions': [0, LENGTH - 1],
            'bos_token_id': BOS, 'evaluation_manifest_sha256': EVALUATION_SHA256,
            'counts': counts, 'calibration': calibration}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=Path('marin-sparsification-passages.json'))
    parser.add_argument('--output', type=Path, default=Path('marin-sparsification-calibration.json'))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f'Output already exists: {args.output}')
    raw = args.manifest.read_bytes()
    if hashlib.sha256(raw).hexdigest() != EVALUATION_SHA256:
        raise ValueError('Fixed evaluation manifest checksum mismatch')
    import duckdb
    root = f'hf://datasets/{DATASET}@{REVISION}/{PREFIX}/summaries'
    with duckdb.connect() as db:
        db.execute('INSTALL httpfs')
        db.execute('LOAD httpfs')
        print('Reading document metadata', flush=True)
        metadata = db.execute('SELECT doc_id, source_id FROM read_parquet(?)',
                              [root + '/docs.parquet']).fetchall()
        sources = {int(doc): source for doc, source in metadata}
        if len(sources) != len(metadata):
            raise ValueError('Duplicate document metadata IDs')
        print('Reading token IDs at positions 0 through 256', flush=True)
        rows = db.execute('''SELECT doc_id, list(pos ORDER BY pos, token_idx),
                                    list(token_idx ORDER BY pos, token_idx),
                                    list(token_id ORDER BY pos, token_idx)
                             FROM read_parquet(?) WHERE pos BETWEEN 0 AND 256
                             GROUP BY doc_id''', [root + '/tokens.parquet']).fetchall()
    if set(sources) != {int(row[0]) for row in rows}:
        raise ValueError('Document and token metadata do not agree')
    result = calibration_manifest(raw, rows, sources)
    payload = (json.dumps(result, indent=2, ensure_ascii=True) + '\n').encode('utf-8')
    with args.output.open('xb') as f:
        f.write(payload)
    print('Fixed pilot and evaluation reproduced exactly.')
    print(f"Calibration: {len(result['calibration'])} documents; {len(result['calibration']) * LENGTH} activation positions")
    print('Calibration halves: 16 documents each')
    print('SHA-256:', hashlib.sha256(payload).hexdigest())
    print('Saved:', args.output.resolve())


if __name__ == '__main__':
    main()
