"""Select disjoint, reproducible corpus passages for Marin sparsification evaluation."""
import argparse
import hashlib
import json
from pathlib import Path

DATASET = 'Station-house/marin-32b-neuron-atlas'
REVISION = '6402b9eb747e285b2809d0c51a1b1b8bc2da27a8'
PREFIX = 'pilot/fineweb-10m-sparse'
MODEL = 'marin-community/marin-32b-base'
MODEL_REVISION = 'f19b346615212ff9a6d92c10861a9cdb100cbf97'
SEED = 48
BOS = 128000
VOCAB = 128256
LENGTH = 257


def select(rows, sources, pilot_n=8, main_n=256):
    """Hash-order documents, excluding invalid windows and exact prefix duplicates."""
    if pilot_n < 1 or main_n < 1:
        raise ValueError('Pilot and evaluation sizes must be positive')
    ordered = sorted(rows, key=lambda row: (hashlib.sha256(
        f'{SEED}:{int(row[0])}'.encode('ascii')).digest(), int(row[0])))
    seen_ids, seen_sources, seen_sequences = set(), set(), set()
    selected = []
    counts = {'documents': len(rows), 'invalid_window': 0,
              'duplicate_source': 0, 'duplicate_prefix': 0, 'eligible_unique': 0}
    for doc, positions, indices, ids in ordered:
        doc = int(doc)
        if doc in seen_ids or doc not in sources:
            raise ValueError(f'Unexpected or repeated document ID: {doc}')
        seen_ids.add(doc)
        if (positions != list(range(LENGTH))
                or len(indices) != LENGTH
                or any(i is None for i in indices)
                or any(b != a + 1 for a, b in zip(indices, indices[1:]))
                or len(ids) != LENGTH
                or ids[0] != BOS
                or any(i is None or not 0 <= i < VOCAB for i in ids)):
            counts['invalid_window'] += 1
            continue
        source = sources[doc]
        seq = tuple(ids)
        if source is not None and source != '' and source in seen_sources:
            counts['duplicate_source'] += 1
            continue
        if seq in seen_sequences:
            counts['duplicate_prefix'] += 1
            continue
        if source is not None and source != '':
            seen_sources.add(source)
        seen_sequences.add(seq)
        counts['eligible_unique'] += 1
        if len(selected) < pilot_n + main_n:
            selected.append({'doc_id': doc, 'source_id': source,
                             'start_token_idx': int(indices[0]),
                             'token_ids': list(seq)})
    if len(selected) != pilot_n + main_n:
        raise ValueError('Insufficient eligible distinct documents')
    return counts, selected[:pilot_n], selected[pilot_n:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('marin-sparsification-passages.json'))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f'Output already exists: {args.output}')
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
    counts, pilot, main_rows = select(rows, sources)
    manifest = {'task': 'task #48', 'dataset': DATASET, 'dataset_revision': REVISION,
                'prefix': PREFIX, 'model': MODEL, 'model_revision': MODEL_REVISION,
                'selection_seed': SEED, 'selection_order': 'SHA-256 of seed:doc_id, ascending',
                'token_positions': [0, LENGTH - 1], 'bos_token_id': BOS,
                'scored_tokens_per_passage': LENGTH - 1, 'counts': counts,
                'pilot': pilot, 'evaluation': main_rows}
    payload = (json.dumps(manifest, indent=2, ensure_ascii=True) + '\n').encode('utf-8')
    with args.output.open('xb') as f:
        f.write(payload)
    print(json.dumps(counts, indent=2))
    print(f'Pilot: {len(pilot)} documents; {len(pilot)*(LENGTH - 1)} scored tokens')
    print(f'Evaluation: {len(main_rows)} documents; {len(main_rows)*(LENGTH - 1)} scored tokens')
    print(f'SHA-256: {hashlib.sha256(payload).hexdigest()}')
    print(f'Saved: {args.output.resolve()}')


if __name__ == '__main__':
    main()
