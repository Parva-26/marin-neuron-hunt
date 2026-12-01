"""Generate the expanded summary CSV from the archived evaluation."""
import argparse
import csv
import gzip
import json
from pathlib import Path

FIELDS = (
    'condition', 'document', 'tokens', 'raw_energy_retention',
    'dense_target_fvu', 'input_only_fvu', 'median_neuron_r2',
    'mean_latent_jaccard', 'mean_latent_cosine',
    'cosine_without_frequent', 'jaccard_without_frequent',
)


def summary_rows(data):
    rows = []
    for result in data['results']:
        row = {key: result[key] for key in FIELDS[:-2]}
        for metric in ('cosine', 'jaccard'):
            row[metric + '_without_frequent'] = result['excluding_frequent'][metric]['mean']
        rows.append(row)
    if len(rows) != 76 or len({(r['condition'], r['document']) for r in rows}) != 76:
        raise ValueError('Expected 76 unique evaluation rows')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    archive = Path(__file__).resolve().parent / 'expanded_results.json.gz'
    data = json.loads(gzip.decompress(archive.read_bytes()))
    with args.output.open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(summary_rows(data))


if __name__ == '__main__':
    main()
