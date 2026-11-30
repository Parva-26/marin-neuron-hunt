"""Validate and summarize the archived steering comparison without network access."""
import argparse
import itertools
import json
import math
import statistics
from collections import Counter
from pathlib import Path


def summarize(data):
    records = data['records']
    if len(records) != data['n_experiments'] or len({r['request'] for r in records}) != len(records):
        raise ValueError('Invalid experiment count or duplicate request')
    rows, prompts, statuses = [], Counter(), Counter()
    for r in records:
        effects = {p['prompt']: p['effect_nats'] for p in r['prompt_effects']}
        values = list(effects.values())
        if not values or len(values) != r['n_prompts'] or len(values) != len(r['prompt_effects']):
            raise ValueError('Invalid prompt count or duplicate within request')
        if not all(math.isfinite(v) for v in values):
            raise ValueError('Nonfinite prompt effect')
        if not math.isclose(statistics.mean(values), r['mean_effect_nats'], abs_tol=1e-8, rel_tol=1e-6):
            raise ValueError('Mean effect mismatch')
        pos = sum(v > 0 for v in values)
        if pos != r['positive_prompt_effects']:
            raise ValueError('Positive effect count mismatch')
        if not all(math.isfinite(r[k]) for k in ('mean_effect_nats', 'baseline_p95_nats', 'set_to', 'k')):
            raise ValueError('Nonfinite experiment summary')
        if r['raised_tail_size'] != 10 or r['opposite_tail_size'] != 10 or not r['targets']:
            raise ValueError('Invalid stored tail size or empty targets')
        if r['side'] not in ('+', '-') or r['k'] != 4 or r['set_to'] * (1 if r['side'] == '+' else -1) <= 0:
            raise ValueError('Unexpected steering setting')
        if r['model'].rsplit('@', 1)[-1] != data['model_revision'] or r['baseline_n'] != 100:
            raise ValueError('Unexpected model or baseline size')
        expected = 'confirmed' if r['mean_effect_nats'] > max(0, r['baseline_p95_nats']) else 'refuted'
        if r['outcome'] != expected:
            raise ValueError('Outcome mismatch')
        counts = Counter(t['status'] for t in r['targets'])
        if len({t['token_id'] for t in r['targets']}) != len(r['targets']):
            raise ValueError('Duplicate target ID')
        seen_ranks = set()
        for t in r['targets']:
            status = t['status']
            if status in ('in_raised_tail', 'in_opposite_tail'):
                sign = 1 if r['side'] == '+' else -1
                if not all(math.isfinite(t[k]) for k in ('raw_lens_value', 'signed_lens_value')):
                    raise ValueError('Nonfinite lens value')
                if t['signed_lens_value'] != sign * t['raw_lens_value']:
                    raise ValueError('Signed lens value mismatch')
                rank_key = 'raised_tail_rank' if status == 'in_raised_tail' else 'opposite_tail_rank'
                key = (status, t[rank_key])
                if key in seen_ranks:
                    raise ValueError('Duplicate tail rank')
                seen_ranks.add(key)
            if status == 'in_raised_tail':
                if not 1 <= t['raised_tail_rank'] <= r['raised_tail_size']:
                    raise ValueError('Invalid raised-tail rank')
            elif status == 'in_opposite_tail':
                if not 1 <= t['opposite_tail_rank'] <= r['opposite_tail_size']:
                    raise ValueError('Invalid opposite-tail rank')
            elif status == 'not_in_stored_tails':
                if any(k in t for k in ('raised_tail_rank', 'opposite_tail_rank', 'raw_lens_value', 'signed_lens_value')):
                    raise ValueError('Unobserved rank or score reported')
            else:
                raise ValueError('Unknown target status')
        prompts.update(effects.keys())
        statuses.update(counts)
        rows.append({'request': r['request'], 'side': r['side'], 'n_prompts': len(values),
                     'positive_prompt_effects': pos, 'n_targets': len(r['targets']),
                     'raised_tail_hits': counts['in_raised_tail'],
                     'mean_effect_nats': statistics.mean(values),
                     'median_effect_nats': statistics.median(values),
                     'min_effect_nats': min(values), 'max_effect_nats': max(values),
                     'baseline_p95_nats': r['baseline_p95_nats'],
                     'mean_minus_baseline_p95_nats': statistics.mean(values)-r['baseline_p95_nats'],
                     'targets_outside_both_tails': [t['token'] for t in r['targets'] if t['status']=='not_in_stored_tails']})
    if sum(prompts.values()) != data['n_prompt_instances'] or len(prompts) != data['n_distinct_prompt_strings']:
        raise ValueError('Prompt totals mismatch')
    overlaps = []
    for a,b in itertools.combinations(records,2):
        x = {p['prompt']:p['effect_nats'] for p in a['prompt_effects']}
        y = {p['prompt']:p['effect_nats'] for p in b['prompt_effects']}
        common = sorted(x.keys() & y.keys())
        if common:
            diffs = [x[p]-y[p] for p in common]
            overlaps.append({'request_a':a['request'],'request_b':b['request'],'n_shared':len(common),
                             'mean_a_minus_b_nats':statistics.mean(diffs),
                             'n_a_greater':sum(v>0 for v in diffs)})
    return {'n_experiments':len(rows),'n_confirmed':sum(r['outcome']=='confirmed' for r in records),
            'n_prompt_instances':sum(prompts.values()),'n_distinct_prompt_strings':len(prompts),
            'prompt_multiplicity':dict(sorted(Counter(prompts.values()).items())),
            'n_positive_prompt_effects':sum(r['positive_prompt_effects'] for r in rows),
            'target_status_counts':dict(statuses), 'experiments':rows,'shared_prompt_comparisons':overlaps}


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=here/'results.json')
    parser.add_argument('--output',type=Path,default=here/'summary.json')
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding='utf-8'))
    args.output.write_text(json.dumps(summarize(data),indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print('Saved:',args.output)


if __name__=='__main__':
    main()
