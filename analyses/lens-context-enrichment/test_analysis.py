"""Check context matching and the arithmetic of saved evaluation summaries."""
import json
import unittest
from pathlib import Path

import numpy as np

from analyze import context_keys, matched_rates, summarize


class MatchingTests(unittest.TestCase):
    def test_randomized_reference_rates(self):
        rng = np.random.default_rng(47)
        for _ in range(100):
            ref = rng.integers(0, 15, size=80)
            hits = rng.integers(0, 2, size=80)
            cases = rng.integers(0, 20, size=25)
            counts, rates = matched_rates(ref, hits, cases)
            expected_counts = [int((ref == k).sum()) for k in cases]
            expected_rates = [hits[ref == k].mean() if n else np.nan
                              for k, n in zip(cases, expected_counts)]
            np.testing.assert_array_equal(counts, expected_counts)
            np.testing.assert_allclose(rates, expected_rates, equal_nan=True)

    def test_context_order(self):
        tok = np.array([1, 2, 3, 2, 1, 3])
        pos = np.array([2, 5])
        np.testing.assert_array_equal(context_keys(tok, pos, 4, 2), [11, 7])
        np.testing.assert_array_equal(context_keys(tok, pos, 4, 3), [27, 39])

    def test_document_weighting(self):
        out = summarize(np.array([1, 1, 0]), np.array([.2, .2, .2]),
                        np.ones(3, dtype=bool), np.array([1, 1, 2]))
        self.assertAlmostEqual(out['excess_rate'], 2/3-.2)
        self.assertAlmostEqual(out['document_weighted_excess'], .3)
        self.assertAlmostEqual(out['omit_most_hits']['excess_rate'], -.2)

    def test_empty_cases(self):
        n, p = matched_rates(np.array([1]), np.array([1]), np.array([], dtype=int))
        self.assertEqual(len(n), 0)
        self.assertEqual(len(p), 0)
        self.assertIsNone(summarize(np.array([]), np.array([]),
                                   np.array([], dtype=bool), np.array([]))['excess_rate'])


class ResultTests(unittest.TestCase):
    def test_saved_summaries(self):
        data = json.loads(Path(__file__).with_name('results.json').read_text(encoding='utf-8'))
        self.assertEqual(len(data['poles']), 8)
        self.assertEqual(len(set(data['reference_document_ids'])), 2441)
        self.assertEqual(data['revision'], '6402b9eb747e285b2809d0c51a1b1b8bc2da27a8')
        for pole in data['poles'].values():
            for split in pole['splits'].values():
                for group in split['support_sensitivity'].values():
                    primary = group['two_token']
                    for key in ('unconditional', 'current_token', 'two_token'):
                        row = group[key]
                        self.assertEqual(row['n'], primary['n'])
                        self.assertEqual(row['hits'], primary['hits'])
                        if row['n']:
                            self.assertAlmostEqual(row['observed_rate'], row['hits']/row['n'])
                            self.assertAlmostEqual(row['excess_rate'], row['observed_rate']-row['expected_rate'])
                            self.assertGreaterEqual(row['expected_rate'], 0)
                            self.assertLessEqual(row['expected_rate'], 1)
                        else:
                            self.assertIsNone(row['excess_rate'])
                    if split['heldout_firings']:
                        self.assertAlmostEqual(group['coverage'], primary['n']/split['heldout_firings'])
                primary = split['support_sensitivity']['20']['two_token']
                strata = split['activation_strata']
                if 'above_median' in strata:
                    groups = [strata['at_or_below_median'], strata['above_median']]
                    for field in ('n', 'hits'):
                        self.assertEqual(sum(g[field] for g in groups), primary[field])
                    if primary['n']:
                        weighted = sum(g['n']*g['excess_rate'] for g in groups if g['n'])/primary['n']
                        self.assertAlmostEqual(weighted, primary['excess_rate'])


if __name__ == '__main__':
    unittest.main()
