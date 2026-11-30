import copy
import json
import unittest
from pathlib import Path
from summarize import summarize


class SummaryTests(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(Path(__file__).with_name('results.json').read_text(encoding='utf-8'))

    def test_totals(self):
        s = summarize(self.data)
        self.assertEqual((s['n_experiments'],s['n_confirmed'],s['n_positive_prompt_effects']), (7,7,128))
        self.assertEqual(s['target_status_counts'],{'in_raised_tail':24,'not_in_stored_tails':3})
        self.assertEqual(s['prompt_multiplicity'],{1:28,2:20,3:20})
        self.assertEqual(len(s['shared_prompt_comparisons']),4)

    def test_mean_mismatch(self):
        self.data['records'][0]['mean_effect_nats'] += 1
        with self.assertRaises(ValueError):
            summarize(self.data)

    def test_missing_token_rank(self):
        self.data['records'][-1]['targets'][0]['raised_tail_rank'] = 11
        with self.assertRaises(ValueError):
            summarize(self.data)

    def test_duplicate_prompt(self):
        p = self.data['records'][0]['prompt_effects']
        p[1] = copy.deepcopy(p[0])
        with self.assertRaises(ValueError):
            summarize(self.data)

    def test_outcome_mismatch(self):
        self.data['records'][0]['outcome'] = 'refuted'
        with self.assertRaises(ValueError):
            summarize(self.data)

    def test_nonfinite_baseline(self):
        self.data['records'][0]['baseline_p95_nats'] = float('nan')
        with self.assertRaises(ValueError):
            summarize(self.data)

    def test_signed_lens_value(self):
        self.data['records'][3]['targets'][0]['signed_lens_value'] *= -1
        with self.assertRaises(ValueError):
            summarize(self.data)

    def test_duplicate_rank(self):
        a, b = self.data['records'][0]['targets'][:2]
        b['raised_tail_rank'] = a['raised_tail_rank']
        with self.assertRaises(ValueError):
            summarize(self.data)

    def test_tail_size(self):
        self.data['records'][0]['raised_tail_size'] = 9
        with self.assertRaises(ValueError):
            summarize(self.data)

    def test_invalid_rank(self):
        self.data['records'][0]['targets'][0]['raised_tail_rank'] = 11
        with self.assertRaises(ValueError):
            summarize(self.data)


if __name__=='__main__':
    unittest.main()
