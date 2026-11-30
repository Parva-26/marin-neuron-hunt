import unittest
from types import SimpleNamespace
from pathlib import Path
import torch
from run_experiment import (COUNTS, SEEDS, MANIFEST_SHA, CALIBRATION_SHA, MODEL, REVISION, evaluate_document, conditions, load_manifest, load_calibration, positive_control, pilot_precision)
from sparsification import Calibration, verify_selection, mask_mlp, score
from summarize_results import summarize, verdict, static_verdict, document_influence, top1_preservation


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = SimpleNamespace(layers=[SimpleNamespace(mlp=SimpleNamespace(down_proj=torch.nn.Identity())) for _ in range(2)])

    def forward(self, input_ids, use_cache=False):
        x = torch.nn.functional.one_hot(input_ids, num_classes=4).float() + torch.arange(1, 5).float()
        for layer in self.model.layers:
            x = layer.mlp.down_proj(x)
        return SimpleNamespace(logits=x)


class RunnerTests(unittest.TestCase):
    def test_conditions(self):
        self.assertEqual(len(list(conditions())), 27)
        self.assertEqual(len({c[0] for c in conditions()}), 27)

    def test_tiny_model(self):
        rankings = torch.tensor([[3, 2, 1, 0], [3, 2, 1, 0]])
        r = evaluate_document(TinyModel(), {'doc_id': 1, 'token_ids': [0, 1, 2, 3]}, torch.device('cpu'), width=4, counts=(2,), static_counts=(2,), rankings=rankings, pilot=True)
        self.assertEqual(len(r['conditions']), 7)
        self.assertEqual(r['conditions']['baseline'], r['conditions']['full_retention'])
        self.assertGreater(r['conditions']['magnitude_2']['kl'], 0)
        self.assertEqual(r['integrity']['static_2'], {'layers': 2, 'positions': 8})

    def test_positive_control(self):
        def rows(loss):
            return [{"conditions": {"baseline": {"loss": 2.0}, "random_1382_48": {"loss": loss}}} for _ in range(8)]
        self.assertFalse(positive_control(rows(2.1))["passed"])
        self.assertTrue(positive_control(rows(2.11))["passed"])
        self.assertAlmostEqual(positive_control(rows(6.0))["relative_loss_percent"], 200)
        with self.assertRaises(ValueError):
            positive_control(rows(6.0)[:-1])

    def test_precision_gate(self):
        def rows(offset):
            return [{"conditions": {"baseline": {"loss": 2.0}, "magnitude_4992": {"loss": 2.08 + offset * (-1)**i}}} for i in range(8)]
        self.assertTrue(pilot_precision(rows(0.10))["passed"])
        self.assertFalse(pilot_precision(rows(0.20))["passed"])
        self.assertAlmostEqual(pilot_precision(rows(0))["normalized_paired_sd_pp"], 0)
        with self.assertRaises(ValueError):
            pilot_precision(rows(0)[:-1])
        with self.assertRaises(ValueError):
            pilot_precision(rows(float("nan")))

    def test_bos_diagnostics(self):
        c = Calibration(1, 4, torch.device('cpu'))
        layers = [SimpleNamespace(mlp=SimpleNamespace(down_proj=torch.nn.Identity()))]
        x = torch.tensor([[[100., 0., 0., 10.], [0., 7., 6., 1.]]])
        for h in range(2):
            with c.collect(layers, h, (1, 2)):
                layers[0].mlp.down_proj(x)
        ranks, _ = c.finalize((2,))
        self.assertEqual(ranks[0, :2].tolist(), [0, 3])
        d = c.bos_diagnostics(2)
        self.assertEqual(d['bos_positions_per_layer'], [2])
        self.assertEqual(d['removed_fraction'], [1.0])
        self.assertEqual(d['bos_majority_fraction'], [1.0])

    def test_document_influence(self):
        ids = list(range(13, -1, -1))
        base = [1.] * 12 + [2., 3.]
        mag = [1.2] * 12 + [2., 3.]
        rand = [[v + .5 for v in mag]] * 3
        d = document_influence(ids, base, mag, rand)
        self.assertEqual(len(d['leave_one_out']), 14)
        self.assertEqual(d['exclude_12_lowest_intact_loss']['omitted_doc_ids'], list(range(2, 14)))
        self.assertAlmostEqual(d['exclude_12_lowest_intact_loss']['relative_loss_percent'], 0.)
        self.assertAlmostEqual(d['exclude_12_lowest_intact_loss']['normalized_gap_percent'], 20.)
        self.assertAlmostEqual(d['leave_one_out'][0]['relative_loss_percent'], 100 * 2.2 / 16)

    def test_calibration(self):
        model = TinyModel()
        c = Calibration(2, 4, torch.device('cpu'))
        for h in range(2):
            with c.collect(model.model.layers, h, (1, 4)):
                model(torch.tensor([[0, 1, 2, 3]]))
        ranks, overlap = c.finalize((2,))
        self.assertEqual(ranks.tolist(), [[3, 2, 1, 0]] * 2)
        self.assertEqual(overlap, {'2': [2, 2]})

    def test_mask_verification(self):
        x = torch.tensor([[[0., -3., 1., 2.]]])
        i = torch.tensor([[[1, 3]]])
        y = torch.tensor([[[0., -3., 0., 2.]]])
        verify_selection(x, y, i, 2, 'magnitude')
        with self.assertRaises(RuntimeError):
            verify_selection(x, x, i, 2, 'magnitude')
        with self.assertRaises(RuntimeError):
            verify_selection(x, y, torch.tensor([[[1, 1]]]), 2, 'magnitude')
        with self.assertRaises(RuntimeError):
            verify_selection(x, torch.tensor([[[0., -3., 1., 0.]]]), torch.tensor([[[1, 2]]]), 2, 'magnitude')
        verify_selection(torch.zeros_like(x), torch.zeros_like(x), torch.tensor([[[0, 1]]]), 2, 'magnitude')

    def test_early_targets(self):
        ids = torch.zeros((1, 40), dtype=torch.long)
        logits = torch.zeros((1, 40, 2))
        logits[:, :16, 0] = -8
        m = score(logits, ids, logits)
        self.assertGreater(m['loss'].item(), m['loss_after_16'].item())
        self.assertAlmostEqual(m['loss_after_16'].item(), m['loss_after_32'].item())

    def test_top1_descriptive_threshold(self):
        self.assertTrue(top1_preservation(0.95))
        self.assertFalse(top1_preservation(0.94999))
        with self.assertRaises(ValueError):
            top1_preservation(float('nan'))

    def test_readout_boundaries(self):
        self.assertEqual(verdict([0, 5], [5.01, 9]), 'confirmed')
        self.assertEqual(verdict([0, 5], [0, 5]), 'refuted')
        self.assertEqual(verdict([4, 6], [6, 9]), 'inconclusive')
        self.assertEqual(static_verdict([-1, 1], True), 'comparable')
        self.assertEqual(static_verdict([2, 4], False), 'inconclusive')

    def test_summary(self):
        def metric(loss):
            return {'loss': loss, 'loss_after_16': loss, 'loss_after_32': loss, 'kl': 0., 'agreement': 1.}
        rows = []
        for i in range(4):
            c = {'baseline': metric(2.), 'full_retention': metric(2.)}
            for k in COUNTS:
                c[f'magnitude_{k}'] = metric(2.04)
                for s in SEEDS:
                    c[f'random_{k}_{s}'] = metric(3.)
            c['static_4992'] = metric(2.04)
            c['static_2160'] = metric(2.5)
            rows.append({'doc_id': i, 'conditions': c, 'integrity': {name: {'layers': 64, 'positions': 64*257} for name in c if name != 'baseline'}})
        result = {'status': 'complete', 'split': 'evaluation', 'manifest_sha256': MANIFEST_SHA, 'calibration_sha256': CALIBRATION_SHA, 'model': MODEL, 'revision': REVISION, 'rows': rows, 'overlaps': {'4992': [3994]*64, '2160': [1800]*64}}
        manifest = {'evaluation': [{'doc_id': i} for i in range(4)]}
        summary = summarize(result, manifest, resamples=100)
        self.assertAlmostEqual(summary['retention_comparisons']['4992']['relative_loss_percent'], 2.)
        self.assertEqual(summary['primary_verdict'], 'confirmed')
        self.assertTrue(summary['top1_preservation']['largely_preserved_argmax'])
        for r in rows:
            r['conditions']['magnitude_4992']['agreement'] = 0.94
        low_agreement = summarize(result, manifest, resamples=100)
        self.assertEqual(low_agreement['primary_verdict'], 'confirmed')
        self.assertFalse(low_agreement['top1_preservation']['largely_preserved_argmax'])
        self.assertFalse(summary['primary_prediction']['prediction_miss'])
        self.assertTrue(summary['primary_follow_up']['evaluate_additional_capabilities'])
        self.assertAlmostEqual(summary['positive_control']['evaluation_relative_loss_percent'], 50)
        self.assertEqual(summary['static_comparisons']['4992']['interpretation'], 'comparable')
        for r in rows:
            r['conditions']['magnitude_4992'] = metric(2.3)
        failed = summarize(result, manifest, resamples=100)
        self.assertEqual(failed['primary_verdict'], 'refuted')
        self.assertTrue(failed['primary_prediction']['prediction_miss'])
        self.assertTrue(failed['primary_follow_up']['investigate_higher_retention'])
        result['overlaps']['4992'][0] = 3993
        self.assertEqual(summarize(result, manifest, resamples=100)['static_comparisons']['2160']['interpretation'], 'inconclusive')


if __name__ == '__main__':
    unittest.main()
