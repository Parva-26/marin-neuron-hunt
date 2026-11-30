import unittest
from types import SimpleNamespace

import torch

from sparsification import mask_mlp, retain, score


class RetentionTests(unittest.TestCase):
    def test_magnitude_signed_values_and_ties(self):
        x = torch.tensor([[[1., -5., 5., 3.], [-3., 1., 4., -4.]]])
        self.assertTrue(torch.equal(retain(x, 2, "magnitude"), torch.tensor([[[0., -5., 5., 0.], [0., 0., 4., -4.]]])))
        self.assertEqual(retain(x, 1, "magnitude")[0, 0].tolist(), [0., -5., 0., 0.])
        self.assertEqual(x[0, 0].tolist(), [1., -5., 5., 3.])

    def test_full_retention(self):
        x = torch.randn(2, 3, 7).bfloat16()
        self.assertTrue(torch.equal(x, retain(x, 7, "magnitude")))

    def test_random_count_and_batch_invariance(self):
        x = torch.arange(1, 65).float().reshape(2, 4, 8)
        kw = {"seed": 48, "layer": 3}
        a = retain(x, 3, "random", doc_ids=[21, 42], **kw)
        b = torch.cat([retain(x[i:i+1], 3, "random", doc_ids=[d], **kw) for i, d in enumerate([21, 42])])
        self.assertTrue(torch.equal(a, b))
        self.assertTrue((a.count_nonzero(dim=-1) == 3).all())
        self.assertTrue(((a == x) | (a == 0)).all())
        self.assertFalse(torch.equal(a, retain(x, 3, "random", doc_ids=[21, 42], seed=49, layer=3)))
        self.assertFalse(torch.equal(a, retain(x, 3, "random", doc_ids=[21, 42], seed=48, layer=4)))

    def test_invalid_conditions(self):
        x = torch.ones(1, 1, 4)
        for k, method in [(0, "magnitude"), (5, "magnitude"), (2, "unknown"), (2, "random")]:
            with self.assertRaises(ValueError):
                retain(x, k, method)

    def test_hook_cleanup(self):
        layers = [SimpleNamespace(mlp=SimpleNamespace(down_proj=torch.nn.Identity())) for _ in range(2)]
        x = torch.tensor([[[1., 4., -3.]]])
        with mask_mlp(layers, 1, "magnitude"):
            for layer in layers:
                self.assertTrue(torch.equal(layer.mlp.down_proj(x), torch.tensor([[[0., 4., 0.]]])))
        for layer in layers:
            self.assertTrue(torch.equal(layer.mlp.down_proj(x), x))
        with self.assertRaises(RuntimeError):
            with mask_mlp(layers, 1, "magnitude"):
                pass
        self.assertTrue(torch.equal(layers[0].mlp.down_proj(x), x))

    def test_shifted_loss_and_identical_distribution(self):
        ids = torch.tensor([[0, 1, 2]])
        logits = torch.tensor([[[0., 5., 0.], [0., 0., 5.], [100., 0., 0.]]])
        metrics = score(logits, ids, logits)
        self.assertLess(metrics["loss"].item(), .02)
        self.assertAlmostEqual(metrics["kl"].item(), 0.)
        self.assertEqual(metrics["agreement"].item(), 1.)
        altered = score(torch.zeros_like(logits), ids, logits)
        self.assertAlmostEqual(altered["loss"].item(), 1.0986123, places=6)
        self.assertGreater(altered["kl"].item(), 0.)
        self.assertEqual(altered["agreement"].item(), 0.)


if __name__ == "__main__":
    unittest.main()
