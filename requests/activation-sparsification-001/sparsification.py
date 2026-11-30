"""Activation retention, calibration and next-token metrics for dense SwiGLU models."""
from contextlib import contextmanager
import hashlib
import torch
import torch.nn.functional as F


def random_seed(seed, doc_id, layer):
    key = f"{seed}:{doc_id}:{layer}".encode("ascii")
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") & ((1 << 63) - 1)


def random_ranks(x, doc_ids, layer, seed):
    ranks = []
    for doc_id in doc_ids:
        generator = torch.Generator(device=x.device)
        generator.manual_seed(random_seed(seed, doc_id, layer))
        ranks.append(torch.rand(x.shape[1:], dtype=torch.float64, device=x.device, generator=generator))
    return torch.stack(ranks)


def select_indices(x, k, method, *, doc_ids=None, layer=0, seed=None, static=None):
    if x.ndim != 3 or not x.is_floating_point():
        raise ValueError("Expected floating-point activations [batch, token, neuron]")
    if not isinstance(k, int) or not 1 <= k <= x.shape[-1]:
        raise ValueError("Invalid retention count")
    if method == "magnitude" and k == x.shape[-1]:
        return torch.arange(k, device=x.device).expand(*x.shape[:2], k)
    if method == "magnitude":
        return torch.argsort(x.abs(), dim=-1, descending=True, stable=True)[..., :k]
    if method == "random":
        if seed is None or doc_ids is None or len(doc_ids) != x.shape[0]:
            raise ValueError("Random retention requires a seed and document IDs")
        return torch.argsort(random_ranks(x, doc_ids, layer, seed), dim=-1, stable=True)[..., :k]
    if method == "static":
        if static is None or static.shape != (x.shape[-1],):
            raise ValueError("Missing static ranking")
        return static[:k].to(x.device).expand(*x.shape[:2], k)
    raise ValueError("Unknown retention method")


def retain(x, k, method, **kwargs):
    indices = select_indices(x, k, method, **kwargs)
    return torch.zeros_like(x).scatter_(-1, indices, x.gather(-1, indices))


def verify_selection(original, masked, indices, k, method, *, doc_ids=None, layer=0, seed=None, static=None, thorough=True):
    """Check the selected indices and actual input delivered to a projection."""
    if indices.shape != (*original.shape[:2], k) or indices.dtype != torch.long:
        raise RuntimeError("Incorrect selection shape or dtype")
    if not bool(((indices >= 0) & (indices < original.shape[-1])).all()):
        raise RuntimeError("Selection index out of range")
    membership = torch.zeros_like(original, dtype=torch.bool).scatter_(-1, indices, True)
    if not bool((membership.sum(-1) == k).all()):
        raise RuntimeError("Incorrect number of distinct selected coordinates")
    if not thorough:
        return
    if not bool(torch.isfinite(original).all()) or not torch.equal(masked, torch.where(membership, original, 0)):
        raise RuntimeError("Masked projection input does not preserve selected values and zero excluded values")
    if method == "static":
        expected = static[:k].to(original.device).expand_as(indices)
        if not torch.equal(indices.sort(-1).values, expected.sort(-1).values):
            raise RuntimeError("Static selection differs from frozen ranking")
        return
    # Independently check the selection boundary and tie rule without a second full sort.
    ranks = original.abs() if method == "magnitude" else -random_ranks(original, doc_ids, layer, seed)
    if k == original.shape[-1]:
        return
    boundary = ranks.masked_fill(~membership, float('inf')).amin(-1, keepdim=True)
    if bool(((ranks > boundary) & ~membership).any()):
        raise RuntimeError("A higher-ranked coordinate was excluded")
    coords = torch.arange(original.shape[-1], device=original.device).expand_as(original)
    last_selected = torch.where(membership & (ranks == boundary), coords, -1).amax(-1, keepdim=True)
    if bool(((ranks == boundary) & ~membership & (coords < last_selected)).any()):
        raise RuntimeError("Selection violates the deterministic tie rule")


@contextmanager
def mask_mlp(layers, k, method, *, doc_ids=None, seed=None, rankings=None, thorough=True, expected_positions=None):
    """Install masking and subsequent verification pre-hooks for one forward."""
    handles = []
    calls = [0] * len(layers)
    checked = [0] * len(layers)
    pending = {}
    report = {"layers": 0, "positions": 0}

    def apply(layer):
        def hook(module, args):
            calls[layer] += 1
            x = args[0]
            static = None if rankings is None else rankings[layer]
            kw = dict(doc_ids=doc_ids, layer=layer, seed=seed, static=static)
            indices = select_indices(x, k, method, **kw)
            masked = torch.zeros_like(x).scatter_(-1, indices, x.gather(-1, indices))
            pending[layer] = (x, indices, kw)
            return (masked, *args[1:])
        return hook

    def check(layer):
        def hook(module, args):
            original, indices, kw = pending.pop(layer)
            if expected_positions is not None and original.shape[:2] != expected_positions:
                raise RuntimeError("Unexpected projection input shape")
            verify_selection(original, args[0], indices, k, method, thorough=thorough, **kw)
            checked[layer] += original.shape[0] * original.shape[1]
        return hook

    try:
        for i, layer in enumerate(layers):
            handles.append(layer.mlp.down_proj.register_forward_pre_hook(apply(i)))
            handles.append(layer.mlp.down_proj.register_forward_pre_hook(check(i)))
        yield report
        if pending or any(n != 1 for n in calls) or any(n == 0 for n in checked):
            raise RuntimeError(f"Incomplete or repeated projection coverage: {calls}")
        report.update(layers=len(layers), positions=sum(checked))
    finally:
        for handle in handles:
            handle.remove()


class Calibration:
    def __init__(self, layers, width, device):
        self.sums = torch.zeros(2, layers, width, dtype=torch.float64, device=device)
        self.positions = torch.zeros(2, layers, dtype=torch.long, device=device)
        self.bos_sums = torch.zeros_like(self.sums)
        self.bos_positions = torch.zeros_like(self.positions)

    @contextmanager
    def collect(self, layers, half, expected_positions):
        handles = []
        calls = [0] * len(layers)
        def hook(i):
            def add(module, args):
                x = args[0]
                if x.shape != (*expected_positions, self.sums.shape[-1]) or not bool(torch.isfinite(x).all()):
                    raise RuntimeError("Invalid calibration input")
                calls[i] += 1
                self.sums[half, i] += x.abs().sum(dim=(0, 1), dtype=torch.float64)
                self.positions[half, i] += x.shape[0] * x.shape[1]
                self.bos_sums[half, i] += x[:, 0, :].abs().sum(dim=0, dtype=torch.float64)
                self.bos_positions[half, i] += x.shape[0]
            return add
        try:
            for i, layer in enumerate(layers):
                handles.append(layer.mlp.down_proj.register_forward_pre_hook(hook(i)))
            yield
            if any(n != 1 for n in calls):
                raise RuntimeError("Incomplete calibration coverage")
        finally:
            for h in handles:
                h.remove()

    def finalize(self, counts=(4992, 2160)):
        if bool((self.positions <= 0).any()):
            raise RuntimeError("Empty calibration half")
        half = torch.argsort(self.sums / self.positions[..., None], dim=-1, descending=True, stable=True)
        full = torch.argsort(self.sums.sum(0) / self.positions.sum(0)[..., None], dim=-1, descending=True, stable=True)
        overlaps = {}
        for k in counts:
            a = torch.zeros_like(half[0], dtype=torch.bool).scatter_(-1, half[0, :, :k], True)
            b = torch.zeros_like(half[1], dtype=torch.bool).scatter_(-1, half[1, :, :k], True)
            overlaps[str(k)] = (a & b).sum(-1).cpu().tolist()
        return full, overlaps

    def bos_diagnostics(self, k=4992):
        total = self.sums.sum(0)
        bos = self.bos_sums.sum(0)
        non_bos_count = (self.positions - self.bos_positions).sum(0)
        if not 1 <= k <= total.shape[-1] or bool((non_bos_count <= 0).any()):
            raise ValueError("Invalid BOS diagnostic configuration")
        full = torch.argsort(total, dim=-1, descending=True, stable=True)[..., :k]
        without_bos = torch.argsort((total - bos) / non_bos_count[:, None], dim=-1, descending=True, stable=True)[..., :k]
        membership = torch.zeros_like(total, dtype=torch.bool).scatter_(-1, without_bos, True)
        removed = (~membership.gather(-1, full)).sum(-1)
        dominated = (bos.gather(-1, full) > 0.5 * total.gather(-1, full)).sum(-1)
        return {"k": k, "bos_positions_per_layer": self.bos_positions.sum(0).cpu().tolist(),
                "removed_count": removed.cpu().tolist(), "removed_fraction": (removed.double() / k).cpu().tolist(),
                "bos_majority_count": dominated.cpu().tolist(), "bos_majority_fraction": (dominated.double() / k).cpu().tolist()}


def score(logits, input_ids, baseline_logits):
    """Per-document next-token loss, forward KL and top-1 agreement."""
    if logits.ndim != 3 or logits.shape != baseline_logits.shape or logits.shape[:2] != input_ids.shape or input_ids.shape[1] < 2:
        raise ValueError("Logits and token IDs must have matching batch and sequence dimensions")
    lp = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
    base = F.log_softmax(baseline_logits[:, :-1, :].float(), dim=-1)
    if not bool(torch.isfinite(lp).all()) or not bool(torch.isfinite(base).all()):
        raise ValueError("Non-finite log probabilities")
    token_loss = -lp.gather(-1, input_ids[:, 1:, None]).squeeze(-1)
    out = {"loss": token_loss.mean(-1), "kl": (base.exp() * (base - lp)).sum(-1).mean(-1),
           "agreement": (base.argmax(-1) == lp.argmax(-1)).float().mean(-1)}
    for n in (16, 32):
        if token_loss.shape[-1] > n:
            out[f"loss_after_{n}"] = token_loss[:, n:].mean(-1)
    return out
