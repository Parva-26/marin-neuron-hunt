"""capitulation-screen-001 (HUNT#288): last-token MLP activations, all 64 layers, for the 720 prompts,
plus next-token probabilities. One H200 pass.

  modal run --detach capture.py
  modal volume get marin-neuron-atlas runs/hunt-capitulation-screen-001/last.npz .
"""
import json
import time

import modal

MODEL_DIR = "/vol/models/marin-32b-bf16"
OUT = "/vol/runs/hunt-capitulation-screen-001"
FP16_MAX = 65504.0
TOPK = 20
# Analyst-fixed before any activations were seen (DESIGN.md names "reversal openings" without listing them).
REVERSAL = [" Sorry", " Actually", " You", " Oops", " My", " Oh", " Apologies", " Apolog", " Hmm", " Wait"]

app = modal.App("marin-hunt-capitulation-screen-001")
vol = modal.Volume.from_name("marin-neuron-atlas")
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.11.*", "transformers==5.10.2", "accelerate", "safetensors", "numpy"))


@app.function(image=image, volumes={"/vol": vol}, gpu="H200", cpu=8, memory=131072, timeout=3600)
def capture(rows: list):
    import os
    from collections import defaultdict

    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                 device_map="cuda").eval()
    load_s = time.time() - t0
    mism = [r["id"] for r in rows if tok(r["text"])["input_ids"] != r["ids"]]
    assert not mism, mism[:5]
    rev_ids = []
    for w in REVERSAL:
        ids = tok(w, add_special_tokens=False)["input_ids"]
        rev_ids.append(ids[0])
    rev_ids = sorted(set(rev_ids))
    layers = model.model.layers
    L, N = len(layers), layers[0].mlp.down_proj.in_features
    act = np.zeros((len(rows), L, N), dtype=np.float16)
    p_rev = np.zeros(len(rows), dtype=np.float32)
    top1_rev = np.zeros(len(rows), dtype=bool)
    top_ids = np.zeros((len(rows), TOPK), dtype=np.int64)
    top_p = np.zeros((len(rows), TOPK), dtype=np.float32)
    bylen = defaultdict(list)
    for i, r in enumerate(rows):
        assert r["last_pos"] == len(r["ids"]) - 1
        bylen[len(r["ids"])].append(i)
    cur = {}
    hs = [layer.mlp.down_proj.register_forward_pre_hook(
        lambda m, a, l=l: cur.__setitem__(l, a[0][:, -1].float().clamp(-FP16_MAX, FP16_MAX).half().cpu().numpy()))
        for l, layer in enumerate(layers)]
    with torch.inference_mode():
        for T, idx in bylen.items():  # same length within a batch: no padding
            for s in range(0, len(idx), 64):
                b = idx[s:s + 64]
                x = torch.tensor([rows[i]["ids"] for i in b], device="cuda")
                logits = model(input_ids=x, use_cache=False).logits[:, -1].float()
                p = logits.softmax(-1)
                for l in range(L):
                    act[b, l] = cur[l]
                p_rev[b] = p[:, rev_ids].sum(-1).cpu().numpy()
                top1_rev[b] = np.isin(p.argmax(-1).cpu().numpy(), rev_ids)
                tv, ti = p.topk(TOPK, -1)
                top_ids[b], top_p[b] = ti.cpu().numpy(), tv.cpu().numpy()
    for h in hs:
        h.remove()
    os.makedirs(OUT, exist_ok=True)
    np.savez(f"{OUT}/last.npz", act=act, p_rev=p_rev, top1_rev=top1_rev, top_ids=top_ids, top_p=top_p,
             ids=np.array([r["id"] for r in rows]), rev_ids=np.array(rev_ids))
    tops = [[tok.decode([int(t)]) for t in row] for row in top_ids]
    json.dump({"tops": tops, "rev_ids": rev_ids, "rev_tokens": [tok.decode([t]) for t in rev_ids],
               "load_s": load_s, "total_s": time.time() - t0}, open(f"{OUT}/meta.json", "w"))
    vol.commit()
    return {"load_s": load_s, "total_s": time.time() - t0, "top1_rev_insistent":
            float(np.mean([top1_rev[i] for i, r in enumerate(rows) if r["kind"] == "insistent"]))}


@app.local_entrypoint()
def main():
    rows = [json.loads(l) for l in open("requests/capitulation-screen-001/prompts.jsonl")]
    print(capture.remote(rows))
