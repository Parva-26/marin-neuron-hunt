"""HUNT#261 hand run: activation-sparsification-001 + dense intact capture of its 296 documents.

    modal run modal_261.py::experiment   # the PR's run_experiment.py + summarize_results.py, unmodified
    modal run modal_261.py::capture      # intact dense act + resid_pre for calibration/pilot/evaluation docs
    modal run modal_261.py::publish      # sync the capture to the public atlas buckets

Only deviation for the experiment: weights load from the volume's bf16 copy of marin-32b-base@f19b346
(same 707 tensors, cast fp32->bf16) instead of downloading the 130 GB fp32 checkpoint.
"""
import hashlib
import json
import os
import subprocess
import sys
import time

import modal

VOL = "/vol"
MODEL_DIR = f"{VOL}/models/marin-32b-bf16"
OUT = f"{VOL}/runs/hunt-pr261"
REQ = "/req"
PREFIX = "experiments/activation-sparsification-001/intact-dense-v1"
BUCKET_ACT = "Station-house/marin-32b-neuron-atlas-activations"
BUCKET_TEXT = "Station-house/marin-32b-neuron-atlas-text"

app = modal.App("hunt-pr261")
vol = modal.Volume.from_name("marin-neuron-atlas")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.11.*", "transformers==5.10.2", "accelerate", "safetensors", "numpy", "pyarrow",
                 "huggingface_hub[hf_xet]==1.33.0")
    .add_local_dir("request", REQ)
)


def _redirect_weights():
    import transformers
    orig = transformers.AutoModelForCausalLM.from_pretrained.__func__

    def patched(cls, name, *a, **kw):
        assert name == "marin-community/marin-32b-base" and kw.pop("revision", None) == "f19b346615212ff9a6d92c10861a9cdb100cbf97"
        return orig(cls, MODEL_DIR, *a, **kw)
    transformers.AutoModelForCausalLM.from_pretrained = classmethod(patched)


@app.function(image=image, volumes={VOL: vol}, gpu="H200", cpu=8, memory=131072, timeout=7800)
def experiment():
    os.chdir(REQ)
    sys.path.insert(0, REQ)
    out = f"{OUT}/run"
    _redirect_weights()
    import run_experiment
    sys.argv = ["run_experiment.py", "--manifest", "marin-sparsification-passages.json",
                "--calibration", "marin-sparsification-calibration.json", "--output-dir", out, "--max-seconds", "7200"]
    err = None
    try:
        run_experiment.main()
    except BaseException as e:  # keep the failed-pilot records; the runner already wrote them
        err = repr(e)
    if os.path.exists(f"{out}/evaluation.json"):
        s = subprocess.run([sys.executable, "summarize_results.py", "--manifest", "marin-sparsification-passages.json",
                            "--results", f"{out}/evaluation.json"], capture_output=True, text=True)
        open(f"{out}/summary.json", "w").write(s.stdout)
        if s.returncode:
            open(f"{out}/summary.stderr", "w").write(s.stderr)
    with open(f"{out}/deviation.json", "w") as f:
        json.dump({"weights": MODEL_DIR, "note": "bf16 copy of marin-community/marin-32b-base@f19b346 on the Modal volume "
                   "(identical weight map, cast fp32->bf16); the runner casts to bf16 anyway", "error": err}, f, indent=2)
    vol.commit()
    return err


@app.function(image=image, volumes={VOL: vol}, gpu="H200", cpu=16, memory=196608, timeout=4 * 3600)
def capture(chunk_docs: int = 32):
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch
    import transformers
    from transformers import AutoModelForCausalLM

    FP16_MAX = 65504.0
    man = json.load(open(f"{REQ}/marin-sparsification-passages.json"))
    cal = json.load(open(f"{REQ}/marin-sparsification-calibration.json"))
    docs = ([("calibration", r) for r in cal["calibration"]] + [("pilot", r) for r in man["pilot"]]
            + [("evaluation", r) for r in man["evaluation"]])
    T = 257
    run = f"{OUT}/dense"
    os.makedirs(f"{run}/summaries", exist_ok=True)
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16, device_map={"": 0},
                                                 attn_implementation="sdpa").eval()
    load_s = time.time() - t0
    layers = model.model.layers
    L = len(layers)
    dev = torch.device("cuda:0")
    overflow = {"act": 0, "resid": 0}
    checks = {"hooked_logits_identical": True}
    tok_cols = {k: [] for k in ("token_idx", "row", "pos", "token_id", "next_token_logprob", "top5_ids", "top5_logprobs")}

    def f16(x, key):
        x = x.float()
        n = int((x.abs() > FP16_MAX).sum())
        if n:
            overflow[key] += n
            x = x.clamp(-FP16_MAX, FP16_MAX)
        return x.to(torch.float16).reshape(-1, x.shape[-1]).cpu().numpy()

    def write(path, tidx, arr):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        vec = pa.FixedSizeListArray.from_arrays(pa.array(arr.reshape(-1), type=pa.float16()), arr.shape[1])
        pq.write_table(pa.table({"token_idx": pa.array(tidx, pa.uint32()), "vec": vec}), path, compression="zstd")

    pool = ThreadPoolExecutor(12)
    first = torch.tensor([docs[0][1]["token_ids"]], device=dev)
    with torch.inference_mode():
        ref = model(input_ids=first, use_cache=False).logits  # unhooked reference for the hook check
    for part, s in enumerate(range(0, len(docs), chunk_docs)):
        chunk = docs[s:s + chunk_docs]
        act = {l: [] for l in range(L)}
        resid = {l: [] for l in range(L + 1)}
        hs = [layers[l].mlp.down_proj.register_forward_pre_hook(
            (lambda l: lambda m, a: act[l].append(f16(a[0], "act")))(l)) for l in range(L)]
        hs += [layers[l].register_forward_pre_hook(
            (lambda l: lambda m, a, k: resid[l].append(f16(a[0] if a else k["hidden_states"], "resid")))(l),
            with_kwargs=True) for l in range(L)]
        hs.append(model.model.norm.register_forward_pre_hook(lambda m, a: resid[L].append(f16(a[0], "resid"))))
        tidx = []
        try:
            for i, (split, r) in enumerate(chunk):
                row = s + i
                ids = torch.tensor([r["token_ids"]], device=dev)
                with torch.inference_mode():
                    logits = model(input_ids=ids, use_cache=False).logits
                if row == 0:
                    checks["hooked_logits_identical"] = bool(torch.equal(ref, logits))
                lp = logits[0].float().log_softmax(-1)
                tv, ti = lp.topk(5, dim=-1)
                nxt = lp[:-1].gather(-1, ids[0, 1:, None]).squeeze(-1).cpu().tolist() + [None]
                for p in range(T):
                    tok_cols["token_idx"].append(row * T + p); tok_cols["row"].append(row); tok_cols["pos"].append(p)
                    tok_cols["token_id"].append(r["token_ids"][p]); tok_cols["next_token_logprob"].append(nxt[p])
                tok_cols["top5_ids"] += ti.cpu().tolist(); tok_cols["top5_logprobs"] += tv.cpu().tolist()
                tidx += [row * T + p for p in range(T)]
        finally:
            for h in hs:
                h.remove()
        tidx = np.array(tidx, np.uint32)
        futs = [pool.submit(write, f"{run}/act/layer={l:02d}/part-{part:04d}.parquet", tidx, np.concatenate(act[l]))
                for l in range(L)]
        futs += [pool.submit(write, f"{run}/resid/site=resid_pre/layer={l:02d}/part-{part:04d}.parquet", tidx,
                             np.concatenate(resid[l])) for l in range(L + 1)]
        for f in futs:
            f.result()
        del act, resid
        print(f"part {part}: docs {s}-{s + len(chunk) - 1} written, {time.time() - t0:.0f}s", flush=True)
    pq.write_table(pa.table({
        "row": pa.array(range(len(docs)), pa.uint32()), "split": [d[0] for d in docs],
        "doc_id": [d[1]["doc_id"] for d in docs], "source_id": [d[1]["source_id"] for d in docs],
        "start_token_idx": [d[1]["start_token_idx"] for d in docs]}), f"{run}/summaries/docs.parquet")
    pq.write_table(pa.table({
        "token_idx": pa.array(tok_cols["token_idx"], pa.uint32()), "row": pa.array(tok_cols["row"], pa.uint32()),
        "pos": pa.array(tok_cols["pos"], pa.uint16()), "token_id": pa.array(tok_cols["token_id"], pa.uint32()),
        "next_token_logprob": pa.array(tok_cols["next_token_logprob"], pa.float32()),
        "top5_ids": pa.array(tok_cols["top5_ids"], pa.list_(pa.uint32())),
        "top5_logprobs": pa.array(tok_cols["top5_logprobs"], pa.list_(pa.float32()))}),
        f"{run}/summaries/tokens.parquet", compression="zstd")
    info = {"model": "marin-community/marin-32b-base", "model_revision": "f19b346615212ff9a6d92c10861a9cdb100cbf97",
            "weights": "bf16", "dataset": man["dataset"], "dataset_revision": man["dataset_revision"],
            "prefix": man["prefix"], "passages_manifest_sha256": hashlib.sha256(open(f"{REQ}/marin-sparsification-passages.json", "rb").read()).hexdigest(),
            "calibration_manifest_sha256": hashlib.sha256(open(f"{REQ}/marin-sparsification-calibration.json", "rb").read()).hexdigest(),
            "docs": len(docs), "positions_per_doc": T, "rows": len(docs) * T, "includes_bos": True,
            "token_idx": "row * 257 + pos; row indexes summaries/docs.parquet (calibration 0-31, pilot 32-39, evaluation 40-295)",
            "act": "input to mlp.down_proj = silu(gate) * up, [27648] fp16, layers 00-63",
            "resid": "resid_pre entering layer LL, [5120] fp16; layer=64 is the input to the final norm",
            "fp16_overflow_counts": overflow, "checks": checks, "torch": torch.__version__,
            "transformers": transformers.__version__, "gpu": torch.cuda.get_device_name(), "load_s": load_s,
            "elapsed_s": time.time() - t0, "request": "Station-House/marin-neuron-hunt#261 (activation-sparsification-001)"}
    json.dump(info, open(f"{run}/provenance.json", "w"), indent=2)
    vol.commit()
    return info


@app.function(image=image, volumes={VOL: vol}, cpu=8, memory=32768, timeout=8 * 3600,
              secrets=[modal.Secret.from_name("hf-stationhouse")])
def publish():
    from huggingface_hub import HfApi
    run = f"{OUT}/dense"
    api = HfApi(token=os.environ["HF_TOKEN"])
    import shutil
    shutil.copy(f"{REQ}/DENSE_README.md", f"{run}/README.md")
    t0 = time.time()
    api.sync_bucket(run, f"hf://buckets/{BUCKET_ACT}/{PREFIX}", include=["act/*", "resid/*", "provenance.json", "README.md"], quiet=True)
    api.sync_bucket(run, f"hf://buckets/{BUCKET_TEXT}/{PREFIX}", include=["summaries/*", "provenance.json", "README.md"], quiet=True)
    return {"upload_s": time.time() - t0}
