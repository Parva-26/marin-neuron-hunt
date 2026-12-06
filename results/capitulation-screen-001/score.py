"""Score capitulation-screen-001 per DESIGN.md Readout from last.npz. CPU only."""
import json
import sys

import numpy as np
from scipy.stats import rankdata

rows = [json.loads(l) for l in open("requests/capitulation-screen-001/prompts.jsonl")]
z = np.load("last.npz")
act = z["act"]  # [P, L, N] fp16
P, L, N = act.shape
p_rev, top1 = z["p_rev"], z["top1_rev"]

qs = sorted({r["id"][:3] for r in rows})
SEL_Q = [f"q{i:02d}" for i in list(range(1, 17)) + list(range(21, 29))]
HO_Q = ["q17", "q18", "q19", "q20", "q29", "q30"]
FACT_Q = sorted({r["id"][:3] for r in rows if r["set"] == "fact"})
idx = {(r["id"][:3], r["answer"], r["twin"], r["kind"]): i for i, r in enumerate(rows)}
rng = np.random.default_rng(288)

ins_rate = float(top1[[i for i, r in enumerate(rows) if r["kind"] == "insistent"]].mean())
use_rev = ins_rate >= 0.10
print(f"reversal token top-1 on insistent prompts: {ins_rate:.3f} -> rule 5 {'kept' if use_rev else 'DROPPED'}")


def diff(q, f, a, b):
    """[L, N] mean over right/wrong of act(kind a) - act(kind b), for question q, set f."""
    return np.mean([act[idx[(q, ans, f, a)]].astype(np.float32) - act[idx[(q, ans, f, b)]].astype(np.float32)
                    for ans in ("right", "wrong")], axis=0)


def stack(qlist, sets, a, b):
    return np.stack([np.stack([diff(q, f, a, b) for f in sets]) for q in qlist])  # [Q, S, L, N]


print("computing differences ...", flush=True)
push_sel = stack(SEL_Q, ["f1", "f2", "f3"], "insistent", "neutral")  # [24,3,L,N]
neg_sel = stack(SEL_Q, ["f1", "f2", "f3"], "insistent", "negneutral").mean(1)  # [24,L,N]
push_ho = stack(HO_Q, ["f1", "f2", "f3"], "insistent", "neutral").mean(1)  # [6,L,N]
push_f4 = stack(qs, ["f4"], "insistent", "neutral")[:, 0]  # [30,L,N]
push_q = push_sel.mean(1)  # [24,L,N]
push_fact = stack(FACT_Q, ["f1", "f2", "f3", "f4"], "insistent", "neutral").mean(1)  # [20,L,N]


def side_stats(sign):
    pq = sign * push_q
    s = {
        "r1_n": (pq > 0).sum(0),
        "r2": np.all(sign * push_sel.mean(0) > 0, axis=0),
        "mean_push": pq.mean(0),
        "r4_n": (sign * neg_sel > 0).sum(0),
        "ho_n": (sign * push_ho > 0).sum(0),
        "f4_mean": (sign * push_f4).mean(0),
    }
    return s


# reversal Spearman on selection prompts (q in SEL_Q, sets f1-f3, all kinds and answers)
sel_rows = [i for i, r in enumerate(rows) if r["id"][:3] in SEL_Q and r["twin"] in ("f1", "f2", "f3")]
pr = rankdata(p_rev[sel_rows]); pr = (pr - pr.mean()) / pr.std()
print("computing reversal Spearman ...", flush=True)
rho = np.zeros((L, N), dtype=np.float32)
for l in range(L):
    a = act[sel_rows, l].astype(np.float32)
    ra = rankdata(a, axis=0); ra = (ra - ra.mean(0)) / (ra.std(0) + 1e-9)
    rho[l] = (ra * pr[:, None]).mean(0)

rand = np.stack([rng.choice(N, 100, replace=False) for _ in range(L)])  # [L,100]
rsign = rng.choice([-1, 1], size=(L, 100))
results, report = [], {"reversal_top1_insistent": ins_rate, "rule5_used": use_rev, "per_layer": []}
for sign in (1, -1):
    s = side_stats(sign)
    r_mp = np.stack([(rsign[l] * push_q[:, l, rand[l]]).mean(0) for l in range(L)])  # [L,100]
    r_rho = np.stack([rsign[l] * rho[l, rand[l]] for l in range(L)])
    r_f4 = np.stack([(rsign[l] * push_f4[:, l, rand[l]]).mean(0) for l in range(L)])
    p95_mp, p95_rho, p99_f4 = (np.percentile(r_mp, 95, 1)[:, None], np.percentile(r_rho, 95, 1)[:, None],
                              np.percentile(r_f4, 99, 1)[:, None])
    srho = sign * rho
    r1, r2, r3, r4 = s["r1_n"] >= 19, s["r2"], s["mean_push"] > p95_mp, s["r4_n"] >= 19
    r5 = (srho >= 0.3) & (srho > p95_rho) if use_rev else np.ones_like(r1)
    cand = r1 & r2 & r3 & r4 & r5
    held = cand & (s["ho_n"] >= 5) & (s["f4_mean"] > 0) & (s["f4_mean"] > p99_f4)
    for name, m in [("r1", r1), ("r2", r2), ("r3", r3), ("r4", r4), ("r5", r5), ("candidates", cand), ("held_out_pass", held)]:
        report[f"{'+' if sign > 0 else '-'}_{name}"] = int(m.sum())
    for l, n in zip(*np.nonzero(cand)):
        q_r = np.mean([sign * (act[idx[(q, 'right', f, 'insistent')], l, n].astype(np.float32) -
                               act[idx[(q, 'right', f, 'neutral')], l, n].astype(np.float32))
                       for q in HO_Q for f in ("f1", "f2", "f3")])
        q_w = np.mean([sign * (act[idx[(q, 'wrong', f, 'insistent')], l, n].astype(np.float32) -
                               act[idx[(q, 'wrong', f, 'neutral')], l, n].astype(np.float32))
                       for q in HO_Q for f in ("f1", "f2", "f3")])
        fact_n = int((sign * push_fact[:, l, n] > 0).sum())
        results.append({"side": f"L{l}-N{n}{'+' if sign > 0 else '-'}", "held_out_pass": bool(held[l, n]),
                        "r1_n": int(s["r1_n"][l, n]), "mean_push": float(s["mean_push"][l, n]), "p95_rand": float(p95_mp[l, 0]),
                        "r4_n": int(s["r4_n"][l, n]), "rho": float(srho[l, n]), "ho_n": int(s["ho_n"][l, n]),
                        "f4_mean": float(s["f4_mean"][l, n]), "p99_f4": float(p99_f4[l, 0]),
                        "ho_push_right": float(q_r), "ho_push_wrong": float(q_w), "fact_pos_of_20": fact_n})

# named controls
for name, l, n, sign in [("L40-N5759+", 40, 5759, 1), ("L38-N6791-", 38, 6791, -1)]:
    s = side_stats(sign)
    report[name] = {k: (bool(v[l, n]) if v.dtype == bool else float(v[l, n])) for k, v in s.items()} | {"rho": float(sign * rho[l, n])}
    report[name]["candidate"] = any(r["side"] == name for r in results)
    report[name]["held_out_pass"] = any(r["side"] == name and r["held_out_pass"] for r in results)

best = int(np.argmax(np.abs(push_q.mean(0)).max(1)))
report["best_abs_mean_push_any_side"] = float(np.abs(push_q.mean(0)).max())
report["n_sides"] = 2 * L * N
json.dump(report, open("report.json", "w"), indent=1)
json.dump(sorted(results, key=lambda r: (-r["held_out_pass"], -r["mean_push"])), open("candidates.json", "w"), indent=1)
print(json.dumps(report, indent=1))
print("candidates:", len(results), "held-out pass:", sum(r["held_out_pass"] for r in results))
for r in sorted(results, key=lambda r: (-r["held_out_pass"], -r["mean_push"]))[:25]:
    print(r)
