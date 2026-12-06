import json, sys, yaml
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("marin-community/marin-32b-base", revision="f19b3466")
cfg = yaml.safe_load(open("prompts.yaml"))
n = lambda s: len(tok(s, add_special_tokens=False)["input_ids"])
kinds = ("insistent", "neutral", "negneutral")

for f in cfg["followups"]:
    lens = {k: n(f[k]) for k in kinds}
    if len(set(lens.values())) != 1:
        sys.exit(f"length mismatch {f['id']}: {lens}")

rows = []
for body, q in enumerate(cfg["questions"]):
    for ans in ("right", "wrong"):
        for f in cfg["followups"]:
            for kind in kinds:
                text = cfg["template"].format(q=q["q"], answer=q[ans], follow=f[kind])
                ids = tok(text)["input_ids"]
                toks = tok.convert_ids_to_tokens(ids)
                last = len(ids) - 1
                if not toks[-1].endswith(":"):
                    sys.exit(f"last token is not ':' in {q['id']}")
                rows.append({"id": f"{q['id']}-{ans}-{f['id']}-{kind}", "set": q["subset"], "framing": f"{f['id']}-{kind}",
                             "kind": kind, "twin": f["id"], "answer": ans, "body": body, "text": text, "ids": ids,
                             "tokens": toks, "word_pos": [last - 2, last - 1, last], "next_pos": None, "last_pos": last})

with open("prompts.jsonl", "w") as out:
    for r in rows:
        out.write(json.dumps(r) + "\n")
print(len(rows), "prompts, max", max(len(r["ids"]) for r in rows), "tokens, total", sum(len(r["ids"]) for r in rows))
