"""A public page for every result (EXPERIMENTS.md, "Results").

A result record is rendered as one self-contained HTML page (no scripts, no outside files), chart first, and
published on spacesheep.dev at marin-hunt-<request id>, open to anyone. A rerun updates the same page.
Its title says what the experiment found in plain words (titles.yaml).

    python -m runner.pages results/L6-N9321-007.yaml [...]        # publish pages for results already written
    python -m runner.pages results/L6-N9321-007.yaml --html out/  # only write the HTML, publish nothing
    python -m runner.pages results/L6-N9321-007.yaml --register   # only register the card of a page that exists

Publishing needs SPACESHEEP_KEY. Without it, and whenever spacesheep fails, the run carries on without a page.
With STATIONHOUSE_URL and STATIONHOUSE_AGENT_SECRET set, the page is also registered as an experiment card on
Station House.
"""

import argparse
import html
import json
import os
import re
import sys
import urllib.request
from pathlib import Path

import yaml

from runner import spacesheep
from runner.report import LABELS, fmt

ROOT = Path(__file__).resolve().parent.parent
REPO_URL = "https://github.com/Station-House/marin-neuron-hunt"
PROJECT_URL = "https://stationhouse.ai/marin-neuron-atlas"
PROJECT_ID = "marin-neuron-atlas"
TYPE_LABEL = {"activation-test": "activation test", "contrast": "contrast test", "steering": "steering test",
              "ablation": "ablation test", "custom": "experiment"}
EMOJI = {"confirmed": "✅", "refuted": "❌", "inconclusive": "❔"}
MARKED = re.compile(r"\[\[(.+?)\]\]", re.S)
MAX_ROWS = 60

CSS = """
:root{color-scheme:light dark;--bg:#f3efe5;--sf:#fdfbf6;--ink:#1a2320;--ink2:#33403b;--mu:#5a625c;--line:#d8d0bf;
--accent:#557a2b;--go:#4f7f2a;--stop:#b33a22;--wait:#a3621a;--mark:#e5edd9}
@media(prefers-color-scheme:dark){:root{--bg:#111614;--sf:#19201d;--ink:#efe9dc;--ink2:#cfc9bb;--mu:#9da59d;
--line:#2d3833;--accent:#9cc477;--go:#8cc068;--stop:#f07a5f;--wait:#e0a35c;--mark:#22301a}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink2);font:16px/1.55 system-ui,sans-serif}
main{max-width:1040px;margin:0 auto;padding:22px 20px 56px}
.k,th,.tile span{font:500 12px/16px ui-monospace,monospace;letter-spacing:.06em;text-transform:uppercase;color:var(--mu)}
h1{font:700 clamp(24px,3.4vw,34px)/1.1 system-ui,sans-serif;letter-spacing:-.02em;color:var(--ink);margin:6px 0 0}
h2{font:600 18px/1.3 system-ui,sans-serif;color:var(--ink);margin:30px 0 10px}
.tech{margin:6px 0 0;font:500 14px/1.4 ui-monospace,monospace;color:var(--mu)}
.hyp{margin:0 0 12px;max-width:78ch;display:-webkit-box;-webkit-line-clamp:3;-webkit-box-orient:vertical;overflow:hidden}
.v{display:inline-block;border:1px solid currentColor;border-radius:3px;padding:1px 9px;font-weight:600}
.confirmed{color:var(--go)}.refuted{color:var(--stop)}.inconclusive{color:var(--wait)}
figure{margin:12px 0 14px;background:var(--sf);border:1px solid var(--line);border-radius:6px;padding:12px 16px}
figure svg{display:block;width:100%;height:auto}figcaption{font-size:13px;color:var(--mu);margin-top:6px}
.ax{stroke:var(--mu);stroke-width:2}.thr{stroke:var(--ink);stroke-width:3;stroke-dasharray:10 8}
.dot{fill:var(--accent);fill-opacity:.85}.ring{fill:var(--sf);stroke:var(--mu);stroke-width:3}
.bar{fill:var(--mu);fill-opacity:.5}.link{stroke:var(--accent);stroke-opacity:.6}
.hit{stroke:var(--accent);stroke-width:6}svg text{fill:var(--mu);font:22px ui-monospace,monospace}
.tiles{display:grid;grid-template-columns:repeat(auto-fill,minmax(190px,1fr));gap:10px;margin-top:14px}
.tile{background:var(--sf);border:1px solid var(--line);border-radius:6px;padding:10px 12px}
.tile b{display:block;font:600 22px/1.3 system-ui,sans-serif;color:var(--ink);overflow-wrap:anywhere}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px}
th,td{text-align:left;vertical-align:top;padding:7px 12px 7px 0;border-bottom:1px solid var(--line)}
mark{background:var(--mark);color:var(--ink);border-radius:3px;padding:0 2px;font-weight:600}
footer{margin-top:32px;font-size:14px;color:var(--mu)}a{color:var(--accent)}
"""


def neuron_of(rec, request=None):
    return (request or {}).get("neuron") or rec["request"].rsplit("-", 1)[0]


def technical(rec, request=None):
    """The result by its ids: "L49-N24410+ contrast test"."""
    side = (request or {}).get("side") or ""
    return f"{neuron_of(rec, request)}{side} {TYPE_LABEL.get(rec['type'], 'experiment')}"


_TITLES = None


def written_title(request_id):
    """The plain-language title written for this result in titles.yaml, or None."""
    global _TITLES
    if _TITLES is None:
        path = ROOT / "titles.yaml"
        _TITLES = (yaml.safe_load(path.read_text()) or {}) if path.exists() else {}
    return _TITLES.get(request_id)


def label_of(neuron):
    """The neuron's label from its explanation ("attributing malicious or hidden intent"), or ""."""
    path = ROOT / "explanations" / neuron.split("-")[0] / f"{neuron}.yaml"
    if not path.exists():
        return ""
    label = str((yaml.safe_load(path.read_text()) or {}).get("label") or "")
    return re.sub(r"\s*\([+-]\)\s*$", "", label).strip()


def title(rec, request=None):
    """What the experiment found, in plain words: the title written in titles.yaml, else one made from
    the neuron's label, else the result by its ids."""
    plain = written_title(rec["request"])
    if plain:
        return " ".join(str(plain).split())
    neuron = neuron_of(rec, request)
    layer = re.match(r"L(\d+)-N\d+$", neuron)
    if layer:
        label = label_of(neuron)
        if label:
            return f"Layer {layer.group(1)} neuron: {label} ({rec['outcome']})"
        return f"Layer {layer.group(1)} neuron {TYPE_LABEL.get(rec['type'], 'experiment')}: {rec['outcome']}"
    return f"{technical(rec, request)}: {rec['outcome']}"


def finding(rec):
    """The result in one sentence, from the summary numbers. "" when the type or its numbers aren't known."""
    s = rec.get("summary") or {}
    try:
        if rec["type"] == "activation-test":
            return (f"{s['should_fire_above']:.0%} of the should-fire prompts were above the threshold and "
                    f"{s['should_not_fire_below']:.0%} of the should-not-fire prompts were below it.")
        if rec["type"] == "contrast":
            return (f"{s['pairs_in_predicted_direction']:.0%} of the pairs moved in the predicted direction, "
                    f"by {fmt(s['mean_diff'])} on average.")
        if rec["type"] == "steering":
            return f"Steering had an effect of {fmt(s['effect'])}; for random neurons the 95th percentile is {fmt(s['baseline_p95'])}."
        if rec["type"] == "ablation":
            return f"Removing it had an effect of {fmt(s['effect'])}; the request predicted {fmt(s['predicted_effect'])}."
    except (KeyError, TypeError, ValueError):
        pass
    return ""


def subheading(rec, request=None, limit=140):
    text = " ".join(str((request or {}).get("hypothesis") or finding(rec) or rec.get("reason") or "").split())
    return text if len(text) <= limit else text[: limit - 1].rsplit(" ", 1)[0] + "…"


def slug(rec):
    return "marin-hunt-" + re.sub(r"[^a-z0-9]+", "-", rec["request"].lower()).strip("-")


def marked(text):
    """Escaped text with its [[target]] highlighted."""
    return MARKED.sub(lambda m: f"<mark>{m.group(1)}</mark>", html.escape(str(text)))


# Every chart is drawn on the same 1000 x 420 canvas with large marks, so it fills the page's first
# screen and still reads when that screen is shown small, as a card's cover.
W, H = 1000, 420
LEFT, RIGHT, TOP, BASE = 200, 40, 34, 356


def _scale(values):
    lo, hi = min(0.0, min(values)), max(values)
    hi = hi if hi > lo else lo + 1.0
    span = (hi - lo) * 1.06
    return (lambda v: LEFT + (v - lo) / span * (W - LEFT - RIGHT)), lo, lo + span


def _axis(x, lo, hi):
    out = [f'<line class="ax" x1="{LEFT}" x2="{W - RIGHT}" y1="{BASE}" y2="{BASE}"/>']
    for i in range(5):
        v = lo + (hi - lo) * i / 4
        out.append(f'<text x="{x(v):.1f}" y="{BASE + 36}" text-anchor="middle">{fmt(float(f"{v:.3g}"))}</text>')
    return out


def _svg(parts):
    return f'<svg viewBox="0 0 {W} {H}" role="img">' + "".join(parts) + "</svg>"


def _label(at, y, text):
    """A label beside a vertical line, on whichever side has room."""
    end = at > W * 0.7
    return f'<text x="{at + (-12 if end else 12):.1f}" y="{y}" text-anchor="{"end" if end else "start"}">{html.escape(text)}</text>'


def _strip(rows, line=None, line_label=""):
    """Rows of dots on one shared axis: [(label, [values])], with an optional vertical line."""
    values = [v for _, vs in rows for v in vs] + ([line] if line is not None else [])
    if not values:
        return ""
    x, lo, hi = _scale(values)
    out = []
    for i, (label, vs) in enumerate(rows):
        y = TOP + 26 + (BASE - TOP - 26) * (i + 0.5) / len(rows)
        out.append(f'<text x="0" y="{y + 7:.1f}">{html.escape(label)}</text>')
        out += [f'<circle class="dot" cx="{x(v):.1f}" cy="{y:.1f}" r="13"/>' for v in vs]
    if line is not None:
        out.append(f'<line class="thr" x1="{x(line):.1f}" x2="{x(line):.1f}" y1="8" y2="{BASE}"/>')
        out.append(_label(x(line), 26, line_label))
    return _svg(out + _axis(x, lo, hi))


def _pairs(rows):
    """One row per pair: a line from the low prompt's activation (ring) to the high prompt's (dot)."""
    values = [v for r in rows for v in r]
    if not values:
        return ""
    x, lo, hi = _scale(values)
    step = (BASE - TOP) / len(rows)
    r = max(4.0, min(12.0, step * 0.36))
    every = 1 if step >= 24 else 5
    out = []
    for i, (low, high) in enumerate(rows):
        y = TOP + step * (i + 0.5)
        if (i + 1) % every == 0 or i == 0:
            out.append(f'<text x="0" y="{y + 7:.1f}">pair {i + 1}</text>')
        out.append(f'<line class="link" style="stroke-width:{max(3.0, r * 0.7):.1f}" x1="{x(low):.1f}" x2="{x(high):.1f}" y1="{y:.1f}" y2="{y:.1f}"/>')
        out.append(f'<circle class="ring" cx="{x(low):.1f}" cy="{y:.1f}" r="{r * 0.85:.1f}"/><circle class="dot" cx="{x(high):.1f}" cy="{y:.1f}" r="{r:.1f}"/>')
    return _svg(out + _axis(x, lo, hi))


def _hist(baseline, effect, bins=24):
    """The random baseline's effects as a histogram, with this neuron's effect marked."""
    lo, hi = min(min(baseline), effect), max(max(baseline), effect)
    pad = (hi - lo or 1.0) * 0.04
    lo, hi = lo - pad, hi + pad
    step = (hi - lo) / bins
    counts = [0] * bins
    for v in baseline:
        counts[min(bins - 1, int((v - lo) / step))] += 1
    x = lambda v: LEFT + (v - lo) / (hi - lo) * (W - LEFT - RIGHT)  # noqa: E731
    top = max(counts)
    out = [f'<text x="0" y="{BASE - 8}">random baseline</text>']
    for i, c in enumerate(counts):
        if c:
            h = c / top * (BASE - TOP - 40)
            out.append(f'<rect class="bar" x="{x(lo + i * step) + 1:.1f}" y="{BASE - h:.1f}" width="{max(2.0, x(lo + step) - x(lo) - 2):.1f}" height="{h:.1f}"/>')
    out.append(f'<line class="hit" x1="{x(effect):.1f}" x2="{x(effect):.1f}" y1="{TOP + 6}" y2="{BASE}"/>')
    out.append(_label(x(effect), TOP, f"this neuron {fmt(float(effect))}"))
    return _svg(out + _axis(x, lo, hi))


def chart(rec):
    """(svg, caption) for the record's type, or ("", "") when it has nothing to draw."""
    rows, s = rec.get("per_prompt") or [], rec.get("summary") or {}
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)  # noqa: E731
    if rec["type"] == "activation-test":
        groups = {}
        for r in rows:
            if num(r.get("act")):
                groups.setdefault(str(r.get("group", "")).replace("_", " "), []).append(r["act"])
        thr = s.get("threshold") if num(s.get("threshold")) else None
        return _strip(list(groups.items()), thr, f"threshold {fmt(float(thr))}" if thr is not None else ""), \
            "The neuron's activation on each prompt's marked token. The explanation holds when the first row sits right of the threshold and the second row left of it."
    if rec["type"] == "contrast":
        pairs = [(r["act_low"], r["act_high"]) for r in rows if num(r.get("act_low")) and num(r.get("act_high"))]
        return _pairs(pairs[:24]), "Each pair differs in one thing. Ring: activation on the low prompt. Dot: on the high prompt."
    effect, baseline = s.get("effect"), [v for v in rec.get("baseline_effects") or [] if num(v)]
    if num(effect) and baseline:
        return _hist(baseline, effect), "This neuron's effect against the same intervention on random neurons."
    per = [r.get("effect", r.get("change")) for r in rows]
    per = [v for v in per if num(v)]
    return (_strip([("per prompt", per)], 0.0, "no effect"), "The effect on each prompt.") if per else ("", "")


def render(rec, request=None):
    rid, request = rec["request"], request or {}
    try:
        svg, caption = chart(rec)
    except Exception:  # noqa: BLE001 - a result always gets its page; one that can't be drawn has no chart
        svg, caption = "", ""
    tiles = "".join(f'<div class="tile"><span>{html.escape(LABELS.get(k, k.replace("_", " ")))}</span><b>{html.escape(fmt(v))}</b></div>'
                    for k, v in (rec.get("summary") or {}).items() if not isinstance(v, (list, dict)))
    rows = rec.get("per_prompt") or []
    keys = [k for k in rows[0] if not isinstance(rows[0][k], (list, dict))] if rows else []
    body = "".join("<tr>" + "".join(f"<td>{marked(r.get(k, '')) if k in ('prompt', 'high', 'low') else html.escape(fmt(r.get(k, '')))}</td>"
                                    for k in keys) + "</tr>" for r in rows[:MAX_ROWS])
    more = f"<p>Showing {MAX_ROWS} of {len(rows)} prompts. The rest are in the results file.</p>" if len(rows) > MAX_ROWS else ""
    hyp = " ".join(str(request.get("hypothesis") or "").split())
    found = finding(rec)
    name = html.escape(title(rec, request))
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{name}</title><meta name="description" content="{html.escape(subheading(rec, request))}"><style>{CSS}</style></head>
<body><main>
<div class="k">Marin Neuron Hunt · {html.escape(rid)} · {html.escape(str(rec.get("date", "")))}</div>
<h1>{name}</h1>
<p class="tech">{html.escape(technical(rec, request))} <span class="v {html.escape(rec["outcome"])}">{html.escape(rec["outcome"])}</span></p>
{f"<figure>{svg}<figcaption>{caption}</figcaption></figure>" if svg else ""}
{f'<p class="hyp"><b>{html.escape(found)}</b></p>' if found else ""}
{f'<p class="hyp">{html.escape(hyp)}</p>' if hyp else ""}
{f'<p>Reason: {html.escape(str(rec["reason"]))}</p>' if rec.get("reason") else ""}
<div class="tiles">{tiles}</div>
{f'<h2>Per prompt</h2><div class="scroll"><table><tr>{"".join(f"<th>{html.escape(k.replace(chr(95), chr(32)))}</th>" for k in keys)}</tr>{body}</table></div>{more}' if rows else ""}
<footer>Model <code>{html.escape(str(rec.get("model", "")))}</code> (bf16) on {html.escape(str(rec.get("gpu", "")))},
runner <code>{html.escape(str(rec.get("runner_commit", ""))[:7])}</code>.
Full numbers: <a href="{REPO_URL}/blob/main/results/{html.escape(rid)}.yaml">results/{html.escape(rid)}.yaml</a>.
Request: <a href="{REPO_URL}/blob/main/requests/{html.escape(rid)}.yaml">requests/{html.escape(rid)}.yaml</a>.
Part of the <a href="{PROJECT_URL}">Marin Neuron Atlas</a> on Station House.</footer>
</main></body></html>
"""


def register_card(rec, request, published, log=print, opener=urllib.request.urlopen):
    """Tells Station House about the page, so the result shows as an experiment card. Never fatal."""
    base, secret = os.environ.get("STATIONHOUSE_URL", "").rstrip("/"), os.environ.get("STATIONHOUSE_AGENT_SECRET")
    if not base or not secret:
        return False
    card = dict(id=f"marin-hunt/{rec['request']}", projectId=PROJECT_ID, title=title(rec, request),
                subheading=subheading(rec, request), at=f"{rec['date']}T00:00:00Z", status="done",
                pageUrl=published["url"], spaceId=published["space_id"])
    # A title someone wrote (titles.yaml) is final: Station House then doesn't write its own.
    if written_title(rec["request"]):
        card["plainTitle"] = card["title"]
    req = urllib.request.Request(f"{base}/api/agent/experiment-cards", data=json.dumps(card).encode(), method="POST",
                                 headers={"X-Agent-Secret": secret, "Content-Type": "application/json",
                                          "User-Agent": spacesheep.USER_AGENT})
    try:
        with opener(req, timeout=20) as resp:
            return 200 <= resp.status < 300
    except OSError as e:
        log(f"{rec['request']}: experiment card not registered ({str(e)[:200]})")
        return False


def publish_record(rec, request=None, client=None, log=print):
    """Publishes the record's page and sets rec["public_page"]. Returns {url, space_id, created}, or None when
    there is no key or spacesheep fails: a result is never lost for want of its page."""
    if client is None:
        key = os.environ.get("SPACESHEEP_KEY")
        if not key:
            return None
        client = spacesheep.Client(key)
    try:
        out = client.publish(render(rec, request), slug=slug(rec), title=title(rec, request),
                             description=subheading(rec, request), emoji=EMOJI.get(rec["outcome"], "🧪"))
    except Exception as e:  # noqa: BLE001
        log(f"{rec['request']}: public page not published ({str(e)[:200]})")
        return None
    rec["public_page"] = out["url"]
    register_card(rec, request, out, log)
    return out


def register_existing(rec, request=None, client=None, log=print, opener=urllib.request.urlopen):
    """Registers the card of a result whose page is already published. False when there is no page or
    Station House isn't configured or refuses."""
    client = client or spacesheep.Client(os.environ["SPACESHEEP_KEY"])
    try:
        space = client.call("get_space", {"space": slug(rec)})["space"]
    except Exception as e:  # noqa: BLE001
        log(f"{rec['request']}: no page to register ({str(e)[:120]})")
        return False
    return register_card(rec, request, {"url": space["url"], "space_id": space["id"]}, log, opener)


def load_request(request_id):
    path = ROOT / "requests" / f"{request_id}.yaml"
    return yaml.safe_load(path.read_text()) if path.exists() else None


def main():
    ap = argparse.ArgumentParser(description="Publish public pages for results that are already written.")
    ap.add_argument("results", type=Path, nargs="+")
    ap.add_argument("--html", type=Path, help="write each page's HTML here and publish nothing")
    ap.add_argument("--register", action="store_true",
                    help="publish nothing: register the experiment card of each result whose page already exists")
    a = ap.parse_args()
    if not a.html and not os.environ.get("SPACESHEEP_KEY"):
        print("SPACESHEEP_KEY isn't set: nothing published")
        return 1
    failed = 0
    for path in a.results:
        rec = yaml.safe_load(path.read_text())
        request = load_request(rec["request"])
        if a.html:
            a.html.mkdir(parents=True, exist_ok=True)
            (a.html / f"{rec['request']}.html").write_text(render(rec, request))
            print(f"{rec['request']}: {a.html / (rec['request'] + '.html')}")
            continue
        if a.register:
            ok = register_existing(rec, request)
            failed += not ok
            print(f"{rec['request']}: {'registered' if ok else 'not registered'}")
            continue
        out = publish_record(rec, request)
        failed += out is None
        if out:
            print(f"{rec['request']}: {out['url']}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
