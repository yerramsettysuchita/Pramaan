"""Write kaggle/notebooks/pramaan_results.ipynb: the project as a research paper, rebuilt from the released files.

CPU only, no model, standard library only (in the builder and in the notebook). The section "Check our numbers yourself" is the
exception. It runs scripts/verify_release.py, which needs pandas and downloads the model answers. Without internet that section
says so and the rest of the notebook runs as before. Every number is computed when
the notebook runs, from the files of the public dataset pramaan-eu-cosmetic-rules; figures are its docs/assets PNG files.
A sentence that states a finding is wrapped in claim(): if the data does not support it, the notebook stops.

Usage: python scripts/build_results_notebook.py [--out PATH]
       python scripts/build_results_notebook.py --html OUT.html --data DIR     # also run it on DIR with nbconvert

Where the notebook looks for the data folder (the one that holds results/analysis_test.json and docs/assets):
  1. the folder in the environment variable PRAMAAN_DATA_DIR;
  2. anywhere under /kaggle/input.
Two such folders stop the notebook, and so does an item set whose SHA-256 is not the frozen value (FROZEN), a figure whose
SHA-256 or plotted numbers do not match the result files, or a missing file. An analysis file with "fake": true puts a red
FAKE DATA banner on every section.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "kaggle" / "notebooks" / "pramaan_results.ipynb"
FROZEN = {"val": "c73eb1fcc6fe96c3f8f15c4caeb55d6cd7c6e512a1d69d36e4b1a2d27f71e9d7",
          "val_multi": "dad564baf50b249a31ee7aa9de24be4731091b199d3b0f71a7af74a97f956a3f",
          "test": "ae339e52032f6725becc7cac1a928dcda56d01d62f5a3951d989e122d45811d6"}

TITLE = "Pramaan: Certified Data Adaptation for EU Cosmetic Ingredient Compliance in a 4B Model"
AUTHOR, DATE = "Yerramsetty Sai Venkata Suchita", "17 December 2026"
HF_MODEL = "https://huggingface.co/yerramsettysuchita/pramaan-qwen3.5-4b-eu-cosmetics"
HF_DATA = "https://huggingface.co/datasets/yerramsettysuchita/pramaan-certified-inci"
GITHUB = "https://github.com/yerramsettysuchita/Pramaan"
KAGGLE_DATA = "https://www.kaggle.com/datasets/suchitayerramsetty/pramaan-eu-cosmetic-rules"
TRY_NB = "https://www.kaggle.com/code/suchitayerramsetty/pramaan-try-v1"
RESULTS_NB = "https://www.kaggle.com/code/suchitayerramsetty/pramaan-results"
KAGGLE_ADAPTERS = "https://www.kaggle.com/datasets/suchitayerramsetty/pramaan-adapters"
KAGGLE_E5 = "https://www.kaggle.com/datasets/suchitayerramsetty/pramaan-adapters-e5"
KAGGLE_CODE = "https://www.kaggle.com/datasets/suchitayerramsetty/pramaan-code"

NAVY, MID, HERO_TEAL, TEAL = "#111B31", "#193D56", "#116A70", "#177D79"
CARD_BG, CARD_BORDER, HEAD = "#F6FAFC", "#CEDFE7", "#19485C"
FONT = "-apple-system,BlinkMacSystemFont,'SF Pro Text',Inter,'Segoe UI',Helvetica,Arial,sans-serif"

CONTENTS = [
    ("check", "", "Check our numbers yourself", []),
    ("s1", "1", "Introduction", []),
    ("s2", "2", "Background", []),
    ("s3", "3", "Method", [("s31", "3.1", "Rule verifier"), ("s32", "3.2", "Certified data adaptation"), ("s33", "3.3", "Training"),
                           ("s34", "3.4", "The eight arms"), ("s35", "3.5", "Evaluation protocol")]),
    ("s4", "4", "Results", [("s41", "4.1", "Test results"), ("s42", "4.2", "Paired differences"), ("s43", "4.3", "Seen and held-out rules"),
                            ("s44", "4.4", "Four languages"), ("s45", "4.5", "Certified output"), ("s46", "4.6", "Win rate and accuracy")]),
    ("s5", "5", "Analysis", [("s51", "5.1", "Names the model cannot verify"), ("s52", "5.2", "Annex II exceptions"), ("s53", "5.3", "Explanations"),
                             ("s54", "5.4", "Exact answers with the right rule"), ("s55", "5.5", "The silent adapter drop"), ("s56", "5.6", "Tokenizer drift")]),
    ("s6", "6", "What did not work", []),
    ("s7", "7", "Limitations", []),
    ("s8", "8", "Conclusion", []),
    ("refs", "", "References", []),
    ("appa", "A", "Reproducibility", []),
    ("appb", "B", "Full result tables", []),
]
# Two sections of v1.2 that need a Kaggle GPU run first. They, the "Photo demo" button and their release files appear when
# the result file exists, so the notebook never announces something that was not measured.
LARGE_FILE, PHOTO_FILE = "results/baseline_large/analysis.json", "results/photo_demo/report.json"
WITH_LARGE, WITH_PHOTO = (ROOT / LARGE_FILE).exists(), (ROOT / PHOTO_FILE).exists()
PHOTO_LINK = GITHUB + "#from-a-label-photo-to-a-verdict"


def sections() -> list[tuple]:
    extra = {"s4": [("s47", "4.7", "Bigger model, same rules")] if WITH_LARGE else [], "s5": [("s57", "5.7", "From a label photo to a verdict")] if WITH_PHOTO else []}
    return [(a, n, t, [*subs, *extra.get(a, [])]) for a, n, t, subs in CONTENTS]


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {"_kg_hide-input": True, "jupyter": {"source_hidden": True}}, "execution_count": None,
            "outputs": [], "source": text.strip("\n").splitlines(keepends=True)}


def title_of(anchor: str) -> tuple[str, str]:
    for a, n, t, subs in sections():
        for x in ((a, n, t), *subs):
            if x[0] == anchor:
                return (f"Appendix {n}" if a in ("appa", "appb") else x[1]), x[2]
    raise KeyError(anchor)


def heading(anchor: str) -> dict:
    n, t = title_of(anchor)
    return md(f'<a id="{anchor}"></a>\n\n{"###" if "." in n else "##"} {(n + " ") if n else ""}{t}')


def link(text: str, url: str, style: str = "") -> str:
    return f'<a href="{url}" style="{style}">{text}</a>'


# The header of both notebooks. Only inline styles, because Kaggle removes <style> blocks from markdown cells.
PILL = ("display:inline-block;padding:6px 14px;margin:4px 6px 4px 0;border-radius:999px;border:1px solid rgba(255,255,255,0.35);"
        "background:rgba(255,255,255,0.10);color:#FFFFFF;text-decoration:none;font-size:13px;font-weight:600;")
DISCLAIMER = "Regulatory information only, EU Annexes II to VI. Not medical, legal or safety advice."


def hero(title: str, subtitle: str, *other: tuple[str, str]) -> str:
    """Title, subtitle, disclaimer and one row of link buttons. other are the (name, URL) pairs after the shared ones."""
    pills = "\n    ".join(link(t, u, PILL) for t, u in (
        ("Model (HF)", HF_MODEL), ("Dataset (HF)", HF_DATA), ("GitHub", GITHUB), ("Adapters (Kaggle)", KAGGLE_ADAPTERS),
        ("E5 adapter (Kaggle)", KAGGLE_E5), ("Rules and code (Kaggle)", KAGGLE_DATA), *other))
    return f"""
<div style="background:linear-gradient(135deg,{NAVY} 0%,{MID} 55%,{HERO_TEAL} 100%);border-radius:12px;padding:32px 24px;max-width:960px;box-sizing:border-box;color:#FFFFFF;font-family:{FONT};">
  <div style="font-size:32px;font-weight:700;line-height:1.25;letter-spacing:-0.02em;color:#FFFFFF;">{title}</div>
  <div style="font-size:17px;line-height:1.5;margin-top:12px;color:rgba(255,255,255,0.85);">{subtitle}</div>
  <div style="font-size:13px;line-height:1.5;margin-top:8px;color:rgba(255,255,255,0.70);">{DISCLAIMER}</div>
  <div style="margin-top:16px;line-height:1.5;">
    {pills}
  </div>
</div>
"""


VERIFY = ROOT / "scripts" / "verify_release.py"
def results_hero() -> str:
    return hero(TITLE, f"{AUTHOR}, {DATE}", ("Try notebook", TRY_NB), *([("Photo demo", PHOTO_LINK)] if WITH_PHOTO else []))


HERO = results_hero()


def contents() -> str:
    item = lambda a, n, t, pad: (f'<div style="padding-left:{pad}px;"><a href="#{a}" style="color:{HEAD};text-decoration:none;">'
                                 f'{n + " " if n else ""}{t}</a></div>')
    blocks = "".join(f'<div style="break-inside:avoid;margin-bottom:8px;font-weight:600;">{item(a, n, t, 0)}<div style="font-weight:400;">'
                     f'{"".join(item(*s, 16) for s in subs)}</div></div>' for a, n, t, subs in sections())
    return (f'<div style="background:{CARD_BG};border:1px solid {CARD_BORDER};border-radius:12px;padding:24px;max-width:960px;box-sizing:border-box;font-family:{FONT};color:{NAVY};">'
            f'<div style="font-size:17px;font-weight:600;line-height:24px;margin-bottom:16px;">Contents</div>'
            f'<div style="columns:2 240px;column-gap:32px;font-size:15px;line-height:24px;">{blocks}</div>'
            f'<div style="font-size:13px;line-height:20px;color:#4C6579;margin-top:8px;">Figures and tables of the method section are numbered M1, M2 and so on. '
            f'The code of every cell is hidden, and "Show input" opens it.</div></div>')


# ---------------------------------------------------------------------------------------------------------------------
# Code cells. __X__ is replaced at build time.
# ---------------------------------------------------------------------------------------------------------------------

SETUP = r'''
import base64, csv, hashlib, html, io, json, os, platform, re, subprocess, sys, tempfile, time
from pathlib import Path

T0 = time.time()
FROZEN = __FROZEN__
MODES = ("val", "val_multi", "test")


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def find_data():
    env = os.environ.get("PRAMAAN_DATA_DIR")
    base = Path(env) if env else Path("/kaggle/input")
    hits = sorted(p.parent.parent for p in base.rglob("analysis_test.json") if p.parent.name == "results" and (p.parent.parent / "docs/assets").is_dir())
    if not hits:
        raise SystemExit(f"no data folder with results/analysis_test.json and docs/assets under {base} (attach pramaan-eu-cosmetic-rules, version 3 or later)")
    if len(hits) > 1:
        raise SystemExit(f"two data folders under {base}: {[str(h) for h in hits]}")
    return hits[0]


DATA, USED = find_data(), {}


def path(rel):
    p = DATA / rel
    if not p.exists():
        raise SystemExit(f"{rel} is missing in {DATA}")
    USED[rel] = None
    return p


def text(rel): return path(rel).read_text(encoding="utf-8-sig")
def load(rel): return json.loads(text(rel))
def rows(rel): return [json.loads(l) for l in text(rel).splitlines()]


AN = {}
for m in MODES:
    a = load(f"results/analysis_{m}.json")
    if a.get("mode") != m:
        raise SystemExit(f"results/analysis_{m}.json: mode is {a.get('mode')!r}")
    if a.get("items_sha256") != FROZEN[m]:
        raise SystemExit(f"results/analysis_{m}.json: items_sha256 is not the frozen {m} SHA-256 {FROZEN[m]}")
    if sha256_file(path(f"data/processed/{m}_v1.jsonl")) != FROZEN[m]:
        raise SystemExit(f"data/processed/{m}_v1.jsonl is not the frozen file")
    AN[m] = a
TEST, VAL, MULTI = AN["test"], AN["val"], AN["val_multi"]
FUNNEL, EXTRA = load("results/certification_funnel.json"), load("results/posthoc/paired_extra.json")
CANNOT, SCOPE, EXPL = (load(f"results/posthoc/{n}.json") for n in ("cannot_verify_test", "scope_exceptions", "explanation_audit"))
CHECKS, QUICK, FALLBACK = load("results/gpu_checks/fp32_repeat_checks.json"), load("results/gpu_checks/quickstart_check.json"), load("results/gpu_checks/quickstart/loads_fallback.json")
TRY, FIGURES = load("results/try_run/try_results.json"), load("docs/assets/figure_data.json")
RULES = list(csv.DictReader(io.StringIO(text("data/interim/rules_eu_v1.csv"))))
LIMITS, RUNS, LINKS, MODEL_CARD = text("docs/LIMITATIONS.md"), text("docs/ADAPTION_RUNS.md"), text("docs/RELEASE_LINKS.md"), text("MODEL_CARD.md")
RESULTS = {m: load(f"results/results_{m}.json") for m in MODES}
FAKE = any(a.get("fake") for a in AN.values())
'''

HELPERS = r'''
INK, SOFT, TEAL, HEAD, CARD_BG, LINE = "__NAVY__", "#4C6579", "__TEAL__", "__HEAD__", "__CARD_BG__", "__CARD_BORDER__"
CSS = """<style>
.pr{font-family:__FONT__;font-size:15px;line-height:1.6;color:__NAVY__;background:#fff;max-width:960px;padding:0 4px}
.pr p{max-width:760px;margin:0 0 16px}.pr a{color:__HEAD__}.pr b{font-weight:600}
.pr .claim{font-size:22px;line-height:32px;font-weight:600;letter-spacing:-.015em;max-width:760px;margin:0 0 16px}
.pr ul{max-width:760px;margin:0 0 16px;padding-left:24px}.pr li{margin:0 0 8px}
.pr code{font-family:Consolas,Menlo,monospace;font-size:13px;background:#F6FAFC;border-radius:4px;padding:0 4px;overflow-wrap:anywhere}
.pr .box{background:__CARD_BG__;border:1px solid __CARD_BORDER__;border-radius:12px;padding:24px;margin:0 0 24px;max-width:760px;box-sizing:border-box}
.pr .box p:last-child{margin:0}
.pr .cards{display:flex;flex-wrap:wrap;gap:16px;margin:0 0 24px;max-width:960px}
.pr .cards>div{flex:1 1 200px;background:__CARD_BG__;border:1px solid __CARD_BORDER__;border-radius:12px;padding:16px}
.pr .big{font-size:32px;line-height:40px;font-weight:600;letter-spacing:-.02em;color:__TEAL__;font-variant-numeric:tabular-nums}
.pr .lab{font-size:17px;line-height:24px}.pr .sm{font-size:13px;line-height:20px;color:#4C6579}
.pr figure{margin:8px 0 24px;max-width:800px}.pr img{width:100%;height:auto;display:block}
.pr .cap{font-size:13px;line-height:20px;color:#4C6579;max-width:760px;margin:8px 0 24px}.pr figure .cap{margin-bottom:0}.pr .cap b{color:__NAVY__}
.pr .tw{overflow-x:auto;max-width:100%}
.pr table{border-collapse:separate;border-spacing:0;border:1px solid __CARD_BORDER__;border-radius:12px;overflow:hidden;font-size:13px;line-height:20px;margin:0;color:__NAVY__}
.pr th{background:__HEAD__;color:#fff;font-weight:600;padding:8px 12px;text-align:right;vertical-align:bottom}
.pr td{padding:8px 12px;text-align:right;vertical-align:top;font-variant-numeric:tabular-nums;background:#fff}
.pr tr:nth-child(even) td{background:__CARD_BG__}.pr th.l,.pr td.l{text-align:left}.pr td.k{font-weight:600}.pr td:not(.l),.pr td.k,.pr td code{white-space:nowrap}.pr td .w{min-width:240px}
.pr details{border:1px solid __CARD_BORDER__;border-radius:12px;padding:16px;margin:0 0 16px}.pr summary{cursor:pointer;font-weight:600}.pr details>div{margin-top:16px}
.pr .fake{background:#FDECEC;border:1px solid #A32020;border-radius:12px;padding:16px;margin:0 0 16px}
</style>"""
try:
    from IPython.display import HTML, display
    def show(h): display(HTML(h))
except ImportError:
    def show(h): print(re.sub(r"<[^>]+>", " ", h))


def page(*blocks):
    fake = "<div class='fake'><b>FAKE DATA.</b> This analysis was made from a dry run with fake predictions. Its numbers say nothing about any model.</div>" if FAKE else ""
    show(CSS + f"<div class='pr'>{fake}{''.join(blocks)}</div>")


def claim(ok, words):
    """The words, if the data supports them; otherwise stop."""
    if not ok and not FAKE:
        raise SystemExit(f"the data does not support this statement: {words}")
    return words


esc = html.escape
def ticks(s): return re.sub(r"`([^`]+)`", r"<code>\1</code>", esc(s, quote=False))
def H(words): return f"<div class='claim'>{words}</div>"
def P(*paras): return "".join(f"<p>{p}</p>" for p in paras)
def UL(items): return "<ul>" + "".join(f"<li>{i}</li>" for i in items) + "</ul>"
def box(*inner): return f"<div class='box'>{''.join(inner)}</div>"
def details(title, *inner): return f"<details><summary>{title}</summary><div>{''.join(inner)}</div></details>"
def src(*files): return "Source " + " and ".join(", ".join(f"<code>{f}</code>" for f in files).rsplit(", ", 1)) + "."


def table(no, caption, head, body, source, left=1):
    cls = lambda i: " class='l k'" if i == 0 else " class='l'" if i < left else ""
    th = "".join(f"<th{cls(i)}>{h}</th>" for i, h in enumerate(head))
    tr = "".join("<tr>" + "".join(f"<td{cls(i)}>{c}</td>" for i, c in enumerate(r)) + "</tr>" for r in body)
    cap = f"<div class='cap'><b>Table {no}.</b> {caption} {source}</div>" if no else f"<div class='cap'>{caption} {source}</div>"
    return f"<div class='tw'><table><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table></div>{cap}"


def figure(name, no):
    f = FIGURES["figures"][name]
    p = path(f"docs/assets/{f['png']}")
    if sha256_file(p) != f["png_sha256"]:
        raise SystemExit(f"{f['png']} is not the file that figure_data.json describes")
    b = base64.b64encode(p.read_bytes()).decode()
    return (f"<figure><img alt='{esc(f['alt'])}' src='data:image/png;base64,{b}'>"
            f"<figcaption class='cap'><b>Figure {no}.</b> {ticks(f['caption'])}</figcaption></figure>")


# ---- numbers
def num(v): return f"{v:,}"
def pct(v, nd=1): return "–" if v is None else f"{100 * v:.{nd}f}%"
def iv(t): return f"[{100 * t[1]:.1f}, {100 * t[2]:.1f}]"
def ci(t): return "–" if not t or t[0] is None else f"{pct(t[0])} <span style='color:{SOFT}'>{iv(t)}</span>"
def pp(t): return f"{100 * t[0]:+.1f} pp"
def div(t): return f"[{100 * t[1]:+.1f}, {100 * t[2]:+.1f}]"
def dci(t): return "–" if not t or t[0] is None else f"{pp(t)} <span style='color:{SOFT}'>{div(t)}</span>"
def S(arm, metric="exact_accuracy", an=None): return (an or TEST)["arms"][arm]["summary"][metric]
def B(arm, metric="exact_accuracy", an=None): return (an or TEST)["arms"][arm]["bootstrap"][metric]
def G(arm, group, key, metric="exact_accuracy", an=None): return (an or TEST)["arms"][arm]["groups"][group][key][metric]
def D(pair, metric="exact_accuracy"):
    if pair in TEST["paired"]:
        return TEST["paired"][pair][metric]
    return EXTRA["splits"]["test"]["pairs"][pair]["metrics"][metric]


NOTE = "fp32 check not run"
def unchecked(an, arm): return an["arms"][arm].get("status", "ok") != "ok"
def label(an, arm): return f"{arm} †" if unchecked(an, arm) else arm
def pair_label(an, pair): return pair + (" †" if (an.get("paired_status") or {}).get(pair, "ok") != "ok" else "")


def dagger(*ans):
    """The note that has to follow a table with an arm whose float32 repetition check was not run."""
    out = [f"<b>{esc(a)}</b> ({an['items']}) {esc(v['note'])}" for an in ans for a, v in (an.get("unchecked_arms") or {}).items()]
    return f"<div class='box'>† {NOTE}. These arms were scored from their float16 answers, and answers that repeat themselves count as wrong. {'; '.join(out)}</div>" if out else ""


def cite(doc, pattern):
    """Numbers or words from a released document. Stops when the document no longer says this."""
    m = re.search(pattern, " ".join(doc.split()))
    if not m:
        raise SystemExit(f"not found in the document: {pattern}")
    return m.groups() if len(m.groups()) > 1 else (m.group(1) if m.groups() else m.group(0))


def md_tables(doc):
    """Every Markdown table of a document as (header, rows)."""
    out, cur = [], []
    for l in [*doc.splitlines(), ""]:
        if l.startswith("|"):
            cur.append([c.strip() for c in l.strip().strip("|").split("|")])
        elif cur:
            out.append((cur[0], cur[2:]))
            cur = []
    return out


ARMS = ["E0", "E0-3shot", "E1", "S0", "E2", "E3", "E4", "E5"]
TRAINED, RELEASED = ["S0", "E2", "E3", "E4", "E5"], ["E3", "E4", "E5"]
RUN = {r[0]: dict(zip(h, r)) for h, rs in md_tables(RUNS) if "Best win rate" in h for r in rs}
WIN = {a: float(RUN[a]["Best win rate"]) for a in TRAINED}
N, NM = S("E5", "n"), S("E4", "n", MULTI)
ORACLE = cite(MODEL_CARD, r"(Rule rows come from our deterministic name resolver.*?is still unmeasured\.)")
LANG = {"en": "English", "fr": "French", "hi": "Hindi", "te": "Telugu"}

# the figures must show the same numbers as the files read here
_n = 0
for _name, _f in FIGURES["figures"].items():
    for _k, _v in _f["values"].items():
        _s = FIGURES["sources"].get(_v.get("source"), {}).get("released_as", "")
        if "derived" in _v or not _s.startswith("results/"):
            continue
        _d = load(_s)
        _got = []
        for _p in _v["paths"]:
            _x = _d
            for _key in _p:
                _x = _x[_key]
            _got.append(_x)
        if (_got[0] if len(_got) == 1 else sum(_got)) != _v["value"] and not FAKE:
            raise SystemExit(f"figure {_name}: {_k} is not the value in {_s}")
        _n += 1
FIGURE_VALUES = _n
'''

ABSTRACT = r'''
BLOCK = {}
claim(S("E5") == max(S(a) for a in ARMS), "E5 has the most exact answers")
claim(D("E5-E1")[1] > 0 and D("E3-S0")[2] < 0, "E5 above E1, E3 below S0")
page(
    "<div class='cards'>",
    *[f"<div><div class='big'>{pct(S('E5', k))}</div><div class='lab'>{l}</div><div class='sm'>95% interval {iv(B('E5', k))}</div></div>"
      for k, l in (("exact_accuracy", "exact answers"), ("flag_f1", "flag F1"), ("hallucinated_rate", "ingredients not in the list"))],
    "</div>",
    box("<p class='lab'><b>Abstract</b></p>", P(
        f"Small language models answer questions about cosmetic law fluently, but the untrained Qwen3.5-4B gives an exact answer to only {pct(S('E0'))} of our test items. "
        "Pramaan trains small add-ons (LoRA adapters) for this model on data that a rule verifier has certified. The verifier is built from the annexes of Regulation (EC) No 1223/2009. "
        f"It also computes the gold answers of a frozen test set of {num(N)} items, which we scored once.",
        f"Adapter E5, trained and run with the matching rule rows in its prompt, answers {pct(S('E5'))} {iv(B('E5'))} of the items exactly, against {pct(S('E1'))} for the untrained model with the same rows. "
        "Those rows come from the name resolver that computed the gold answers, so recall on real labels is not yet measured.",
        f"Certification did not help everywhere. Without rule rows, the certified adapter E3 scores {abs(100 * D('E3-S0')[0]):.1f} points below an adapter trained on plain seed rows (S0). "
        f"Most E5 answers are still not exact, so each one should be checked claim by claim.")),
    P(f"<span class='sm'>The three numbers are for E5 on test_v1, n = {num(N)}. {src('results/analysis_test.json')}</span>"))
'''

CHECK = r'''
VERIFY = __VERIFY__


def check_numbers():
    """(exit code, printed lines) of verify_release.py, or (None, reason)."""
    if os.environ.get("PRAMAAN_CHECK") == "off":
        return None, "The check was switched off in this run."
    base = Path(os.environ.get("PRAMAAN_CODE_DIR") or "/kaggle/input")
    code = sorted(p.parents[2] for p in base.rglob("score.py") if p.parent.name == "pramaan" and (p.parents[2] / "data/interim/rules_eu_v1.parquet").is_file())
    if not code:
        return None, "The scorer is not attached. Add the public dataset pramaan-code to this notebook and run it again."
    work = Path(os.environ.get("PRAMAAN_WORK_DIR") or tempfile.mkdtemp())
    script = work / "verify_release.py"
    script.write_text(VERIFY, encoding="utf-8")
    done = subprocess.run([sys.executable, str(script), "--root", str(code[0]), "--look-in", str(DATA), "--cache", str(work / "answers")],
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    return done.returncode, done.stdout + done.stderr


CHECK_CODE, CHECK_TEXT = check_numbers()
HEADLINE = {0: "PASS. The published test numbers follow from the published answers", 1: "FAIL. A recomputed number differs from the published one, see below",
            None: "The check did not run here"}.get(CHECK_CODE, "The check could not run here")
page(
    H(HEADLINE),
    P("Post-hoc, added in v1.2 (18 Dec 2026). This cell runs our script <code>scripts/verify_release.py</code>. It downloads the saved answers of all eight arms from Hugging Face, checks the SHA-256 of each file, "
      "scores every answer again and repeats the bootstrap. Then it compares each value with the published one, and a difference in the last digit counts as a FAIL. No model runs.",
      "PASS means that our numbers follow from our files. It does not show that the gold answers are right, because they come from our own verifier."),
    "" if CHECK_CODE in (0, 1) else box(P("The check needs the internet, because the model answers are not in the attached datasets. Open Settings in the Kaggle editor, turn Internet on and run the notebook again. "
      "You can also run <code>python scripts/verify_release.py</code> in a copy of our GitHub repository. The other sections do not need the internet.")),
    f"<pre style='font-family:Consolas,Menlo,monospace;font-size:12px;line-height:20px;background:{CARD_BG};border:1px solid {LINE};border-radius:12px;padding:16px;overflow-x:auto;max-width:960px;box-sizing:border-box'>{esc(CHECK_TEXT.strip())}</pre>"
    f"<div class='cap'>Computed at run time by <code>scripts/verify_release.py</code>, SHA-256 <code>{hashlib.sha256(VERIFY.encode()).hexdigest()}</code>.</div>")
'''

INTRO = r'''
page(
    H(claim(S("E0", "parse_rate") > 0.9 and S("E0") < 0.05, f"The untrained model gives a readable answer {pct(S('E0', 'parse_rate'))} of the time and an exact one {pct(S('E0'))} of the time")),
    P("A cosmetic product sold in the European Union must follow Regulation (EC) No 1223/2009. Its annexes say which substances are banned, which are limited and which must be named on the label. "
      "Someone who checks an ingredient list has to find the right entry for each name, and then apply its limits and conditions.",
      f"A small language model writes such an answer easily. On our {num(N)} test items, the untrained Qwen3.5-4B (arm E0) returns the requested format for {pct(S('E0', 'parse_rate'))} of them. "
      f"Only {pct(S('E0'))} {iv(B('E0'))} of its answers are exact, and its flag F1, which balances missed flags against wrong ones, is {pct(S('E0', 'flag_f1'))}. Fluency hides the error.",
      "We ask whether training data that a verifier has checked can close part of this gap, and we report where it does not."),
    P("<b>Contributions</b>"),
    UL([f"<b>A verifier from the legal text.</b> It holds {num(len(RULES))} rules from Annexes II to VI and checks an answer claim by claim.",
        "<b>Certified data adaptation.</b> Adaption rewrote and translated our questions, and the verifier kept, repaired or dropped each row.",
        f"<b>Three released adapters.</b> E3, E4 and E5 are LoRA adapters for Qwen3.5-4B, and E4 also covers French, Hindi and Telugu.",
        f"<b>A frozen benchmark of {num(N)} items.</b> We fixed every setting before the test run and scored the set once.",
        f"<b>Two findings for other users of the tools.</b> Current tokenizers split Hindi and Telugu differently from the training stack (Section 5.6). One common loader drops the adapter without an error (Section 5.5)."]))
'''

BACKGROUND = r'''
by_annex = {}
for r in RULES:
    by_annex[r["annex"]] = by_annex.get(r["annex"], 0) + 1
annex = [("II", "Prohibited substances", "It lists substances that a cosmetic product must not contain. Some entries ban a substance only under a condition or with an exception."),
         ("III", "Restricted substances", "It lists substances that are allowed only within limits, for example in one product type or up to a stated share. It also names the fragrance allergens that must appear on the label."),
         ("IV", "Colorants", "It lists the colorants that may be used. Entries can limit them to some product types or set purity conditions."),
         ("V", "Preservatives", "It lists the preservatives that may be used. Most entries state a maximum concentration."),
         ("VI", "UV filters", "It lists the filters that may protect skin or product from ultraviolet light. Entries state a maximum concentration and sometimes a required warning.")]
items = rows("data/processed/val_v1.jsonl")
what = {"T1": "Check a full ingredient list", "T2": "Check one ingredient at a stated share", "T3": "Say which fragrance allergens need a declaration",
        "T5": "Spot invented ingredient names"}


def gold_words(g):
    out = [f"{esc(f['inci'])} <code>{f['verdict']}</code> {f['rule_id']}" for f in g["flags"]]
    out += [f"declare {esc(x)}" for x in g["label_warnings"]] + [f"cannot verify {esc(x)}" for x in g["cannot_verify"]]
    return "<br>".join(out) or "nothing to report"


ex = []
for t, w in what.items():
    it = min((x for x in items if x["task"] == t and (t != "T5" or len(x["gold"]["cannot_verify"]) == 1)), key=lambda x: (len(x["prompt"]), x["id"]))
    ex.append([t, w, f"<div class='w'>{esc(it['prompt'])}</div>".replace("\n", "<br>"), f"<div class='w'>{gold_words(it['gold'])}</div>", f"<span style='white-space:nowrap'>{it['id']}</span>"])
page(
    H("Five annexes decide what a cosmetic product may contain"),
    table("M1", "The five annexes and the number of rules we took from each.", ["Annex", "Content", "What it does", "Rules"],
          [[a, t, f"<div class='w'>{w}</div>", num(by_annex[a])] for a, t, w in annex], src("data/interim/rules_eu_v1.csv"), left=3),
    P("The benchmark has four task types. Every item asks a question in plain language, and the gold answer lists flags with a verdict and a rule ID, label declarations and names that cannot be verified."),
    table("M2", "One real, short example of each task from val_v1. The verdict <code>check_scope</code> means that a person has to look at the conditions of the rule.",
          ["Task", "Goal", "Question", "Gold answer", "Item"], ex, src("data/processed/val_v1.jsonl"), left=5))
'''

VERIFIER = r'''
page(
    H(f"The verifier holds {num(len(RULES))} rules and computes every gold answer"),
    P("The verifier is ordinary code, not a model. It splits an ingredient list into names, matches each name to the rule table, and applies the limits and conditions of each rule. "
      "The result is a verdict for each ingredient, such as <code>not_allowed</code>, <code>over_limit</code> or <code>check_scope</code>.",
      "We use this one verifier three times. It computes the gold answers, it certifies the training rows, and it can check each claim of a new answer. "
      "This makes the data consistent, but it also means that a gap in the verifier is a gap in the gold answers (Section 7)."),
    figure("pipeline", "M1"))
'''

ADAPTATION = r'''
v2, v3 = FUNNEL["batches"]["seed v2"]["by_lang"], FUNNEL["batches"]["seed v3-extra"]["by_lang"]
every = [*v2.values(), *v3.values()]
n_all = sum(b["adaption_rows"] for b in every)
dec = {k: sum(b["decision"].get(k, 0) for b in every) for k in ("keep", "repair", "drop")}
te = cite(RUNS, r"every one of the ([\d,]+) rows is found in that download")
body = []
for name, group in (("Seed v2", v2), ("Seed v3-extra", v3)):
    for l, b in group.items():
        body.append([name, LANG[l], num(b["adaption_rows"]), *[num(b["decision"].get(k, 0)) for k in ("keep", "repair", "drop")]])
page(
    H(claim(dec["keep"] < 0.05 * n_all, f"The verifier kept {num(dec['keep'])} of {num(n_all)} adapted answers unchanged and repaired {num(dec['repair'])}")),
    P("We wrote seed questions from real product labels of Open Beauty Facts. Adaption's Adaptive Data then rewrote questions and answers, and its translate job produced the French, Hindi and Telugu versions.",
      "The verifier then certified each row. It kept a row whose answer was right, replaced a wrong answer with its own verdict and a template text, and dropped a row whose question had lost needed information. "
      "The certified training rows therefore carry Adaption's questions, but mostly our answers."),
    figure("funnel", "M2"),
    details("Certification by batch and language. The table shows how many rows were kept, repaired and dropped",
            table("M3", "Certification decisions per batch and language.", ["Batch", "Language", "Adaption rows", "Kept", "Repaired", "Dropped"], body, src("results/certification_funnel.json"), left=2)),
    P(f"All {te} translated questions in E4 are identical to Adaption's output. {src('docs/ADAPTION_RUNS.md')}"))
'''

TRAINING = r'''
fields = ["Learning rate", "Epochs", "LoRA r / alpha", "Iterations (done / max)"]
same = {f: {RUN[a][f] for a in TRAINED} for f in fields}
claim(all(len(v) == 1 for v in same.values()), "one recipe for all five runs")
lr, ep, lora, it = (next(iter(same[f])) for f in fields)
gemma = cite(RUNS, r"(The sixth run is not a Pramaan arm\.)")
page(
    H("All five trained arms use one fixed recipe, and no arm was tuned"),
    P(f"Adaption's AutoScientist trained each adapter. Every run used learning rate {float(lr):g}, {ep} epochs, LoRA rank and alpha of {lora} and one iteration. We chose one iteration on purpose, so that the arms differ in their data.",
      f"Two things limit this comparison. E4 has {num(FUNNEL['training_sets']['e4_train']['rows'])} rows against {num(FUNNEL['training_sets']['e3_train']['rows'])} for the others, so it also trained for more steps. "
      "Each arm was trained once, so the variation between repeated runs is not measured."),
    table("M4", "The five AutoScientist runs. The win rate is Adaption's own number (Section 4.6).", ["Arm", "Run ID", "Rows", "Learning rate", "Epochs", "LoRA r / alpha", "Best win rate"],
          [[a, f"<code>{RUN[a]['Run ID'].strip('`')}</code>", num(FUNNEL["training_sets"][f"{a.lower()}_train"]["rows"]), RUN[a]["Learning rate"], RUN[a]["Epochs"], RUN[a]["LoRA r / alpha"], RUN[a]["Best win rate"]] for a in TRAINED],
          src("docs/ADAPTION_RUNS.md", "results/certification_funnel.json"), left=2),
    P("The account holds a sixth run, a trial with Gemma 3 4B. It is in no experiment or result of this paper."))
'''

ARMS_CELL = r'''
desc = {"E0": ("Untrained base model", "question"), "E0-3shot": ("Untrained base model", "three worked examples and the question"),
        "E1": ("Untrained base model", "rule rows and the question"), "S0": ("Plain seed rows with gold answers, no Adaption", "question"),
        "E2": ("Adaption's raw output, not certified", "question"), "E3": ("Adaption's questions with certified answers", "question"),
        "E4": ("E3's rows and certified French, Hindi and Telugu rows", "question"), "E5": ("E3's rows with rule rows in each prompt", "rule rows and the question")}
page(
    H("Three arms prompt the untrained model, and five arms are trained"),
    table("M5", "The eight arms. We release E3, E4 and E5.", ["Arm", "Training data", "Prompt at test time", "Training rows", "Released"],
          [[a, desc[a][0], desc[a][1], num(FUNNEL["training_sets"][f"{a.lower()}_train"]["rows"]) if a in TRAINED else "none", "yes" if a in RELEASED else "no"] for a in ARMS],
          src("results/certification_funnel.json"), left=3),
    P(f"<b>The rule rows of E1 and E5 come from an oracle.</b> {esc(ORACLE)} E1 and E5 show what a model does with the right rows in hand."))
'''

PROTOCOL = r'''
when = cite(LIMITS, r"\(written (17 Dec 2026, \d\d:\d\d IST), before they were run\)")
cite(LIMITS, r"that arm's float16 answers on that split are reported as unscored")
passed = [c for c in CHECKS["checks"] if c["float32_repeats"]]
claim(len(passed) == len(CHECKS["checks"]), "every float32 check repeated")
name = {"val": "val_v1", "test": "test_v1"}
page(
    H("Every setting was frozen before the test set was scored, once"),
    table("M6", "The three frozen item sets. The notebook has just recomputed these SHA-256 values.", ["Set", "Items", "Languages", "SHA-256"],
          [["val_v1", num(S("E5", "n", VAL)), "English", f"<code>{FROZEN['val']}</code>"], ["val_multi_v1", num(NM), "English, French, Hindi, Telugu", f"<code>{FROZEN['val_multi']}</code>"],
           ["test_v1", num(N), "English", f"<code>{FROZEN['test']}</code>"]], src("data/processed/*.jsonl"), left=4),
    P("<b>Metrics.</b> An answer is exact when its flags, label declarations and unverifiable names all equal the gold answer. Flags are compared by ingredient and verdict, and rule IDs are not compared. "
      "A second metric, <code>cited_exact</code>, also asks for a right rule ID. It was not declared in advance, so exact answers stay the primary metric.",
      f"<b>Scored once.</b> test_v1 was run once on Kaggle, in two parts that were merged. Arms, prompts and settings were frozen before that run, and nothing was changed after we saw the numbers. "
      f"All arms use greedy decoding in float16 and at most {num(TEST['max_new_tokens'])} new tokens.",
      f"<b>Intervals.</b> We resample the items {num(TEST['n_boot'])} times (bootstrap) and report 95% intervals. For a difference between two arms we resample the same items for both (paired bootstrap)."),
    P(f"<b>The float32 check.</b> Lower precision can make a model repeat itself, so a repeating float16 answer is run again in float32. If it repeats there too, it is the model's own behaviour and is scored as wrong. "
      f"{['No', 'One', 'Two', 'Three'][len(passed)]} such checks were still open when the test results were known. We wrote the rule for them down first ({when}), and it said that an arm whose answer does not repeat in float32 is reported as not scored. "
      f"We then ran the checks once, and all {len(passed)} answers repeated. No number changed."),
    table("M7", "The float32 checks that the rule was written for.", ["Arm", "Set", "Item", "Repeats in float16", "Repeats in float32"],
          [[c["arm"], name[c["split"]], c["id"], "yes" if c["float16_repeats"] else "no", "yes" if c["float32_repeats"] else "no"] for c in CHECKS["checks"]],
          src("results/gpu_checks/fp32_repeat_checks.json", "docs/LIMITATIONS.md"), left=3),
    P("<b>Tokenizers.</b> Each adapter is evaluated with the tokenizer file it was trained with, and each untrained arm with the tokenizer of the base model. Section 5.6 explains why this matters."))
'''

R_TEST = r'''
best = all(S("E5", m) == max(S(a, m) for a in ARMS) for m in ("exact_accuracy", "flag_f1"))
page(
    H(claim(best and D("E5-E1")[1] > 0, f"Training with rule rows lifts exact answers from {pct(S('E1'))} to {pct(S('E5'))}")),
    P(f"E5 has the most exact answers and the highest flag F1 of the eight arms. E1 is the fair comparison, because the untrained model reads the same rule rows there. "
      f"{claim(S('S0') > S('E3'), 'Among the arms without rule rows, the plain seed rows (S0) beat the certified rows (E3)')}, {pct(S('S0'))} to {pct(S('E3'))}."),
    figure("results_test", "1"), dagger(TEST),
    table("1", f"All arms on test_v1 with 95% bootstrap intervals, n = {num(N)}. Rule-ID consistency is the share of flags whose cited rule belongs to the named ingredient. Lower is better for ingredients not in the list.",
          ["Arm", "Exact answers", "Flag F1", "Rule-ID consistency", "Ingredients not in the list", "Readable answers"],
          [[esc(label(TEST, a)), *[ci(B(a, m)) for m in TEST["headline_metrics"]]] for a in ARMS], src("results/analysis_test.json")),
    P(f"<b>Read E5 with its condition.</b> Its rule rows come from the resolver that computed the gold answers, so every needed row is there by construction. "
      f"Even so, {pct(1 - S('E5'))} of E5's answers are not exact."))
'''

R_PAIRS = r'''
pairs = [("E5", "E0-3shot"), ("E5", "E1"), ("E4", "E0-3shot"), ("E4", "S0"), ("E3", "S0"), ("E3", "E2")]
read = lambda t: "clear gain" if t[1] > 0 else "clear loss" if t[2] < 0 else "no clear difference"
claim(read(D("E5-E1")) == read(D("E4-E0-3shot")) == read(D("E3-E2")) == "clear gain" and read(D("E4-S0")) == "no clear difference" and read(D("E3-S0")) == "clear loss", "the readings")
claim(EXTRA["note"].startswith("POST-HOC"), "post-hoc note")
page(
    H("E5 gains clearly, E4 does not clearly beat the seed rows, and E3 falls below them"),
    P(f"E5 gains {pp(D('E5-E1'))} {div(D('E5-E1'))} on the untrained model with the same rows. Certification also helps when it is compared with the raw output it started from, since E3 gains {pp(D('E3-E2'))} on E2.",
      f"The other side matters as much. E3 scores {pp(D('E3-S0'))} {div(D('E3-S0'))} against S0, so rewriting the questions did not help exact answers here. E4 minus S0 is {pp(D('E4-S0'))} {div(D('E4-S0'))}, and that interval includes zero."),
    figure("paired_test", "2"), dagger(TEST),
    table("2", "Paired differences in exact answers and flag F1, first arm minus second arm. Pairs marked post-hoc were computed after the test run and were not declared in advance.",
          ["Pair", "Exact answers", "Flag F1", "Reading for exact answers", "Declared"],
          [[f"{a} minus {b}", dci(D(f"{a}-{b}")), dci(D(f"{a}-{b}", "flag_f1")), read(D(f"{a}-{b}")), "yes" if f"{a}-{b}" in TEST["paired"] else "post-hoc"] for a, b in pairs],
          src("results/analysis_test.json", "results/posthoc/paired_extra.json")))
'''

R_SEEN = r'''
sn = {k: G("E5", "rules", k, "n") for k in ("seen", "unseen")}
held = len(load("data/processed/heldout_rules_v1.json")["rule_ids"])
page(
    H(claim(all(G(a, "rules", "unseen") < G(a, "rules", "seen") for a in ARMS), "Every arm does worse on rules that were held out of training")),
    P(f"We kept {num(held)} rules out of every training row. The gold answers of {num(sn['unseen'])} test items use at least one of them. E5 answers {pct(G('E5', 'rules', 'unseen'))} of these items exactly, against {pct(G('E5', 'rules', 'seen'))} of the other {num(sn['seen'])}.",
      "The untrained arms also drop, so part of the gap comes from harder items and not from training. Even with the right rule row in the prompt, an unfamiliar rule is harder to apply."),
    table("3", f"Exact answers and flag F1 on items with trained and with held-out rules, n = {num(sn['seen'])} and {num(sn['unseen'])}. Point estimates.",
          ["Arm", "Exact, trained rules", "Exact, held-out rules", "Flag F1, trained rules", "Flag F1, held-out rules"],
          [[esc(label(TEST, a)), *[pct(G(a, "rules", k, m)) for m in ("exact_accuracy", "flag_f1") for k in ("seen", "unseen")]] for a in ARMS], src("results/analysis_test.json")))
'''

R_LANG = r'''
CL, three, ls = MULTI["cross_lingual"], ["E0-3shot", "E3", "E4"], ["fr", "hi", "te"]
agree = {a: {l: CL[a]["per_lang"][l]["agree_rate"] for l in ls} for a in three}
d = EXTRA["splits"]["val_multi"]["pairs"]["E4-E0-3shot"]["metrics"]["exact_accuracy"]
claim(d[1] < 0 < d[2], "E4's lead over E0-3shot is not clear")
claim(all(G("E4", "lang", l, an=MULTI) > G(a, "lang", l, an=MULTI) for l in LANG for a in ("E0-3shot", "E3")), "E4 leads in every language")
claim(all(agree["E3"][l] < agree["E4"][l] < agree["E0-3shot"][l] for l in ls), "E4's agreement is between E3's and E0-3shot's")
page(
    H("E4 leads in all four languages, but its answers agree with its own English answers less often than E0-3shot's"),
    P(f"val_multi_v1 asks the same validation questions in four languages. E4 has the most exact answers in each of them. E3 was trained in English only, and it drops in the other three.",
      f"E4's lead over E0-3shot is not a clear gain, {pp(d)} {div(d)} over all {num(NM)} items (post-hoc)."),
    figure("languages", "3"),
    P("<b>Agreement is the weak side of E4.</b> A consistent model gives the same verdict whatever the language of the question. "
      + " ".join(f"In {LANG[l]}, E4 repeats its English verdict on {pct(agree['E4'][l])} of the items and E0-3shot on {pct(agree['E0-3shot'][l])}." for l in ls)),
    table("4", "Share of items with the same verdict as the arm's own English answer, and share of items that are right in all four languages. Agreement does not mean that the answer is right.",
          ["Arm", "French", "Hindi", "Telugu", "Same in all four", "Exact in all four"],
          [[a, *[f"{pct(agree[a][l])} <span style='color:{SOFT}'>(n = {CL[a]['per_lang'][l]['pairs']})</span>" for l in ls], pct(CL[a]["all_langs"]["all_agree_rate"]),
            f"{pct(CL[a]['all_langs']['all_correct_rate'])} <span style='color:{SOFT}'>(n = {CL[a]['all_langs']['items']})</span>"] for a in three],
          src("results/analysis_val_multi.json")), dagger(MULTI))
'''

R_CERT = r'''
cert = [f"{a}_certified" for a in RELEASED]
claim(S("E5_certified") > S("E5") and all(S(f"{a}_certified") < S(a) for a in ("E3", "E4")), "certification changes exact answers in both directions")
page(
    H("The verifier raises E5's exact answers and lowers those of E3 and E4"),
    P("After the model answers, the verifier can remove each claim that the rule table does not support. This is the certified output of an adapter.",
      f"For E5 the exact answers rise from {pct(S('E5'))} to {pct(S('E5_certified'))}. For E3 they fall from {pct(S('E3'))} to {pct(S('E3_certified'))} and for E4 from {pct(S('E4'))} to {pct(S('E4_certified'))}, "
      "because the verifier also removes a right verdict that cites a wrong rule."),
    table("5", "Each released adapter alone and after the verifier removed unsupported claims.", ["Arm", "Exact answers", "Flag F1", "Share of right flags found", "Flag claims removed"],
          [r for a in RELEASED for r in ([esc(label(TEST, a)), ci(B(a)), ci(B(a, "flag_f1")), pct(S(a, "flag_recall")), "none"],
                                         [esc(label(TEST, a + "_certified")).replace("_", " "), ci(B(a + "_certified")), ci(B(a + "_certified", "flag_f1")), pct(S(a + "_certified", "flag_recall")),
                                          f"{num(TEST['arms'][a + '_certified']['output']['flag_rejected'])} of {num(TEST['arms'][a + '_certified']['output']['flag_claims'])}"])],
          src("results/analysis_test.json")),
    box(P(f"<b>What these rows do not show.</b> The verifier is the engine that computed the gold answers. A certified row therefore shows what is left after the check, and it is not independent accuracy. "
          "The flags that remain are right by construction. What the model missed stays missing.")))
'''

R_WIN = r'''
def spearman(xs, ys):
    rank = lambda v: [sorted(v).index(x) + 1 for x in v]
    n = len(xs)
    if len(set(xs)) < n or len(set(ys)) < n:
        raise SystemExit("ties in the rank correlation")
    return 1 - 6 * sum((a - b) ** 2 for a, b in zip(rank(xs), rank(ys))) / (n * (n * n - 1))


rho = {m: spearman([WIN[a] for a in TRAINED], [S(a, an=AN[m]) for a in TRAINED]) for m in ("val", "test")} if not FAKE else {"val": 0, "test": 0}
claim(rho["test"] < 0 and min(WIN, key=WIN.get) == "E5" and max(WIN, key=WIN.get) == "E2", "opposite directions")
meaning = cite(RUNS, r"(AutoScientist win rate is .*?The judge is not documented\.)")
page(
    H("The adapter with the lowest win rate gives the most exact answers"),
    P(f"Adaption reports a best win rate for each run. {esc(meaning)}",
      f"E2 has the highest win rate and the fewest exact answers, and E5 has the lowest win rate and the most. The rank correlation over the {len(TRAINED)} adapters is {rho['test']:+.1f} on the test set and {rho['val']:+.1f} on val_v1. "
      "Five points are too few for a test, so we only describe the pattern. The two numbers measure different things, and neither replaces the other."),
    figure("winrate_vs_accuracy", "4"),
    table("6", "Adaption's best win rate next to our own measurements.", ["Adapter", "Best win rate", "Exact, val_v1", "Exact, test_v1", "Flag F1, test_v1"],
          [[esc(label(TEST, a)), f"{WIN[a]:.4f}", pct(S(a, an=VAL)), pct(S(a)), pct(S(a, "flag_f1"))] for a in sorted(TRAINED, key=WIN.get, reverse=True)],
          src("docs/ADAPTION_RUNS.md", "results/analysis_val.json", "results/analysis_test.json")))
'''

A_CANNOT = r'''
ca = CANNOT["arms"]
claim(CANNOT["note"].startswith("POST-HOC"), "post-hoc note")
known = {a: ca[a]["fp_by_class"]["resolver knows: no rule"] for a in RELEASED}
claim(all(known[a] > 0.7 * ca[a]["false_positives"] for a in RELEASED), "most are known names without a rule")
page(
    H("Most false alarms are real ingredients that simply have no rule"),
    P("A good answer says when a name cannot be verified, for example because it is invented. The adapters say this too often.",
      f"E5 reports {num(ca['E5']['false_positives'])} names wrongly, and {num(known['E5'])} of them are known ingredients without any rule. If this one field were ignored, E5's exact answers would be {pct(ca['E5']['exact_accuracy_if_cannot_verify_ignored'])} "
      f"instead of {pct(ca['E5']['exact_accuracy'])}. This count was made after the test run, and the primary number stays the one that includes the field."),
    table("7", f"Names wrongly reported as unverifiable on test_v1, n = {num(CANNOT['items'])} (post-hoc).", ["Arm", "Wrong reports", "Known name, no rule", "Known name, has a rule", "Exact answers", "Exact if the field is ignored"],
          [[a, num(ca[a]["false_positives"]), num(known[a]), num(ca[a]["fp_by_class"]["resolver knows: has rule"]), pct(ca[a]["exact_accuracy"]), pct(ca[a]["exact_accuracy_if_cannot_verify_ignored"])] for a in RELEASED],
          src("results/posthoc/cannot_verify_test.json")))
'''

A_SCOPE = r'''
sc = SCOPE["splits"]["test_v1"]
e5 = sc["arms"]["E5"]
claim(sc["arms"]["E3"]["said_not_allowed"] == sc["arms"]["E4"]["said_not_allowed"] == 0, "E3 and E4 never say not_allowed there")
page(
    H(f"An open exception affects {num(sc['gold_flags_with_open_exception'])} of {num(sc['gold_flags'])} gold flags"),
    P("Some entries of Annex II ban a substance with an exception. The verifier does not read the product context, so it cannot rule the exception out. It then answers <code>check_scope</code> and asks a person to look.",
      "Hydroquinone in a face cream shows the effect. The only exception is for artificial nail systems, so E5 is right to say that it is not allowed. The verifier still leaves the claim open, and the display lists it under \"Needs a check\" so that a banned ingredient cannot disappear from the result."),
    figure("example", "5"),
    P(f"On test_v1, E5 said <code>not_allowed</code> for {e5['said_not_allowed']} of these flags, and the score counts each as wrong. Accepting them would make {e5['misses_that_become_exact']} more of its {num(sc['items'])} answers exact. E3 and E4 never said it. "
      f"For the two entries concerned ({' and '.join(sc['gold_flags_by_rule'])}), no label can show whether the exception applies, so <code>check_scope</code> is a fair answer there. The count is post-hoc. {src('results/posthoc/scope_exceptions.json')}"))
'''

A_EXPL = r'''
t2 = EXPL["t2_by_arm"]
n_sample = {a: sum(1 for s in EXPL["samples"] if s["arm"] == a) for a in ("E3", "E0")}
fav = "t2_answers_with_EU-III-155"
claim("all 10 sampled E3 texts state a false legal fact" in EXPL["conclusion"] and n_sample["E3"] == 10, "all sampled E3 texts are wrong")
claim("All 5 sampled E0 passes are also wrong" in EXPL["conclusion"] and n_sample["E0"] == 5, "all sampled E0 passes are wrong")
page(
    H(claim(all(t2[a]["t2_pass"] < 0.02 * t2[a]["t2_checked"] for a in ("S0", "E3", "E4")), "Without rule rows, the adapters invent the legal reference in their explanations")),
    P(f"An automatic check compares the stated annex entry, percentage and conclusion of each limit answer with the rule table. {t2['E3']['t2_pass']} of {t2['E3']['t2_checked']} E3 explanations pass, against {t2['E5']['t2_pass']} of {t2['E5']['t2_checked']} for E5, which can read the rule. "
      f"E3 cites the same entry, EU-III-155, in {t2['E3'][fav]} of {t2['E3']['t2_checked']} limit answers, while only {EXPL['gold_T2_flags_with_EU-III-155']} gold flags use it.",
      f"We read {n_sample['E3']} failed E3 texts by hand, and all of them state a false legal fact. We also read {n_sample['E0']} texts of the untrained model that passed, and all of those are wrong too. "
      "A pass only means that no checkable error was found, because a vague text passes. We therefore do not rank the arms by this rate."),
    table("8", "Automatic check of the explanations on limit questions (T2) of test_v1 (post-hoc).", ["Arm", "Checked", "No checkable error", "Wrong annex entry", "Wrong percentage", "Wrong conclusion", "Cites EU-III-155"],
          [[esc(label(TEST, a)), num(t2[a]["t2_checked"]), num(t2[a]["t2_pass"]), *[num(t2[a]["t2_fail_types"].get(k, 0)) for k in ("annex_entry", "percentage", "conclusion")], num(t2[a][fav])] for a in ARMS],
          src("results/posthoc/explanation_audit.json")))
'''

A_CITED = r'''
claim(all(S(a, "cited_exact") < 0.02 for a in ARMS if a not in ("E1", "E5")), "few exact answers cite the right rule")
page(
    H("Only the arms that read rule rows cite the right rule"),
    P(f"An exact answer can still cite a wrong rule. When we also ask for a right rule ID, E5 falls only from {pct(S('E5'))} to {pct(S('E5', 'cited_exact'))}. E4 falls from {pct(S('E4'))} to {pct(S('E4', 'cited_exact'))} and E3 from {pct(S('E3'))} to {pct(S('E3', 'cited_exact'))}. "
      "The verdict of an adapter without rule rows may be useful, but its rule number is not."),
    table("9", "Exact answers, and exact answers that also cite a right rule for every flag. The second metric was not declared in advance.", ["Arm", "Exact answers", "Exact with the right rule"],
          [[esc(label(TEST, a)), ci(B(a)), ci(B(a, "cited_exact"))] for a in ARMS], src("results/analysis_test.json")))
'''

A_LOADER = r'''
fb = FALLBACK[0]
claim(fb["path"] == "AutoModelForCausalLM" and fb["lora_B_not_zero"] == 0, "the CausalLM path loads no adapter weights")
good = [x for x in QUICK["adapter_loads"] if x["path"] == "AutoModelForImageTextToText"]
claim(good and all(x["lora_B_not_zero"] == x["lora_B_tensors"] for x in good), "the ImageTextToText path loads all weights")
ag = QUICK["agreement"]
claim(all(v["same_text"] == v["items"] for v in ag.values()), "identical answers")
v = QUICK["versions"]["used"]
page(
    H("One common loader drops the adapter without an error"),
    P(f"The base model is an image and text model, and the adapter names its layers accordingly. Loaded through <code>AutoModelForCausalLM</code>, peft creates {fb['modules_with_lora_A']} adapter modules, but {fb['lora_B_not_zero']} of them receive trained weights. "
      "The program keeps running and returns the answers of the untrained base model.",
      f"Loaded through <code>AutoModelForImageTextToText</code>, all {good[0]['lora_B_not_zero']} modules receive their weights. With this loader the published example gives the same text as the vLLM evaluation on "
      + " and ".join(f"{x['same_text']} of {x['items']} validation items for {a}" for a, x in ag.items()) + ". Our example script now uses only this loader and stops when the adapter weights are zero."),
    table("10", f"What each loader does with the adapter (transformers {v['transformers']}, peft {v['peft']}, Kaggle T4).", ["Loader", "Adapter", "Adapter modules", "Modules with trained weights"],
          [[x["path"], x["adapter"].upper(), x["modules_with_lora_A"], x["lora_B_not_zero"]] for x in [fb, *{y["adapter"]: y for y in good}.values()]],
          src("results/gpu_checks/quickstart/loads_fallback.json", "results/gpu_checks/quickstart_check.json"), left=2))
'''

A_TOK = r'''
drift = MULTI["tokenizer_drift"]["E4"]
since = cite(text("docs/ADAPTION_FINDINGS.md"), r"From (5\.\d+) on, `AutoTokenizer` loads")
nl = {l: MULTI["arms"]["E4"]["groups"]["lang"][l]["n"] for l in LANG}
claim(drift == nl["hi"] + nl["te"], "every Hindi and Telugu item, and no other")
page(
    H(f"Current software reads {num(drift)} of {num(NM)} multilingual questions differently from the training stack"),
    P(f"Hindi and Telugu write many vowels as marks that attach to a letter. The tokenizer saved by the training stack splits a word at each such mark. Version {since} and later of transformers keep the marks inside the word, even when they load the tokenizer from the adapter folder.",
      f"The two give different tokens for all {num(nl['hi'])} Hindi and {num(nl['te'])} Telugu items, and for no English or French item. Nothing warns about this. A user who loads an adapter with today's default tokenizer feeds it Hindi and Telugu in a form it was not trained on.",
      "Our evaluation encodes each adapter's input with the adapter's own <code>tokenizer.json</code>, so our numbers are not affected. Users should load the same file. We do not know whether the training stack meant to save this version. "
      + src("results/analysis_val_multi.json", "docs/ADAPTION_FINDINGS.md")))
'''

R_LARGE = r'''
BIG = load("results/baseline_large/analysis.json")
big, LOOSE, CONTENT = BIG["model"].split("/")[1], BIG["lenient"], BIG["content"]
if BIG["items_sha256"] != FROZEN["val"] or any(BIG["arms"][a][k] != B(a, k, VAL) for a in ("E1", "E5") for k in BIG["arms"][a]):
    raise SystemExit("results/baseline_large/analysis.json does not belong to this validation run")
why = {a: BIG["parse_audit"][a]["unreadable"] for a in (big, "E1", "E5")}
lost = {a: sum(k["answers"] for k in v.values()) for a, v in why.items()}
part = lambda start, key="answers": sum(v[key] for k, v in why[big].items() if k.startswith(start))
claim(part("bare list") + part("complete object") + part("starts as a bare list") + part("cut off") == lost[big] and LOOSE["rewritten"] == {big: part("bare list"), "E1": 0, "E5": 0}
      and CONTENT["rewritten"] == {big: part("bare list") + part("complete object"), "E1": 0, "E5": 0}, "the parse audit names every answer")
claim(all(t["pairs"][f"{big}-E1"]["exact_accuracy"][2] < 0 for t in (BIG, LOOSE)), "fewer exact answers than E1 in the first two tables")
claim(all(t["pairs"][f"E5-{big}"][k][1] > 0 for t in (BIG, LOOSE, CONTENT) for k in ("exact_accuracy", "flag_f1")), "E5 leads in all three tables")
claim(all(CONTENT["pairs"][f"{big}-E1"][k][1] < 0 < CONTENT["pairs"][f"{big}-E1"][k][2] for k in ("exact_accuracy", "flag_f1")), "no clear gap to E1 with the format set aside")
claim(LOOSE["pairs"][f"{big}-E1"]["flag_f1"][1] < 0 < LOOSE["pairs"][f"{big}-E1"]["flag_f1"][2], "flag F1 near E1 with the lenient parser")
names = {"E1": "E1, Qwen3.5-4B, untrained", "E5": "E5, Qwen3.5-4B with our adapter", big: f"{big}, untrained"}
three = ("exact_accuracy", "flag_f1", "hallucinated_rate")
large = lambda no, caption, t: table(no, caption, ["Model", "Exact answers", "Flag F1", "Ingredients not in the list"],
    [[esc(names[a]), *[ci(t["arms"][a][k]) for k in three]] for a in ("E1", big, "E5")]
    + [[f"{esc(x)} minus {esc(y)}", *[dci(t["pairs"][f"{x}-{y}"][k]) for k in three]] for x, y in ((big, "E1"), ("E5", big))], src("results/baseline_large/analysis.json"))
page(
    H(f"The untrained bigger model misses the answer format in {num(lost[big])} of {num(BIG['items'])} answers, and E5 stays ahead"),
    P(f"Post-hoc, v1.2 (18 Dec 2026), validation only. {esc(big)} gets exactly the prompts of E1, with the same rule rows and the same decoding.",
      "The official scorer counts an answer that it cannot read as wrong. Table 11 uses that scorer, and it is our protocol."),
    large(11, f"Bigger model, same rules, strict scoring. Validation set, n = {num(BIG['items'])}, with 95% bootstrap intervals.", BIG),
    P(f"{num(lost[big])} answers of {esc(big)} cannot be read, against {num(lost['E1'])} of E1 and {num(lost['E5'])} of E5. {num(part('bare list'))} are a bare list of flags instead of the required object. "
      f"{num(part('complete object'))} hold the complete object but misplace or omit the closing tag, {num(part('starts as a bare list'))} are a broken object and {num(part('cut off'))} was cut off.",
      "Table 12 is a sensitivity analysis. Its parser also reads a bare list as the flags and accepts nothing else. It was applied to all three models."),
    large(12, f"The same answers with the lenient parser. Post-hoc, n = {num(BIG['items'])}.", LOOSE),
    P(f"With the lenient parser the flag F1 of {esc(big)} is no longer clearly different from that of E1, and its exact answers stay fewer.",
      f"Table 13 sets the format aside. Its parser also reads the {num(part('complete object'))} complete objects whose closing tag is missing or misplaced. It was applied to all three models too, and it was added after we had seen Tables 11 and 12."),
    large(13, f"The same answers, also reading complete objects with a missing or misplaced closing tag. Post-hoc, n = {num(BIG['items'])}.", CONTENT),
    P("With the format set aside, the gap to E1 is not clear in exact answers or flag F1, so there is no evidence that the bigger model handles the rules less well than E1.",
      "E5 leads clearly in both measures in all three tables. On this prompt, size without training did not replace its training."),
    box(P(f"The limits are validation only, one prompt that was written for the 4B model and not tuned for the bigger one, float16 and a single run. "
          f"Only Table 11 follows our protocol. The {num(part('starts as a bare list'))} broken objects and the answer that was cut off count as wrong in all three tables.")))
'''

A_PHOTO = r'''
PH = load("results/photo_demo/report.json")
tot, pic = PH["totals"], path("docs/assets/photo_demo.png")
if sha256_file(pic) != PH["figure_sha256"]:
    raise SystemExit("photo_demo.png is not the file that results/photo_demo/report.json describes")
few = " and ".join(str(int(p[6:8])) for p in PH["figure_photos"])
page(
    H(f"Qwen3.5-4B read {num(tot['matched'])} of {num(tot['true_names'])} ingredient names correctly from {tot['photos']} label photos"),
    P("Post-hoc, added in v1.2 (18 Dec 2026). The base model reads the ingredient list from a photo. A public name match finds the rule rows, E5 answers, and the verifier sorts each claim.",
      f"The sorted answer was the same for the photo and for the list typed by hand in {tot['same_model_verdict']} of {tot['photos']} photos. The model wrote {num(tot['read_names'] - tot['matched'])} names that are not on the labels in that form."),
    f"<figure><img alt='Photos {few}, each beside the ingredient list that was read and the sorted verdict' src='data:image/png;base64,{base64.b64encode(pic.read_bytes()).decode()}'>"
    f"<figcaption class='cap'><b>Figure 6.</b> Photos {few}, {esc(PH['figure_rule'])}. {src('results/photo_demo/report.json')}</figcaption></figure>",
    table(14, "Every photo, in counts.", ["Photo", "Names on the label", "Names read", "Right", "Same E5 verdict", "Same verifier answer"],
          [[str(int(p["photo"][6:8])), p["true_names"], p["read_names"], p["matched"], *["yes" if p[k] else "no" for k in ("same_model_verdict", "same_verifier_verdict")]] for p in PH["photos"]], src("results/photo_demo/report.json")),
    box(P("These are a few photos of our own products. They are counts and no benchmark, and they say nothing about other labels, cameras or light.")))
'''

NOT_WORK = r'''
claim(D("E3-S0")[2] < 0 and D("E3-E0-3shot")[1] < 0 < D("E3-E0-3shot")[2] and D("E4-S0")[1] < 0 < D("E4-S0")[2], "the three comparisons")
page(UL([
    f"<b>Certified rows did not beat plain seed rows.</b> E3 minus S0 is {pp(D('E3-S0'))} {div(D('E3-S0'))} in exact answers.",
    f"<b>E3 did not beat three worked examples.</b> E3 minus E0-3shot is {pp(D('E3-E0-3shot'))} {div(D('E3-E0-3shot'))}, which is not a clear difference.",
    f"<b>E4 is not clearly better than the seed rows.</b> E4 minus S0 is {pp(D('E4-S0'))} {div(D('E4-S0'))} (post-hoc).",
    f"<b>{claim(S('E2') == min(S(a) for a in ARMS), 'Raw adapted rows gave the fewest exact answers of all arms.')}</b> E2 answers {pct(S('E2'))} of the items exactly, and only {pct(S('E2', 'parse_rate'))} of its answers are readable.",
    f"<b>Adapters without rule rows do not know the rule numbers.</b> {pct(S('E3', 'cited_exact'))} of E3's answers and {pct(S('E4', 'cited_exact'))} of E4's are exact and cite a right rule.",
    f"<b>The verifier lowers the exact answers of E3 and E4.</b> It removes right verdicts that cite a wrong rule (Section 4.5).",
    f"<b>Full list checks stay hard.</b> E5 answers {pct(G('E5', 'task', 'T1'))} of the full lists (T1) exactly, against {pct(G('E5', 'task', 'T2'))} of the single limit questions (T2).",
    f"<b>Held-out rules stay hard.</b> E5 answers {pct(G('E5', 'rules', 'unseen'))} of those items exactly (Section 4.3)."]))
'''

LIMITATIONS = r'''
same, diff = cite(LIMITS, r"(\d) of the 5 outputs were byte-identical\. (\d) differed, and on 1 of those")
cite(LIMITS, r"On these 5 items the vLLM float16 run gave the same verdict as float32 every time")
cite(LIMITS, r"It does not match every spelling variant of a rule table name")
law, cosing = cite(MODEL_CARD, r"consolidated text of (\d+ May 2026), CosIng export of (\d+ Nov 2026)")
page(
    P("These are the limits we measured or know of. The full text gives the evidence for each."),
    UL([f"<b>The gold answers come from our own verifier.</b> The verifier does not match every spelling of an ingredient, and one missed case is documented.",
        f"<b>Rule rows come from an oracle.</b> E1 and E5 always see the rows they need, because the resolver that finds them also computed the gold answers. Its recall on real labels is not yet measured.",
        f"<b>Exceptions are not resolved from the product context.</b> The verifier answers <code>check_scope</code> even when a product is clearly outside the exception (Section 5.2).",
        f"<b>The evaluation runs in float16.</b> Of 5 items run in both precisions with transformers, {same} gave the same text and {diff} differed, with one changed verdict. The vLLM run that we score gave the float32 verdict on all 5. Five items give no rate.",
        f"<b>Each adapter was trained once.</b> The variation between repeated training runs is not measured, and E4 trained on more rows than the others.",
        f"<b>The scope is EU Annexes II to VI only.</b> The rules follow the consolidated text of {law} and the CosIng export of {cosing}. No other law is covered.",
        "<b>The model is small and often wrong.</b> Check each answer with the verifier and the legal text before you rely on it. This work gives regulatory information only, and it is not medical, legal or safety advice."]),
    P("<a href='__HF_DATA__/blob/main/docs/LIMITATIONS.md'>Full limitations text</a>. " + src("docs/LIMITATIONS.md", "MODEL_CARD.md")))
'''

CONCLUSION = r'''
page(P(f"A small model can learn to apply EU cosmetic rules better than it does untrained, if it reads the rule while it answers. Training with rule rows raised exact answers from {pct(S('E1'))} to {pct(S('E5'))} on {num(N)} test items, "
       f"and {pct(S('E5', 'cited_exact'))} of the answers are exact and also cite a right rule. Certified rows did better than the raw adapted rows, but without rule rows in the prompt they did not beat plain seed rows. Most answers are still not exact, and the rule rows came from an oracle. "
       "The next step is to measure retrieval on real labels. Until then, the safe way to use Pramaan is to let the verifier check each claim and to let a person decide what it leaves open."))
'''

# HTML only, as for every cell that starts with a <div>. Kaggle does not render Markdown inside an HTML block.
REFS = f"""
<div style="font-family:{FONT};font-size:15px;line-height:1.6;color:{NAVY};max-width:760px;">
<ol>
<li>European Parliament and Council. <a href="http://data.europa.eu/eli/reg/2009/1223/oj">Regulation (EC) No 1223/2009 on cosmetic products</a>, consolidated text from <a href="https://eur-lex.europa.eu">EUR-Lex</a>. © European Union.</li>
<li>European Commission. <a href="https://single-market-economy.ec.europa.eu/sectors/cosmetics/cosmetic-ingredient-database_en">CosIng, the Commission database of cosmetic substances and ingredients</a>.</li>
<li>European Commission. <a href="https://eur-lex.europa.eu/eli/dec_impl/2025/1175/oj">Commission Implementing Decision (EU) 2025/1175, glossary of common ingredient names</a>.</li>
<li>Open Beauty Facts contributors. <a href="https://world.openbeautyfacts.org">Open Beauty Facts</a>, Open Database License 1.0.</li>
<li>Qwen Team. <a href="https://huggingface.co/Qwen/Qwen3.5-4B">Qwen3.5-4B model card</a>.</li>
<li>Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L. and Chen, W. (2021). <a href="https://arxiv.org/abs/2106.09685">LoRA, Low-Rank Adaptation of Large Language Models</a>.</li>
<li>Efron, B. and Tibshirani, R. J. (1993). An Introduction to the Bootstrap. Chapman and Hall.</li>
<li>Adaption. <a href="https://docs.adaptionlabs.ai/autoscientist/interpreting-results/">Interpreting results</a>, AutoScientist documentation.</li>
</ol>
</div>
"""

REPRO = r'''
links = md_tables(LINKS)
clean = lambda c: re.sub(r"(?<!['>])(https://\S+)", r"<a href='\1'>link</a>", re.sub(r"\[`?([^\]`]+)`?\]\((\S+?)\)", r"<a href='\2'>\1</a>", c))
v = QUICK["versions"]["used"]
part = next(iter(RESULTS["test"]["tokenizer_check"].values()))
for f in sorted(p.relative_to(DATA).as_posix() for p in DATA.rglob("*.md") if p.parent.name in ("docs",)):
    USED.setdefault(f, None)
hashes = [[f"<code>{f}</code>", f"{(DATA / f).stat().st_size:,}", f"<code>{sha256_file(DATA / f)}</code>"] for f in sorted(USED)]
page(
    H("Every number above was computed from these files when the notebook ran"),
    P(f"The notebook used {len(hashes)} files of one public dataset. It compared {num(FIGURE_VALUES)} numbers shown in the figures with the result files, and they are equal.",
      "The evaluation itself needs GPUs. The public code dataset holds the code that the evaluation notebooks ran."),
    details("Input files with their SHA-256", table("A1", "Every file this notebook read.", ["File", "Bytes", "SHA-256"], hashes, "Computed at run time.", left=1)),
    details("Software and model versions", table("A2", "Versions used in the evaluation and in this notebook.", ["What", "Version"],
            [["Base model", f"{TEST['base_model']} at <code>{TEST['base_revision']}</code>"], ["Evaluation engine", esc(TEST["engine"]) + ", float16"],
             *[[f"{k}, quick-start and float32 checks", esc(str(v[k]))] for k in ("transformers", "peft", "torch", "torchao") if v.get(k)],
             ["Prompt builder", esc(CHECKS["prompt_builder"])], ["Tokenizer policy", esc(part["policy"])], ["Python in this notebook", platform.python_version()]],
            src("results/analysis_test.json", "results/gpu_checks/quickstart_check.json", "results/results_test.json"), left=2)),
    *[table(f"A{i}", c, [esc(x) for x in h], [[clean(x) for x in r] for r in rs], src("docs/RELEASE_LINKS.md"), left=len(h))
      for i, (c, (h, rs)) in enumerate(zip(("The Hugging Face repositories and the commits of their tags.", "The Kaggle datasets and notebooks, with their versions."), links[:2]), 3)],
    P("The evaluation and GPU check notebooks are not public on Kaggle. Their input datasets are.", f"This notebook ran in {time.time() - T0:.1f} seconds on a CPU."))
'''

FULL = r'''
def full(an):
    arms, head = list(an["arms"]), {"exact_accuracy": "Exact answers", "flag_f1": "Flag F1", "rule_consistency": "Rule-ID consistency", "hallucinated_rate": "Ingredients not in the list", "parse_rate": "Readable answers"}
    other = {"flags_exact_accuracy": "Flags exact", "label_warning_f1": "Label declaration F1", "cannot_verify_recall": "Unverifiable names found", "explanation_pass_rate": "Explanations without checkable error", "cited_exact": "Exact with the right rule"}
    f, L = src(f"results/analysis_{an['mode']}.json"), lambda a: esc(label(an, a))
    cell = lambda a, m: "–" if m == "explanation_pass_rate" and a.endswith("_certified") else ci(an["arms"][a]["bootstrap"].get(m))
    out = [table("", "Main metrics with 95% bootstrap intervals. Certified rows show a " + esc(an["certified_note"]) + ".", ["Arm", *head.values()], [[L(a), *[cell(a, m) for m in head]] for a in arms], f),
           table("", "Other metrics. Flags exact compares flags only and ignores declarations and unverifiable names. Certified rows carry our template explanations, so no explanation rate is given for them. Exact with the right rule is a secondary metric that was not declared in advance.",
                 ["Arm", *other.values()], [[L(a), *[cell(a, m) for m in other]] for a in arms], f)]
    if an["paired"]:
        out.append(table("", "Paired differences over the same items, first arm minus second arm.", ["Pair", *head.values()], [[esc(pair_label(an, p)), *[dci(d.get(m)) for m in head]] for p, d in an["paired"].items()], f))
    for g, words in (("task", "task"), ("rules", "rules seen in training or held out"), ("lang", "language")):
        if g in an["arms"][arms[0]]["groups"]:
            ks = an["arms"][arms[0]]["groups"][g]
            out.append(table("", f"Exact answers by {words}. Point estimates.", ["Arm", *[f"{k} (n = {ks[k]['n']})" for k in ks]], [[L(a), *[pct(an["arms"][a]["groups"][g][k].get("exact_accuracy")) for k in ks]] for a in arms], f))
    keys = {"mean_output_tokens": "Mean tokens", "p95_output_tokens": "95th percentile", "hit_cap": f"At the limit of {num(an['max_new_tokens'])}", "degenerate_repetition": "Repeats itself", "parse_fail_malformed": "Malformed", "partial_schema": "Partial answer"}
    out.append(table("", "Length and form of the answers, in items unless stated.", ["Arm", *keys.values()],
                     [[L(a), *["–" if (o := an["arms"][a]["output"]).get(k) is None else num(round(o[k])) for k in keys]] for a in arms if not a.endswith("_certified")], f))
    if an.get("not_scored_arms"):
        out.append(box("Not scored " + esc(json.dumps(an["not_scored_arms"]))))
    return "".join(out) + dagger(an)


page(P("The tables below hold every metric of every arm on the three item sets. The certified rows are not independent accuracy (Section 4.5)."),
     *[details(f"{an['items'].split('.')[0]}, {num(next(iter(an['arms'].values()))['summary']['n'])} items. {w}", full(an))
       for an, w in ((TEST, "The test set, scored once"), (VAL, "The validation set, in English"), (MULTI, "The validation questions in four languages"))])
'''


def source(path: Path) -> str:
    """A Python file as a raw string literal, so the notebook shows and runs the same bytes."""
    text = path.read_text(encoding="utf-8")
    if "'''" in text or text.endswith("\\"):
        raise SystemExit(f"{path.name} cannot be written as a raw string")
    return "r'''" + text + "'''"


def build_cells() -> list[dict]:
    subs = {"__FROZEN__": json.dumps(FROZEN), "__NAVY__": NAVY, "__TEAL__": TEAL, "__HEAD__": HEAD, "__CARD_BG__": CARD_BG,
            "__CARD_BORDER__": CARD_BORDER, "__FONT__": FONT, "__HF_DATA__": HF_DATA, "__VERIFY__": source(VERIFY)}

    def cell(text: str) -> dict:
        for k, v in subs.items():                # __VERIFY__ is last, so nothing is replaced inside it
            text = text.replace(k, v)
        return code(text)
    cells = [md(results_hero()), cell(SETUP), cell(HELPERS), cell(ABSTRACT), md(contents()), heading("check"), cell(CHECK)]
    for anchor, body in (("s1", INTRO), ("s2", BACKGROUND), ("s3", None), ("s31", VERIFIER), ("s32", ADAPTATION), ("s33", TRAINING), ("s34", ARMS_CELL),
                         ("s35", PROTOCOL), ("s4", None), ("s41", R_TEST), ("s42", R_PAIRS), ("s43", R_SEEN), ("s44", R_LANG), ("s45", R_CERT),
                         ("s46", R_WIN), *([("s47", R_LARGE)] if WITH_LARGE else []), ("s5", None), ("s51", A_CANNOT), ("s52", A_SCOPE), ("s53", A_EXPL), ("s54", A_CITED), ("s55", A_LOADER),
                         ("s56", A_TOK), *([("s57", A_PHOTO)] if WITH_PHOTO else []), ("s6", NOT_WORK), ("s7", LIMITATIONS), ("s8", CONCLUSION)):
        cells += [heading(anchor)] + ([cell(body)] if body else [])
    return cells + [heading("refs"), md(REFS), heading("appa"), cell(REPRO), heading("appb"), cell(FULL)]


def write_notebook(path: Path, cells: list[dict]) -> None:
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 4}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def execute(nb_path: Path, data_dir: Path) -> list[str]:
    """Run the code cells in one namespace on data_dir; return the HTML shown, with each markdown cell in its place.
    The section that downloads the model answers is off here unless PRAMAAN_CHECK says otherwise."""
    nb, shown = json.loads(nb_path.read_text(encoding="utf-8")), []
    old = os.environ.get("PRAMAAN_DATA_DIR")
    os.environ["PRAMAAN_DATA_DIR"] = str(data_dir)
    check = os.environ.get("PRAMAAN_CHECK")
    os.environ.setdefault("PRAMAAN_CHECK", "off")
    try:
        ns: dict = {"__name__": "__pramaan_results__"}
        for c in nb["cells"]:
            src = "".join(c["source"])
            if c["cell_type"] == "markdown":
                shown.append(src)
                continue
            exec(compile(src, "<cell>", "exec"), ns)
            ns["show"] = shown.append          # page() looks show() up at call time
    finally:
        os.environ.pop("PRAMAAN_DATA_DIR", None)
        if old is not None:
            os.environ["PRAMAAN_DATA_DIR"] = old
        if check is None:
            os.environ.pop("PRAMAAN_CHECK", None)
    return shown


def to_html(nb_path: Path, data_dir: Path, out: Path) -> float:
    """Run the notebook in a real kernel (nbclient) and write nbconvert HTML without the code; return the seconds."""
    import time

    import nbformat
    from nbclient import NotebookClient
    from nbconvert import HTMLExporter
    nb = nbformat.read(str(nb_path), as_version=4)
    old = os.environ.get("PRAMAAN_DATA_DIR")
    os.environ["PRAMAAN_DATA_DIR"] = str(data_dir)
    t = time.time()
    try:
        NotebookClient(nb, timeout=180, kernel_name="python3").execute()
    finally:
        os.environ.pop("PRAMAAN_DATA_DIR", None)
        if old is not None:
            os.environ["PRAMAAN_DATA_DIR"] = old
    seconds = time.time() - t
    ex = HTMLExporter(exclude_input=True, exclude_input_prompt=True, exclude_output_prompt=True)
    body, _ = ex.from_notebook_node(nb, resources={"metadata": {"name": "Pramaan"}})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(body, encoding="utf-8")
    return seconds


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--html", help="also run the notebook on --data and write this HTML file")
    ap.add_argument("--data", help="a built pramaan-eu-cosmetic-rules folder")
    a = ap.parse_args(argv)
    out = Path(a.out)
    write_notebook(out, build_cells())
    print(f"wrote {out} (sha256 {hashlib.sha256(out.read_bytes()).hexdigest()})")
    if a.html:
        if not a.data:
            raise SystemExit("--html needs --data")
        s = to_html(out, Path(a.data).resolve(), Path(a.html))
        print(f"wrote {a.html} ({Path(a.html).stat().st_size:,} bytes), the notebook ran in {s:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
