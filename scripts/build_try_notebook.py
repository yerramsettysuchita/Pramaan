"""Write kaggle/notebooks/pramaan_try.ipynb: type in a product, get the model's answer and the verifier-certified answer.

Usage: python scripts/build_try_notebook.py
Published as suchitayerramsetty/pramaan-try-v1. Its version 1 ran on a Kaggle GPU on 17 Dec 2026 and E5 answered all three
products (results/try_run_v1: the log and the answers; run_status() reads them). The code cells have not changed since; they
are also tested locally with the fake engine (tests/test_try_notebook.py).
On Kaggle: GPU T4 x2, internet on, and two public datasets: pramaan-code (version 4) for the code and
pramaan-eu-cosmetic-rules for the adapters (adapters/<arm>/, each file checked against RELEASE_MANIFEST.json). The model
runs through pramaan.run_eval.smoke, the vLLM path that passed in the Kaggle smoke run of 16 Dec 2026; transformers + peft
is not used because peft refuses the torchao version of the Kaggle image. It never reads test_v1 (that public dataset
holds it): the Hindi and Telugu questions come from val_multi_v1.
"""
from __future__ import annotations

import hashlib
import json
import pprint
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from build_notebook import NOTEBOOK_DIR  # noqa: E402
from build_results_notebook import (CARD_BG, CARD_BORDER, FONT, HEAD, MID, NAVY, RESULTS_NB, TEAL, code, hero, md,  # noqa: E402
                                    write_notebook)

OUT = NOTEBOOK_DIR / "pramaan_try.ipynb"
# The text of v1.1. The published Try notebook stays as it is in v1.2, so this is fixed here (the cards use
# pramaan.readme_facts.retrieval_wording, which also tells the v1.2 coverage).
RETRIEVAL_WORDING = (
    'Rule rows come from our deterministic name resolver, the same one that computed the gold answers, so retrieval recall on this benchmark is perfect by '
    'construction. It runs on any ingredient list, but its recall on real-world labels is not yet measured. Simple name matching, without that resolver, '
    'recovers 97.2% (val) and 96.6% (test) of the rule rows the gold answers need. The benchmark kept only lists the resolver could read at 70% or more. On'
    ' 300 products that this rule left out, the resolver recognised 42.6% [39.6, 45.5] of the ingredient names (post-hoc, coverage only), and correctness '
    'on such labels is still unmeasured.')
# one Hindi and one Telugu question of val_multi_v1, chosen for their length and product, not by any model's answer
EXAMPLES = ("val-T1-0059-hi", "val-T1-0034-te")


def examples() -> list[dict]:
    path = ROOT / "data" / "processed" / "val_multi_v1.jsonl"
    items = {i["id"]: i for i in map(json.loads, path.read_text(encoding="utf-8").splitlines())}
    return [{"ingredients": i["inci_text"], "product_type": i["product_type"], "product": i["product_context"],
             "concentrations": i["concentrations"] or {}, "question": i["prompt"], "lang": i["lang"]}
            for i in (items[k] for k in EXAMPLES)]

HERO = hero("Check a cosmetic's ingredient list against EU rules", "In Pramaan, a small model answers and a rule verifier checks every claim it makes.",
            ("Results notebook", RESULTS_NB))


def run_status() -> tuple[str, str]:
    """(status sentence, minutes to load the model), read from the saved log and answers of version 1."""
    folder = ROOT / "results" / "try_run_v1"
    log = json.loads((folder / "pramaan-try-v1.log").read_text(encoding="utf-8"))
    text = "".join(x["data"] for x in log)
    answers = json.loads((folder / "try_results.json").read_text(encoding="utf-8"))
    day, = set(re.findall(r"^(\d{4}-\d\d-\d\d) \d\d:\d\d:\d\d,", text, re.M))
    arm, = {a["arm"] for a in answers}
    if any(a["fake"] or not a["parsed"] for a in answers) or len(answers) != 3 or "3 answer(s) in " not in text or day != "2026-12-17":
        raise SystemExit("results/try_run_v1 does not support the status text")
    load = int(re.search(r"engine ready \((\d+)s to load\)", text)[1])
    return (f"Version 1 of this notebook ran on a Kaggle GPU on 17 Dec 2026. {arm} answered all three products, and the run took about "
            f"{log[-1]['time'] / 60:.0f} minutes."), f"{load / 60:.0f}"


STATUS, LOAD_MINUTES = run_status()
# HTML only. Kaggle does not render Markdown inside an HTML block, so ** would show as asterisks.
INTRO = f"""
<div style="font-family:{FONT};font-size:15px;line-height:1.6;color:{NAVY};max-width:760px;">
<p><b>What the three groups mean.</b> The notebook sorts every claim of the model into one of three groups.</p>
<ul>
<li><b>Confirmed</b> means that the rule table says the same.</li>
<li><b>Needs a check</b> means that the verifier itself leaves the point open, for example because the rule has an exception it cannot rule out. A person has to decide.</li>
<li><b>Rejected</b> means that the rule table does not support the claim.</li>
</ul>
<p><b>What it shows first.</b> The page starts with three products. One is a face cream with hydroquinone, and the others are a Hindi and a Telugu question from our validation set.</p>
<p><b>How to check your own product.</b> Choose <i>Copy and Edit</i>, change <code>PRODUCTS</code> in the next cell and run all cells. Keep GPU T4 x2 and the internet on. Most of the time goes into installing vLLM and loading the model. Loading alone took about {LOAD_MINUTES} minutes in our run.</p>
<p><b>Which model, and why.</b> The notebook uses adapter E5, which gave the most exact answers in our evaluation. It was trained in English and reads rule rows placed before the question.</p>
<p><b>What we know about finding the rule rows.</b> {RETRIEVAL_WORDING}</p>
<p><b>How to switch to E4.</b> Set <code>ARM = "E4"</code> in the next cell. E4 was trained on English, French, Hindi and Telugu and gets the question only.</p>
<p><b>Status.</b> {STATUS} The results at the end of this page come from the saved run of the version you are reading.</p>
</div>
"""

CONFIG = r'''
# ---- your products (edit this) --------------------------------------------------------------
ARM = "E5"                    # "E5" (default), "E4" (trained in four languages) or "E3"

PRODUCTS = [
    {"ingredients": "AQUA, GLYCERIN, HYDROQUINONE, PHENOXYETHANOL, LINALOOL, PARFUM",
     "product_type": "leave_on",                       # "leave_on" or "rinse_off"
     "product": "face cream",                          # in a few words
     "concentrations": {}},                            # optional, in percent: {"PHENOXYETHANOL": 0.9}
    # Hindi and Telugu, from val_multi_v1. "question" is optional: the exact text the model gets.
__EXAMPLES__
]

# ---- settings -------------------------------------------------------------------------------
import os, sys, json, hashlib, shutil, time, subprocess
from pathlib import Path

ARM = os.environ.get("PRAMAAN_TRY_ARM") or ARM
PRODUCTS = json.loads(os.environ["PRAMAAN_TRY_PRODUCTS"]) if os.environ.get("PRAMAAN_TRY_PRODUCTS") else PRODUCTS
ENGINE = os.environ.get("PRAMAAN_ENGINE", "vllm")      # "fake" = local check without a GPU
FAKE = ENGINE == "fake"
BASE_MODEL = "Qwen/Qwen3.5-4B"
BASE_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
VLLM_SPEC = "vllm==0.34.0"
if ARM not in ("E3", "E4", "E5"):
    raise SystemExit(f"STOP: ARM must be E3, E4 or E5, not {ARM!r}")
'''

DISCOVER = r'''
# ---- find the two public datasets and check the SHA-256 of every file this notebook uses -------------------------
INPUT_ROOT = Path(os.environ.get("PRAMAAN_INPUT_ROOT") or "/kaggle/input")
WORK = Path(os.environ.get("PRAMAAN_WORK_DIR") or "/kaggle/working").resolve()
WORK.mkdir(parents=True, exist_ok=True)


def stop(msg):
    raise SystemExit(f"STOP: {msg}")


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def one_folder(what, dataset, hits):
    if len(hits) != 1:
        stop(f"{what}: found {len(hits)} folders under {INPUT_ROOT}, expected 1. Attach the dataset suchitayerramsetty/{dataset} once.")
    return hits[0]


def check_files(folder, files, name):
    if not files:
        stop(f"{name}: the manifest lists no files")
    bad = [rel for rel, sha in files.items() if not (folder / rel).is_file() or sha256_file(folder / rel) != sha]
    if bad:
        stop(f"{name}: {len(bad)} file(s) are missing or differ from the manifest: {bad[:5]}")
    print(f"{name}: {len(files)} files match their SHA-256")


DATA = one_folder("the code", "pramaan-code", [m.parent for m in sorted(INPUT_ROOT.rglob("MANIFEST.json"))
                  if json.loads(m.read_text(encoding="utf-8")).get("dataset_name") == "pramaan-code"])
check_files(DATA, {f["dest"]: f["sha256"] for f in json.loads((DATA / "RELEASE_MANIFEST.json").read_text(encoding="utf-8"))["files"]
                   if f["dest"] != "dataset-metadata.json"}, "pramaan-code")
RULES = one_folder(f"the {ARM} adapter", "pramaan-eu-cosmetic-rules", [m.parent for m in sorted(INPUT_ROOT.rglob("RELEASE_MANIFEST.json"))
                   if (m.parent / "adapters" / ARM.lower() / "adapter_model.safetensors").is_file()])
PREFIX = f"adapters/{ARM.lower()}/"
check_files(RULES, {f["dest"]: f["sha256"] for f in json.loads((RULES / "RELEASE_MANIFEST.json").read_text(encoding="utf-8"))["files"]
                    if f["dest"].startswith(PREFIX)}, f"pramaan-eu-cosmetic-rules, {PREFIX}")
# the evaluation code expects models/<arm>_v1/adapter/
shutil.copytree(RULES / PREFIX, WORK / "adapters" / "models" / f"{ARM.lower()}_v1" / "adapter", dirs_exist_ok=True)
os.environ["PRAMAAN_ADAPTERS_ROOT"] = str(WORK / "adapters")          # pramaan.eval_infer reads it; workers inherit it
os.environ.pop("PRAMAAN_ADAPTERS_E5_ROOT", None)
sys.path.insert(0, str(DATA / "src"))
'''

ITEMS = r'''
# ---- turn the products into questions -------------------------------------------------------
from pramaan import eval_infer as ei, run_eval as rv, verifier as V
from pramaan.score import _as_list, _input_tokens, _resolve, parse_verdict
from pramaan.rules import normalize_name

if not (Path(ei.ADAPTERS[ARM.lower()]) / "adapter_model.safetensors").exists():
    stop(f"the {ARM} adapter is not where the evaluation code looks for it")


def question(p):
    """The wording the model was trained on. Returns (question, note or None)."""
    kind, what = p["product_type"].replace("_", "-"), p["product"]
    names, conc = V.parse_inci(p["ingredients"]), p.get("concentrations") or {}
    if len(names) == 1 and len(conc) == 1:
        (n, c), = conc.items()
        return (f"A {kind} product ({what}) contains {n} at {c}%. Is that within the EU limit under Regulation (EC) "
                "No 1223/2009?"), None
    q = f"I'm checking a {kind} product ({what}). Ingredients: {p['ingredients']}. "
    note = None
    if conc:
        q += " ".join(f"{n} is present at {c}%." for n, c in conc.items()) + " "
        note = ("This question mixes a full list with concentrations. The model was not trained or measured on that "
                "wording; the verifier does use the concentrations.")
    return q + ("Is everything allowed in the EU? Flag any prohibited or restricted ingredient, any required label "
                "declaration, and any name you cannot verify."), note


TRY = []
for k, p in enumerate(PRODUCTS):
    p = {**p, "ingredients": " ".join(str(p.get("ingredients") or "").split()).rstrip(". "), "product": str(p.get("product") or "cosmetic product")}
    if p.get("product_type") not in V.PRODUCT_TYPES:
        stop(f"product {k + 1}: product_type must be one of {V.PRODUCT_TYPES}, not {p.get('product_type')!r}")
    names = V.parse_inci(p["ingredients"])
    if not names:
        stop(f"product {k + 1}: the ingredient list is empty")
    conc = {str(n): float(c) for n, c in (p.get("concentrations") or {}).items()}
    unknown = [n for n in conc if not _resolve(n, _input_tokens(p["ingredients"])[0])]
    if unknown:
        stop(f"product {k + 1}: concentration given for {unknown}, which is not in the ingredient list")
    p["concentrations"] = conc
    q, note = (str(p["question"]), None) if p.get("question") else question(p)
    item = {"id": f"try-{k:03d}", "task": "TRY", "lang": p.get("lang") or "en", "prompt": q, "inci_text": p["ingredients"],
            "product_type": p["product_type"], "product_context": p["product"], "concentrations": conc or None}
    if FAKE:                                            # the stand-in model answers with this
        item["gold_full"] = V.analyse(item["inci_text"], item["product_type"], item["product_context"], item["concentrations"])
    TRY.append({"item": item, "note": note})
    print(f"product {k + 1}: {len(names)} ingredients\n  {q}\n")

ITEMS_PATH = WORK / "try_items.jsonl"
ITEMS_PATH.write_text("".join(json.dumps(t["item"], ensure_ascii=False) + "\n" for t in TRY), encoding="utf-8")
'''

INSTALL = r'''
# ---- vLLM and the base model at the pinned commit (the same steps as the evaluation notebooks) ---------------
WORKER_ENV, LOCAL_BASE = {}, "FAKE"
if not FAKE:
    from pramaan import kaggle_diag as kd
    DIAG = kd.diagnose(WORK / "diag")
    WORKER_ENV = DIAG["worker_env"]
    kd.require_link_ok(DIAG)
    t = time.time()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", VLLM_SPEC, "huggingface_hub"], check=False)
    from huggingface_hub import snapshot_download
    LOCAL_BASE = snapshot_download(BASE_MODEL, revision=BASE_REVISION,
                                   allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt"])
    print(f"installed and downloaded in {time.time() - t:.0f}s")
'''

GENERATE = r'''
# ---- the model answers (vLLM, float16, greedy, GPU 0) -------------------------------------------------------
t = time.time()
RUN = rv.smoke(data=DATA, items_path=ITEMS_PATH, items_sha=sha256_file(ITEMS_PATH), arms=[ARM], out_dir=WORK / "try",
               base_model=str(LOCAL_BASE), fake=FAKE, log_dir=WORK / "try" / "logs", n=len(TRY), timeout_min=30,
               worker_env=WORKER_ENV, gpus=[0])
W = RUN["workers"].get("vllm-gpu0") or {}
R = (W.get("arms") or {}).get(ARM) or {}
if "outputs" not in R:
    for lp in RUN["logs"].values():
        print(Path(lp).read_text(encoding="utf-8", errors="replace")[-6000:])
    raise SystemExit("STOP: the model did not answer; the end of the worker log is above")
ANSWERS = {o["id"]: o for o in R["outputs"]}
print(f"{len(ANSWERS)} answer(s) in {time.time() - t:.0f}s" + ("  (FAKE engine: no model was run)" if FAKE else ""))
'''

CERTIFY = r'''
# ---- check every claim against the rule table: certify_text of the Pramaan package in pramaan-code ---------------
import importlib.util
_spec = importlib.util.spec_from_file_location("pramaan.certify_text", DATA / "pramaan_package" / "src" / "pramaan" / "certify_text.py")
certify_text = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(certify_text)
certify_answer = certify_text.certify_answer
'''

SHOW = r'''
import html as _html, re
try:
    from IPython.display import display, HTML
    def show(h): display(HTML(h))
except ImportError:
    def show(h): print(re.sub(r"<[^>]+>", " ", h))

esc = lambda x: _html.escape("" if x is None else str(x))
CSS = """<style>
.pt{font-family:__FONT__;font-size:15px;line-height:24px;color:__NAVY__;background:#fff;max-width:960px;box-sizing:border-box;padding:4px}
.pt h2{font-size:22px;line-height:32px;font-weight:600;letter-spacing:-.015em;margin:24px 0 8px;color:__NAVY__}
.pt h3{font-size:17px;line-height:24px;font-weight:600;margin:0 0 8px;color:__NAVY__}.pt b{font-weight:600}
.pt .row{display:flex;flex-wrap:wrap;gap:16px;margin:0 0 16px}.pt .row>div{flex:1 1 264px}
.pt .card{background:__CARD_BG__;border:1px solid __CARD_BORDER__;border-radius:12px;padding:16px;margin:0 0 16px;box-sizing:border-box;overflow-wrap:anywhere}
.pt .row .card{margin:0}.pt .claim{border-top:1px solid __CARD_BORDER__;padding:8px 0}.pt .sm{font-size:13px;line-height:20px;color:#4C6579}
.pt .dot{display:inline-block;width:8px;height:8px;border-radius:4px;margin-right:8px;vertical-align:middle}
.pt pre{font:13px/20px Consolas,Menlo,monospace;white-space:pre-wrap;overflow-wrap:anywhere;margin:0}
.pt .warn{background:#FFF6E5;border:1px solid #E8C98A;border-radius:12px;padding:16px;margin:0 0 16px}
.pt .tw{overflow-x:auto;margin:0 0 16px}.pt table{border-collapse:separate;border-spacing:0;border:1px solid __CARD_BORDER__;border-radius:12px;overflow:hidden;font-size:13px;line-height:20px}
.pt th{background:__HEAD__;color:#fff;font-weight:600;padding:8px 12px;text-align:left}.pt td{background:#fff;padding:8px 12px;text-align:left;vertical-align:top}.pt tr:nth-child(even) td{background:__CARD_BG__}
.pt details{border:1px solid __CARD_BORDER__;border-radius:12px;padding:16px;margin:0 0 16px}.pt summary{cursor:pointer;font-weight:600}
</style>"""
NOTE = lambda t: f"<div class='warn'>{t}</div>"


def table(head, rows):
    if not rows:
        return "<div class='sm'>none</div>"
    th = "".join(f"<th>{esc(h)}</th>" for h in head)
    return f"<div class='tw'><table><tr>{th}</tr>" + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</table></div>"


def group(name, color, claims, empty):
    body = "".join(f"<div class='claim'><b>{a}</b><br>{b}<div class='sm'>{c}</div></div>" for a, b, c in claims) or f"<div class='sm'>{empty}</div>"
    return f"<div class='card'><h3 data-group='{name}'><span class='dot' style='background:{color}'></span>{name} <span class='sm'>{len(claims)} claim{'' if len(claims) == 1 else 's'}</span></h3>{body}</div>"


LANGUAGE = {"en": "English", "hi": "Hindi", "te": "Telugu", "fr": "French"}
RESULTS = []
for k, t in enumerate(TRY):
    item, o = t["item"], ANSWERS[t["item"]["id"]]
    text = o.get("text") or ""
    r = certify_answer(text, item)
    RESULTS.append({"item": {a: b for a, b in item.items() if a != "gold_full"}, "arm": ARM, "fake": FAKE, "model_text": text, **r})
    open_claims = {(c["inci"], f"{c['claimed']} ({c['rule_id']})") for c in r["needs_check"]}
    ok = [c for c in r["claims"] if c[3] is None]
    no = [c for c in r["claims"] if c[3] is not None and (_resolve(c[1], _input_tokens(item["inci_text"])[0]), c[2]) not in open_claims]
    said = lambda kind, detail: esc(kind) + (f", {esc(detail)}" if detail else "")
    H = [f"<h2>Product {k + 1}, {esc(item['product_context'])}. The verifier confirms {len(ok)}, leaves {len(r['needs_check'])} open and rejects {len(no)}</h2>"]
    if FAKE:
        H.append(NOTE("<b>FAKE ENGINE.</b> No model was run, and this text is a stand-in."))
    if t["note"]:
        H.append(NOTE(esc(t["note"])))
    H.append(f"<div class='card'><h3>The question, in {LANGUAGE.get(item['lang'], esc(item['lang']))}</h3>{esc(item['prompt'])}</div>")
    if o.get("finish_reason") == "length":
        H.append(NOTE("The answer hit the length limit and was cut off."))
    if not r["parsed"]:
        H.append(NOTE("The answer has no readable verdict block, so there is nothing to check. Use the verifier's answer below."))
    H.append("<div class='row'>"
             + group("Confirmed", "__TEAL__", [(esc(b), "✓ confirmed, " + said(a, c), "The rule table says the same.") for a, b, c, _ in ok], "No claim was confirmed.")
             + group("Needs a check", "__MID__", [(esc(c["inci"]), esc(f"{c['claimed']} ({c['rule_id']})"),
                                                  "⚠ The verifier says " + esc(c["verifier"]) + ". " + esc(c["reason"]) + (f"<br><b>Exception it could not rule out.</b> {esc(c['exception'])}" if c["exception"] else ""))
                                                 for c in r["needs_check"]], "No claim was left open.")
             + group("Rejected", "#8FA5B3", [(esc(b), said(a, c), "✗ " + esc(why)) for a, b, c, why in no], "No claim was rejected.") + "</div>")
    if any(c["exception"] and c["claimed"] == "not_allowed" for c in r["needs_check"]):
        H.append(NOTE("<b>Do not read this as allowed.</b> The ingredient is on the EU list of prohibited substances (Annex II). The verifier does "
                      "not use the product's description to rule out the exception. If your product is clearly outside it, the ban applies."))
    H.append("<h3 data-group='Added'>Added by the verifier, because the model did not say it</h3>" + table(["Type", "Ingredient", "Rule", "Why"], [[esc(x) for x in m] for m in r["added"]]))
    H.append("<h3 data-group='Certified'>Certified answer, confirmed claims only</h3><div class='card'><pre>" + (esc(json.dumps(r["certified"], ensure_ascii=False, indent=1)) if r["parsed"] else "none") + "</pre>"
             + ("<div class='sm'>Not in it, <b>still to be checked: " + ", ".join(dict.fromkeys(esc(c["inci"]) for c in r["needs_check"])) + "</b></div>" if r["needs_check"] else "") + "</div>")
    H.append(f"<details data-group='Full'><summary>The model's full answer ({ARM})</summary><pre>{esc(text) or '(empty)'}</pre></details>")
    H.append("<details><summary>The verifier's own full answer</summary>" + table(["Type", "Ingredient", "Rule", "Detail"],
             [["flag", esc(f["inci"]), esc(f"{f['verdict']} ({f['rule_id']})"), esc(f.get("reason") or f.get("limit") or "")] for f in r["verifier"]["flags"]]
             + [["label declaration", esc(w["inci"]), esc(w["rule_id"]), esc(w["reason"])] for w in r["verifier"]["label_warnings"]]
             + [["cannot verify", esc(n), "", "not in the rule table or the EU ingredient glossary"] for n in r["verifier"]["cannot_verify"]]) + "</details>")
    show(CSS + "<div class='pt'>" + "".join(H) + "</div>")
(WORK / "try_results.json").write_text(json.dumps(RESULTS, indent=2, ensure_ascii=False), encoding="utf-8")
show(CSS + "<div class='pt'><div class='card'><b>What the verifier cannot do.</b> It only knows names in the EU rule table and ingredient glossary, and matches them by fixed rules. A misspelt "
     "name shows up as \"cannot verify\", not as safe. No flags does not mean a product is legal or safe.</div></div>")
shutil.rmtree(WORK / "adapters", ignore_errors=True)          # the copied adapter is not part of the output
'''


def build_cells() -> list[dict]:
    show = SHOW
    for k, v in (("__HEAD__", HEAD), ("__CARD_BG__", CARD_BG), ("__CARD_BORDER__", CARD_BORDER), ("__FONT__", FONT), ("__NAVY__", NAVY),
                 ("__TEAL__", TEAL), ("__MID__", MID)):
        show = show.replace(k, v)
    rows = ",\n".join("    " + pprint.pformat(e, width=116, sort_dicts=False).replace("\n", "\n    ") for e in examples())
    config = code(CONFIG.replace("__EXAMPLES__", rows + ","))
    config["metadata"] = {}                                 # the one cell a reader edits stays open
    return [md(HERO), md(INTRO), md("## 1 The ingredient list is all you need to type"), config, code(DISCOVER), code(ITEMS),
            md("## 2 The model answers on a Kaggle GPU"), code(INSTALL), code(GENERATE),
            md("## 3 The verifier confirms, questions or rejects each claim"), code(CERTIFY), code(show)]


def main() -> int:
    write_notebook(OUT, build_cells())
    print(f"wrote {OUT} (sha256 {hashlib.sha256(OUT.read_bytes()).hexdigest()})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
