"""Write kaggle/notebooks/pramaan_eval.ipynb (Kaggle evaluation notebook) and the two frozen test-part notebooks
pramaan_eval_testA.ipynb / pramaan_eval_testB.ipynb (the same cells with MODE = "test" and TEST_PART = "A" / "B" fixed
in the configuration cell) with the standard library only.

Usage: python scripts/build_notebook.py   (scripts/build_kaggle_upload.py runs it)
The notebook runs on Kaggle (GPU T4 x2, internet on) with the pramaan-code and pramaan-adapters datasets attached
(scripts/build_kaggle_upload.py). Its first code cell finds them by the dataset_name in their MANIFEST.json anywhere
under /kaggle/input and checks every file's SHA-256 (DISCOVER below). MODE is "val" (default) or "val_multi"; test_v1
runs only in the two test-part notebooks (scripts/merge_test_results.py merges their results).
test_v1 lives only in the separate pramaan-test dataset: MODE = "test" requires it (and checks its frozen SHA-256), every
other mode and the smoke notebook stop if it is attached. pramaan-code and pramaan-adapters never contain test_v1.
Run kaggle/notebooks/pramaan_smoke.ipynb (scripts/build_smoke_notebook.py) on Kaggle first; it must pass before a full run.
Local check without a GPU: scripts/run_notebook_local.py executes the code cells with PRAMAAN_ENGINE=fake.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KAGGLE_DIR = ROOT / "kaggle"                  # kaggle/datasets/*.zip, kaggle/notebooks/*.ipynb, kaggle/UPLOAD_STEPS.md
NOTEBOOK_DIR = KAGGLE_DIR / "notebooks"
# E5 is in ARMS_TO_RUN / ARMS_TEST only when models/e5_v1/manifest.json records a downloaded artifact (its SHA-256)
_E5_MAN = ROOT / "models" / "e5_v1" / "manifest.json"
INCLUDE_E5 = _E5_MAN.exists() and bool(json.loads(_E5_MAN.read_text(encoding="utf-8")).get("artifact_sha256"))
OUT = NOTEBOOK_DIR / "pramaan_eval.ipynb"
TEST_PART_OUT = {part: NOTEBOOK_DIR / f"pramaan_eval_test{part}.ipynb" for part in ("A", "B")}

NAVY, MID, TEAL = "#111B31", "#193D56", "#116A70"
CARD_BG, CARD_BORDER, NUM = "#F6FAFC", "#CEDFE7", "#177D79"
HEAD = "#19485C"

SECTIONS = [
    ("s01", "01. Setup", "Environment and SHA checks"),
    ("s02", "02. Base model", "Identity check"),
    ("s03", "03. Pipeline", "From item to score"),
    ("s04", "04. Prompts", "One renderer for every arm"),
    ("s05", "05. Mode", "Item sets"),
    ("s06", "06. Inference", "Greedy decoding per arm"),
    ("s07", "07. Scores", "score.py results"),
    ("s08", "08. Uncertainty", "Bootstrap 95% CIs"),
    ("s09", "09. Errors", "Wrong answers, side by side"),
    ("s10", "10. Results", "Summary table"),
]


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def heading(anchor: str, title: str, subtitle: str, lead: str = "") -> dict:
    return md(f'<a id="{anchor}"></a>\n\n## {title} · {subtitle}\n\n{lead}')


HERO = f"""
<div style="background:linear-gradient(135deg,{NAVY} 0%,{MID} 55%,{TEAL} 100%);border-radius:16px;padding:34px 36px 30px;color:#FFFFFF;font-family:Inter,Segoe UI,Helvetica,Arial,sans-serif;">
  <div style="font-size:12px;letter-spacing:0.22em;text-transform:uppercase;opacity:0.78;font-weight:600;">Pramaan · Research notebook · Evaluation v1</div>
  <div style="font-size:30px;font-weight:700;margin-top:10px;line-height:1.2;">Proof-backed cosmetic ingredient answers</div>
  <div style="font-size:16px;opacity:0.9;margin-top:10px;max-width:760px;line-height:1.5;">Does a 4B model fine-tuned on certified data (E3) answer EU Annex II–VI questions better than the same base model zero-shot (E0) or with the right rule rows in hand (E1)? Every answer is scored against gold computed from the rule table.</div>
  <div style="margin-top:18px;font-size:13px;opacity:0.85;">Qwen3.5-4B · vLLM greedy · val_v1 (200) / val_multi_v1 (en, hi, te, fr) / test_v1 (once) · score.py · bootstrap 95% CIs</div>
</div>
"""

TOC = "\n".join(f'<li style="margin:3px 0;"><a href="#{a}" style="color:{HEAD};text-decoration:none;">'
                f'<b>{t}</b> · {s}</a></li>' for a, t, s in SECTIONS)
TOC_MD = f"""
<div style="background:{CARD_BG};border:1px solid {CARD_BORDER};border-radius:12px;padding:16px 22px;margin-top:6px;font-family:Inter,Segoe UI,Helvetica,Arial,sans-serif;">
<div style="font-size:11px;letter-spacing:0.18em;text-transform:uppercase;color:{HEAD};font-weight:700;margin-bottom:6px;">Contents</div>
<ol style="list-style:none;padding-left:0;margin:0;columns:2;font-size:14px;">
{TOC}
</ol></div>
"""

SVG = f"""
<svg viewBox="0 0 980 230" width="100%" style="max-width:980px;font-family:Inter,Segoe UI,Helvetica,Arial,sans-serif;" role="img" aria-label="Evaluation pipeline">
  <defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{HEAD}"/></marker></defs>
  <g font-size="13">
    <rect x="10" y="80" width="130" height="64" rx="12" fill="{CARD_BG}" stroke="{CARD_BORDER}"/>
    <text x="75" y="106" text-anchor="middle" font-weight="700" fill="{NAVY}">Items</text>
    <text x="75" y="126" text-anchor="middle" fill="#4A6572" font-size="11">val_v1 / val_multi_v1</text>
    <rect x="180" y="80" width="150" height="64" rx="12" fill="{CARD_BG}" stroke="{CARD_BORDER}"/>
    <text x="255" y="106" text-anchor="middle" font-weight="700" fill="{NAVY}">Prompt builder</text>
    <text x="255" y="126" text-anchor="middle" fill="#4A6572" font-size="11">artifact template, think off</text>
    <rect x="372" y="14" width="170" height="52" rx="12" fill="#FFFFFF" stroke="{TEAL}"/>
    <text x="457" y="36" text-anchor="middle" font-weight="700" fill="{TEAL}">E0 · base</text>
    <text x="457" y="54" text-anchor="middle" fill="#4A6572" font-size="11">0-shot / 3-shot + schema</text>
    <rect x="372" y="86" width="170" height="52" rx="12" fill="#FFFFFF" stroke="{TEAL}"/>
    <text x="457" y="108" text-anchor="middle" font-weight="700" fill="{TEAL}">E1 · base + rows</text>
    <text x="457" y="126" text-anchor="middle" fill="#4A6572" font-size="11">oracle rule retrieval</text>
    <rect x="372" y="158" width="170" height="52" rx="12" fill="#FFFFFF" stroke="{TEAL}"/>
    <text x="457" y="180" text-anchor="middle" font-weight="700" fill="{TEAL}">E3 · base + LoRA</text>
    <text x="457" y="198" text-anchor="middle" fill="#4A6572" font-size="11">certified training data</text>
    <rect x="584" y="80" width="140" height="64" rx="12" fill="{CARD_BG}" stroke="{CARD_BORDER}"/>
    <text x="654" y="106" text-anchor="middle" font-weight="700" fill="{NAVY}">vLLM workers</text>
    <text x="654" y="126" text-anchor="middle" fill="#4A6572" font-size="11">fp16 · 2×T4 · 2048 tok</text>
    <rect x="766" y="80" width="200" height="64" rx="12" fill="{HEAD}"/>
    <text x="866" y="106" text-anchor="middle" font-weight="700" fill="#FFFFFF">score.py + report</text>
    <text x="866" y="126" text-anchor="middle" fill="#D7ECEF" font-size="11">predictions SHA-256 · CIs</text>
  </g>
  <g stroke="{HEAD}" stroke-width="1.6" fill="none" marker-end="url(#ah)">
    <path d="M140,112 L176,112"/>
    <path d="M330,104 C350,70 352,40 368,40"/><path d="M330,112 L368,112"/><path d="M330,120 C350,154 352,184 368,184"/>
    <path d="M542,40 C566,40 562,100 580,104"/><path d="M542,112 L580,112"/><path d="M542,184 C566,184 562,124 580,120"/>
    <path d="M724,112 L762,112"/>
  </g>
</svg>
"""

# The first code cell of both Kaggle notebooks ends with this block (standard library only): it finds the two datasets
# by the dataset_name in their MANIFEST.json anywhere under /kaggle/input (never by slug or path), unpacks a dataset
# that Kaggle kept as a .zip, checks every file's SHA-256, and stops with what is actually under /kaggle/input.
DISCOVER = r"""
# ---- find the attached datasets by MANIFEST.json dataset_name and check every file's SHA-256 ------------------------
INPUT_ROOT = Path(os.environ.get("PRAMAAN_INPUT_ROOT") or "/kaggle/input")
WORK = Path(os.environ.get("PRAMAAN_WORK_DIR") or "/kaggle/working").resolve()
WORK.mkdir(parents=True, exist_ok=True)
TEST_DATASET = "pramaan-test"          # test_v1 lives only here; read only by the test-part notebooks (MODE = "test")
NEEDED = ("pramaan-code", "pramaan-adapters") + ((TEST_DATASET,) if globals().get("MODE") == "test" else ())
E5_DATASET = "pramaan-adapters-e5"     # optional: the E5 adapter, used when attached (verified like the others)
KNOWN = ("pramaan-code", "pramaan-adapters", TEST_DATASET, E5_DATASET)

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def input_listing(root, limit=300):
    lines = []
    if not root.exists():
        return f"{root} does not exist"
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        depth = len(Path(dirpath).relative_to(root).parts)
        lines.append("  " * depth + f"{Path(dirpath).name}/")
        for fn in sorted(filenames)[:20]:
            lines.append("  " * (depth + 1) + f"{fn} ({os.path.getsize(os.path.join(dirpath, fn)):,} bytes)")
        if len(filenames) > 20:
            lines.append("  " * (depth + 1) + f"... {len(filenames) - 20} more files")
        if len(lines) > limit:
            lines.append("... (listing cut)")
            break
    return "\n".join(lines)

def stop(msg):
    print(f"STOP: {msg}\n\nWhat is under {INPUT_ROOT}:\n{input_listing(INPUT_ROOT)}")
    raise SystemExit(f"STOP: {msg}")

def find_datasets(root):
    found = {}
    for m in (sorted(root.rglob("MANIFEST.json")) if root.exists() else []):
        try:
            name = json.loads(m.read_text(encoding="utf-8")).get("dataset_name")
        except Exception:
            continue
        if name in KNOWN:
            found.setdefault(name, []).append(m.parent)
    for name in NEEDED + (E5_DATASET,):       # Kaggle kept the upload as a zip: unpack it into the working dir
        zips = sorted(root.rglob(f"{name}.zip")) if root.exists() and name not in found else []
        if len(zips) == 1:
            dest = WORK / "_unzipped" / name
            if not (dest / "MANIFEST.json").exists():
                import zipfile
                with zipfile.ZipFile(zips[0]) as z:
                    z.extractall(dest)
            if json.loads((dest / "MANIFEST.json").read_text(encoding="utf-8")).get("dataset_name") == name:
                found[name] = [dest]
                print(f"{name}: unpacked {zips[0]} into {dest}")
    return found

t_check = time.time()
FOUND = find_datasets(INPUT_ROOT)
if TEST_DATASET not in NEEDED and (TEST_DATASET in FOUND or (INPUT_ROOT.exists() and any(INPUT_ROOT.rglob(f"{TEST_DATASET}.zip")))):
    stop(f"{TEST_DATASET} is attached, but test_v1 is read only by pramaan_eval_testA.ipynb / pramaan_eval_testB.ipynb "
         f"(MODE = \"test\"). "
         f"Remove {TEST_DATASET} from the inputs.")
missing = [n for n in NEEDED if n not in FOUND]
if missing:
    stop(f"dataset(s) not attached: {', '.join(missing)} (no MANIFEST.json with that dataset_name under {INPUT_ROOT}). "
         f"Add Input: {', '.join(NEEDED)}.")
twice = {n: [str(p) for p in FOUND[n]] for n in FOUND if len(FOUND[n]) > 1}
if twice:
    stop(f"a dataset is attached more than once: {twice}. Remove the extra copy.")
DATASETS = {n: FOUND[n][0] for n in NEEDED + ((E5_DATASET,) if E5_DATASET in FOUND else ())}
MANIFESTS = {n: json.loads((d / "MANIFEST.json").read_text(encoding="utf-8")) for n, d in DATASETS.items()}
for n, d in DATASETS.items():
    if n != TEST_DATASET and (any("test_v1" in rel for rel in MANIFESTS[n]["files"]) or any(d.rglob("test_v1*"))):
        stop(f"{n} contains test_v1; these notebooks must not see it")
    if n == TEST_DATASET and sorted(MANIFESTS[n]["files"]) != ["test_v1.jsonl", "test_v1.sha256"]:
        stop(f"{n} must hold exactly test_v1.jsonl and test_v1.sha256; MANIFEST.json lists {sorted(MANIFESTS[n]['files'])}")
    absent = [rel for rel in MANIFESTS[n]["files"] if not (d / rel).is_file()]
    if absent:
        stop(f"{n}: {len(absent)} file(s) listed in MANIFEST.json are missing, e.g. {absent[:5]}")
    bad = [rel for rel, f in MANIFESTS[n]["files"].items() if sha256_file(d / rel) != f["sha256"]]
    if bad:
        stop(f"{n}: SHA-256 differs from MANIFEST.json for {len(bad)} file(s): {bad}")
    print(f"{n}: {len(MANIFESTS[n]['files'])} files match MANIFEST.json (built {MANIFESTS[n]['built_utc']}) at {d}")
DATA = DATASETS["pramaan-code"]
os.environ["PRAMAAN_ADAPTERS_ROOT"] = str(DATASETS["pramaan-adapters"])   # pramaan.eval_infer reads it; workers inherit it
if E5_DATASET in DATASETS:
    os.environ["PRAMAAN_ADAPTERS_E5_ROOT"] = str(DATASETS[E5_DATASET])
sys.path.insert(0, str(DATA / "src"))
print(f"datasets verified in {time.time() - t_check:.0f}s; code {DATA}; adapters {DATASETS['pramaan-adapters']}; work {WORK}")
"""


CALLOUT = (f'<div style="background:#EEF6F8;border-left:4px solid {NUM};border-radius:8px;padding:12px 16px;'
           f'font-family:Inter,Segoe UI,Helvetica,Arial,sans-serif;font-size:14px;color:#1F3A44;line-height:1.5;">{{}}</div>')

CELLS = [
    md(HERO),
    md(TOC_MD),

    heading("s01", *SECTIONS[0][1:], "Configuration, then the two attached datasets (`pramaan-code`, `pramaan-adapters`) "
            "found by the `dataset_name` in their `MANIFEST.json` and every file checked against its SHA-256, before "
            "anything else runs. Then installs and the `pramaan` package from `pramaan-code`."),
    code(r'''
# ---- configuration -------------------------------------------------------------------------
import os, sys, json, glob, hashlib, time, subprocess
from pathlib import Path

MODE = "val"            # "val" (default) | "val_multi" (val_v1 in en/hi/te/fr: cross-lingual consistency)
                        # | "test": test_v1, scored ONCE, only after the val review and explicit approval; needs the
                        #   pramaan-test dataset attached. Arms, prompts and settings are frozen before it runs.
TEST_PART = None        # MODE = "test" runs in two frozen parts: pramaan_eval_testA.ipynb fixes "A", _testB.ipynb "B"
ARMS_TO_RUN = ["E0", "E0-3shot", "E1", "E3", "S0", "E2", "E4"]   # arms whose adapter is not attached are skipped
ARMS_VAL_MULTI = ["E0-3shot", "E3", "E4"]                         # the arms MODE = "val_multi" runs
ARMS_TEST = ["E0", "E0-3shot", "E1", "E3", "S0", "E2", "E4"]      # the full frozen test plan (all must be attached)
TEST_PARTS = {"A": [["E0-3shot", "E3"], ["E0", "E1"]],            # test part -> its arms, one list per GPU worker
              "B": [["S0"], ["E2", "E4"]]}                       # (each GPU gets one long-prompt arm)
TEST_V1_SHA256 = "ae339e52032f6725becc7cac1a928dcda56d01d62f5a3951d989e122d45811d6"   # frozen test_v1.jsonl
ENGINE = os.environ.get("PRAMAAN_ENGINE", "vllm")   # "vllm" (fp16, fp32 transformers fallback) | "hf" (fp32 transformers only) | "fake" (smoke test)
                                                    # | "hf16" (Plan B, off by default: transformers fp16 per GPU + fla-core kernels)
PLAN_B_BUILD_CAUSAL_CONV1D = False   # ENGINE "hf16" only: causal-conv1d 1.7.0 has no torch-2.14 wheel, so it compiles from source
BASE_MODEL = "Qwen/Qwen3.5-4B"
BASE_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"   # pinned commit (see section 02)
VLLM_SPEC = "vllm==0.34.0"   # the version on the Kaggle T4 x2 image used so far
MAX_MODEL_LEN = 8192         # longest prompt of every attached item set + 2048 must fit (asserted in section 04)
JOB_TIMEOUT_MIN = 600        # a worker running longer than this is killed
N_BOOT = 1000

FAKE = ENGINE == "fake"
if MODE not in ("val", "val_multi", "test"):
    raise SystemExit("MODE must be 'val', 'val_multi' or 'test'")
print(f"engine {ENGINE}{'  (FAKE predictions: smoke test only, not results)' if FAKE else ''}; mode {MODE}")
''' + DISCOVER),
    code(r'''
# ---- installs (Kaggle, internet on) ------------------------------------------------------------
if not FAKE:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", VLLM_SPEC, "huggingface_hub", "peft"], check=False)
    import importlib.metadata as md
    for pkg in ("vllm", "transformers", "torch", "peft", "huggingface_hub"):
        try:
            print(f"{pkg:<16} {md.version(pkg)}")
        except md.PackageNotFoundError:
            print(f"{pkg:<16} not installed")
'''),
    code(r'''
# ---- display helpers (inline styles only) -----------------------------------------------------------
import html as _html
try:
    from IPython.display import HTML, display
    def show(h): display(HTML(h))
except ImportError:                       # plain Python (local smoke test)
    import re as _re
    def show(h): print(_re.sub(r"<[^>]+>", " ", h).replace("&nbsp;", " "))

FONT = "font-family:Inter,Segoe UI,Helvetica,Arial,sans-serif;"
def esc(x): return _html.escape(str(x))
def fmt(v, pct=True, nd=1):
    if v is None: return "–"
    if isinstance(v, bool): return "yes" if v else "no"
    if isinstance(v, float): return f"{100*v:.{nd}f}%" if pct else f"{v:.3f}"
    return esc(v)

def cards(items):
    """items: [(label, value, sub)] -> a row of light metric cards."""
    cells = "".join(
        f'<div style="flex:1 1 170px;background:#F6FAFC;border:1px solid #CEDFE7;border-radius:12px;padding:14px 16px;">'
        f'<div style="font-size:11px;letter-spacing:0.14em;text-transform:uppercase;color:#4A6572;font-weight:600;">{esc(l)}</div>'
        f'<div style="font-size:26px;font-weight:700;color:#177D79;margin-top:4px;">{v}</div>'
        f'<div style="font-size:12px;color:#5D7480;margin-top:2px;">{esc(s)}</div></div>' for l, v, s in items)
    show(f'<div style="display:flex;flex-wrap:wrap;gap:12px;margin:8px 0 14px;{FONT}">{cells}</div>')

def table(header, rows, caption=None):
    th = "".join(f'<th style="background:#19485C;color:#FFFFFF;padding:8px 12px;text-align:left;font-weight:600;font-size:13px;">{esc(h)}</th>' for h in header)
    body = ""
    for i, r in enumerate(rows):
        bg = "#F6FAFC" if i % 2 else "#FFFFFF"
        body += "<tr>" + "".join(f'<td style="background:{bg};padding:7px 12px;border-bottom:1px solid #E3EDF2;font-size:13px;color:#1F3A44;vertical-align:top;">{c}</td>' for c in r) + "</tr>"
    cap = f'<caption style="caption-side:top;text-align:left;font-size:12px;color:#4A6572;padding:4px 0 8px;letter-spacing:0.06em;text-transform:uppercase;">{esc(caption)}</caption>' if caption else ""
    show(f'<table style="border-collapse:separate;border-spacing:0;border:1px solid #CEDFE7;border-radius:12px;overflow:hidden;margin:6px 0 16px;{FONT}">{cap}<thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>')

def callout(text, kind="info"):
    bg, edge = {"info": ("#EEF6F8", "#177D79"), "warn": ("#FFF7E8", "#C98A1B"), "bad": ("#FCEDEC", "#B4483C")}[kind]
    show(f'<div style="background:{bg};border-left:4px solid {edge};border-radius:8px;padding:12px 16px;margin:8px 0 14px;{FONT}font-size:14px;color:#1F3A44;line-height:1.5;">{text}</div>')

def pre(text, maxlen=1800):
    t = text if len(text) <= maxlen else text[:maxlen] + "\n…"
    return f'<pre style="white-space:pre-wrap;background:#F6FAFC;border:1px solid #CEDFE7;border-radius:8px;padding:10px 12px;font-size:12px;margin:4px 0;">{esc(t)}</pre>'
'''),
    code(r'''
# ---- the verified datasets (checked in the first cell) ------------------------------------------------------
prov, aprov = MANIFESTS["pramaan-code"]["provenance"], MANIFESTS["pramaan-adapters"]["provenance"]["adapters"]
cards([("Files verified", sum(len(m["files"]) for m in MANIFESTS.values()), "SHA-256 vs both MANIFEST.json files"),
       ("val_v1", prov["val_v1_sha256"][:8], "200-item validation set"),
       ("val_multi_v1", prov["val_multi_v1_sha256"][:8], "en / hi / te / fr"),
       ("Adapters", len(aprov), ", ".join(sorted(aprov)))])
from pramaan import eval_infer as ei, eval_report as er, score as sc
assert Path(ei.ADAPTERS["e3"]).resolve().is_relative_to(DATASETS["pramaan-adapters"].resolve()) or FAKE, \
    "pramaan.eval_infer did not pick up the adapters dataset (PRAMAAN_ADAPTERS_ROOT)"
callout(", ".join(f"<code>{n}</code>" for n in DATASETS) + ": every file matches its <code>MANIFEST.json</code>. "
        + ("test_v1 comes only from <code>pramaan-test</code>." if MODE == "test" else
           "test_v1 is not attached and not in these datasets."))
# ---- arms: MODE = "val_multi" / "test" run their own sets; an arm the attached package cannot run is skipped -------
if MODE == "val_multi":
    ARMS_TO_RUN = list(ARMS_VAL_MULTI)
WORKER_GROUPS = None                  # None: the arms are split over the GPUs by prompt length (run_eval.split_arms)
if MODE == "test":                    # two frozen parts; every ARMS_TEST adapter must be attached in both
    _parts = [a for groups in TEST_PARTS.values() for g in groups for a in g]
    assert sorted(_parts) == sorted(ARMS_TEST) and len(set(_parts)) == len(_parts), "TEST_PARTS must split ARMS_TEST"
    if TEST_PART not in TEST_PARTS:
        raise SystemExit('MODE = "test" runs only in pramaan_eval_testA.ipynb / pramaan_eval_testB.ipynb '
                         f'(TEST_PART "A" / "B"), not with TEST_PART = {TEST_PART!r}')
    ARMS_TO_RUN = list(ARMS_TEST)
elif TEST_PART is not None:
    raise SystemExit(f'TEST_PART = {TEST_PART!r} is only for MODE = "test"')
SKIPPED_ARMS = {}
for a in ARMS_TO_RUN:
    if a not in ei.ARMS:
        SKIPPED_ARMS[a] = "not defined by the packaged pramaan.eval_infer"
    elif ei.ARMS[a]["adapter"] and not (ei.ADAPTERS[ei.ARMS[a]["adapter"]] / "adapter_model.safetensors").exists():
        ad = Path(ei.ADAPTERS[ei.ARMS[a]["adapter"]])
        SKIPPED_ARMS[a] = f"adapter not in the attached dataset (no {ad.parent.name}/{ad.name}/adapter_model.safetensors)"
ARMS_TO_RUN = [a for a in ARMS_TO_RUN if a not in SKIPPED_ARMS]
if MODE == "test" and SKIPPED_ARMS:            # the test arms are frozen: a missing arm stops the run, it is not skipped
    raise SystemExit(f"MODE = \"test\" runs exactly ARMS_TEST; these cannot run: {SKIPPED_ARMS}")
if MODE == "test":
    WORKER_GROUPS = [list(g) for g in TEST_PARTS[TEST_PART]]
    ARMS_TO_RUN = [a for g in WORKER_GROUPS for a in g]
    print(f"test part {TEST_PART}: GPU workers {WORKER_GROUPS}")
if SKIPPED_ARMS:
    callout("Skipped arms: " + "; ".join(f"<b>{esc(a)}</b>: {esc(r)}" for a, r in SKIPPED_ARMS.items()), "warn")
assert ARMS_TO_RUN, "no arm can run with the attached dataset"
print("arms:", ", ".join(ARMS_TO_RUN))
'''),

    heading("s02", *SECTIONS[1][1:], "The adapter was trained on `togethercomputer/Qwen3.5-4B`. If that repo's weights "
            "are byte-identical to `Qwen/Qwen3.5-4B` we evaluate on Qwen's; if they differ we evaluate **every** arm on "
            "the togethercomputer weights. The check uses the LFS SHA-256 of each safetensors shard from the repo file "
            "listings (no weights needed), then re-hashes the downloaded shards we actually load."),
    code(r'''
IDENTITY = json.loads((DATA / "data/processed/base_model_identity_v1.json").read_text(encoding="utf-8"))
ref = IDENTITY["repos"]["Qwen/Qwen3.5-4B"]
rows = [[esc(r), "yes" if v["reachable"] else f"no (HTTP {v.get('http_status')})", esc(v.get("commit", "–"))[:12],
         "<br>".join(f"{esc(p)}<br><code>{s['sha256']}</code>" for p, s in v.get("shards", {}).items()) or "–"]
        for r, v in IDENTITY["repos"].items()]
table(["Repo", "Readable (packaging time)", "Commit", "Shard SHA-256"], rows, "Recorded when the dataset was packaged")
a = IDENTITY["artifact_vs_reference"]
table(["Artifact file", "Byte-identical to reference", "What matches"],
      [["config.json", fmt(a["config.json"]["byte_identical"]), "architecture fields: " + fmt(a["config.json"]["architecture_fields_identical"])],
       ["tokenizer.json", fmt(a["tokenizer.json"]["byte_identical"]),
        f"vocab {fmt(a['tokenizer.json']['semantics']['vocab_identical'])}, merges {fmt(a['tokenizer.json']['semantics']['merges_identical'])}; "
        f"extra tokens in artifact: {esc(', '.join(a['tokenizer.json']['semantics']['added_tokens_only_in_artifact']))}"],
       ["chat_template.jinja", fmt(a["chat_template.jinja"]["byte_identical"]), "one raise_exception removed; rendering identical for our prompts"]],
      "Files shipped inside the E3 artifact vs Qwen/Qwen3.5-4B")

def hf_tree(repo, token=None):
    import urllib.request
    hdr = {"User-Agent": "pramaan-eval/1.0", **({"Authorization": f"Bearer {token}"} if token else {})}
    req = lambda u: json.loads(urllib.request.urlopen(urllib.request.Request(u, headers=hdr), timeout=60).read())
    info = req(f"https://huggingface.co/api/models/{repo}")
    tree = req(f"https://huggingface.co/api/models/{repo}/tree/{info['sha']}?recursive=true")
    return info["sha"], {f["path"]: f["lfs"]["oid"] for f in tree if f["type"] == "file" and f["path"].endswith(".safetensors")}

HF_TOKEN = None
if not FAKE:
    try:
        from kaggle_secrets import UserSecretsClient
        HF_TOKEN = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        HF_TOKEN = os.environ.get("HF_TOKEN")
    try:
        tg_commit, tg_shards = hf_tree("togethercomputer/Qwen3.5-4B", HF_TOKEN)
        _, q_shards = hf_tree("Qwen/Qwen3.5-4B")
        same = tg_shards == q_shards
        callout(f"togethercomputer/Qwen3.5-4B is readable now. Shards byte-identical to Qwen/Qwen3.5-4B: <b>{same}</b>.",
                "info" if same else "warn")
        if not same:
            BASE_MODEL, BASE_REVISION = "togethercomputer/Qwen3.5-4B", tg_commit
            callout("Weights differ: every arm is evaluated on <b>togethercomputer/Qwen3.5-4B</b>.", "warn")
    except Exception as e:
        callout("togethercomputer/Qwen3.5-4B is not readable (" + esc(type(e).__name__) + "). Byte identity is "
                "<b>unverified</b>; every arm uses <b>Qwen/Qwen3.5-4B</b> at the pinned commit. Add an <code>HF_TOKEN</code> "
                "secret with access to that repo to run the comparison.", "warn")
print("BASE_MODEL", BASE_MODEL, "@", BASE_REVISION)
'''),
    code(r'''
# ---- download the base model once and re-hash the shards we load -----------------------------------------
if not FAKE:
    from huggingface_hub import snapshot_download
    LOCAL_BASE = snapshot_download(BASE_MODEL, revision=BASE_REVISION, token=HF_TOKEN,
                                   allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt"])
    expected = ref["shards"] if BASE_MODEL == "Qwen/Qwen3.5-4B" else hf_tree(BASE_MODEL, HF_TOKEN)[1]
    got = {p: sha256_file(Path(LOCAL_BASE) / p) for p in expected}
    ok = all(got[p] == (s["sha256"] if isinstance(s, dict) else s) for p, s in expected.items())
    table(["Shard", "SHA-256 (downloaded)", "Matches listing"], [[esc(p), f"<code>{h}</code>", fmt(ok)] for p, h in got.items()])
    assert ok, "downloaded shards do not match the recorded SHA-256"
else:
    LOCAL_BASE = None
'''),

    heading("s03", *SECTIONS[2][1:], ""),
    md(SVG + "\n\n" + CALLOUT.format(
        "<b>E1 is oracle retrieval.</b> Its rule rows come from our own name index, the same resolver that produced the "
        "gold answers, so retrieval recall and name normalisation are perfect by construction. E1 measures what the base "
        "model does with the right rows in hand; it is an upper bound for retrieval, not a deployable retriever.")),

    heading("s04", *SECTIONS[3][1:], "Every arm goes through `eval_infer.build_prompt`. The string below is exactly what "
            "the model receives. E3 gets the bare training rendering; E0 and E1 add a system message stating the answer "
            "schema (the base model has never seen it), E0-3shot adds three fixed s0_train examples as earlier turns, and E1 "
            "adds the retrieved rows before the question. Each arm is tokenized by its own tokenizer and vLLM receives "
            "token IDs: adapter arms use the adapters' training `tokenizer.json`, base arms the base model's tokenizer. "
            "The last check asserts that the workers' encoder gives exactly those IDs for every prompt of this mode, and "
            "records for information where vLLM's own text tokenization would have differed (Hindi / Telugu)."),
    code(r'''
demo_items = [json.loads(l) for l in (DATA / "data/processed/val_v1.jsonl").read_text(encoding="utf-8").splitlines()]
demo = next(i for i in demo_items if i["task"] == "T2")
for arm in ARMS_TO_RUN:
    p = ei.build_prompt(demo, arm)
    show(f'<div style="{FONT}font-size:13px;font-weight:700;color:#19485C;margin-top:10px;">{arm} · {esc(ei.ARMS[arm]["note"])} · {len(p)} characters</div>' + pre(p))

# the hand-written renderer must equal the artifact chat template (jinja) with thinking off
if not FAKE:
    from transformers import AutoTokenizer
    tok_art = AutoTokenizer.from_pretrained(str(ei.ADAPTERS["e3"]))
    for arm in ARMS_TO_RUN:
        msgs = ei.chat_messages(demo, arm)
        ref_str = tok_art.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        assert ref_str == ei.build_prompt(demo, arm), f"{arm}: renderer differs from the artifact chat template"
    trained = tok_art.apply_chat_template([{"role": "user", "content": demo["prompt"]},
                                           {"role": "assistant", "content": "X"}], tokenize=False)
    assert trained == ei.build_prompt(demo, "E3") + "X<|im_end|>\n", "training rendering differs from the generation prefix"
    callout("Renderer = artifact chat template (thinking off) for every arm, and the E3 generation prompt is exactly the "
            "prefix of a rendered training example.")
'''),
    code(r'''
# ---- tokenizer check, per arm: the workers' encoder must give each arm's intended token IDs on every text of MODE ----
# Intended (eval_infer.TOKENIZER_POLICY): adapter arms -> the adapters' training tokenizer.json (saved by transformers
# 5.13.0, pre-tokenizer \p{L}+); base arms -> AutoTokenizer(base), which vLLM loads. The workers hand vLLM token IDs
# (vllm.inputs.TokensPrompt), so vLLM never tokenizes a prompt itself. For information only: how many texts vLLM's
# own text tokenization (base tokenizer, add_special_tokens=True: the path before this fix) would have encoded
# differently. Hindi / Telugu texts differ there (combining marks); val_v1, test_v1 and e3_train do not.
shots = json.loads((DATA / "data/processed/fewshot_e0_v1.json").read_text(encoding="utf-8"))
show(f'<div style="{FONT}font-size:13px;color:#1F3A44;">E0-3shot examples (s0_train row_ids): <b>{esc(", ".join(shots["row_ids"]))}</b></div>')
from pramaan import run_eval as rv
TRAINING_TOKENIZER_SHA256 = "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523"   # e2/e3/e4/s0 tokenizer.json
TOK_SPLIT = {"val": "val_v1", "val_multi": "val_multi_v1", "test": "test_v1"}[MODE]
TOK_ARMS = [a for a in ei.ARMS if ei.arm_tokenizer(a)["kind"] == "base" or Path(ei.arm_tokenizer(a)["file"]).exists()]
TOK_TEXTS = ei.tokenizer_check_texts(DATA, splits=(TOK_SPLIT,), arms=TOK_ARMS,
                                     item_files={"test_v1": DATASETS["pramaan-test"] / "test_v1.jsonl"} if MODE == "test" else None)
TRAIN_TOK_FILES = {Path(d).parent.name: sha256_file(Path(d) / "tokenizer.json") for d in ei.ADAPTERS.values()
                   if (Path(d) / "tokenizer.json").exists()}
assert set(TRAIN_TOK_FILES.values()) <= {TRAINING_TOKENIZER_SHA256}, f"an adapter ships another tokenizer.json: {TRAIN_TOK_FILES}"
tok_arm = lambda g: "E3" if g.startswith("e3_train") else g.split(" · ")[1]
TOK_CHECK = {"policy": ei.TOKENIZER_POLICY, "mode": MODE, "split": TOK_SPLIT,
             "intended": {a: ("training tokenizer.json" if ei.arm_tokenizer(a)["kind"] == "training" else "AutoTokenizer(base)")
                          for a in TOK_ARMS},
             "training_tokenizer_sha256": TRAIN_TOK_FILES, "texts": {k: len(v) for k, v in TOK_TEXTS.items()}}
if not FAKE:
    import importlib.metadata as md
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer
    tk_base = AutoTokenizer.from_pretrained(str(LOCAL_BASE))                 # what vLLM 0.34 loads (vllm/tokenizers/hf.py)
    tk_train = Tokenizer.from_file(str(Path(ei.ADAPTERS["e3"]) / "tokenizer.json"))   # = every adapter's (SHA-256 above)
    enc_train = lambda t: list(tk_train.encode(t, add_special_tokens=False).ids)
    enc_base = lambda t: list(tk_base.encode(t, add_special_tokens=False))
    vllm_text = lambda t: list(tk_base(t, truncation=True, max_length=MAX_MODEL_LEN + 1, add_special_tokens=True)["input_ids"])
    WORKER_TOKS = rv.ArmTokenizers(str(LOCAL_BASE))                          # the encoders the workers use
    TOK_ASSERT, TOK_VS_TEXT, TOK_TRAIN_VS_TEXT, LONGEST = {}, {}, {}, {}
    for g, ts in TOK_TEXTS.items():
        arm = tok_arm(g)
        w = [WORKER_TOKS.encoder(arm)(t) for t in ts]
        intended = [(enc_train if ei.arm_tokenizer(arm)["kind"] == "training" else enc_base)(t) for t in ts]
        v = [vllm_text(t) for t in ts]
        tr = intended if ei.arm_tokenizer(arm)["kind"] == "training" else [enc_train(t) for t in ts]
        TOK_ASSERT[g] = sum(x != y for x, y in zip(w, intended))
        TOK_VS_TEXT[g] = sum(x != y for x, y in zip(w, v))
        TOK_TRAIN_VS_TEXT[g] = sum(x != y for x, y in zip(tr, v))
        if not g.startswith("e3_train"):
            LONGEST[g] = max(map(len, w))
    TOK_CHECK.update({"inference_tokenizer": f"AutoTokenizer({BASE_MODEL}@{str(BASE_REVISION)[:8]}): {type(tk_base).__name__}",
                      "transformers": md.version("transformers"), "tokenizers": md.version("tokenizers"),
                      "worker_vs_intended": TOK_ASSERT, "worker_vs_vllm_text_tokenization": TOK_VS_TEXT,
                      "training_tokenizer_vs_vllm_text_tokenization": TOK_TRAIN_VS_TEXT, "longest_prompt": LONGEST})
    (WORK / "tokenizer_check.json").write_text(json.dumps(TOK_CHECK, indent=2), encoding="utf-8")
    table(["Rendered texts", "n", "Intended tokenizer", "Worker ≠ intended (must be 0)",
           "Worker ≠ vLLM text default (info)", "Training ≠ vLLM text default (info)", "Longest prompt"],
          [[esc(g), f"{len(TOK_TEXTS[g]):,}", TOK_CHECK["intended"][tok_arm(g)], TOK_ASSERT[g], TOK_VS_TEXT[g],
            TOK_TRAIN_VS_TEXT[g], LONGEST.get(g, "–")] for g in TOK_TEXTS],
          f"Per-arm tokenizer check ({ei.TOKENIZER_POLICY}; {type(tk_base).__name__}, transformers {md.version('transformers')})")
    n_bad = sum(TOK_ASSERT.values())
    assert n_bad == 0, f"{n_bad} texts: the workers' encoder differs from the arm's intended tokenizer ({TOK_ASSERT})"
    n_fixed, n_train = sum(TOK_VS_TEXT.values()), sum(TOK_TRAIN_VS_TEXT.values())
    callout(f"All {sum(map(len, TOK_TEXTS.values())):,} texts ({TOK_SPLIT} for {len(TOK_ARMS)} arms + e3_train): the "
            "workers' token IDs equal each arm's intended tokenizer. For information: vLLM's own text tokenization "
            f"would have differed from the training tokenizer on {n_train:,} texts; the per-arm IDs change "
            f"{n_fixed:,} of them (adapter arms only).", "info" if n_train == 0 else "warn")
    # vLLM max_model_len: the longest prompt (as the workers encode it) + the token cap must fit
    assert MAX_MODEL_LEN == rv.MAX_MODEL_LEN == rv.VLLM_KW["max_model_len"], "max_model_len differs between notebook and workers"
    worst = max(LONGEST.values())
    assert worst + ei.MAX_NEW_TOKENS <= MAX_MODEL_LEN, \
        f"longest {TOK_SPLIT} prompt {worst} tokens + {ei.MAX_NEW_TOKENS} > max_model_len {MAX_MODEL_LEN}"
else:
    TOK_CHECK["skipped"] = "FAKE: no base snapshot, so the token-ID comparison and the max_model_len assert did not run"
    (WORK / "tokenizer_check.json").write_text(json.dumps(TOK_CHECK, indent=2), encoding="utf-8")
    print(f"FAKE: {sum(map(len, TOK_TEXTS.values())):,} texts rendered ({TOK_SPLIT} x {len(TOK_ARMS)} arms + e3_train); "
          f"policy {ei.TOKENIZER_POLICY}; training tokenizer.json identical across {len(TRAIN_TOK_FILES)} adapters "
          f"({next(iter(TRAIN_TOK_FILES.values()), '')[:8]}); token-ID comparison skipped (needs the base snapshot)")
'''),

    heading("s05", *SECTIONS[4][1:], "`MODE = \"val\"` by default. `MODE = \"test\"` (only in `pramaan_eval_testA.ipynb` and "
            "`pramaan_eval_testB.ipynb`) reads test_v1 from the separate `pramaan-test` dataset, checks its frozen SHA-256 "
            "and runs its frozen part of `ARMS_TEST` (`TEST_PARTS`): each part is run once, after the val review and "
            "explicit approval, and nothing is changed because of it; `scripts/merge_test_results.py` merges the two parts. `MODE = \"val_multi\"` runs val_multi_v1 (the val_v1 items in English, Hindi, Telugu and French; gold "
            "identical to the English item) with E0-3shot, E3 and E4, and adds a cross-lingual consistency report."),
    code(r'''
ITEM_FILES = {"val": "val_v1.jsonl", "val_multi": "val_multi_v1.jsonl", "test": "test_v1.jsonl"}
if MODE not in ITEM_FILES:
    raise SystemExit("MODE must be 'val', 'val_multi' or 'test'")
TEST_PROTOCOL = None
if MODE == "test":                       # test_v1: only from pramaan-test, only its frozen bytes, scored once
    for _f in (f"results_test_{TEST_PART}.json", f"test_protocol_{TEST_PART}.json"):
        if (WORK / _f).exists():
            raise SystemExit(f"{WORK / _f} already exists: test part {TEST_PART} is run once. Nothing was rerun.")
    ITEMS_PATH = DATASETS["pramaan-test"] / ITEM_FILES[MODE]
    ITEMS_SHA = sha256_file(ITEMS_PATH)
    assert ITEMS_SHA == TEST_V1_SHA256 == ITEMS_PATH.with_suffix(".sha256").read_text().split()[0] \
        == MANIFESTS["pramaan-test"]["provenance"]["test_v1_sha256"], "test_v1 does not match its frozen SHA-256"
    TEST_PROTOCOL = {
        "statement": "test_v1 is scored once and never used to change anything: arms, prompts and settings were frozen "
                     "before this run (after the val review and explicit approval).",
        "frozen_before_run": {"arms": list(ARMS_TEST), "prompt_builder": ei.PROMPT_BUILDER_VERSION,
                              "tokenizer_policy": ei.TOKENIZER_POLICY, "sampling": ei.sampling_settings(),
                              "max_model_len": MAX_MODEL_LEN, "base_model": BASE_MODEL, "base_revision": BASE_REVISION,
                              "test_parts": TEST_PARTS, "n_boot": N_BOOT, "max_new_tokens": ei.MAX_NEW_TOKENS,
                              "datasets_built_utc": {n: MANIFESTS[n]["built_utc"] for n in DATASETS},
                              "datasets_manifest_sha256": {n: sha256_file(DATASETS[n] / "MANIFEST.json") for n in DATASETS},
                              "test_v1_sha256": ITEMS_SHA},
        "part": TEST_PART, "part_worker_groups": WORKER_GROUPS,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (WORK / f"test_protocol_{TEST_PART}.json").write_text(json.dumps(TEST_PROTOCOL, indent=2), encoding="utf-8")
else:                                    # val / val_multi: pramaan-code only (pramaan-test is refused in the first cell)
    ITEMS_PATH = DATA / "data/processed" / ITEM_FILES[MODE]
    ITEMS_SHA = sha256_file(ITEMS_PATH)
    assert ITEMS_SHA == ITEMS_PATH.with_suffix(".sha256").read_text().split()[0] == prov[f"{ITEMS_PATH.stem}_sha256"]
ITEMS = [json.loads(l) for l in ITEMS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
from collections import Counter
mix = Counter(i["task"] for i in ITEMS)
if MODE == "val_multi":
    langs = Counter(i["lang"] for i in ITEMS)
    table(["Language", "Items"], [[esc(l), n] for l, n in sorted(langs.items(), key=lambda kv: (kv[0] != "en", kv[0]))],
          "val_multi_v1: items per language (translations failing the verbatim name / percentage check were dropped)")
cards([("Mode", MODE, f"{ITEMS_PATH.name}"), ("Items", f"{len(ITEMS):,}", " / ".join(f"{t} {mix[t]}" for t in sorted(mix))),
       ("Held-out items", sum(bool(i.get("heldout_rule_ids")) for i in ITEMS), "rules unseen in training"),
       ("SHA-256", ITEMS_SHA[:8], "verified")])
'''),

    heading("s06", *SECTIONS[5][1:], "Generation never runs in this kernel. Each engine run is a separate Python process "
            "(`python -m pramaan.run_eval worker`), so its GPU memory is released when it exits and re-running a cell cannot "
            "hold stale memory. Phase 1: vLLM in float16, one worker per T4 (`CUDA_VISIBLE_DEVICES=0` and `1`), each running "
            "different arms in parallel; each worker has its own flashinfer JIT workspace and the second starts only after "
            "the first has loaded its engine. Before each full arm, a 5-item sanity gate: empty output or NaN/inf "
            "logprobs fail it; degenerate repetition fails it only in float16 and only if the same item does not also "
            "repeat in a short float32 check (otherwise it is model behaviour: the arm is kept and those items are "
            "scored as wrong). Phase 2: transformers in float32 across both T4s (`device_map=\"auto\"`, batch 2, a "
            "batch that runs out of memory is halved; the dtype is never changed) runs the float32 repetition checks "
            "and reruns every arm without accepted predictions. Every worker error is kept in full in "
            "<code>error_&lt;worker&gt;.txt</code>. This cell only reads the files the workers write.\n\n"
            + CALLOUT.format("<b>Resume.</b> Cached predictions are reused when the items' SHA-256, the token cap, the prompt "
                             "builder, the engine and the dtype all match (vLLM float16, or the transformers float32 fallback). "
                             "After a crash or a restart, Run All picks up where it stopped: finished arms are not rerun. "
                             "Delete <code>/kaggle/working/predictions/&lt;mode&gt;/&lt;arm&gt;.jsonl</code> to force an arm to rerun.")),
    code(r'''
# ---- GPU memory check (in a subprocess: this kernel never touches CUDA) --------------------------------------
from pramaan import run_eval as rv
GPU_CODE, GPU_REPORT = rv.gpu_check(DATA, FAKE)
if GPU_REPORT:
    table(["GPU", "Name", "Free (GiB)", "Total (GiB)", "Used (GiB)"],
          [[g["index"], esc(g["name"]), f"{g['free_gib']:.2f}", f"{g['total_gib']:.2f}",
            (f'<b style="color:#B4483C;">{g["used_gib"]:.2f}</b>' if g["used_gib"] > rv.GPU_BUSY_GIB else f"{g['used_gib']:.2f}")]
           for g in GPU_REPORT], "torch.cuda.mem_get_info per GPU, before any model is loaded")
if GPU_CODE == rv.EXIT_GPU_BUSY:
    callout(f"<b>{esc(rv.GPU_BUSY_MSG)}</b> More than {rv.GPU_BUSY_GIB:g} GiB is already in use on a target GPU "
            "(usually a model left in memory by an earlier attempt in this kernel).", "bad")
    raise SystemExit(rv.GPU_BUSY_MSG)
assert GPU_CODE == 0 and GPU_REPORT, f"gpu-check failed (exit {GPU_CODE}): is a GPU accelerator attached?"
'''),
    code(r'''
# ---- before the workers: linker diagnosis for vLLM (pramaan.kaggle_diag), Plan B installs for ENGINE = "hf16" -------
WORKER_ENV = {}
if not FAKE and ENGINE == "vllm":
    from pramaan import kaggle_diag as kd
    DIAG = kd.diagnose(WORK / "diag")
    WORKER_ENV = DIAG["worker_env"]
    print(f"link test passed: {DIAG['link_test']['ok']}; actions {DIAG['actions']}; link works now {DIAG['link_ok']}; "
          f"vLLM worker env {WORKER_ENV or 'none'}")
    try:
        kd.require_link_ok(DIAG)     # vLLM cannot JIT-build flashinfer's norm module without this link: stop now
    except kd.LinkFailed as e:
        print(f"STOP: {e}")
        raise SystemExit("link test failed (full output above); ENGINE = \"hf\" runs float32 transformers instead")
if not FAKE and ENGINE == "hf16":
    for spec in [rv.PLAN_B_PIP] + ([rv.PLAN_B_CAUSAL_CONV1D_PIP] if PLAN_B_BUILD_CAUSAL_CONV1D else []):
        p = subprocess.run([sys.executable, "-m", "pip", "install", *spec], capture_output=True, text=True)
        print(f"$ pip install {' '.join(spec)}  (exit {p.returncode})\n{p.stdout}{p.stderr}")
'''),
    code(r'''
# ---- inference: worker subprocesses (phase 1 vLLM fp16 per GPU, phase 2 transformers fp32 on both) ------------
PRED_DIR = WORK / "predictions" / MODE
t_run = time.time()
try:      # vLLM: flashinfer's norm module is built in each worker's workspace first (full ninja output printed)
    RUN = rv.evaluate(data=DATA, items_path=ITEMS_PATH, items_sha=ITEMS_SHA, arms=ARMS_TO_RUN, pred_dir=PRED_DIR,
                      base_model=LOCAL_BASE or "FAKE", base_repo=BASE_MODEL, base_revision=BASE_REVISION,
                      engine=ENGINE if ENGINE in ("hf", "hf16") else "vllm", fake=FAKE, log_dir=WORK / "logs" / MODE,
                      max_model_len=MAX_MODEL_LEN, timeout_min=JOB_TIMEOUT_MIN, worker_env=WORKER_ENV,
                      worker_groups=WORKER_GROUPS)
except rv.PrebuildFailed as e:
    print(f"STOP before any vLLM worker started: {e}")
    raise SystemExit("flashinfer norm prebuild failed (full ninja output above)")
if RUN["plan"]:
    table(["Worker", "Arms"], [[esc(t), esc(", ".join(a))] for t, a in RUN["plan"].items()],
          f"Workers run this session ({(time.time() - t_run) / 60:.1f} min)")
def _hist(s):
    return "<br>".join(f"{esc(h['engine'])} {esc(h['dtype'])}: {esc(h['status'])} — {esc(h.get('reason', ''))}"
                       for h in s.get("history", [])) or "–"
table(["Arm", "Status", "Engine", "dtype", "Earlier attempts (why)"],
      [[a, esc(s["status"]), esc(s.get("engine", "–")), esc(s.get("dtype", "–")), _hist(s)] for a, s in RUN["arms"].items()],
      "Per-arm outcome")
FAILED = [a for a, s in RUN["arms"].items() if s["status"] not in ("ok", "cached")]
if FAILED:
    callout("No predictions for " + ", ".join(f"<b>{esc(a)}</b> ({esc(RUN['arms'][a]['status'])})" for a in FAILED)
            + ". They are left out of the scores below; the full errors follow, worker logs are in "
            f"<code>{esc(WORK / 'logs' / MODE)}</code>.", "bad")
    for a in FAILED:                                   # the complete reason, never shortened
        print(f"===== {a}: {RUN['arms'][a]['status']}\n{RUN['arms'][a].get('reason', '')}")
    for ef in sorted(PRED_DIR.glob("error_*.txt")):
        print(f"\n===== {ef.name}\n" + ef.read_text(encoding="utf-8"))
ARMS_TO_RUN = [a for a in ARMS_TO_RUN if a not in FAILED]
assert ARMS_TO_RUN, "no arm produced predictions"
'''),
    code(r'''
# ---- read the predictions files the workers wrote ----------------------------------------------------------
PRED_SHA, PRED_META = {}, {}
for arm in ARMS_TO_RUN:
    path = PRED_DIR / f"{arm}.jsonl"
    PRED_META[arm] = json.loads(path.with_suffix(".meta.json").read_text(encoding="utf-8"))
    PRED_SHA[arm] = sha256_file(path)
    assert PRED_SHA[arm] == PRED_META[arm]["predictions_sha256"], f"{arm}: predictions file changed after it was written"
RECORDS = {arm: ei.read_predictions(PRED_DIR / f"{arm}.jsonl") for arm in ARMS_TO_RUN}
OUTSTATS = {arm: er.output_stats(RECORDS[arm], ei.MAX_NEW_TOKENS) for arm in ARMS_TO_RUN}
table(["Arm", "Engine", "dtype", "Gate", "Minutes", "Min / 100 items", "Output tokens/s"],
      [[arm, esc(PRED_META[arm]["engine"]), esc(PRED_META[arm]["dtype"]),
        ("passed" if (PRED_META[arm].get("gate") or {}).get("passed") else "–")
        + "".join(f"<br><small>{esc(r)}</small>" for r in (PRED_META[arm].get("gate") or {}).get("reasons") or []),
        f"{PRED_META[arm].get('seconds', 0) / 60:.1f}", f"{PRED_META[arm].get('seconds', 0) / len(ITEMS) * 100 / 60:.1f}",
        f"{PRED_META[arm].get('output_tokens', 0) / max(PRED_META[arm].get('seconds', 0), 1e-9):.0f}"] for arm in ARMS_TO_RUN],
      "How each arm was generated (from the predictions meta)")
table(["Arm", "Mean output tokens", "p95 output tokens", f"Hit the {ei.MAX_NEW_TOKENS}-token cap", "Parse fail: truncated",
       "Parse fail: malformed", "Partial schema (parsed)", "Degenerate repetition (scored wrong)"],
      [[arm, f"{OUTSTATS[arm]['mean_output_tokens']:.0f}", OUTSTATS[arm]["p95_output_tokens"], OUTSTATS[arm]["hit_cap"],
        OUTSTATS[arm]["parse_fail_truncated"], OUTSTATS[arm]["parse_fail_malformed"], OUTSTATS[arm]["partial_schema"],
        OUTSTATS[arm].get("degenerate_repetition", 0)]
       for arm in ARMS_TO_RUN],
      "Output length and parse failures (truncated = no verdict and hit the cap; malformed = stopped but invalid JSON / no "
      "verdict; degenerate repetition = a 20-token span more than 5 times, model behaviour, counted as wrong)")
table(["Arm", "Predictions file", "SHA-256", "Parse status"],
      [[arm, f"{arm}.jsonl", f"<code>{PRED_SHA[arm]}</code>",
        esc(", ".join(f"{k} {v}" for k, v in Counter(r["parse_status"] for r in RECORDS[arm]).most_common()))] for arm in ARMS_TO_RUN])
'''),

    heading("s07", *SECTIONS[6][1:], "Item-level scoring with `score.py` (flags compare ingredient + verdict). "
            "**Exact** = parsed with no flag, label-warning or cannot-verify error."),
    code(r'''
ROWS = {arm: er.score_predictions(ITEMS, RECORDS[arm]) for arm in ARMS_TO_RUN}
SUMMARY = {arm: er.summarize(ROWS[arm]) for arm in ARMS_TO_RUN}
best = max(ARMS_TO_RUN, key=lambda a: SUMMARY[a]["exact_accuracy"])
cards([(f"{arm} exact", fmt(SUMMARY[arm]["exact_accuracy"]), f"parse {fmt(SUMMARY[arm]['parse_rate'])} · flag F1 {fmt(SUMMARY[arm]['flag_f1'])}")
       for arm in ARMS_TO_RUN])
metrics = [("parse_rate", "Parse rate"), ("exact_accuracy", "Exact accuracy"), ("flags_exact_accuracy", "Flags exact"),
           ("flag_precision", "Flag precision"), ("flag_recall", "Flag recall"), ("flag_f1", "Flag F1"),
           ("rule_consistency", "Rule-id consistency"), ("hallucinated_rate", "Hallucinated names"),
           ("label_warning_f1", "Label-warning F1")]
table(["Metric"] + ARMS_TO_RUN, [[lbl] + [fmt(SUMMARY[a][k]) for a in ARMS_TO_RUN] for k, lbl in metrics], "Overall")

tasks = sorted({i["task"] for i in ITEMS})
by_task = {a: er.by_group(ROWS[a], "task") for a in ARMS_TO_RUN}
table(["Task", "n"] + [f"{a} exact" for a in ARMS_TO_RUN] + [f"{a} flag F1" for a in ARMS_TO_RUN],
      [[t, by_task[ARMS_TO_RUN[0]][t]["n"]] + [fmt(by_task[a][t]["exact_accuracy"]) for a in ARMS_TO_RUN]
       + [fmt(by_task[a][t]["flag_f1"]) for a in ARMS_TO_RUN] for t in tasks], "Per task (T1 list check · T2 limit · T3 allergen · T5 invented names)")

held = {a: er.by_group(ROWS[a], "heldout") for a in ARMS_TO_RUN}
if any(True in held[a] for a in ARMS_TO_RUN):
    table(["Split", "n"] + [f"{a} exact" for a in ARMS_TO_RUN] + [f"{a} flag F1" for a in ARMS_TO_RUN],
          [[("held-out rules" if h else "seen rules"), held[ARMS_TO_RUN[0]][h]["n"]]
           + [fmt(held[a][h]["exact_accuracy"]) for a in ARMS_TO_RUN] + [fmt(held[a][h]["flag_f1"]) for a in ARMS_TO_RUN]
           for h in (False, True)], "Held-out-rule split")
else:
    callout("No held-out-rule items in this mode: val_v1 is disjoint from held-out rules by construction. The split is "
            "reported on test_v1.")

table(["Cannot-verify handling"] + ARMS_TO_RUN,
      [["Precision"] + [fmt(SUMMARY[a]["cannot_verify_precision"]) for a in ARMS_TO_RUN],
       ["Recall"] + [fmt(SUMMARY[a]["cannot_verify_recall"]) for a in ARMS_TO_RUN],
       ["Invented names caught (T5)"] + [fmt(SUMMARY[a]["invented_name_recall"]) for a in ARMS_TO_RUN],
       ["False cannot-verify per item"] + [fmt(SUMMARY[a]["false_cannot_verify_per_item"], pct=False) for a in ARMS_TO_RUN]])

table(["Explanation checks"] + ARMS_TO_RUN,
      [["Checked (parsed answers)"] + [SUMMARY[a]["explanation_checked"] for a in ARMS_TO_RUN],
       ["Pass rate"] + [fmt(SUMMARY[a]["explanation_pass_rate"]) for a in ARMS_TO_RUN]]
      + [[f"fails: {t}"] + [er.explanation_failures(ROWS[a]).get(t, 0) for a in ARMS_TO_RUN]
         for t in sorted({t for a in ARMS_TO_RUN for t in er.explanation_failures(ROWS[a])})],
      "Annex entries, percentages, regulation numbers, medical wording, length ≤ 600, conclusions vs gold")

# ---- cross-lingual consistency (MODE = "val_multi" only) -------------------------------------------------------
XLING = {}
if MODE == "val_multi":
    XLING = {a: er.cross_lingual_consistency(ITEMS, RECORDS[a]) for a in ARMS_TO_RUN}
    by_lang = {a: er.by_group(ROWS[a], "lang") for a in ARMS_TO_RUN}
    L = XLING[ARMS_TO_RUN[0]]["langs"]
    table(["Language", "n"] + [f"{a} exact" for a in ARMS_TO_RUN] + [f"{a} parse" for a in ARMS_TO_RUN],
          [[esc(l), by_lang[ARMS_TO_RUN[0]][l]["n"]] + [fmt(by_lang[a][l]["exact_accuracy"]) for a in ARMS_TO_RUN]
           + [fmt(by_lang[a][l]["parse_rate"]) for a in ARMS_TO_RUN] for l in L], "Per language (vs gold)")
    table(["Language"] + [f"{a} same verdict as English" for a in ARMS_TO_RUN]
          + [f"{a} both right / only en / only this / both wrong" for a in ARMS_TO_RUN],
          [[esc(l)] + [f"{fmt(XLING[a]['per_lang'][l]['agree_rate'])} ({XLING[a]['per_lang'][l]['agree_with_en']}/{XLING[a]['per_lang'][l]['pairs']})"
                       for a in ARMS_TO_RUN]
           + [" / ".join(str(XLING[a]["per_lang"][l][k]) for k in ("both_correct", "en_only_correct", "lang_only_correct", "both_wrong"))
              for a in ARMS_TO_RUN] for l in L if l != "en"],
          "Cross-lingual consistency: parsed verdict (flags, label warnings, cannot-verify) equal to the English answer's")
    cards([(f"{a} all {len(L)} languages agree", fmt(XLING[a]["all_langs"]["all_agree_rate"]),
            f"{XLING[a]['all_langs']['all_agree']}/{XLING[a]['all_langs']['items']} items · all correct "
            f"{XLING[a]['all_langs']['all_correct']}") for a in ARMS_TO_RUN])
'''),

    heading("s08", *SECTIONS[7][1:], f"Item-level bootstrap (`N_BOOT` resamples, seed 2026). The same resampled items are "
            "used for every arm, so the differences are paired."),
    code(r'''
PAIRS = [(a, b) for a, b in (("E3", "E0"), ("E3", "E0-3shot"), ("E3", "E1"), ("E0-3shot", "E0"), ("E1", "E0"),
                             ("E3", "S0"), ("E3", "E2"), ("E4", "E3"), ("E5", "E1"), ("E5", "E3"))
         if a in ARMS_TO_RUN and b in ARMS_TO_RUN]
BOOT = er.bootstrap(ROWS, n_boot=N_BOOT, pairs=PAIRS)
ci = lambda t: "–" if t[0] is None else f"{fmt(t[0])} <span style='color:#5D7480'>[{fmt(t[1])}, {fmt(t[2])}]</span>"
table(["Metric"] + ARMS_TO_RUN, [[m] + [ci(BOOT[a][m]) for a in ARMS_TO_RUN] for m in er.METRICS], "Point estimate [95% CI]")
def dci(t):
    if t[0] is None: return "–"
    sig = t[1] is not None and (t[1] > 0 or t[2] < 0)
    color = "#177D79" if sig and t[0] > 0 else ("#B4483C" if sig else "#1F3A44")
    return f"<b style='color:{color}'>{100*t[0]:+.1f} pp</b> <span style='color:#5D7480'>[{100*t[1]:+.1f}, {100*t[2]:+.1f}]</span>"
if PAIRS:
    table(["Metric"] + [f"{a} − {b}" for a, b in PAIRS], [[m] + [dci(BOOT[f"{a}-{b}"][m]) for a, b in PAIRS] for m in er.METRICS],
          "Paired differences (bold teal / red = 95% CI excludes 0)")
'''),

    heading("s09", *SECTIONS[8][1:], "Up to two wrong answers per task and arm: unparsed answers first, then the ones "
            "with the most errors."),
    code(r'''
if MODE == "test":                       # test_v1 item text stays out of the notebook output
    callout("MODE = \"test\": wrong answers are counted, not shown; test_v1 items stay out of the notebook output "
            "(the predictions files hold the answers).")
for arm in (ARMS_TO_RUN if MODE != "test" else []):
    ex = er.error_examples(ITEMS, RECORDS[arm], ROWS[arm], k=2)
    show(f'<div style="{FONT}font-size:15px;font-weight:700;color:#19485C;margin:14px 0 4px;">{arm} · {len([r for r in ROWS[arm] if not r["exact"]])} wrong of {len(ROWS[arm])}</div>')
    for e in ex:
        errs = ", ".join(f"{k} {v}" for k, v in e["errors"].items() if v)
        show(f'<div style="{FONT}font-size:12px;color:#4A6572;margin-top:8px;"><b>{esc(e["id"])}</b> · {esc(e["parse_status"])} · {esc(errs) or "no counted errors"}</div>'
             + pre("PROMPT\n" + e["prompt"], 700) + pre("GOLD\n" + json.dumps(e["gold"], ensure_ascii=False), 900)
             + pre("ANSWER\n" + (e["answer"] or ""), 1200))
'''),

    heading("s10", *SECTIONS[9][1:], "The numbers to quote, with the predictions' SHA-256 so every figure traces to a file."),
    code(r'''
RESULTS = {"mode": MODE, "items": ITEMS_PATH.name, "items_sha256": ITEMS_SHA, "base_model": BASE_MODEL,
           "base_revision": BASE_REVISION, "engine": ENGINE, "fake": FAKE, "n_boot": N_BOOT,
           "arms": {a: {"predictions_sha256": PRED_SHA[a], "summary": SUMMARY[a], "by_task": by_task[a],
                        "output": OUTSTATS[a], "bootstrap": BOOT[a],
                        "engine": PRED_META[a]["engine"], "dtype": PRED_META[a]["dtype"], "gate": PRED_META[a].get("gate")}
                    for a in ARMS_TO_RUN},
           "failed_arms": {a: RUN["arms"][a] for a in FAILED},
           "max_new_tokens": ei.MAX_NEW_TOKENS,
           "tokenizer_check": TOK_CHECK,
           "paired": {f"{a}-{b}": BOOT[f"{a}-{b}"] for a, b in PAIRS},
           "skipped_arms": SKIPPED_ARMS,
           "test_protocol": TEST_PROTOCOL,
           "cross_lingual": {a: {k: v for k, v in XLING[a].items() if k != "items"} for a in XLING}}
out = WORK / (f"results_test_{TEST_PART}.json" if MODE == "test" else f"results_{MODE}.json")
out.write_text(json.dumps(RESULTS, indent=2, default=str))
table(["Arm", "What it is", "Exact [95% CI]", "Flag F1 [95% CI]", "Parse", "Fail: trunc. / malformed",
       "Tokens mean / p95", "Hit cap", "Expl. pass", "Invented caught", "Predictions SHA-256"],
      [[f"<b>{a}</b>", esc(ei.ARMS[a]["note"]), ci(BOOT[a]["exact_accuracy"]), ci(BOOT[a]["flag_f1"]),
        fmt(SUMMARY[a]["parse_rate"]), f"{OUTSTATS[a]['parse_fail_truncated']} / {OUTSTATS[a]['parse_fail_malformed']}",
        f"{OUTSTATS[a]['mean_output_tokens']:.0f} / {OUTSTATS[a]['p95_output_tokens']}", OUTSTATS[a]["hit_cap"],
        fmt(SUMMARY[a]["explanation_pass_rate"]), fmt(SUMMARY[a]["invented_name_recall"]),
        f"<code>{PRED_SHA[a][:16]}…</code>"] for a in ARMS_TO_RUN], f"{MODE}_v1 · {len(ITEMS):,} items · {BASE_MODEL}")
callout(f"Saved <code>{esc(out.name)}</code> (sha256 <code>{sha256_file(out)[:16]}…</code>)."
        + (" <b>FAKE predictions: these are not results.</b>" if FAKE else ""), "warn" if FAKE else "info")
'''),
]


def substitute(cells: list[dict], pairs: list[tuple[str, str]]) -> list[dict]:
    """Replace each (old, new) exactly once across the cells (the config cell is the first code cell)."""
    out, done = [], 0
    for c in cells:
        src = "".join(c["source"])
        for old, new in pairs:
            done += src.count(old)
            src = src.replace(old, new)
        out.append({**c, "source": src.splitlines(keepends=True)})
    assert done == len(pairs), f"substitute: {done} of {len(pairs)} replacements found"
    return out


def with_e5(cells: list[dict]) -> list[dict]:
    """Add E5 to ARMS_TO_RUN and ARMS_TEST, and to test part B on the GPU without E4, when INCLUDE_E5."""
    if not INCLUDE_E5:
        return cells
    return substitute(cells, [(lst, lst[:-1] + ', "E5"]') for lst in (
        'ARMS_TO_RUN = ["E0", "E0-3shot", "E1", "E3", "S0", "E2", "E4"]',
        'ARMS_TEST = ["E0", "E0-3shot", "E1", "E3", "S0", "E2", "E4"]')]
        + [('"B": [["S0"], ["E2", "E4"]]', '"B": [["S0", "E5"], ["E2", "E4"]]')])


def test_part(cells: list[dict], part: str) -> list[dict]:
    """The eval notebook with MODE = "test" and TEST_PART fixed (nothing else changes)."""
    return substitute(cells, [('MODE = "val"            # "val" (default)', 'MODE = "test"           # "val" (default)'),
                              ('TEST_PART = None        #', f'TEST_PART = "{part}"         #')])


def write_notebook(path: Path, cells: list[dict]) -> None:
    nb = {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "kaggle": {"accelerator": "gpu", "isInternetEnabled": True, "dataSources": [], "isGpuEnabled": True}},
        "nbformat": 4, "nbformat_minor": 5}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> int:
    cells = with_e5(CELLS)
    write_notebook(OUT, cells)
    print(f"wrote {OUT.relative_to(ROOT)}: {len(CELLS)} cells "
          f"({sum(c['cell_type'] == 'code' for c in CELLS)} code); E5 in the arm lists: {INCLUDE_E5}")
    for part, path in TEST_PART_OUT.items():
        write_notebook(path, test_part(cells, part))
        print(f"wrote {path.relative_to(ROOT)}: MODE = \"test\", TEST_PART = \"{part}\"")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
