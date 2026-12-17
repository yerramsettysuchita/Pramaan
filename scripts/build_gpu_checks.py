"""Write kaggle/notebooks/pramaan_gpu_checks.ipynb: the model card's quick start on a GPU, and the pending float32 checks.

STATUS: RUN ON KAGGLE on 17 Dec 2026. The notebook on disk is the record of that run (docs/LIMITATIONS.md quotes its
SHA-256; results in results/gpu_checks/), so this script no longer writes over it. examples/infer.py changed after the run:
the CausalLM fallback, which silently drops the adapter, is gone.

First code cell  nvidia-smi (stops without two GPUs), then the torchao / peft conflict of the Kaggle image.
Part 1  The quick-start code of docs/MODEL_CARD.md, copied verbatim at build time, runs in its own process with
        transformers + peft; then E4 and E5 answer 5 val_v1 items. Verdicts are compared with the stored vLLM answers.
        Every load() is checked: which transformers class loaded the base model, how many modules have a lora_A, and that
        the adapter's weights are in them. The CausalLM fallback of examples/infer.py is forced once and checked too.
Part 2  The float32 repetition check that could not run in the evaluation: pramaan.run_eval's own worker (--check-arms,
        function repeat_check) on S0 test-T3-1300, E4 test-T5-1600 and S0 val-T1-0000. The check needs the float16
        record and its .meta.json; the notebook carries those three records, byte for byte, with their metadata.

Datasets: pramaan-code, pramaan-adapters, pramaan-adapters-e5, and pramaan-test for the two test sentinels only (the two
lines are picked by id; no other test item is parsed). Nothing here trains, changes a setting or rescores an arm.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import build_results_notebook as RN  # noqa: E402
from build_notebook import DISCOVER, NOTEBOOK_DIR, write_notebook  # noqa: E402
from build_results_notebook import CARD_BG, CARD_BORDER, HEAD, MID, NAVY, TEAL, code, heading, md  # noqa: E402
from pramaan import eval_infer as ei, release as R, release_package as P  # noqa: E402

OUT = NOTEBOOK_DIR / "pramaan_gpu_checks.ipynb"
CARD = ROOT / "docs" / "MODEL_CARD.md"
OUTPUTS = ROOT / "results" / "kaggle_outputs"
VAL_IDS = ("val-T1-0000", "val-T1-0001", "val-T2-0080", "val-T3-0130", "val-T5-0160")
SENTINELS = (("test", "S0", "test-T3-1300"), ("test", "E4", "test-T5-1600"), ("val", "S0", "val-T1-0000"))
PRED_DIRS = {"val": OUTPUTS / "val/predictions/val", "test": OUTPUTS / "test_B/predictions/test"}
EVAL_TRANSFORMERS = "5.20.2"          # the version recorded in the logs of our Kaggle evaluation runs
SETUP_MIN = 8                         # ASSUMED minutes for installs, dataset checks and the base-model download

SECTIONS = [("s01", "01. GPU", "nvidia-smi and the torchao conflict"),
            ("s02", "02. Inputs", "Datasets, stored records, base model"),
            ("s03", "03. Part 1", "The model card's quick start, as written"),
            ("s04", "04. Part 1", "Agreement with the vLLM answers"),
            ("s05", "05. Part 2", "Float32 check of the pending items"),
            ("s06", "06. Summary", "Findings and files to download")]


# --------------------------------------------------------------------------- what the notebook carries

def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def quick_start(card: str) -> dict[str, str]:
    """The three code blocks of the card's quick start, verbatim: pip commands, the E4 example, the E5 example."""
    part = card.split("## Quick start\n", 1)[1].split("\n## ", 1)[0]
    blocks = re.findall(r"```(python)?\n(.*?)```", part, re.S)
    shell, py = [b for lang, b in blocks if not lang], [b for lang, b in blocks if lang]
    if len(shell) != 1 or len(py) != 2 or 'load("e4")' not in py[0] or 'load("e5")' not in py[1]:
        raise SystemExit("docs/MODEL_CARD.md: the quick start no longer has one pip block, an E4 and an E5 example")
    if any("'''" in b for b in shell + py):
        raise SystemExit("docs/MODEL_CARD.md: a quick-start block holds ''' and cannot be embedded")
    return {"shell": shell[0], "e4": py[0], "e5": py[1]}


def recorded_sha(mode: str, arm: str) -> tuple[str, dict | None]:
    """(predictions SHA-256 in results_<mode>.json, the pending history entry when the arm is in failed_arms)."""
    res = json.loads((ROOT / "results" / f"results_{mode}.json").read_text(encoding="utf-8"))
    if arm in res["arms"]:
        return res["arms"][arm]["predictions_sha256"], None
    entry, = [h for h in res["failed_arms"][arm]["history"] if h["status"] == "pending_fp32_check"]
    return entry["predictions_sha256"], entry


def payload() -> dict:
    vllm = {}
    for arm in ("E4", "E5"):
        p, (want, _) = PRED_DIRS["val"] / f"{arm}.jsonl", recorded_sha("val", arm)
        raw = p.read_bytes()
        if sha(raw) != want:
            raise SystemExit(f"{p}: does not match results_val.json")
        recs = {r["id"]: r for r in map(json.loads, raw.splitlines())}
        vllm[arm] = {"predictions_sha256": want, "answers": {i: recs[i]["text"] for i in VAL_IDS},
                     "tokens": {i: recs[i]["n_output_tokens"] for i in VAL_IDS}}
    sentinels = []
    for split, arm, item in SENTINELS:
        p, (want, entry) = PRED_DIRS[split] / f"{arm}.jsonl", recorded_sha(split, arm)
        raw = p.read_bytes()
        line, = [ln for ln in raw.splitlines(keepends=True) if json.loads(ln)["id"] == item]
        meta = json.loads(p.with_suffix(".meta.json").read_text(encoding="utf-8"))
        if sha(raw) != want or meta["predictions_sha256"] != want or meta["gate"]["pending_fp32_check"] != [item]:
            raise SystemExit(f"{split} {arm}: the stored float16 run does not wait for a float32 check of {item}")
        sentinels.append({"split": split, "arm": arm, "id": item, "record_line": line.decode("utf-8"), "meta": meta,
                          "pending_entry": entry})
    carried = ("src/pramaan/certify_text.py", "src/pramaan/release_package.py", "LICENSE", "NOTICE",
               "data/curation/overrides_eu_v1.json")              # package sources the attached pramaan-code lacks
    return {"vllm": vllm, "sentinels": sentinels, "infer_py": R.inference_example(ROOT).decode("utf-8"),
            "package_files": {n: (ROOT / n).read_bytes().decode("utf-8") for n in carried},
            "wheel": {"name": P.WHEEL, "sha256": sha(P.wheel_bytes(ROOT))}}


def estimate() -> tuple[int, int, list[str]]:
    """(low, high) minutes on Kaggle. Speed: the float32 check that did run there (test A, E0-3shot, transformers)."""
    rep = json.loads(next((OUTPUTS / "test_A").rglob("E0-3shot.repeat-check.*.json")).read_text(encoding="utf-8"))
    n_tok = sum(o["n_output_tokens"] for o in rep["outputs"])
    speed = n_tok / rep["seconds"]
    tokens = sum(sum(v["tokens"].values()) for v in payload()["vllm"].values()) + 2 * 150    # + two quick-start answers
    part1, part2 = tokens / speed / 60 + 3, 3 * ei.MAX_NEW_TOKENS / speed / 60 + 2           # + start-up and model loads
    low, high = SETUP_MIN * 0.6 + part1 + part2, SETUP_MIN * 2 + (part1 + part2) * 1.8
    return round(low), round(high), [
        f"measured (Kaggle test A log): transformers float32 on 2 x T4 wrote {n_tok:,} tokens in {rep['seconds']:.0f} s = {speed:.1f} tokens/s",
        f"Part 1: about {tokens:,} tokens and 4 model loads, about {part1:.0f} min",
        f"Part 2: 3 items of up to {ei.MAX_NEW_TOKENS:,} tokens and 2 model loads, about {part2:.0f} min",
        f"NOT in any log, assumed about {SETUP_MIN} min: pip installs, dataset checks, the base-model download",
        "upper end: double the assumed set-up, and 1.8 x the rest (LoRA speed is not measured; a check that does not repeat is rerun)"]


# --------------------------------------------------------------------------- markdown

HERO = f"""
<div style="background:linear-gradient(135deg,{NAVY} 0%,{MID} 55%,{TEAL} 100%);border-radius:16px;padding:34px 36px 30px;color:#FFFFFF;font-family:Inter,Segoe UI,Helvetica,Arial,sans-serif;">
  <div style="font-size:12px;letter-spacing:0.22em;text-transform:uppercase;opacity:0.78;font-weight:600;">Pramaan · Research notebook · GPU checks</div>
  <div style="font-size:30px;font-weight:700;margin-top:10px;line-height:1.2;">Two open items, checked on a GPU</div>
  <div style="font-size:16px;opacity:0.9;margin-top:10px;max-width:760px;line-height:1.5;">Does the model card's quick start work as written? Do the three answers that repeated in float16 also repeat in float32? Nothing here trains, tunes or rescores a model.</div>
  <div style="margin-top:18px;font-size:13px;opacity:0.85;">Qwen3.5-4B · transformers + peft · GPU T4 x2 · 5 val_v1 items · 3 pending repetition checks</div>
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

**Attach** `pramaan-code`, `pramaan-adapters`, `pramaan-adapters-e5` and `pramaan-test`. Accelerator **GPU T4 x2**, internet **on**.
"""

# --------------------------------------------------------------------------- code cells

GPU = r'''
import hashlib, importlib.util, json, os, shutil, subprocess, sys, threading, time
from importlib import metadata
from pathlib import Path

T0 = time.time()
ENGINE = os.environ.get("PRAMAAN_ENGINE", "hf")            # "fake" = local check with stand-in models, no GPU
FAKE = ENGINE == "fake"
EVAL_TRANSFORMERS = "__TRANSFORMERS__"                      # the version of our evaluation runs

# ---- 1. the GPUs ------------------------------------------------------------------------------------------------
if not FAKE:
    try:
        print(subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=True).stdout)
        GPUS = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                              text=True, check=True).stdout.splitlines()
    except (FileNotFoundError, subprocess.CalledProcessError) as e:
        raise RuntimeError("STOP: NO GPU. Settings > Accelerator > GPU T4 x2, then run again.") from e
    GPUS = [g.strip() for g in GPUS if g.strip()]
    if len(GPUS) < 2:
        raise RuntimeError(f"STOP: {len(GPUS)} GPU ({GPUS}). The float32 check needs two: Accelerator > GPU T4 x2.")

# ---- 2. torchao: peft refuses the image's old version as soon as it adds a LoRA layer -------------------------------
PROBE = """
import importlib.util, json
r = {"torch": False, "vllm": None, "peft_lora": False, "errors": {}}
def step(name, fn):
    try:
        fn(); r[name] = True
    except Exception as e:
        r[name] = False; r["errors"][name] = f"{type(e).__name__}: {e}"[:300]
def t():
    import torch
    assert torch.cuda.is_available(), "torch does not see a GPU"
    torch.ones(2, device="cuda").sum().item()
def lora():
    import torch
    from peft import LoraConfig, get_peft_model
    class M(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.q_proj = torch.nn.Linear(4, 4)
        def forward(self, x):
            return self.q_proj(x)
    get_peft_model(M(), LoraConfig(r=2, target_modules=["q_proj"]))(torch.ones(1, 4))
step("torch", t); step("peft_lora", lora)
if importlib.util.find_spec("vllm"):
    step("vllm", lambda: __import__("vllm"))
print("PROBE" + json.dumps(r))
"""

def pip(*args):
    print("$ pip", *args)
    p = subprocess.run([sys.executable, "-m", "pip", *args], capture_output=True, text=True)
    print((p.stdout + p.stderr)[-1500:])
    return p.returncode

def probe():
    """Imports in a separate process, so a broken package cannot break this kernel."""
    p = subprocess.run([sys.executable, "-c", PROBE], capture_output=True, text=True)
    line = [x for x in p.stdout.splitlines() if x.startswith("PROBE")]
    r = json.loads(line[-1][5:]) if line else {"torch": False, "vllm": None, "peft_lora": False,
                                               "errors": {"process": (p.stdout + p.stderr)[-600:]}}
    print("   ", r)
    return r

def version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None

PACKAGES = ("peft", "torch", "transformers", "torchao", "vllm")
VERSIONS = {"image": {n: version(n) for n in PACKAGES}}
TORCHAO_FIX = "not touched (fake engine)"
if not FAKE:
    print("image versions:", VERSIONS["image"])
    if version("transformers") != EVAL_TRANSFORMERS:          # the same version as the evaluation runs
        if pip("install", "-q", f"transformers=={EVAL_TRANSFORMERS}"):
            raise RuntimeError(f"STOP: transformers {EVAL_TRANSFORMERS} could not be installed")
    if version("peft") is None and pip("install", "-q", "peft"):
        raise RuntimeError("STOP: peft could not be installed")
    print("before the fix:")
    before = probe()
    failed = pip("install", "-q", "-U", "torchao>=0.16.1")
    print("after the upgrade:")
    after = probe()
    broke_vllm = before["vllm"] is True and after["vllm"] is False
    if not failed and after["torch"] and after["peft_lora"] and not broke_vllm:
        TORCHAO_FIX = "upgraded"
    else:
        print("the upgrade failed or broke a package: uninstalling torchao instead")
        pip("uninstall", "-y", "torchao")
        after = probe()
        if not (after["torch"] and after["peft_lora"]):
            raise RuntimeError(f"STOP: torch / peft do not work with or without torchao: {after['errors']}")
        TORCHAO_FIX = "uninstalled"
    if after["vllm"] is None:
        print("vLLM is not installed in this image, so there was nothing to break. This notebook does not use it.")
    import peft, torch
    print("peft", peft.__version__, "| torch", torch.__version__, "| transformers", version("transformers"),
          "| torchao", version("torchao") or "not installed")
VERSIONS["used"] = {n: version(n) for n in PACKAGES}
print("torchao:", TORCHAO_FIX)
'''

INPUTS = r'''
MODE = "test"      # only so that the check below accepts pramaan-test: two sentinel lines are read from it, by id
BASE_MODEL, BASE_REVISION = "__BASE_MODEL__", "__BASE_REVISION__"

__DISCOVER__

if E5_DATASET not in DATASETS:
    stop(f"{E5_DATASET} is not attached; Part 1 needs the E5 adapter")
from pramaan import eval_infer as ei, eval_report as er, run_eval as rv
from pramaan.score import parse_verdict
'''

LOOK = r'''
# ---- look: the tables and cards of pramaan_results.ipynb --------------------------------------------------------------
import html as _html
INK, INK2 = "#191919", "#666666"
HEAD, CARD_BG, CARD_BORDER = "__HEAD__", "__CARD_BG__", "__CARD_BORDER__"
FONT = "Inter,Segoe UI,Helvetica,Arial,sans-serif"
try:
    from IPython.display import display, HTML
    def show(h): display(HTML(h))
except ImportError:                                   # plain Python: print the text only
    import re as _re
    def show(h): print(_re.sub(r"<[^>]+>", " ", h))


__HELPERS__
def yes(v): return "–" if v is None else ("✓ yes" if v else "✗ no")


PROBLEMS = []              # shown here and raised by the last cell: a failed part does not stop the other one
def problem(text):
    PROBLEMS.append(text)
    show(callout("<b>FAILED.</b> " + esc(text), "fake"))
if FAKE:
    show(callout("<b>FAKE ENGINE.</b> Stand-in models: nothing below is a result.", "fake"))
'''

PAYLOAD = r'''
# ---- records this notebook carries, written by scripts/build_gpu_checks.py (nothing typed by hand) ---------------------
PAYLOAD = json.loads(r"""__PAYLOAD__""")
print("stored vLLM val answers:", {a: len(v["answers"]) for a, v in PAYLOAD["vllm"].items()},
      "| pending checks:", [f"{s['arm']} {s['id']}" for s in PAYLOAD["sentinels"]])
'''

BASE = r'''
# ---- the base model at the pinned commit (one download, used by both parts) -------------------------------------------
LOCAL_BASE = "FAKE"
if not FAKE:
    from huggingface_hub import snapshot_download
    t = time.time()
    LOCAL_BASE = snapshot_download(BASE_MODEL, revision=BASE_REVISION,
                                   allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt"])
    print(f"{BASE_MODEL}@{BASE_REVISION[:8]} ready in {time.time() - t:.0f}s: {LOCAL_BASE}")
'''

CARD_CODE = r"""
# ---- copied verbatim from docs/MODEL_CARD.md, section "Quick start" ---------------------------------------------------
CARD_SHELL = r'''__SHELL__'''

CARD_E4 = r'''__E4__'''

CARD_E5 = r'''__E5__'''
"""

LOAD_CHECK = r'''
# ---- put in front of the card's code: look at what every load() returns, before it is used ----------------------------
LOAD_CHECK = """
# ==== added by the GPU check notebook, not part of the card: check every load() ====
import json, os, struct, sys
sys.path.insert(0, "examples")
import infer
_loads, _used = [], []

def _watch(name):
    "Record which transformers class really loaded the base model."
    import transformers
    cls = getattr(transformers, name)
    original = cls.from_pretrained
    def from_pretrained(*args, **kwargs):
        try:
            model = original(*args, **kwargs)
        except Exception as e:
            print(f"{name} did not load the base model: {type(e).__name__}: {str(e)[:300]}", flush=True)
            raise
        _used.append(name)
        return model
    cls.from_pretrained = staticmethod(from_pretrained)

def _adapter_keys(folder):
    path = os.path.join(folder, "adapter_model.safetensors")
    if not os.path.exists(path):
        return []
    with open(path, "rb") as f:
        header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
    return sorted(k for k in header if k != "__metadata__")

_original_load = infer.load
def _checked_load(adapter):
    _used.clear()
    tok, model = _original_load(adapter)
    layers = [n for n, m in model.named_modules() if hasattr(m, "lora_A")]
    lora_b = [bool(p.detach().any()) for n, p in model.named_parameters() if ".lora_B." in n]
    keys = _adapter_keys(adapter)
    r = {"adapter": adapter, "path": _used[-1] if _used else "stand-in", "class": type(model.get_base_model()).__name__,
         "modules_with_lora_A": len(layers), "lora_B_tensors": len(lora_b), "lora_B_not_zero": sum(lora_b),
         "adapter_file_tensors": len(keys), "first_adapter_keys": keys[:3], "first_modules": layers[:3]}
    _loads.append(r)
    with open(LOADS_FILE, "w", encoding="utf-8") as f:
        json.dump(_loads, f, indent=1)
    print(f"LOADED {adapter} through {r['path']}: class {r['class']}, {len(layers)} modules with lora_A, "
          f"{sum(lora_b)} of {len(lora_b)} lora_B tensors not zero", flush=True)
    for k in keys[:3]:
        print("   adapter key:", k, flush=True)
    if not layers:
        raise RuntimeError(f"{adapter}: 0 modules with lora_A; the adapter is not in the model ({r['path']})")
    if not any(lora_b):          # peft only warns when no key matches: LoRA layers exist, but do nothing
        raise RuntimeError(f"{adapter}: every lora_B is zero; no adapter weight was loaded ({r['path']}), this is the base model")
    return tok, model
infer.load = _checked_load
if WATCH:
    _watch("AutoModelForImageTextToText"); _watch("AutoModelForCausalLM")

"""
FALLBACK = """
# ==== force the second path of examples/infer.py: AutoModelForCausalLM ====
import transformers
def _blocked(*args, **kwargs):
    raise ValueError("blocked by the GPU check notebook, to reach the CausalLM fallback")
transformers.AutoModelForImageTextToText.from_pretrained = staticmethod(_blocked)
infer.load("e4")
print("FALLBACK CHECK DONE")
"""
'''

PREPARE = r'''
# ---- a folder laid out like the released model repo: examples/, e4/, e5/, pramaan_package/ ----------------------------
FAKE_INFER = """
import json
class Weight:
    def detach(self): return self
    def any(self): return True
class Model:
    lora_A = None
    def __init__(self, name): self.name = name
    def named_modules(self): return [("fake.q_proj", self)]
    def named_parameters(self): return [("fake.q_proj.lora_B.default.weight", Weight())]
    def get_base_model(self): return self
def load(adapter): return adapter, Model(adapter)
def answer(tok, model, question):
    for prompt, text in json.load(open("fake_answers.json", encoding="utf-8"))[model.name.upper()]:
        if prompt in question:
            return text
    return '<verdict>{"flags":[],"label_warnings":["LINALOOL"],"cannot_verify":["GLYCERIN"]}</verdict>'
"""
QS = WORK / "quickstart"
if QS.exists():
    shutil.rmtree(QS)
(QS / "examples").mkdir(parents=True)
(QS / "examples" / "infer.py").write_text(FAKE_INFER if FAKE else PAYLOAD["infer_py"], encoding="utf-8", newline="\n")
if not FAKE:
    for key in ("e4", "e5"):
        os.symlink(ei.ADAPTERS[key], QS / key, target_is_directory=True)

# The package is rebuilt from the attached pramaan-code plus the files it does not hold yet, and must equal the release
# wheel byte for byte.
SRC = WORK / "package_source"
for rel, text in PAYLOAD["package_files"].items():
    (SRC / rel).parent.mkdir(parents=True, exist_ok=True)
    (SRC / rel).write_bytes(text.encode("utf-8"))
spec = importlib.util.spec_from_file_location("release_package", SRC / "src/pramaan/release_package.py")
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)
for rel in [f"src/pramaan/{m}" for m in builder.MODULES] + list(builder.DATA):
    if rel not in PAYLOAD["package_files"]:
        (SRC / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(DATA / rel, SRC / rel)
wheel = builder.wheel_bytes(SRC)
if hashlib.sha256(wheel).hexdigest() != PAYLOAD["wheel"]["sha256"]:
    raise RuntimeError("STOP: the rebuilt package differs from the release wheel; rebuild this notebook")
(QS / "pramaan_package").mkdir()
(QS / "pramaan_package" / PAYLOAD["wheel"]["name"]).write_bytes(wheel)
print("package", PAYLOAD["wheel"]["name"], "sha256", PAYLOAD["wheel"]["sha256"])

QS_ENV = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", "HF_HUB_DISABLE_PROGRESS_BARS": "1"}
QS_ENV.pop("PYTHONPATH", None)                             # the quick start must find the INSTALLED package
if FAKE:
    import zipfile
    with zipfile.ZipFile(QS / "pramaan_package" / PAYLOAD["wheel"]["name"]) as z:
        z.extractall(QS / "site")
    QS_ENV["PYTHONPATH"] = str(QS / "site")
else:                                                      # the card's pip commands, as written
    print(CARD_SHELL)
    p = subprocess.run(["bash", "-ec", CARD_SHELL], cwd=QS, env=QS_ENV, capture_output=True, text=True)
    print((p.stdout + p.stderr)[-2500:])
    if p.returncode:
        problem(f"Part 1: the card's pip commands ended with exit code {p.returncode}")
    now = {n: version(n) for n in PACKAGES}
    if now != VERSIONS["used"]:
        print("the pip commands changed versions:", now)
        VERSIONS["used"] = now
'''

RUN = r'''
# ---- the card's code, then the same load / answer / certify_answer calls on 5 val_v1 items -----------------------------
VAL_IDS = __VAL_IDS__
VAL = {i["id"]: i for i in map(json.loads, (DATA / "data/processed/val_v1.jsonl").read_text(encoding="utf-8").splitlines())
       if i["id"] in VAL_IDS}
NO_GOLD = [{k: v for k, v in VAL[i].items() if k != "gold"} for i in VAL_IDS]       # the script never sees the gold answers
(QS / "val_items.json").write_text(json.dumps(NO_GOLD), encoding="utf-8")
if FAKE:
    (QS / "fake_answers.json").write_text(json.dumps({a: [[VAL[i]["prompt"], v["answers"][i]] for i in VAL_IDS]
                                                      for a, v in PAYLOAD["vllm"].items()}), encoding="utf-8")

AFTER_E4 = """

# ==== added by the GPU check notebook, not part of the card ====
import gc, json, time
print("QUICK START E4 answer:", text, flush=True)
_out = {"E4": {"quick_start": {"answer": text, "result": result}, "items": []}}
_items = json.load(open("val_items.json", encoding="utf-8"))

def _save():
    with open("answers.json", "w", encoding="utf-8") as f:
        json.dump(_out, f, ensure_ascii=False, indent=1)

def _run(arm, tok, model, ask):
    for it in _items:
        t = time.time()
        a = answer(tok, model, ask(it))
        took = round(time.time() - t, 1)
        r = certify_answer(a, it)
        _out[arm]["items"].append({"id": it["id"], "answer": a, "seconds": took, "result": r})
        print(f"\\n[{arm}] {it['id']} ({took}s)")
        print("  answer:   ", a)
        print("  certified:", r["certified"])
        print("  rejected: ", [c for c in r["claims"] if c[3]])
        print("  missed:   ", r["missed"], flush=True)
        _save()

def _free():
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except ImportError:
        pass

_run("E4", tok, model, lambda it: it["prompt"])
del tok, model
_free()

# ==== the card's E5 example, verbatim ====
"""
AFTER_E5 = """

# ==== added by the GPU check notebook, not part of the card ====
print("\\nQUICK START E5 answer:", text, flush=True)
_out["E5"] = {"quick_start": {"answer": text, "result": certify_answer(text, item)}, "items": []}
_free()
tok, model = load("e5")
_run("E5", tok, model, lambda it: eval_infer.user_message(it, "E5"))
print("\\nQUICK START DONE")
"""
WATCHED = f"WATCH = {not FAKE}\n"
(QS / "run_quickstart.py").write_text(WATCHED + 'LOADS_FILE = "loads.json"\n' + LOAD_CHECK + CARD_E4 + AFTER_E4 + CARD_E5 + AFTER_E5, encoding="utf-8")
(QS / "run_fallback.py").write_text(WATCHED + 'LOADS_FILE = "loads_fallback.json"\n' + LOAD_CHECK + FALLBACK, encoding="utf-8")

def stream(cmd, cwd, env, timeout_min):
    """Run in its own process, so its GPU memory is free afterwards; print the output as it comes."""
    p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         encoding="utf-8", errors="replace")
    timer = threading.Timer(timeout_min * 60, p.kill)
    timer.start()
    try:
        for line in p.stdout:
            print(line, end="")
    finally:
        timer.cancel()
    return p.wait()

t = time.time()
QS_EXIT = stream([sys.executable, "run_quickstart.py"], QS, QS_ENV, 45)
QS_SECONDS = round(time.time() - t)
print(f"\nexit code {QS_EXIT} after {QS_SECONDS}s")
if QS_EXIT:
    problem(f"Part 1: the quick start ended with exit code {QS_EXIT}; the traceback is above")

# examples/infer.py falls back to AutoModelForCausalLM when the ImageTextToText class does not load. Reach it on purpose.
FALLBACK_OK = None
if not FAKE:
    print("\n==== the CausalLM fallback ====")
    FALLBACK_OK = stream([sys.executable, "run_fallback.py"], QS, QS_ENV, 15) == 0
    if not FALLBACK_OK:                      # a finding about a path the answers above did not use: shown and recorded
        show(callout("<b>The CausalLM fallback of examples/infer.py does not work with this adapter</b> (error above). "
                     "The load table in the next section says which path the answers used.", "warn"))
'''

COMPARE = r'''
# ---- transformers + peft against the stored vLLM float16 answers -------------------------------------------------------
ANSWERS = json.loads((QS / "answers.json").read_text(encoding="utf-8")) if (QS / "answers.json").exists() else {}
def read_loads(name):
    return json.loads((QS / name).read_text(encoding="utf-8")) if (QS / name).exists() else []
LOADS, FALLBACK_LOADS = read_loads("loads.json"), read_loads("loads_fallback.json")
show(table(["load", "path that ran", "class", "modules with lora_A", "lora_B not zero", "first 3 adapter keys"],
           [[esc(r["adapter"]) + (" (forced fallback)" if k else ""), esc(r["path"]), esc(r["class"]), r["modules_with_lora_A"],
             f"{r['lora_B_not_zero']} / {r['lora_B_tensors']}", "<br>".join(map(esc, r["first_adapter_keys"]))]
            for k, rs in enumerate((LOADS, FALLBACK_LOADS)) for r in rs],
           "The card loads E4 and E5 once each; the 5-item run loads E5 once more. 0 modules, or only zeros in lora_B, stops the run."))
if len(LOADS) != 3 or not all(r["modules_with_lora_A"] and r["lora_B_not_zero"] for r in LOADS):
    problem(f"Part 1: {len(LOADS)} of 3 adapter loads were checked, or one has no LoRA weights")
ROWS = []
for arm, ref in PAYLOAD["vllm"].items():
    for r in ANSWERS.get(arm, {}).get("items", []):
        it, v, claims = VAL[r["id"]], ref["answers"][r["id"]], r["result"]["claims"]
        a, b = er.canonical_verdict(r["answer"], it), er.canonical_verdict(v, it)
        ROWS.append({"arm": arm, "id": r["id"], "parsed": a is not None, "same_verdict": a is not None and a == b,
                     "same_json": a is not None and parse_verdict(r["answer"]) == parse_verdict(v),
                     "same_text": r["answer"].strip() == v.strip(),
                     "confirmed": sum(c[3] is None for c in claims), "rejected": sum(c[3] is not None for c in claims),
                     "missed": len(r["result"]["missed"]), "seconds": r["seconds"]})
        if not ROWS[-1]["same_verdict"]:
            print(f"DIFFERENT: {arm} {r['id']}\n  transformers: {r['answer'][:1500]}\n  vLLM:         {v[:1500]}\n")
show(table(["arm · item", "parsed", "same verdict as vLLM", "same JSON (with rule IDs)", "same text", "confirmed", "rejected", "missed", "s"],
           [[f"{r['arm']} · {r['id']}", yes(r["parsed"]), yes(r["same_verdict"]), yes(r["same_json"]), yes(r["same_text"]),
             r["confirmed"], r["rejected"], r["missed"], r["seconds"]] for r in ROWS],
           "Same verdict: the same ingredients with the same verdicts, label declarations and cannot-verify names. "
           "Confirmed, rejected, missed: claims as counted by certify_answer."))
AGREE = {a: {k: sum(r[k] for r in ROWS if r["arm"] == a) for k in ("parsed", "same_verdict", "same_json", "same_text")}
            | {"items": sum(r["arm"] == a for r in ROWS)} for a in PAYLOAD["vllm"]}
show(cards([(f"{v['same_verdict']} / {v['items']}", f"same text: {v['same_text']} / {v['items']}", f"{a} verdicts equal to vLLM")
            for a, v in AGREE.items()]))
if len(ROWS) != 2 * len(VAL_IDS):
    problem(f"Part 1: {len(ROWS)} of {2 * len(VAL_IDS)} item answers were produced")
CARD_SHA = hashlib.sha256((CARD_SHELL + CARD_E4 + CARD_E5).encode("utf-8")).hexdigest()
QUICKSTART = {"fake": FAKE, "card_code_sha256": CARD_SHA, "exit_code": QS_EXIT, "seconds": QS_SECONDS, "versions": VERSIONS,
              "torchao": TORCHAO_FIX, "base_model": BASE_MODEL, "base_revision": BASE_REVISION, "agreement": AGREE, "rows": ROWS,
              "adapter_loads": LOADS, "fallback_ok": FALLBACK_OK, "fallback_loads": FALLBACK_LOADS,
              "vllm_predictions_sha256": {a: v["predictions_sha256"] for a, v in PAYLOAD["vllm"].items()}, "answers": ANSWERS}
(WORK / "quickstart_check.json").write_text(json.dumps(QUICKSTART, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
'''

FP32 = r'''
# ---- pramaan.run_eval's own float32 worker, started the way run_eval.evaluate starts it --------------------------------
CHECK = WORK / "fp32_check"
if CHECK.exists():
    shutil.rmtree(CHECK)
ITEM_FILES = {"val": DATA / "data/processed/val_v1.jsonl", "test": DATASETS[TEST_DATASET] / "test_v1.jsonl"}

def lines_by_id(path, ids):
    """The lines of the ids asked for; a line that does not name one of them is skipped without being parsed."""
    found = {}
    with open(path, "rb") as f:
        for line in f:
            if any(f'"{i}"'.encode() in line for i in ids):
                i = json.loads(line)["id"]
                if i in ids:
                    found[i] = line.rstrip(b"\r\n") + b"\n"
    if set(found) != set(ids):
        raise RuntimeError(f"{path}: not found: {sorted(set(ids) - set(found))}")
    return [found[i] for i in ids]

for split in ("test", "val"):
    todo = [s for s in PAYLOAD["sentinels"] if s["split"] == split]
    pred_dir, items_path = CHECK / split, CHECK / f"items_{split}.jsonl"
    pred_dir.mkdir(parents=True)
    items_path.write_bytes(b"".join(lines_by_id(ITEM_FILES[split], [s["id"] for s in todo])))
    items_sha = sha256_file(items_path)
    for s in todo:
        weights = ei.ADAPTERS[ei.ARMS[s["arm"]]["adapter"]] / "adapter_model.safetensors"
        if sha256_file(weights) != s["meta"]["adapter_sha256"]:
            raise RuntimeError(f"{s['arm']}: the attached adapter is not the one the float16 answer came from")
        record = rv.pred_path(pred_dir, s["arm"])
        record.write_bytes(s["record_line"].encode("utf-8"))          # the stored float16 answer, byte for byte
        full = {k: s["meta"].get(k) for k in ("predictions_sha256", "dataset_sha256")}
        meta = {**s["meta"], "predictions_sha256": sha256_file(record), "dataset_sha256": items_sha, "excerpt_of": full}
        record.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    job = {"tag": "hf-fp32", "log": CHECK / "logs" / f"{split}.log", "env": rv._env(DATA, None if FAKE else "0,1"),
           "cmd": rv._cmd("worker", "--tag", "hf-fp32", "--engine", "hf", "--dtype", "float32",
                          "--batch-size", str(rv.HF_FALLBACK_BATCH), "--arms", "", "--check-arms", ",".join(s["arm"] for s in todo),
                          "--items", str(items_path), "--items-sha", items_sha, "--out-dir", str(pred_dir),
                          "--base-model", str(LOCAL_BASE), "--base-repo", BASE_MODEL, "--base-revision", BASE_REVISION,
                          "--max-model-len", str(rv.MAX_MODEL_LEN), *(["--fake"] if FAKE else []))}
    print(f"== {split}: " + ", ".join(f"{s['arm']} {s['id']}" for s in todo))
    print("exit codes:", rv.run_jobs([job], timeout_min=60))
'''

RECORD = r'''
# ---- one entry per pending check ----------------------------------------------------------------------------------------
CHECKS, ARM_STATUS = [], {}
for s in PAYLOAD["sentinels"]:
    pred_dir, arm, entry = CHECK / s["split"], s["arm"], s["pending_entry"]
    row = {"split": s["split"], "arm": arm, "id": s["id"], "float16_repeats": True, "float32_repeats": None,
           "verdict": "check did not run", "fp16_predictions_sha256": entry["predictions_sha256"]}
    reports = sorted(pred_dir.glob(f"{arm}.repeat-check.*.json"))
    if len(reports) == 1:
        rep = json.loads(reports[0].read_text(encoding="utf-8"))          # the file run_eval.repeat_check writes
        row.update(float32_repeats=s["id"] in rep["fp32_repeats"], verdict=rep["verdict"], reasons=rep["reasons"],
                   seconds=rep["seconds"], n_output_tokens=rep["outputs"][0]["n_output_tokens"],
                   report=reports[0].relative_to(WORK).as_posix(), report_sha256=sha256_file(reports[0]))
        # the arm's status as run_eval.evaluate records it, with the SHA-256 of the FULL float16 predictions file
        kept = {"engine": entry["engine"], "dtype": entry["dtype"], "predictions_sha256": entry["predictions_sha256"],
                "seconds": entry.get("seconds")}
        ARM_STATUS.setdefault(s["split"], {})[arm] = (
            {"status": "ok", **kept, "gate_notes": rep["reasons"], "history": [entry]} if rep["verdict"] == "passed" else
            {"status": "gate_failed", **kept, "reason": "; ".join(rep["reasons"]), "history": [entry]})
    else:
        status_file = pred_dir / "status_hf-fp32.json"
        status = json.loads(status_file.read_text(encoding="utf-8")) if status_file.exists() else {}
        row["reasons"] = [(status.get(arm) or {}).get("reason") or f"no report; see fp32_check/logs/{s['split']}.log"]
        problem(f"Part 2: {arm} {s['id']}: the float32 check did not run: {row['reasons'][0]}")
    CHECKS.append(row)
FP32_OUT = {"fake": FAKE, "repetition_rule": rv.REPETITION_RULE, "prompt_builder": ei.PROMPT_BUILDER_VERSION,
            "base_model": BASE_MODEL, "base_revision": BASE_REVISION, "versions": VERSIONS, "torchao": TORCHAO_FIX,
            "code_manifest_sha256": sha256_file(DATA / "MANIFEST.json"), "checks": CHECKS, "arm_status": ARM_STATUS}
(WORK / "fp32_repeat_checks.json").write_text(json.dumps(FP32_OUT, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
show(table(["arm · item", "repeats in float16", "repeats in float32", "verdict of the check", "tokens", "s"],
           [[f"{c['arm']} · {c['id']}", yes(True), yes(c["float32_repeats"]), c["verdict"], c.get("n_output_tokens", "–"),
             c.get("seconds", "–")] for c in CHECKS],
           "passed: the item repeats in float32 too, so the repetition is the model's behaviour and the float16 answers stand. "
           "failed: it repeats in float16 only, so the gate rejects that arm's float16 answers."))
'''

SUMMARY = r'''
for p in (CHECK / "items_test.jsonl", QS / "e4", QS / "e5"):          # no test item and no adapter in the output folder
    if p.is_symlink() or p.is_file():
        p.unlink()
shutil.rmtree(SRC, ignore_errors=True)
QS_OK = QS_EXIT == 0 and len(ROWS) == 2 * len(VAL_IDS) and not any(p.startswith("Part 1") for p in PROBLEMS)
show(cards([("ran" if QS_OK else "FAILED", f"torchao: {TORCHAO_FIX}", "Quick start as written"),
            (f"{sum(r['same_verdict'] for r in ROWS)} / {len(ROWS)}", "transformers + peft vs vLLM", "Same verdict"),
            (f"{sum(c['float32_repeats'] is True for c in CHECKS)} / {len(CHECKS)}", "items that repeated in float16", "Also repeat in float32")]))
for name in ("quickstart_check.json", "fp32_repeat_checks.json"):
    print(f"{name}  sha256 {sha256_file(WORK / name)}")
print(f"total {(time.time() - T0) / 60:.1f} min" + ("  (FAKE engine: not a result)" if FAKE else ""))
if PROBLEMS:
    raise RuntimeError("GPU CHECKS FAILED: " + " | ".join(PROBLEMS))
print("GPU CHECKS DONE")
'''


def fill(text: str, **values: str) -> str:
    for k, v in values.items():
        if text.count(f"__{k}__") != 1:
            raise SystemExit(f"placeholder __{k}__ must occur exactly once")
        text = text.replace(f"__{k}__", v)
    return text


def build_cells() -> list[dict]:
    qs, data, base = quick_start(CARD.read_text(encoding="utf-8")), json.dumps(payload()), R.base_identity(ROOT)
    if '"""' in data:                                                     # ASCII JSON goes into a raw string
        raise SystemExit('the payload holds """ and cannot be embedded')
    helpers = re.findall(r"(?ms)^def (?:esc|table|cards|callout)\(.*?(?=^def |\Z)", RN.HELPERS)
    if len(helpers) != 4:
        raise SystemExit("build_results_notebook.HELPERS: esc / table / cards / callout not found")
    hidden = code(fill(PAYLOAD, PAYLOAD=data))
    hidden["metadata"] = {"_kg_hide-input": True}
    part1 = ("The three blocks below are copied from the model card when this notebook is built. They run in their own process, "
             "in a folder laid out like the released repo, with the installed package. Then E4 and E5 answer 5 val_v1 items "
             "through the same functions.")
    part2 = ("In float16 each of these answers repeated a 20-token span more than 5 times. `run_eval.repeat_check` generates the "
             "same item in float32. If it repeats there too, the repetition is the model's behaviour. Only the two named test "
             "items are read, by id.")
    return [md(HERO), md(TOC_MD),
            heading(*SECTIONS[0], "Stops here without two GPUs."), code(fill(GPU, TRANSFORMERS=EVAL_TRANSFORMERS)),
            heading(*SECTIONS[1], "Every attached file is checked against its SHA-256."),
            code(fill(INPUTS, BASE_MODEL=base["base_model"], BASE_REVISION=base["base_revision"], DISCOVER=DISCOVER.strip("\n"))),
            code(fill(LOOK, HEAD=HEAD, CARD_BG=CARD_BG, CARD_BORDER=CARD_BORDER, HELPERS="".join(helpers))), hidden, code(BASE),
            heading(*SECTIONS[2], part1), code(fill(CARD_CODE, SHELL=qs["shell"], E4=qs["e4"], E5=qs["e5"])), code(LOAD_CHECK), code(PREPARE),
            code(fill(RUN, VAL_IDS=json.dumps(list(VAL_IDS)))),
            heading(*SECTIONS[3], "The vLLM answers are the stored float16 val_v1 predictions of the evaluation."), code(COMPARE),
            heading(*SECTIONS[4], part2), code(FP32), code(RECORD), heading(*SECTIONS[5]), code(SUMMARY)]


STEPS = """Kaggle steps
1. Code > New Notebook > File > Import Notebook: kaggle/notebooks/pramaan_gpu_checks.ipynb (keep it private)
2. Add Input, all four: pramaan-code, pramaan-adapters, pramaan-adapters-e5, pramaan-test
3. Settings: Accelerator GPU T4 x2; Internet On. No secret is needed.
4. Save Version > Save & Run All. The last printed line must be: GPU CHECKS DONE
5. From the output, download quickstart_check.json, fp32_repeat_checks.json and the folder fp32_check/"""


def main() -> int:
    if OUT.exists():
        print(f"refused: {OUT.name} was run on 17 Dec 2026 and is kept as it was; move it away to build a new one", file=sys.stderr)
        return 1
    write_notebook(OUT, build_cells())
    low, high, why = estimate()
    print(f"run-time estimate on Kaggle: {low} to {high} min")
    print("".join(f"  - {w}\n" for w in why))
    for p in (OUT, Path(__file__).resolve(), ROOT / "tests" / "test_gpu_checks.py"):
        print(f"{sha(p.read_bytes()) if p.exists() else 'missing':64}  {p.relative_to(ROOT).as_posix()}")
    print("\n" + STEPS + "\n\nNOT YET RUN ON A GPU")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
