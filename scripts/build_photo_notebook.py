"""Write kaggle/notebooks/pramaan_photo.ipynb: from a photo of a cosmetic label to a checked verdict, in two stages.

Usage: python scripts/build_photo_notebook.py          (CPU; the notebook itself needs Kaggle's GPU T4 x2 and the internet)

Post-hoc, added in v1.2 (18 Dec 2026). STATUS: not run on Kaggle yet. The code was only tried locally with a stand-in model.
Stage 1, read   the base model Qwen3.5-4B, without an adapter, copies the ingredient list from each photo.
Stage 2, check  public retrieval finds the rule rows, adapter E5 answers, and the verifier sorts every claim. The cells come
                from scripts/build_try_notebook.py. E5 is put on the same base model as in examples/infer.py, with the
                check that its lora_B weights are not all zero. E5 also answers the typed true text, for comparison.
The package steps are those of scripts/build_gpu_checks.py, which ran on Kaggle on 17 Dec 2026.
Datasets: pramaan-code, pramaan-eu-cosmetic-rules and the private pramaan-photos-demo. It never reads test_v1.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import build_gpu_checks as G  # noqa: E402
import build_results_notebook as B  # noqa: E402
import build_try_notebook as T  # noqa: E402

OUT = T.NOTEBOOK_DIR / "pramaan_photo.ipynb"
OWNER = "suchitayerramsetty"
METADATA = {"id": f"{OWNER}/pramaan-photo", "title": "Pramaan photo", "code_file": OUT.name, "language": "python", "kernel_type": "notebook",
            "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
            "dataset_sources": [f"{OWNER}/{s}" for s in ("pramaan-code", "pramaan-eu-cosmetic-rules", "pramaan-photos-demo")],
            "competition_sources": [], "kernel_sources": [], "model_sources": []}
CARRIED = ("scripts/photo_lib.py", "src/pramaan/retrieve_public.py", "data/curation/synonyms_public_v1.json")

HERO = B.hero("From a label photo to a verdict", "Qwen3.5-4B reads the ingredient list, adapter E5 answers, and a rule verifier checks every claim.",
              ("Try notebook", B.TRY_NB))
INTRO = f"""
<div style="font-family:{B.FONT};font-size:15px;line-height:1.6;color:{B.NAVY};max-width:760px;">
<p><b>What happens here.</b> The base model Qwen3.5-4B reads the ingredient list from a photo. A simple public name match finds the EU rule rows. Adapter E5 answers, and the verifier sorts each claim into confirmed, needs a check or rejected.</p>
<p><b>How we measure it.</b> The true list of every photo was typed by hand. We count the names that were read correctly, and we compare the verdict from the photo with the verdict from the typed text.</p>
<p><b>What it cannot show.</b> These are a few photos of our own products. The page gives counts and no percentages, and it is not a benchmark. We did not train the model on photos.</p>
<p>Post-hoc, added in v1.2 (18 Dec 2026).</p>
</div>
"""

CONFIG = r'''
import os, sys, json, hashlib, shutil, time, subprocess, importlib.util
from pathlib import Path
ARM = "E5"
BASE_MODEL, BASE_REVISION = "Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
MAX_SIDES = (2048, 1536, 1024)                # longest side of a photo in pixels; a smaller one is tried when the memory is full
READ_TOKENS = 1024
PRODUCTS = []
'''

PHOTOS = r'''
# ---- the photos, the typed truth and the code this notebook carries ----------------------------------------------------
PHOTO_DIR = one_folder("the photos", "pramaan-photos-demo", [m.parent for m in sorted(INPUT_ROOT.rglob("photos_manifest.json"))])
PHOTO_FILES = json.loads((PHOTO_DIR / "photos_manifest.json").read_text(encoding="utf-8"))["files"]
check_files(PHOTO_DIR, PHOTO_FILES, "pramaan-photos-demo")
check_files(RULES, {f["dest"]: f["sha256"] for f in json.loads((RULES / "RELEASE_MANIFEST.json").read_text(encoding="utf-8"))["files"]
                    if f["dest"] in ("data/interim/rules_eu_v1.csv", "examples/infer.py")}, "pramaan-eu-cosmetic-rules, rules and infer.py")
TRUTH = json.loads((PHOTO_DIR / "truth.json").read_text(encoding="utf-8"))["photos"]
CARRIED = __CARRIED__
if {n: hashlib.sha256(t.encode("utf-8")).hexdigest() for n, t in CARRIED.items()} != __SUMS__:
    stop("the code carried in this notebook was changed")
PUBLIC_DIR = WORK / "public_retrieval"
for rel, text in CARRIED.items():
    (PUBLIC_DIR / rel).parent.mkdir(parents=True, exist_ok=True)
    (PUBLIC_DIR / rel).write_bytes(text.encode("utf-8"))
(PUBLIC_DIR / "data/interim").mkdir(parents=True, exist_ok=True)
shutil.copyfile(RULES / "data/interim/rules_eu_v1.csv", PUBLIC_DIR / "data/interim/rules_eu_v1.csv")


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


photo_lib = load_module("photo_lib", PUBLIC_DIR / "scripts/photo_lib.py")
public = load_module("retrieve_public", PUBLIC_DIR / "src/pramaan/retrieve_public.py")
from pramaan import eval_infer as ei, verifier as V
print(f"{len(TRUTH)} photos with a typed list")
'''

BASE = r'''
# ---- the base model at the pinned commit, loaded once for both stages --------------------------------------------------
if not FAKE:
    infer = load_module("infer", RULES / "examples/infer.py")
    import torch
    from huggingface_hub import snapshot_download
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor, AutoTokenizer
    if (infer.BASE_MODEL, infer.BASE_REVISION) != (BASE_MODEL, BASE_REVISION):
        stop("examples/infer.py names another base model")
    t = time.time()
    LOCAL_BASE = snapshot_download(BASE_MODEL, revision=BASE_REVISION, allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt"])
    TOK, PROC = AutoTokenizer.from_pretrained(LOCAL_BASE), AutoProcessor.from_pretrained(LOCAL_BASE)

    def load_base(dtype):
        m = AutoModelForImageTextToText.from_pretrained(LOCAL_BASE, dtype=dtype, device_map="auto")
        m.eval()
        return m

    DTYPE = torch.float16
    MODEL = load_base(DTYPE)
    print(f"{type(MODEL).__name__} loaded in {time.time() - t:.0f}s")
'''

READ = r'''
# ---- stage 1, the base model without an adapter copies the list from each photo -----------------------------------------
def read_photo(path, side):
    im = Image.open(path).convert("RGB")
    im.thumbnail((side, side))
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": photo_lib.READ_PROMPT}]}]
    prompt = PROC.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    if not prompt.endswith(ei.THINK_OFF_PREFIX) or prompt.count("<|image_pad|>") != 1:
        stop("the chat template did not give the prompt with one image and thinking off")
    enc = PROC(text=[prompt], images=[im], return_tensors="pt").to(MODEL.get_input_embeddings().weight.device)
    with torch.no_grad():
        if not bool(torch.isfinite(MODEL(**enc, logits_to_keep=1).logits.float()).all()):
            raise FloatingPointError("float16 gave numbers that are not finite")
        out = MODEL.generate(**enc, do_sample=False, max_new_tokens=READ_TOKENS, eos_token_id=TOK.convert_tokens_to_ids("<|im_end|>"))
    ids = out[0, enc["input_ids"].shape[1]:]
    return TOK.decode(ids, skip_special_tokens=True), len(ids) >= READ_TOKENS, im.size


def read_with_fallbacks(path):
    global MODEL, DTYPE
    sides = list(MAX_SIDES)
    while sides:
        try:
            return read_photo(path, sides[0])
        except torch.cuda.OutOfMemoryError:
            print(f"{path.name}: the memory is full at {sides[0]} pixels")
            sides.pop(0)
        except FloatingPointError as e:
            if DTYPE == torch.float32:
                raise
            print(f"{path.name}: {e}, loading the model in float32")
            MODEL, DTYPE = None, torch.float32
        torch.cuda.empty_cache()
        if MODEL is None:
            MODEL = load_base(DTYPE)
    stop(f"{path.name} does not fit into the memory")


READ = []
for name in sorted(TRUTH):
    t = time.time()
    if FAKE:                                  # stand-in: the true list without its last name
        raw, cut, size = f"INGREDIENTS: {', '.join(V.parse_inci(TRUTH[name]['ingredients'])[:-1])}\nPRODUCT TYPE: {TRUTH[name]['product']}", False, (0, 0)
    else:
        raw, cut, size = read_with_fallbacks(PHOTO_DIR / name)
    r = photo_lib.parse_reading(raw)
    if cut:
        r["problems"].append("the reading hit the length limit and was cut off")
    kind, shown = photo_lib.product_type(r["product"])
    READ.append({"photo": name, "raw": raw, "reading": r, "product_type": kind, "product_type_shown": shown, "pixels": list(size), "seconds": round(time.time() - t, 1)})
    print(f"{name}: {len(V.parse_inci(r['ingredients']))} names in {READ[-1]['seconds']}s. {'; '.join(r['problems'])}\n{raw}\n")

# every reading becomes a product for the cells of the Try notebook, followed by the typed list of the same photo
SLOTS = []
for r in READ:
    if V.parse_inci(r["reading"]["ingredients"]):
        SLOTS.append((r["photo"], "from_photo"))
        PRODUCTS.append({"ingredients": r["reading"]["ingredients"], "product_type": r["product_type"], "product": r["reading"]["product"] or "cosmetic product"})
    SLOTS.append((r["photo"], "from_truth"))
    PRODUCTS.append(dict(TRUTH[r["photo"]]))
'''

ANSWER = r'''
# ---- stage 2, public retrieval finds the rule rows and E5 answers -------------------------------------------------------
if not FAKE:
    from peft import PeftModel
    MODEL = PeftModel.from_pretrained(MODEL, str(RULES / PREFIX))
    if not any("lora_B" in name and p.device.type != "meta" and bool(p.detach().any()) for name, p in MODEL.named_parameters()):
        stop("the adapter E5 was not applied, because no lora_B weight is different from zero")
    MODEL.eval()
ANSWERS, ROWS = {}, {}
for x in TRY:
    item, t = x["item"], time.time()
    context, ROWS[item["id"]] = photo_lib.public_context(item["inci_text"], public, ei, V)
    message = f"{context}\n\nQuestion:\n{item['prompt'].strip()}"
    if FAKE:
        g = item["gold_full"]
        verdict = {"flags": [{k: f[k] for k in ("inci", "rule_id", "verdict")} for f in g["flags"]],
                   "label_warnings": list(dict.fromkeys(w["inci"] for w in g["label_warnings"])), "cannot_verify": g["cannot_verify"]}
        text, full = f"<verdict>{json.dumps(verdict)}</verdict>", False
    else:
        if infer.render(message) != ei.render_chat(message, ei.ARMS[ARM]["system"], []):
            stop("examples/infer.py and the evaluation code build different prompts")
        text = infer.answer(TOK, MODEL, message)
        full = len(TOK(text, add_special_tokens=False)["input_ids"]) >= infer.MAX_NEW_TOKENS - 1
    ANSWERS[item["id"]] = {"text": text, "finish_reason": "length" if full else "stop"}
    print(f"{item['id']}: {len(ROWS[item['id']]['rows'])} rule rows, answered in {time.time() - t:.0f}s")
'''

MEASURE = r'''
# ---- how well it worked, in counts ---------------------------------------------------------------------------------------
import base64, io
from importlib import metadata
by_photo = {r["photo"]: r for r in READ}
for (name, slot), result, x in zip(SLOTS, RESULTS, TRY):
    by_photo[name][slot] = json.loads(json.dumps({k: result[k] for k in ("parsed", "claims", "certified", "needs_check", "added", "verifier", "model_text", "item")}))
    by_photo[name][slot]["rule_rows"] = ROWS[x["item"]["id"]]
SCORES = [photo_lib.score_photo(r, TRUTH[r["photo"]], V) for r in READ]
TOTAL = photo_lib.totals(SCORES)


def thumb(path):
    from PIL import Image
    im, b = Image.open(path).convert("RGB"), io.BytesIO()
    im.thumbnail((360, 360))
    im.save(b, "JPEG", quality=80)
    return f"<img alt='{esc(path.name)}' style='max-width:180px;border-radius:8px' src='data:image/jpeg;base64,{base64.b64encode(b.getvalue()).decode()}'>"


def version(n):
    try:
        return metadata.version(n)
    except metadata.PackageNotFoundError:
        return None


yes = lambda b: "yes" if b else "no"
show(CSS + "<div class='pt'>" + (NOTE("<b>FAKE ENGINE.</b> No model was run, and these counts mean nothing.") if FAKE else "")
     + f"<h2>{TOTAL['matched']} of {TOTAL['true_names']} names were read correctly, and {TOTAL['same_model_verdict']} of {TOTAL['photos']} photos gave the same verdict as the typed text</h2>"
     + table(["Photo", "Read from the photo", "Names right, on the label, read", "Missed", "Not on the label", "Same E5 verdict", "Same verifier answer"],
             [[thumb(PHOTO_DIR / s["photo"]), esc(by_photo[s["photo"]]["reading"]["ingredients"]) or "nothing", f"{s['matched']}, {s['true_names']}, {s['read_names']}",
               esc(", ".join(s["missed"])) or "none", esc(", ".join(s["extra"])) or "none", yes(s["same_model_verdict"]), yes(s["same_verifier_verdict"])] for s in SCORES])
     + "<div class='card'>These are counts for a few photos of our own products. They are no estimate for other labels. Two names count as the same after the parsing and "
       "normalisation of our name resolver. The verdict is the same when every claim of E5 lands in the same group and the verifier adds the same points.</div></div>")
OUT = {"fake": FAKE, "model": f"{BASE_MODEL}@{BASE_REVISION} reads, with adapter {ARM} it answers", "dtype": "fake" if FAKE else str(DTYPE),
       "prompt": photo_lib.READ_PROMPT, "read_tokens": READ_TOKENS, "versions": {n: version(n) for n in ("transformers", "peft", "torch", "torchao")}, "truth": TRUTH,
       "photos_sha256": {n: s for n, s in PHOTO_FILES.items() if n.endswith(".jpg")}, "photos": READ, "scores": SCORES, "totals": TOTAL}
(WORK / "photo_results.json").write_text(json.dumps(OUT, indent=1, ensure_ascii=False), encoding="utf-8")
(WORK / "try_results.json").unlink(missing_ok=True)
shutil.rmtree(PUBLIC_DIR, ignore_errors=True)
print("wrote photo_results.json. Download it into results/photo_demo/")
'''


def build_cells() -> list[dict]:
    carried = {rel: (ROOT / rel).read_bytes().decode("utf-8") for rel in CARRIED}
    sums = {rel: hashlib.sha256(t.encode("utf-8")).hexdigest() for rel, t in carried.items()}
    photos = PHOTOS.replace("__SUMS__", repr(sums)).replace("__CARRIED__", repr(carried))
    gpu = G.GPU.replace("__TRANSFORMERS__", G.EVAL_TRANSFORMERS).replace("The float32 check needs two", "This notebook needs two")
    show = next("".join(c["source"]) for c in T.build_cells() if c["cell_type"] == "code" and "def group(name, color" in "".join(c["source"]))
    c, m = B.code, B.md
    return [m(HERO), m(INTRO), c(gpu), c(CONFIG), c(T.DISCOVER), c(photos), m("## 1 The base model reads the photo"), c(BASE), c(READ),
            m("## 2 Public retrieval finds the rules and E5 answers"), c(T.ITEMS), c(ANSWER), m("## 3 The verifier sorts every claim"),
            m("Every photo appears twice, first with the list that was read and then with the typed list."), c(T.CERTIFY), c(show),
            m("## 4 What was read and what changed"), c(MEASURE)]


def main() -> int:
    B.write_notebook(OUT, build_cells())
    print(f"wrote {OUT} (sha256 {hashlib.sha256(OUT.read_bytes()).hexdigest()})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
