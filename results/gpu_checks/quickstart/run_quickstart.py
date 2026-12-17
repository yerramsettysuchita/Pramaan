WATCH = True
LOADS_FILE = "loads.json"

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

import sys
sys.path.insert(0, "examples")
from infer import load, answer                      # examples/infer.py
from pramaan.certify_text import certify_answer     # pramaan_package/

inci = "AQUA, GLYCERIN, HYDROQUINONE, LINALOOL"
item = {"inci_text": inci, "product_type": "leave_on", "product_context": "face cream"}
question = (f"I'm checking a leave-on product (face cream). Ingredients: {inci}. Is everything allowed in the EU? "
            "Flag any prohibited or restricted ingredient, any required label declaration, and any name you cannot verify.")

tok, model = load("e4")                             # downloads the base model; a GPU is recommended
text = answer(tok, model, question)

result = certify_answer(text, item)                 # checks every claim against the rule table; no model needed
print("certified:", result["certified"])            # the confirmed claims, or None if the answer has no valid block
print("to check: ", result["needs_check"])          # not refuted: the verifier cannot decide. Never read these as allowed
print("rejected: ", [c for c in result["claims"] if c[3]])      # (kind, ingredient, detail, reason), with the ones to check
print("added:    ", result["added"])                # required by the rule table, not said by the model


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
        print(f"\n[{arm}] {it['id']} ({took}s)")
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
from pramaan import eval_infer
text = answer(*load("e5"), eval_infer.user_message({**item, "prompt": question}, "E5"))


# ==== added by the GPU check notebook, not part of the card ====
print("\nQUICK START E5 answer:", text, flush=True)
_out["E5"] = {"quick_start": {"answer": text, "result": certify_answer(text, item)}, "items": []}
_free()
tok, model = load("e5")
_run("E5", tok, model, lambda it: eval_infer.user_message(it, "E5"))
print("\nQUICK START DONE")
