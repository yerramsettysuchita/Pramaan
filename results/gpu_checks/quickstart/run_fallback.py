WATCH = True
LOADS_FILE = "loads_fallback.json"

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


# ==== force the second path of examples/infer.py: AutoModelForCausalLM ====
import transformers
def _blocked(*args, **kwargs):
    raise ValueError("blocked by the GPU check notebook, to reach the CausalLM fallback")
transformers.AutoModelForImageTextToText.from_pretrained = staticmethod(_blocked)
infer.load("e4")
print("FALLBACK CHECK DONE")
