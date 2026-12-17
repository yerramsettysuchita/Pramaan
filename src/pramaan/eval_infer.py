"""Inference for the evaluation arms: one prompt builder, greedy decoding, vLLM (with a transformers fallback).

Prompt rendering
  Every arm goes through build_prompt(). The rendering is the E3 artifact's chat template
  (models/e3_v1/adapter/chat_template.jinja) applied to [optional system, user] with
  add_generation_prompt=True and enable_thinking=False, written out by hand so it does not depend on a
  jinja runtime:
      [<|im_start|>system\\n{system}<|im_end|>\\n]<|im_start|>user\\n{user}<|im_end|>\\n<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n
  For a single-turn [user, assistant] conversation the same template renders the assistant turn as
  "<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n{completion}<|im_end|>", so the generation prompt with
  thinking off is exactly the prefix the E3 completions were trained after. (Assumes AutoScientist's "chat"
  data format applied this template with no system message; the notebook re-checks the string against
  tokenizer.apply_chat_template on the artifact template.) Content is trimmed, as the template does.

Arms (ARMS)
  E0  base model, zero-shot. The base model has never seen the answer schema, so its system message states
      the schema (FORMAT_SPEC); no examples.
  E1  base model + FORMAT_SPEC + the rule rows for every input INCI name that our name index resolves,
      inserted before the question in the fixed format of rule_context(). This is ORACLE retrieval: the
      lookup is the same resolver the gold answers were computed with, so retrieval recall and name
      normalisation are perfect by construction. It measures what a model does with the right rows in hand,
      not a deployable retriever.
  E0-3shot  E0's system message plus 3 fixed worked examples from s0_train (one T1, one T2, one T5; row_ids in
      data/processed/fewshot_e0_v1.json), given as earlier user/assistant turns, identical for every item.
      Earlier assistant turns render as "<|im_start|>assistant\n{completion}<|im_end|>" (the template only adds
      <think> blocks after the last user turn). The examples are training rows, so they share no prompt,
      product or T2 ingredient+concentration with val_v1 / test_v1.
  E3  base model + the E3 LoRA adapter, user message only (exactly the training rendering).
  S0 / E2 / E4  base model + that arm's LoRA adapter, user message only, exactly as E3 (same recipe, same base
      model; only the training data differs). Each adapter has its own LoRA id (adapter_int_id).
  E5  base model + the E5 LoRA adapter: E1's user message (oracle rule rows + "Question:" + the question) with NO
      system message. E5 was trained on e3_train rows rendered with build_prompt(row, "E5") itself and the same
      certified completions as E3 (scripts/build_e5.py), so its training prefix is exactly its inference prompt.
      Its adapter ships in its own dataset (pramaan-adapters-e5): PRAMAAN_ADAPTERS_E5_ROOT names that folder.

Decoding: greedy (temperature 0), max_new_tokens 2048 for every arm (one constant, also for later arms),
stop at <|im_end|>, seed 0. Generation itself runs in subprocesses (pramaan.run_eval: vLLM float16 data
parallel on both GPUs, fp16 sanity gate, transformers float32 fallback).
Tokenizer per arm (TOKENIZER_POLICY): the engines are given token IDs, never strings to tokenize.
  adapter arms (E2, E3, E4, S0, ...): the adapter's own training tokenizer, <adapter>/tokenizer.json, loaded with
      tokenizers.Tokenizer.from_file. The adapters were trained under transformers 5.13.0, whose AutoTokenizer
      gave exactly this file (pre-tokenizer \\p{L}+); transformers >= 5.18 loads Qwen3_5Tokenizer for the base model
      ([\\p{L}\\p{M}]+), which splits Hindi / Telugu combining marks differently.
  base arms (E0, E0-3shot, E1): AutoTokenizer.from_pretrained(<base model>), which is what vLLM itself loads.
  arm_tokenizer() names the choice; pramaan.run_eval.ArmTokenizers builds the encoders.
tokenizer_mismatches() counts rendered texts whose token IDs differ between two encoders.
Outputs: predictions jsonl (one record per item: id, arm, task, text, finish_reason, n_output_tokens,
parse_status, had_think) and a .meta.json beside it with the run settings and the predictions' SHA-256.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from pramaan.rules import ROOT
from pramaan.score import parse_verdict
from pramaan.verifier import limit_text, load_data, parse_inci, resolve_ingredients

PROMPT_BUILDER_VERSION = "pramaan-prompt-v2"   # v2: E0-3shot (multi-turn); single-turn strings unchanged
MAX_NEW_TOKENS = 2048                  # every arm (E0, E0-3shot, E1, E2, E3, later S0/E4/E5)
STOP = ["<|im_end|>"]
THINK_OFF_PREFIX = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
# Adapters live under <root>/models/<key>_v1/adapter. <root> is the repo (or the packaged code dataset) unless
# PRAMAAN_ADAPTERS_ROOT names another folder: on Kaggle the adapters are a separate dataset (pramaan-adapters),
# and the notebook sets this variable before importing pramaan, so the worker subprocesses inherit it.
ADAPTERS_ROOT = Path(os.environ["PRAMAAN_ADAPTERS_ROOT"]) if os.environ.get("PRAMAAN_ADAPTERS_ROOT") else ROOT
E3_ADAPTER_DIR = ADAPTERS_ROOT / "models" / "e3_v1" / "adapter"
FEWSHOT_JSON = ROOT / "data" / "processed" / "fewshot_e0_v1.json"

FORMAT_SPEC = (
    "You check cosmetic ingredient lists against the EU Cosmetics Regulation (EC) No 1223/2009, Annexes II to VI.\n"
    "Answer with one <verdict>...</verdict> block holding a single-line JSON object, then at most two sentences "
    "of explanation.\n"
    'JSON schema: {"flags":[{"inci":"<ingredient as written in the list>","rule_id":"EU-<annex>-<entry>",'
    '"verdict":"<verdict>"}],"label_warnings":["<fragrance allergen that must be declared on the label>"],'
    '"cannot_verify":["<name that is not in the EU ingredient glossary>"]}\n'
    "verdict is one of: not_allowed, over_limit, not_allowed_for_product_type, within_limit, check_limit, "
    "check_scope.\n"
    "Use empty lists when nothing applies."
)

ARMS = {
    "E0": {"adapter": None, "system": FORMAT_SPEC, "retrieval": False,
           "note": "base model, zero-shot (schema stated in the system message)"},
    "E0-3shot": {"adapter": None, "system": FORMAT_SPEC, "retrieval": False, "shots": FEWSHOT_JSON,
                 "note": "base model + schema + 3 fixed s0_train examples (T1, T2, T5)"},
    "E1": {"adapter": None, "system": FORMAT_SPEC, "retrieval": True,
           "note": "base model + oracle rule-row retrieval (our name index; same resolver as gold)"},
    "E3": {"adapter": "e3", "system": None, "retrieval": False,
           "note": "base model + E3 LoRA adapter (training rendering, no system message)"},
    # same recipe as E3 (hparams_fixed_v1.json, Qwen/Qwen3.5-4B); only the training data differs
    "S0": {"adapter": "s0", "system": None, "retrieval": False,
           "note": "base model + S0 LoRA adapter (seed prompts + gold verdict + template explanation, no Adaption)"},
    "E2": {"adapter": "e2", "system": None, "retrieval": False,
           "note": "base model + E2 LoRA adapter (Adaption raw output of the same 2,000 rows, uncertified)"},
    "E4": {"adapter": "e4", "system": None, "retrieval": False,
           "note": "base model + E4 LoRA adapter (E3 rows + certified fr/hi/te rows)"},
    "E5": {"adapter": "e5", "system": None, "retrieval": True,
           "note": "base model + E5 LoRA adapter (trained on oracle rule-row prompts, no system message; E3's gold completions)"},
}
# E5 ships in its own dataset; PRAMAAN_ADAPTERS_E5_ROOT names it (default: the same root as the other adapters)
ADAPTERS_E5_ROOT = Path(os.environ["PRAMAAN_ADAPTERS_E5_ROOT"]) if os.environ.get("PRAMAAN_ADAPTERS_E5_ROOT") else ADAPTERS_ROOT
ADAPTERS = {"e3": E3_ADAPTER_DIR, "s0": ADAPTERS_ROOT / "models" / "s0_v1" / "adapter",
            "e2": ADAPTERS_ROOT / "models" / "e2_v1" / "adapter", "e4": ADAPTERS_ROOT / "models" / "e4_v1" / "adapter",
            "e5": ADAPTERS_E5_ROOT / "models" / "e5_v1" / "adapter"}


TOKENIZER_POLICY = "per-arm-v1"   # adapter arms: <adapter>/tokenizer.json; base arms: AutoTokenizer(base)


def arm_tokenizer(arm: str) -> dict:
    """Which tokenizer encodes this arm's prompts: {"kind": "training", "file": <adapter>/tokenizer.json} for an
    adapter arm, {"kind": "base"} (AutoTokenizer of the base model) otherwise."""
    a = ARMS[arm]["adapter"]
    return {"kind": "training", "file": ADAPTERS[a] / "tokenizer.json"} if a else {"kind": "base"}


def adapter_int_id(key: str) -> int:
    """A distinct, stable LoRA id per adapter (vLLM caches adapters by this id, so two adapters must never
    share one within an engine)."""
    return sorted(ADAPTERS).index(key) + 1

RULE_ROW_MAX_CHARS = 400
RULE_CONTEXT_HEADER = "EU rule rows for ingredients in this list (looked up by name):"


# --------------------------------------------------------------------------- prompt builder

def render_chat(user: str, system: str | None = None, shots: list[tuple[str, str]] = ()) -> str:
    """The artifact chat template, generation prompt, thinking off (see the module docstring).
    shots = earlier (user, assistant) turns; they render without <think> blocks, as the template does."""
    out = ""
    if system is not None:
        out += f"<|im_start|>system\n{system.strip()}<|im_end|>\n"
    for u, a in shots:
        out += f"<|im_start|>user\n{u.strip()}<|im_end|>\n<|im_start|>assistant\n{a.strip()}<|im_end|>\n"
    out += f"<|im_start|>user\n{user.strip()}<|im_end|>\n" + THINK_OFF_PREFIX
    return out


_SHOTS: dict[str, list[tuple[str, str]]] = {}


def load_shots(path: Path) -> list[tuple[str, str]]:
    """(prompt, completion) pairs of a few-shot file, in file order."""
    key = str(path)
    if key not in _SHOTS:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        _SHOTS[key] = [(r["prompt"], r["completion"]) for r in data["examples"]]
    return _SHOTS[key]


def chat_messages(item: dict, arm: str) -> list[dict]:
    """The same conversation as build_prompt, as chat messages (for checking against apply_chat_template)."""
    cfg = ARMS[arm]
    msgs = [{"role": "system", "content": cfg["system"]}] if cfg["system"] else []
    for u, a in (load_shots(cfg["shots"]) if cfg.get("shots") else []):
        msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    return msgs + [{"role": "user", "content": user_message(item, arm)}]


def _one_line(text: str) -> str:
    return " ".join(str(text).split())


def rule_row_line(name: str, rule: dict) -> str:
    """One fixed-format line per (input name, rule)."""
    bits = [f"{name} -> {rule['rule_id']}", f"Annex {rule['annex']}/{rule['ref_no']}", rule["status"],
            f"limits: {_one_line(limit_text(rule))}"]
    if rule.get("warning_raw"):
        bits.append(f"warnings: {_one_line(rule['warning_raw'])}")
    if rule.get("is_fragrance_allergen"):
        bits.append("fragrance allergen: declare above 0.001 % (leave-on) / 0.01 % (rinse-off)")
    line = " | ".join(bits)
    return line if len(line) <= RULE_ROW_MAX_CHARS else line[:RULE_ROW_MAX_CHARS - 3] + "..."


def rule_context(inci_text: str) -> str:
    """E1's retrieved rows: every parsed input name with at least one resolved rule, in input order."""
    rules = load_data()[0]
    lines = []
    for name, rule_ids, _ in resolve_ingredients(parse_inci(inci_text)):
        lines += [rule_row_line(name, rules[rid]) for rid in rule_ids]
    lines = list(dict.fromkeys(lines))
    body = "\n".join(f"- {l}" for l in lines) if lines else "- (no rule rows found for these names)"
    return f"{RULE_CONTEXT_HEADER}\n{body}"


def user_message(item: dict, arm: str) -> str:
    cfg = ARMS[arm]
    if cfg["retrieval"]:
        return f"{rule_context(item['inci_text'])}\n\nQuestion:\n{item['prompt'].strip()}"
    return item["prompt"]


def build_prompt(item: dict, arm: str) -> str:
    """The exact string sent to the model for one item and arm."""
    cfg = ARMS[arm]
    shots = load_shots(cfg["shots"]) if cfg.get("shots") else []
    return render_chat(user_message(item, arm), cfg["system"], shots)


def tokenizer_mismatches(encode_a, encode_b, texts: list[str]) -> list[int]:
    """Indices of texts whose token IDs differ; encode_x(text) -> list[int] (no special tokens added)."""
    return [i for i, t in enumerate(texts) if list(encode_a(t)) != list(encode_b(t))]


def tokenizer_check_texts(root: Path = ROOT, splits: tuple[str, ...] = ("val_v1", "test_v1", "val_multi_v1"),
                          item_files: dict[str, Path] | None = None, arms: list[str] | None = None) -> dict[str, list[str]]:
    """Every rendered text the tokenizer check covers (thinking off):
    val_v1 / test_v1 (and val_multi_v1 when it is present): the generation prompt of every arm; e3_train: the
    generation prompt and the full rendered training example (prompt + completion + <|im_end|>).
    splits: the item sets to render (the Kaggle notebooks pass ("val_v1", "val_multi_v1"): their dataset has no
    test_v1). val_multi_v1 is skipped when its file is absent; any other listed split must exist.
    item_files: {split: path} for a split that is not under <root>/data/processed (test_v1 comes from its own
    dataset on Kaggle). arms: the arms to render (default: every arm in ARMS)."""
    def jl(path):
        return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    item_files = item_files or {}
    out = {}
    for name in splits:
        path = Path(item_files.get(name) or Path(root) / "data" / "processed" / f"{name}.jsonl")
        if name == "val_multi_v1" and name not in item_files and not path.exists():
            continue
        items = jl(path)
        for arm in (arms or ARMS):
            out[f"{name} · {arm}"] = [build_prompt(it, arm) for it in items]
    train = jl(Path(root) / "data" / "processed" / "e3_train.jsonl")
    out["e3_train · prompt"] = [render_chat(r["prompt"]) for r in train]
    out["e3_train · full example"] = [render_chat(r["prompt"]) + r["completion"].strip() + "<|im_end|>\n" for r in train]
    return out


# --------------------------------------------------------------------------- parsing

def strip_think(text: str) -> tuple[str, bool]:
    """Remove a leading <think>...</think> block if the model produced one anyway."""
    if not isinstance(text, str):
        return "", False
    if "</think>" in text:
        return text.split("</think>", 1)[1].lstrip("\n"), True
    return text, text.lstrip().startswith("<think>")


def parse_status(text, finish_reason: str | None = None) -> str:
    """ok | ok_partial_schema | invalid_json | no_verdict | truncated (no parseable verdict, hit max tokens)."""
    body, _ = strip_think(text)
    obj = parse_verdict(body)
    if obj is not None:
        return "ok" if {"flags", "label_warnings", "cannot_verify"} <= obj.keys() else "ok_partial_schema"
    if finish_reason == "length":
        return "truncated"
    return "invalid_json" if "<verdict>" in body else "no_verdict"


def answer_text(record: dict) -> str:
    """What gets scored: the raw text without any think block."""
    return strip_think(record.get("text"))[0]


# --------------------------------------------------------------------------- files

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_predictions(path: Path, items: list[dict], arm: str, outputs: list[dict], meta: dict) -> str:
    """outputs[i] = {"text", "finish_reason", "n_output_tokens"[, "degenerate_repetition"]} for items[i].
    degenerate_repetition (run_eval.repeated_span on the output tokens) is recorded per item; the scorer counts
    such an answer as wrong. Returns the file's SHA-256."""
    assert len(items) == len(outputs)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for it, o in zip(items, outputs):
        _, had_think = strip_think(o.get("text"))
        lines.append(json.dumps({
            "id": it["id"], "arm": arm, "task": it["task"], "text": o.get("text"),
            "finish_reason": o.get("finish_reason"), "n_output_tokens": o.get("n_output_tokens"),
            "parse_status": parse_status(o.get("text"), o.get("finish_reason")), "had_think": had_think,
            "degenerate_repetition": bool(o.get("degenerate_repetition")),
        }, ensure_ascii=False, sort_keys=True) + "\n")
    path.write_text("".join(lines), encoding="utf-8")
    sha = sha256_file(path)
    meta = {**meta, "arm": arm, "arm_note": ARMS[arm]["note"], "n_items": len(items),
            "prompt_builder": PROMPT_BUILDER_VERSION, "predictions_file": path.name, "predictions_sha256": sha,
            "written_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return sha


def read_predictions(path: Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


# --------------------------------------------------------------------------- decoding settings
# The engines (vLLM, transformers) live in pramaan.run_eval and run in subprocesses.

def sampling_settings() -> dict:
    return {"temperature": 0.0, "max_tokens": MAX_NEW_TOKENS, "stop": STOP, "seed": 0}
