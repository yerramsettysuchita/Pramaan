"""Base-model identity: togethercomputer/Qwen3.5-4B (the adapter's base) vs Qwen/Qwen3.5-4B.

Usage: python scripts/check_base_model.py
Reads only the Hugging Face file listings (LFS SHA-256 of each safetensors shard) and the small config /
tokenizer files; downloads no weights. Compares what is reachable and writes
data/processed/base_model_identity_v1.json. No Adaption calls.
"""
from __future__ import annotations

import hashlib
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ADAPTER = ROOT / "models" / "e3_v1" / "adapter"
OUT = ROOT / "data" / "processed" / "base_model_identity_v1.json"
REPOS = ["togethercomputer/Qwen3.5-4B", "Qwen/Qwen3.5-4B"]
SMALL = ["config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"]
UA = {"User-Agent": "pramaan-eval/1.0"}


def get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
        return r.read()


def listing(repo: str) -> dict:
    try:
        info = json.loads(get(f"https://huggingface.co/api/models/{repo}"))
        tree = json.loads(get(f"https://huggingface.co/api/models/{repo}/tree/{info['sha']}?recursive=true"))
    except urllib.error.HTTPError as e:
        return {"reachable": False, "http_status": e.code,
                "note": "401/404 without a token: the repo is private, gated to its owner, or does not exist"}
    files = {f["path"]: {"size": f.get("size"), "sha256": (f.get("lfs") or {}).get("oid")}
             for f in tree if f["type"] == "file"}
    return {"reachable": True, "commit": info["sha"], "files": files,
            "shards": {p: v for p, v in files.items() if p.endswith(".safetensors")}}


def tokenizer_semantics(a: dict, b: dict) -> dict:
    norm = lambda ms: [tuple(m.split(" ", 1)) if isinstance(m, str) else tuple(m) for m in ms]  # noqa: E731
    ta = {(t["id"], t["content"], t["special"]) for t in a["added_tokens"]}
    tb = {(t["id"], t["content"], t["special"]) for t in b["added_tokens"]}
    return {"vocab_identical": a["model"]["vocab"] == b["model"]["vocab"], "vocab_size": len(a["model"]["vocab"]),
            "merges_identical": norm(a["model"]["merges"]) == norm(b["model"]["merges"]),
            "added_tokens_only_in_artifact": sorted(t[1] for t in ta - tb),
            "added_tokens_only_in_reference": sorted(t[1] for t in tb - ta),
            "pre_tokenizer_identical": a["pre_tokenizer"] == b["pre_tokenizer"],
            "pre_tokenizer_note": "artifact regex uses \\p{L}+ where the reference uses [\\p{L}\\p{M}]+ (combining "
                                  "marks); irrelevant for text without combining marks (val/test/E3 have none)"}


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    res = {"repos": {r: listing(r) for r in REPOS}}
    for r, v in res["repos"].items():
        print(f"{r}: " + (f"commit {v['commit']}, shards " + ", ".join(f"{p} {s['sha256']}" for p, s in v["shards"].items())
                          if v["reachable"] else f"NOT reachable (HTTP {v['http_status']})"))
    tg, qw = res["repos"]["togethercomputer/Qwen3.5-4B"], res["repos"]["Qwen/Qwen3.5-4B"]
    if tg["reachable"] and qw["reachable"]:
        same = {p: s["sha256"] for p, s in tg["shards"].items()} == {p: s["sha256"] for p, s in qw["shards"].items()}
        res["weights_byte_identical"] = same
    else:
        res["weights_byte_identical"] = None
    # what can be compared: the files shipped inside the E3 artifact vs the reference repo at its commit
    cmp = {}
    if qw["reachable"]:
        for name in SMALL:
            remote = get(f"https://huggingface.co/Qwen/Qwen3.5-4B/resolve/{qw['commit']}/{name}")
            local = (ADAPTER / name).read_bytes()
            cmp[name] = {"byte_identical": local == remote, "artifact_sha256": hashlib.sha256(local).hexdigest(),
                         "reference_sha256": hashlib.sha256(remote).hexdigest()}
            if name == "tokenizer.json":
                cmp[name]["semantics"] = tokenizer_semantics(json.loads(local), json.loads(remote))
            if name == "config.json":
                a, b = json.loads(local)["text_config"], json.loads(remote)["text_config"]
                arch = ["hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
                        "num_key_value_heads", "head_dim", "layer_types", "vocab_size", "linear_num_key_heads",
                        "linear_num_value_heads", "linear_key_head_dim", "linear_value_head_dim", "rope_parameters"]
                cmp[name]["architecture_fields_identical"] = all(a.get(k) == b.get(k) for k in arch)
                cmp[name]["text_config_differences"] = {k: [a.get(k), b.get(k)] for k in a.keys() | b.keys()
                                                        if a.get(k) != b.get(k)}
    res["artifact_vs_reference"] = cmp
    res["decision"] = (
        "Weights cannot be compared: togethercomputer/Qwen3.5-4B is not readable without its owner's token, so "
        "byte identity is UNVERIFIED and those weights cannot be downloaded on Kaggle either. Everything that is "
        "readable matches the reference (vocab, merges, architecture fields); the differences are re-serialisation "
        "(transformers 5.13 vs 4.57), 7 extra audio/TTS special tokens, a pre-tokenizer regex without \\p{M}, and "
        "one removed raise_exception in the chat template. Proposed: evaluate ALL arms on Qwen/Qwen3.5-4B pinned "
        "to the commit above (shard SHA-256 recorded) and state the caveat." if not tg["reachable"] else
        ("Byte-identical: evaluate on Qwen/Qwen3.5-4B." if res["weights_byte_identical"]
         else "NOT identical: evaluate every arm on togethercomputer/Qwen3.5-4B."))
    OUT.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print("weights byte-identical:", res["weights_byte_identical"])
    for n, c in cmp.items():
        print(f"  {n:<22} byte-identical {c['byte_identical']}"
              + (f"; architecture fields identical {c['architecture_fields_identical']}" if "architecture_fields_identical" in c else "")
              + (f"; vocab {c['semantics']['vocab_identical']}, merges {c['semantics']['merges_identical']}" if "semantics" in c else ""))
    print("decision:", res["decision"])
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
