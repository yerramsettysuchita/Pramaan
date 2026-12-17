"""Package the Kaggle evaluation dataset folder (not uploaded). SUPERSEDED: the Kaggle datasets are built by
scripts/build_kaggle_upload.py into kaggle/. The v1b and v2 folders were moved (not deleted) to
_archive/kaggle_superseded_2026-12-16/kaggle_inputs/ on 2026-12-16; --version v1b / v2 refuse to rebuild over that
archive. build_kaggle_upload.py still imports verified_adapters() from here.

Usage: python scripts/package_kaggle.py [--version v2]      (v2 is the default)
       python scripts/package_kaggle.py --version v1b          v1's data + E3 adapter with the current code
       python scripts/package_kaggle.py --version v1 --force   rebuild v1 (refused without --force if it exists)
v1b built kaggle_inputs/pramaan-eval-v1b/ (now archived): the same data files and E3 adapter as v1, with the current
  src/pramaan (a code change after v1 was frozen gets a new version; pramaan-eval-v1 and its MANIFEST stay as
  they are). MANIFEST name "pramaan-eval-v1b".
v2 built kaggle_inputs/pramaan-eval-v2/ (now archived): everything v1 holds, plus
  data/processed/val_multi_v1.jsonl (+ .sha256)   checked against its recorded SHA-256
  models/<arm>_v1/adapter/ for EVERY arm whose models/<arm>_v1/manifest.json records a downloaded artifact; the
                           artifact must match the manifest's SHA-256 and each extracted file its archive member
v1 is left untouched by a v2 build. Both versions write MANIFEST.json (SHA-256 and size of every file + provenance).
v1 builds _archive/kaggle_v1_superseded/pramaan-eval-v1/ (archived; superseded) with the repo layout (so pramaan.rules.ROOT resolves to the folder):
  src/pramaan/*.py                      the package (score.py, eval_infer.py, eval_report.py, verifier, ...)
  data/interim/                         rules_eu_v1.parquet, name_index_eu_v1.json, glossary (the name index needs it)
  data/curation/                        synonyms, explanation templates, invented names
  data/processed/                       val_v1, test_v1 (+ .sha256), held-out rules, base-model identity check,
                                        E0-3shot examples, e3_train.jsonl (for the tokenizer check)
  models/e3_v1/adapter/                 the extracted E3 LoRA adapter
  MANIFEST.json                         SHA-256 and size of every file, plus provenance
Refuses if test_v1 or val_v1 no longer match their recorded SHA-256, or the adapter does not match the
downloaded artifact. The folder is rebuilt from scratch each time.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "_archive" / "kaggle_v1_superseded" / "pramaan-eval-v1"   # archived 2026-12-14 (superseded by v1b / v2)
ARCHIVED_INPUTS = ROOT / "_archive" / "kaggle_superseded_2026-12-16" / "kaggle_inputs"   # moved 2026-12-16
OUT_V2 = ARCHIVED_INPUTS / "pramaan-eval-v2"
OUT_V1B = ARCHIVED_INPUTS / "pramaan-eval-v1b"
FILES_V2_EXTRA = ["data/processed/val_multi_v1.jsonl", "data/processed/val_multi_v1.sha256"]
ARTIFACT = ROOT / "models" / "e3_v1" / "adaption_qwen3_5_4b_dataset_f9ef183d.tgz"
ARTIFACT_SHA = "2c98e3b7c1fa679b6f305a45f7607c3456b6dea5e60d9eac458f3fb5e047a182"
FILES = [
    "data/interim/rules_eu_v1.parquet",
    "data/interim/name_index_eu_v1.json",
    "data/interim/glossary_2025_1175.json",
    "data/curation/synonyms_v1.json",
    "data/curation/explanation_templates_v1.json",
    "data/curation/invented_names_v1.json",
    "data/processed/val_v1.jsonl",
    "data/processed/val_v1.sha256",
    "data/processed/test_v1.jsonl",
    "data/processed/test_v1.sha256",
    "data/processed/heldout_rules_v1.json",
    "data/processed/base_model_identity_v1.json",
    "data/processed/fewshot_e0_v1.json",
    "data/processed/fp32_repetition_evidence_v1.json",   # FIX 4: float32 repetition already shown (smoke run 2)
    "data/processed/e3_train.jsonl",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verified_adapters() -> dict[str, dict]:
    """{arm dir name: info} for every models/<arm>_v1 with a downloaded artifact; refuses on any mismatch."""
    out = {}
    for man_path in sorted((ROOT / "models").glob("*_v1/manifest.json")):
        d = man_path.parent
        man = json.loads(man_path.read_text(encoding="utf-8"))
        if not man.get("artifact") or not man.get("artifact_sha256"):
            print(f"  {d.name}: no downloaded artifact recorded; not packaged")
            continue
        art = d / man["artifact"]
        if sha256(art) != man["artifact_sha256"]:
            raise SystemExit(f"{d.name}: artifact SHA-256 differs from manifest.json")
        adapter = d / "adapter"
        n = 0
        with tarfile.open(art, "r:*") as t:
            for m in t.getmembers():
                if m.isfile():
                    n += 1
                    if hashlib.sha256(t.extractfile(m).read()).hexdigest() != sha256(adapter / Path(m.name).name):
                        raise SystemExit(f"{d.name}: extracted adapter file differs from the artifact: {m.name}")
        files = sorted(p for p in adapter.iterdir() if p.is_file())
        if len(files) != n:
            raise SystemExit(f"{d.name}: adapter folder has {len(files)} files, artifact {n}")
        out[d.name] = {"arm": man.get("arm"), "artifact": man["artifact"], "sha256": man["artifact_sha256"],
                       "autoscientist_experiment": man.get("experiment_id"),
                       "best_win_rate": (man.get("run") or {}).get("best_win_rate"), "files": files}
    return out


def write_manifest(out: Path, name: str, provenance: dict) -> dict:
    files = {}
    for p in sorted(x for x in out.rglob("*") if x.is_file()):
        rel = p.relative_to(out).as_posix()
        files[rel] = {"sha256": sha256(p), "bytes": p.stat().st_size}
    manifest = {"name": name, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "provenance": {"test_v1_sha256": files["data/processed/test_v1.jsonl"]["sha256"],
                               "val_v1_sha256": files["data/processed/val_v1.jsonl"]["sha256"], **provenance},
                "files": files}
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    total = sum(f["bytes"] for f in files.values())
    print(f"packaged {len(files)} files ({total / 1e6:.1f} MB) into {out.relative_to(ROOT)}")
    for rel, f in files.items():
        print(f"  {f['bytes']:>12,}  {f['sha256'][:16]}  {rel}")
    print(f"MANIFEST.json sha256 {sha256(out / 'MANIFEST.json')}. Not uploaded.")
    return manifest


def check_frozen() -> None:
    for name in ("test_v1", "val_v1", "val_multi_v1"):
        if name == "val_multi_v1" and not (ROOT / "data" / "processed" / f"{name}.jsonl").exists():
            continue
        recorded = (ROOT / "data" / "processed" / f"{name}.sha256").read_text(encoding="utf-8").split()[0]
        actual = sha256(ROOT / "data" / "processed" / f"{name}.jsonl")
        if recorded != actual:
            raise SystemExit(f"{name}.jsonl does not match its recorded SHA-256")
        if name == "val_multi_v1":
            sys.path.insert(0, str(ROOT / "src"))
            from pramaan.val_multi import VAL_MULTI_V1_SHA256
            if actual != VAL_MULTI_V1_SHA256:
                raise SystemExit(f"val_multi_v1.jsonl is not the frozen file {VAL_MULTI_V1_SHA256}")


def main_v2() -> int:
    check_frozen()
    for f in FILES_V2_EXTRA:
        if not (ROOT / f).exists():
            raise SystemExit(f"{f} is missing (run scripts/adaption_val_multi.py)")
    adapters = verified_adapters()
    if "e3_v1" not in adapters or adapters["e3_v1"]["sha256"] != ARTIFACT_SHA:
        raise SystemExit("E3 adapter missing or not the recorded artifact")
    if OUT_V2.exists():
        shutil.rmtree(OUT_V2)
    OUT_V2.mkdir(parents=True)
    copies = [(p, Path("src/pramaan") / p.name) for p in sorted((ROOT / "src" / "pramaan").glob("*.py"))]
    copies += [(ROOT / f, Path(f)) for f in FILES + FILES_V2_EXTRA]
    for d, info in adapters.items():
        copies += [(p, Path("models") / d / "adapter" / p.name) for p in info["files"]]
    for src, rel in copies:
        dst = OUT_V2 / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    identity = json.loads((ROOT / "data/processed/base_model_identity_v1.json").read_text(encoding="utf-8"))
    write_manifest(OUT_V2, "pramaan-eval-v2", {
        "val_multi_v1_sha256": sha256(ROOT / "data/processed/val_multi_v1.jsonl"),
        "val_multi_v1_frozen": True,
        "e3_artifact": {"file": ARTIFACT.name, "sha256": ARTIFACT_SHA, "compression": "zstd tar (despite .tgz)",
                        "autoscientist_experiment": "f9ef183d-f1d5-4591-927c-127cd7d30df1",
                        "adapter_base_model_name": "togethercomputer/Qwen3.5-4B"},
        "adapters": {d: {k: v for k, v in info.items() if k != "files"} for d, info in adapters.items()},
        "reference_base_model": {"repo": "Qwen/Qwen3.5-4B", "commit": identity["repos"]["Qwen/Qwen3.5-4B"].get("commit"),
                                 "shards": identity["repos"]["Qwen/Qwen3.5-4B"].get("shards")},
        "base_model_identity": identity["decision"]})
    return 0


def _e3_provenance(identity: dict) -> dict:
    return {"e3_artifact": {"file": ARTIFACT.name, "sha256": ARTIFACT_SHA, "compression": "zstd tar (despite .tgz)",
                            "autoscientist_experiment": "f9ef183d-f1d5-4591-927c-127cd7d30df1",
                            "adapter_base_model_name": "togethercomputer/Qwen3.5-4B"},
            "reference_base_model": {"repo": "Qwen/Qwen3.5-4B", "commit": identity["repos"]["Qwen/Qwen3.5-4B"].get("commit"),
                                     "shards": identity["repos"]["Qwen/Qwen3.5-4B"].get("shards")},
            "base_model_identity": identity["decision"]}


def main_v1b() -> int:
    """v1's data files and E3 adapter with the current src/pramaan, as pramaan-eval-v1b (v1 is not touched)."""
    check_frozen()
    adapters = verified_adapters()
    if "e3_v1" not in adapters or adapters["e3_v1"]["sha256"] != ARTIFACT_SHA:
        raise SystemExit("E3 adapter missing or not the recorded artifact")
    if OUT_V1B.exists():
        shutil.rmtree(OUT_V1B)
    OUT_V1B.mkdir(parents=True)
    copies = [(p, Path("src/pramaan") / p.name) for p in sorted((ROOT / "src" / "pramaan").glob("*.py"))]
    copies += [(ROOT / f, Path(f)) for f in FILES]
    copies += [(p, Path("models/e3_v1/adapter") / p.name) for p in adapters["e3_v1"]["files"]]
    for src, rel in copies:
        dst = OUT_V1B / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    identity = json.loads((ROOT / "data/processed/base_model_identity_v1.json").read_text(encoding="utf-8"))
    write_manifest(OUT_V1B, "pramaan-eval-v1b", {
        **_e3_provenance(identity),
        "supersedes": {"name": "pramaan-eval-v1", "same_data_and_adapter": True,
                       "change": "src/pramaan code: full worker error capture, per-worker flashinfer JIT workspace "
                                 "and staggered vLLM start, fp32 fallback batch 2 with OOM halving, fp16-only "
                                 "repetition gate with fp32 check, smoke subcommand"}})
    return 0


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", choices=["v1", "v1b", "v2"], default="v2")
    ap.add_argument("--force", action="store_true", help="allow rebuilding an existing v1 folder")
    args = ap.parse_args()
    if args.version in ("v1b", "v2"):               # never rebuilt over the archive (move, never delete)
        raise SystemExit(f"--version {args.version} is superseded by scripts/build_kaggle_upload.py (kaggle/); the "
                         f"last build is archived in {ARCHIVED_INPUTS.relative_to(ROOT)} and is not rebuilt")
    if (OUT / "MANIFEST.json").exists() and not args.force:
        raise SystemExit(f"{OUT.relative_to(ROOT)} exists and is kept untouched; pass --force to rebuild it")
    for name in ("test_v1", "val_v1"):
        recorded = (ROOT / "data" / "processed" / f"{name}.sha256").read_text(encoding="utf-8").split()[0]
        actual = sha256(ROOT / "data" / "processed" / f"{name}.jsonl")
        if recorded != actual:
            raise SystemExit(f"{name}.jsonl does not match its recorded SHA-256")
    if sha256(ARTIFACT) != ARTIFACT_SHA:
        raise SystemExit("E3 artifact SHA-256 mismatch")
    adapter = ROOT / "models" / "e3_v1" / "adapter"
    with tarfile.open(ARTIFACT, "r:zst") as t:          # the extracted adapter must equal the artifact's files
        for m in t.getmembers():
            if m.isfile():
                data = t.extractfile(m).read()
                if hashlib.sha256(data).hexdigest() != sha256(adapter / Path(m.name).name):
                    raise SystemExit(f"extracted adapter file differs from the artifact: {m.name}")

    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    copies = [(p, Path("src/pramaan") / p.name) for p in sorted((ROOT / "src" / "pramaan").glob("*.py"))]
    copies += [(ROOT / f, Path(f)) for f in FILES]
    copies += [(p, Path("models/e3_v1/adapter") / p.name) for p in sorted(adapter.iterdir()) if p.is_file()]
    for src, rel in copies:
        dst = OUT / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    files = {}
    for p in sorted(x for x in OUT.rglob("*") if x.is_file()):
        rel = p.relative_to(OUT).as_posix()
        files[rel] = {"sha256": sha256(p), "bytes": p.stat().st_size}
    identity = json.loads((ROOT / "data/processed/base_model_identity_v1.json").read_text(encoding="utf-8"))
    manifest = {
        "name": "pramaan-eval-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "provenance": {
            "test_v1_sha256": files["data/processed/test_v1.jsonl"]["sha256"],
            "val_v1_sha256": files["data/processed/val_v1.jsonl"]["sha256"],
            "e3_artifact": {"file": ARTIFACT.name, "sha256": ARTIFACT_SHA, "compression": "zstd tar (despite .tgz)",
                            "autoscientist_experiment": "f9ef183d-f1d5-4591-927c-127cd7d30df1",
                            "adapter_base_model_name": "togethercomputer/Qwen3.5-4B"},
            "reference_base_model": {"repo": "Qwen/Qwen3.5-4B",
                                     "commit": identity["repos"]["Qwen/Qwen3.5-4B"].get("commit"),
                                     "shards": identity["repos"]["Qwen/Qwen3.5-4B"].get("shards")},
            "base_model_identity": identity["decision"],
        },
        "files": files,
    }
    (OUT / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    total = sum(f["bytes"] for f in files.values())
    print(f"packaged {len(files)} files ({total / 1e6:.1f} MB) into {OUT.relative_to(ROOT)}")
    for rel, f in files.items():
        print(f"  {f['bytes']:>12,}  {f['sha256'][:16]}  {rel}")
    print(f"MANIFEST.json sha256 {sha256(OUT / 'MANIFEST.json')}. Not uploaded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
