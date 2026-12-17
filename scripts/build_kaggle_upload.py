"""Build the one Kaggle folder kaggle/ (nothing is uploaded).

Usage: python scripts/build_kaggle_upload.py            build the four zips, the notebooks and UPLOAD_STEPS.md
       python scripts/build_kaggle_upload.py --only code
                                                        rebuild only these zips (code / adapters / test / e5); the
                                                        others must exist and are re-verified, byte for byte unchanged
       python scripts/build_kaggle_upload.py --verify   only re-check the existing zips (entries, hashes, secrets)

Writes:
  kaggle/datasets/pramaan-code.zip     the pramaan package (only the modules the notebooks and workers import) and
                                       the data they read: val_v1, val_multi_v1, the rule table, name index,
                                       glossary, curation files, held-out rules, base-model identity, E0-3shot
                                       examples, fp32 repetition evidence, e3_train (tokenizer check).
                                       NO test_v1 and NO adapters.
  kaggle/datasets/pramaan-adapters.zip the four LoRA adapters (E3, S0, E2, E4), each checked against its downloaded
                                       artifact (scripts/package_kaggle.py verified_adapters).
  kaggle/datasets/pramaan-adapters-e5.zip   the E5 adapter only (models/e5_v1/adapter, checked against its
                                       downloaded artifact), when models/e5_v1 holds a verified download; a separate
                                       input so pramaan-adapters stays byte-identical.
  kaggle/datasets/pramaan-test.zip     test_v1.jsonl + test_v1.sha256 only (frozen SHA-256 checked), for the two
                                       test-part notebooks; every other mode and the smoke notebook refuse it.
  kaggle/notebooks/pramaan_smoke.ipynb, pramaan_eval.ipynb, pramaan_eval_testA.ipynb, pramaan_eval_testB.ipynb
                                       (scripts/build_smoke_notebook.py, scripts/build_notebook.py)
  kaggle/UPLOAD_STEPS.md               the upload steps, with each zip's SHA-256 and size
Each zip holds MANIFEST.json at its root: dataset_name, built_utc, every file's path, SHA-256 and size.
Zips are written with zipfile from the source files (no staging copy), so every entry name uses forward slashes.
After writing, each zip is re-opened and checked: entry names, MANIFEST at the root, every hash, no test_v1, and a
secret scan (.env-style names, token patterns, OPENROUTER / ADAPTION_API_KEY, and the values of .env and of
secret-looking environment variables; values are never printed).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "kaggle"                 # the one Kaggle folder: datasets/ (zips), notebooks/, UPLOAD_STEPS.md
DATASETS_DIR, NOTEBOOKS_DIR = OUT / "datasets", OUT / "notebooks"
CODE_NAME, ADAPTERS_NAME, TEST_NAME = "pramaan-code", "pramaan-adapters", "pramaan-test"
TEST_FILES = {"test_v1.jsonl": "data/processed/test_v1.jsonl", "test_v1.sha256": "data/processed/test_v1.sha256"}

# the import closure of run_eval, eval_infer, eval_report, score and kaggle_diag (the modules the notebooks import;
# the workers run python -m pramaan.run_eval), computed from the import statements; checked again in main()
CODE_MODULES = ("__init__", "bench", "certify_adapted", "eval_infer", "eval_report", "kaggle_diag", "obf", "rules",
                "run_eval", "score", "templates", "verifier")
NOTEBOOK_ENTRY_MODULES = ("run_eval", "eval_infer", "eval_report", "score", "kaggle_diag")
CODE_DATA = (
    "data/interim/rules_eu_v1.parquet",
    "data/interim/name_index_eu_v1.json",
    "data/interim/glossary_2025_1175.json",
    "data/curation/synonyms_v1.json",
    "data/curation/explanation_templates_v1.json",
    "data/curation/invented_names_v1.json",
    "data/processed/val_v1.jsonl",
    "data/processed/val_v1.sha256",
    "data/processed/val_multi_v1.jsonl",
    "data/processed/val_multi_v1.sha256",
    "data/processed/heldout_rules_v1.json",
    "data/processed/base_model_identity_v1.json",
    "data/processed/fewshot_e0_v1.json",
    "data/processed/fp32_repetition_evidence_v1.json",
    "data/processed/e3_train.jsonl",
)
ADAPTER_DIRS = ("e3_v1", "s0_v1", "e2_v1", "e4_v1")
E5_NAME, E5_DIR = "pramaan-adapters-e5", "e5_v1"     # optional: built only when models/e5_v1 is a verified download
FROZEN = {"val_v1": "c73eb1fcc6fe96c3f8f15c4caeb55d6cd7c6e512a1d69d36e4b1a2d27f71e9d7",
          "val_multi_v1": "dad564baf50b249a31ee7aa9de24be4731091b199d3b0f71a7af74a97f956a3f",
          "test_v1": "ae339e52032f6725becc7cac1a928dcda56d01d62f5a3951d989e122d45811d6"}
SECRET_NAME = re.compile(r"(^|/)(\.env[^/]*|kaggle\.json|credentials[^/]*|[^/]*secret[^/]*|[^/]*\.pem)$", re.I)
SECRET_PATTERNS = {
    "huggingface token": re.compile(rb"hf_[A-Za-z0-9]{30,}"),
    "kaggle token": re.compile(rb"KGAT_[A-Za-z0-9]{16,}"),
    "openai/openrouter-style key": re.compile(rb"sk-(?:or-v1-)?[A-Za-z0-9_\-]{20,}"),
    "OPENROUTER": re.compile(rb"OPENROUTER", re.I),
    "ADAPTION_API_KEY": re.compile(rb"ADAPTION_API_KEY"),
    "private key block": re.compile(rb"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
}
SECRET_ENV_KEY = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|PASS|CREDENTIAL", re.I)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def import_closure() -> list[str]:
    import ast
    deps = {}
    for p in (ROOT / "src" / "pramaan").glob("*.py"):
        mods = set()
        for n in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            if isinstance(n, ast.ImportFrom) and n.module and n.module.startswith("pramaan"):
                mods |= ({n.module.split(".")[1]} if "." in n.module else {a.name for a in n.names})
            elif isinstance(n, ast.Import):
                mods |= {a.name.split(".")[1] for a in n.names if a.name.startswith("pramaan.")}
        deps[p.stem] = mods
    need, todo = {"__init__"}, list(NOTEBOOK_ENTRY_MODULES)
    while todo:
        m = todo.pop()
        if m not in need:
            need.add(m)
            todo += sorted(deps.get(m, ()))
    return sorted(need)


def code_entries() -> list[tuple[str, Path]]:
    if import_closure() != sorted(CODE_MODULES):
        raise SystemExit(f"CODE_MODULES is out of date: the import closure is {import_closure()}")
    for name in ("val_v1", "val_multi_v1"):
        got = sha256_file(ROOT / f"data/processed/{name}.jsonl")
        rec = (ROOT / f"data/processed/{name}.sha256").read_text(encoding="utf-8").split()[0]
        if not got == rec == FROZEN[name]:
            raise SystemExit(f"{name}.jsonl does not match its frozen SHA-256")
    entries = [(f"src/pramaan/{m}.py", ROOT / "src" / "pramaan" / f"{m}.py") for m in CODE_MODULES]
    entries += [(rel, ROOT / rel) for rel in CODE_DATA]
    return entries


def test_entries() -> list[tuple[str, Path]]:
    """test_v1.jsonl and its .sha256, at the zip root; both must match the frozen SHA-256."""
    got = sha256_file(ROOT / TEST_FILES["test_v1.jsonl"])
    rec = (ROOT / TEST_FILES["test_v1.sha256"]).read_text(encoding="utf-8").split()[0]
    if not got == rec == FROZEN["test_v1"]:
        raise SystemExit("test_v1.jsonl does not match its frozen SHA-256")
    return [(rel, ROOT / src) for rel, src in TEST_FILES.items()]


def adapter_entries() -> tuple[list[tuple[str, Path]], dict]:
    from package_kaggle import verified_adapters
    adapters = verified_adapters()
    missing = [d for d in ADAPTER_DIRS if d not in adapters]
    if missing:
        raise SystemExit(f"adapters missing or unverified: {missing}")
    entries = [(f"models/{d}/adapter/{p.name}", p) for d in ADAPTER_DIRS for p in adapters[d]["files"]]
    prov = {d: {k: v for k, v in adapters[d].items() if k != "files"} for d in ADAPTER_DIRS}
    return entries, prov


def e5_entries() -> tuple[list[tuple[str, Path]], dict] | None:
    """The E5 adapter files (verified against the downloaded artifact), or None if E5 has no verified download."""
    from package_kaggle import verified_adapters
    adapters = verified_adapters()
    if E5_DIR not in adapters:
        return None
    entries = [(f"models/{E5_DIR}/adapter/{p.name}", p) for p in adapters[E5_DIR]["files"]]
    return entries, {E5_DIR: {k: v for k, v in adapters[E5_DIR].items() if k != "files"}}


def manifest_for(name: str, entries: list[tuple[str, Path]], provenance: dict) -> dict:
    return {"dataset_name": name,
            "built_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "builder": "scripts/build_kaggle_upload.py",
            "files": {rel: {"sha256": sha256_file(src), "bytes": src.stat().st_size} for rel, src in entries},
            "provenance": provenance}


def write_zip(path: Path, manifest: dict, entries: list[tuple[str, Path]]) -> None:
    tmp = path.with_suffix(".zip.partial")
    with zipfile.ZipFile(tmp, "w") as z:
        z.writestr(zipfile.ZipInfo("MANIFEST.json", date_time=(2026, 12, 14, 0, 0, 0)),
                   json.dumps(manifest, indent=2, ensure_ascii=False), compress_type=zipfile.ZIP_DEFLATED)
        for rel, src in entries:
            assert "\\" not in rel and not rel.startswith("/")
            z.write(src, arcname=rel,
                    compress_type=zipfile.ZIP_STORED if rel.endswith(".safetensors") else zipfile.ZIP_DEFLATED)
    os.replace(tmp, path)


def secret_values() -> dict[str, bytes]:
    """{name: value} from .env and from secret-looking environment variables (values are never printed)."""
    vals = {}
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8", errors="replace").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                v = v.strip().strip("'\"")
                if len(v) >= 8:
                    vals[f".env:{k.strip()}"] = v.encode()
    for k, v in os.environ.items():
        if SECRET_ENV_KEY.search(k) and len(v) >= 8:
            vals[f"env:{k}"] = v.encode()
    return vals


def verify_zip(path: Path, expect_name: str) -> dict:
    """Re-open a zip: entries, MANIFEST, hashes, no test_v1 (pramaan-test: exactly test_v1.jsonl + .sha256 with the
    frozen SHA-256), secret scan. Returns a report; raises on any problem."""
    problems = []
    secrets = secret_values()
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        if "MANIFEST.json" not in names:
            problems.append("no MANIFEST.json at the zip root")
        man = json.loads(z.read("MANIFEST.json"))
        if man.get("dataset_name") != expect_name:
            problems.append(f"dataset_name {man.get('dataset_name')!r}, expected {expect_name!r}")
        backslash = [n for n in names if "\\" in n]
        nested_manifest = [n for n in names if n.endswith("MANIFEST.json") and n != "MANIFEST.json"]
        test_v1 = [n for n in names if "test_v1" in n] if expect_name != TEST_NAME else []
        if expect_name == TEST_NAME:
            if sorted(names) != sorted(["MANIFEST.json", *TEST_FILES]):
                problems.append(f"pramaan-test must hold exactly MANIFEST.json, test_v1.jsonl, test_v1.sha256: {sorted(names)}")
            elif not (hashlib.sha256(z.read("test_v1.jsonl")).hexdigest() == FROZEN["test_v1"]
                      == z.read("test_v1.sha256").decode().split()[0] == man.get("provenance", {}).get("test_v1_sha256")):
                problems.append("test_v1.jsonl in pramaan-test does not match the frozen SHA-256")
        listed = set(man["files"])
        extra = sorted(set(names) - listed - {"MANIFEST.json"})
        missing = sorted(listed - set(names))
        bad_hash = []
        hits = {}
        for n in names:
            data = z.read(n)
            if n != "MANIFEST.json" and n in listed and hashlib.sha256(data).hexdigest() != man["files"][n]["sha256"]:
                bad_hash.append(n)
            if SECRET_NAME.search(n):
                hits.setdefault(n, []).append("secret-looking file name")
            for label, pat in SECRET_PATTERNS.items():
                if pat.search(data):
                    hits.setdefault(n, []).append(label)
            for label, value in secrets.items():
                if value in data:
                    hits.setdefault(n, []).append(f"value of {label}")
    for label, lst in (("backslash in entry name", backslash), ("MANIFEST.json not at the root", nested_manifest),
                       ("test_v1 in the zip", test_v1), ("entries not in MANIFEST", extra),
                       ("MANIFEST files missing from the zip", missing), ("SHA-256 differs from MANIFEST", bad_hash)):
        if lst:
            problems.append(f"{label}: {lst}")
    if hits:
        problems.append(f"secret scan hits: {hits}")
    report = {"zip": path.name, "entries": len(names), "first_entry": names[0], "backslash_entries": len(backslash),
              "manifest_files": len(man["files"]), "secret_values_checked": len(secrets),
              "secret_patterns_checked": sorted(SECRET_PATTERNS), "secret_hits": hits, "problems": problems,
              "sha256": sha256_file(path), "bytes": path.stat().st_size, "dataset_name": man.get("dataset_name")}
    if problems:
        raise SystemExit(f"{path.name}: " + "; ".join(problems))
    return report


UPLOAD_STEPS = """# Kaggle upload steps

Built by `scripts/build_kaggle_upload.py` on {built}. Nothing here has been uploaded.

## 1. Datasets

| Dataset title (type exactly) | Upload this file | Size | SHA-256 |
|---|---|---|---|
| `pramaan-code` | `{ds}/pramaan-code.zip` | {code_bytes:,} bytes | `{code_sha}` |
| `pramaan-adapters` | `{ds}/pramaan-adapters.zip` | {ad_bytes:,} bytes | `{ad_sha}` |
| `pramaan-test` | `{ds}/pramaan-test.zip` | {test_bytes:,} bytes | `{test_sha}` |
{e5_row}

A dataset whose SHA-256 equals the one already on Kaggle does not need a new version. `pramaan-test` is attached
ONLY to the two test-part notebooks, and only for their single runs.

On kaggle.com: Datasets, New Dataset, give the title above, drag in the zip, Create. Keep them private.
The notebooks find each dataset by the `dataset_name` field inside its `MANIFEST.json`, not by the title or the URL
slug. If Kaggle unpacks the zip, the notebooks search `/kaggle/input` at any depth for `MANIFEST.json`. If Kaggle keeps
the zip file as it is, they find the zip under `/kaggle/input` and unpack it into `/kaggle/working/_unzipped/` first.
Either way every file is then checked against its SHA-256 before anything else runs.

`pramaan-code` holds {code_files} files and no test_v1. `pramaan-adapters` holds {ad_files} files: the E3, S0, E2 and E4
adapters. `pramaan-test` holds test_v1.jsonl and test_v1.sha256 only.

## 2. Notebooks

Import each notebook (File, Import Notebook) from `{nbdir}/`. For **every** notebook:

| Setting | Value |
|---|---|
| Add Input (datasets) | `pramaan-code` **and** `pramaan-adapters`{e5_input} (plus `pramaan-test` for the two test-part notebooks only) |
| Accelerator | GPU T4 x2 |
| Internet | On (pip installs vLLM; the base model is downloaded from Hugging Face) |
| Secrets | optional `HF_TOKEN` (only the eval notebooks' base-model identity check uses it) |

## 3. Order

1. Run `pramaan_smoke.ipynb` first (Run All).
   - The first code cell checks every attached dataset. On a problem it stops within the first minute with a message that
     starts `STOP:` and lists what is under `/kaggle/input`.
   - The linker test runs next, before any install or download. A linker failure ends the run with
     `SMOKE FAILED: link test`.
   - **Pass** is this line at the end of the log: `SMOKE PASSED (vLLM path)`. Anything else, including
     `SMOKE FAILED`, is a fail: download the log and do not start the full run.
2. Only after the smoke test passes, run `pramaan_eval.ipynb` (Run All). It runs `MODE = "val"` (val_v1, 200 items,
   all arms whose adapter is attached). The last cell writes `/kaggle/working/results_val.json` and shows a box
   reading `Saved results_val.json (sha256 …)`. For the cross-lingual run set `MODE = "val_multi"` in the first cell and
   Run All again. `MODE = "test"` stops in this notebook.
3. **test_v1, only after the val review and explicit approval: two frozen parts, each run once.**
   `pramaan_eval_testA.ipynb` (`TEST_PART = "A"`) and `pramaan_eval_testB.ipynb` (`TEST_PART = "B"`) have
   `MODE = "test"` fixed; do not edit them. Attach `pramaan-test` as an extra input and keep every other input attached
   (both parts check that every `ARMS_TEST` adapter is attached). Run All in each, in separate sessions (they can run
   at the same time). Each checks test_v1's frozen SHA-256 (`ae339e52…`), writes `test_protocol_<part>.json` before
   inference and `results_test_<part>.json` at the end, and refuses to run again in a session that already has either
   file. Wrong answers are not printed. Download each session's whole `/kaggle/working` output (the results, the
   protocol and `predictions/test/`).
4. Merge locally: `python scripts/merge_test_results.py <part A output folder> <part B output folder>` writes
   `results_test.json` (paired bootstrap over the same 2,000 items, recomputed from both parts' prediction files). It
   refuses if the parts' frozen settings, test_v1 SHA-256 or code differ.

test_v1 is only in `pramaan-test`. With `MODE` val / val_multi, and in the smoke notebook, an attached `pramaan-test`
stops the first cell.
"""


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--only", default="code,adapters,test,e5",
                    help="comma list of zips to (re)build: code, adapters, test, e5 (only if E5 is downloaded); the "
                         "others must exist and are verified")
    args = ap.parse_args()
    only = {x.strip() for x in args.only.split(",") if x.strip()}
    if only - {"code", "adapters", "test", "e5"}:
        raise SystemExit(f"--only: unknown {sorted(only - {'code', 'adapters', 'test', 'e5'})}")
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    code_zip, ad_zip = DATASETS_DIR / f"{CODE_NAME}.zip", DATASETS_DIR / f"{ADAPTERS_NAME}.zip"
    test_zip, e5_zip = DATASETS_DIR / f"{TEST_NAME}.zip", DATASETS_DIR / f"{E5_NAME}.zip"
    before = {z.name: sha256_file(z) for z in (code_zip, ad_zip, test_zip, e5_zip) if z.exists()}
    if not args.verify and "e5" in only:
        e5 = e5_entries()
        if e5 is None:
            print("E5: no verified download in models/e5_v1; pramaan-adapters-e5 is not built")
        else:
            write_zip(e5_zip, manifest_for(E5_NAME, e5[0], {"adapters": e5[1],
                                                            "adapter_base_model_name": "togethercomputer/Qwen3.5-4B"}), e5[0])
    if not args.verify and "test" in only:
        write_zip(test_zip, manifest_for(TEST_NAME, test_entries(), {
            "test_v1_sha256": FROZEN["test_v1"],
            "use": "pramaan_eval.ipynb MODE = \"test\" only: scored once, after the val review and explicit approval; "
                   "arms, prompts and settings are frozen before the run"}), test_entries())
    if not args.verify and "code" in only:
        code = code_entries()
        identity = json.loads((ROOT / "data/processed/base_model_identity_v1.json").read_text(encoding="utf-8"))
        write_zip(code_zip, manifest_for(CODE_NAME, code, {
            "val_v1_sha256": FROZEN["val_v1"], "val_multi_v1_sha256": FROZEN["val_multi_v1"],
            "test_v1": "not included; it is packaged separately after approval",
            "modules": list(CODE_MODULES),
            "reference_base_model": {"repo": "Qwen/Qwen3.5-4B",
                                     "commit": identity["repos"]["Qwen/Qwen3.5-4B"].get("commit")}}), code)
    if not args.verify and "adapters" in only:
        ad, ad_prov = adapter_entries()
        write_zip(ad_zip, manifest_for(ADAPTERS_NAME, ad, {"adapters": ad_prov,
                                                           "adapter_base_model_name": "togethercomputer/Qwen3.5-4B"}), ad)
    if not args.verify:
        import build_notebook
        import build_smoke_notebook
        build_smoke_notebook.main()
        build_notebook.main()
    reports = [verify_zip(code_zip, CODE_NAME), verify_zip(ad_zip, ADAPTERS_NAME), verify_zip(test_zip, TEST_NAME)]
    e5_report = verify_zip(e5_zip, E5_NAME) if e5_zip.exists() else None
    reports_all = reports + ([e5_report] if e5_report else [])
    for r in reports_all:
        print(json.dumps(r, indent=1))
    kept = {z: before[z] for z in before if z.split(".")[0].split("-")[-1] not in only or args.verify}
    for name, sha in kept.items():                   # a zip that was not rebuilt must be byte-identical
        if sha256_file(DATASETS_DIR / name) != sha:
            raise SystemExit(f"{name} changed although it was not rebuilt")
        print(f"{name}: not rebuilt, unchanged ({sha})")
    if not args.verify:
        built = json.loads(zipfile.ZipFile(code_zip).read("MANIFEST.json"))["built_utc"]
        (OUT / "UPLOAD_STEPS.md").write_text(UPLOAD_STEPS.format(
            built=built, ds=DATASETS_DIR.relative_to(ROOT).as_posix(), nbdir=NOTEBOOKS_DIR.relative_to(ROOT).as_posix(),
            code_bytes=reports[0]["bytes"], code_sha=reports[0]["sha256"],
            ad_bytes=reports[1]["bytes"], ad_sha=reports[1]["sha256"], test_bytes=reports[2]["bytes"],
            test_sha=reports[2]["sha256"], code_files=reports[0]["manifest_files"], ad_files=reports[1]["manifest_files"],
            e5_input=(f" **and** `{E5_NAME}`" if e5_report else ""),
            e5_row=(f"| `{E5_NAME}` | `{DATASETS_DIR.relative_to(ROOT).as_posix()}/{E5_NAME}.zip` | {e5_report['bytes']:,} bytes | "
                    f"`{e5_report['sha256']}` |" if e5_report else "")),
            encoding="utf-8")
        print(f"wrote {(OUT / 'UPLOAD_STEPS.md').relative_to(ROOT)}. Not uploaded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
