"""Kaggle release: build the two Kaggle dataset folders. Dry run by default.

  pramaan-eu-cosmetic-rules   the E3, E4 and E5 adapters, the data, the cards, an example and the pramaan package
  pramaan-code                a new version of the code dataset the notebooks use: every file of
                              kaggle/datasets/pramaan-code.zip byte for byte, plus the pramaan package and licences

Usage:
  python scripts/release_kaggle.py                 dry run (default, same as --dry-run): checks, then prints every
                                                   file that would be uploaded with its size and SHA-256
  python scripts/release_kaggle.py --build --owner KAGGLE_USER [--out release/kaggle]
                                                   checks, then writes the folders, dataset-metadata.json and
                                                   RELEASE_MANIFEST.json (a folder must not exist or be empty)
  python scripts/release_kaggle.py --upload --owner KAGGLE_USER --confirm "UPLOAD TO KAGGLE" [--public]
                                                   build, then upload both with the kaggle package: a new version
                                                   of a dataset that exists, a new dataset otherwise
                                                   (private unless --public; folders uploaded as zip). Credentials
                                                   come from the kaggle package's own configuration and are never
                                                   read or printed here.

Refuses (exit 1, nothing written or uploaded) when any check in pramaan.release.preflight fails: an unfilled result
placeholder in a card (run scripts/fill_results.py first), a secret-looking file name (kaggle.json included), a
file that contains a secret value from .env or the environment, or a frozen file that no longer matches its SHA-256.

Folder layout of pramaan-eu-cosmetic-rules
  MODEL_CARD.md, DATASET_CARD.md     the cards from docs/
  LICENSE, NOTICE                    Apache 2.0 (our code); which licence covers what, with the EUR-Lex reuse terms
  LICENSE-Qwen3.5-4B.txt             Apache 2.0 text of Qwen/Qwen3.5-4B at the pinned commit (docs/third_party/)
  pramaan_package/                   the installable verifier, resolver, rule table data and prompt builder
  adapters/e3/, e4/, e5/             adapter files (verified against the downloaded artifact) + pramaan_config.json
  data/...                           the released data files (pramaan.release.DATA_FILES)
  examples/infer.py                  minimal transformers + peft inference (generated)
  docs/                              LIMITATIONS.md, ADAPTION_FINDINGS.md and ADAPTION_RUNS.md, which the cards refer to
  dataset-metadata.json              title, id OWNER/pramaan-eu-cosmetic-rules, licence ODbL-1.0 (the data derives from
                                     Open Beauty Facts; NOTICE says what covers the adapters, the code and the EU text)
pramaan-code keeps licence "other": it is mostly code (Apache 2.0) with some ODbL rows; its NOTICE lists both.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pramaan import release as R  # noqa: E402

CONFIRM = "UPLOAD TO KAGGLE"
SLUG = "pramaan-eu-cosmetic-rules"
TITLE = "Pramaan EU cosmetic rule adapters and data"
CODE_SLUG = "pramaan-code"
CODE_ZIP = "kaggle/datasets/pramaan-code.zip"
VERSION_NOTE = "card redesign with figures"
ABOUT = {"subtitle": "Rule-verified EU cosmetic ingredient data, adapters and results",
         "description": "# Pramaan: EU cosmetic rules, data, adapters and results\n\n"
         "LoRA adapters E3, E4 and E5 for Qwen/Qwen3.5-4B, the rule table of Regulation (EC) No 1223/2009 (Annexes II to VI), the "
         "training and evaluation sets, the result and analysis files, and the verifier as a Python package. Start with "
         "`MODEL_CARD.md` and `DATASET_CARD.md`.\n\n"
         "**Licence.** The data is ODbL-1.0. It contains information from [Open Beauty Facts](https://world.openbeautyfacts.org), "
         "© Open Beauty Facts contributors, made available under the Open Database License. Our code and adapter weights are "
         "Apache 2.0; `NOTICE` lists every source and its terms.\n\n"
         "Regulatory information only. Not medical, legal or safety advice."}


def metadata(owner: str, title: str = TITLE, slug: str = SLUG, licence: str = R.DATA_LICENCE,
             about: dict | None = None) -> bytes:
    meta = {"title": title, "id": f"{owner}/{slug}", "licenses": [{"name": licence}], **(about or {})}
    return (json.dumps(meta, indent=2) + "\n").encode("utf-8")


def plan(root: Path = ROOT, owner: str = "OWNER") -> list[R.Entry]:
    entries: list[R.Entry] = []
    for key in R.RELEASE_ADAPTERS:
        entries += R.adapter_entries(root, key, f"adapters/{key}/")
    entries += R.data_entries(root) + R.result_entries(root) + R.evidence_entries(root)
    entries += [R.doc_entry(root, "docs/MODEL_CARD.md", "MODEL_CARD.md"),
                R.doc_entry(root, "docs/DATASET_CARD.md", "DATASET_CARD.md"),
                R.Entry("examples/infer.py", data=R.inference_example(root)),
                R.Entry("dataset-metadata.json", data=metadata(owner, about=ABOUT))]
    entries += R.licence_entries(root) + R.package_entries(root)
    return R.relink(entries + R.linked_doc_entries(root) + R.asset_entries(root))


def plan_code(root: Path = ROOT, owner: str = "OWNER") -> list[R.Entry]:
    """pramaan-code as it is on Kaggle (each file checked against its MANIFEST.json) + the package and licences.

    The notebooks find the dataset by MANIFEST.json and check only the files listed there, so added files do not
    change a run. The zip itself is not changed. test_v1 must never be in it."""
    with zipfile.ZipFile(root / CODE_ZIP) as z:
        files = {n: z.read(n) for n in z.namelist() if not n.endswith("/")}
    listed = json.loads(files["MANIFEST.json"])["files"]
    entries = [R.Entry(n, data=b) for n, b in files.items()]
    bad = [e.dest for e in entries if e.dest != "MANIFEST.json" and (listed.get(e.dest) or {}).get("sha256") != e.sha256()]
    bad += [f"{n} (test_v1 is never part of {CODE_SLUG})" for n in files if "test_v1" in n]
    if bad or set(listed) != set(files) - {"MANIFEST.json"}:
        raise R.ReleaseError([f"{CODE_ZIP} does not match its MANIFEST.json: {b}" for b in bad or ["file list"]])
    return entries + R.licence_entries(root) + R.package_entries(root) \
        + [R.Entry("dataset-metadata.json", data=metadata(owner, CODE_SLUG, CODE_SLUG, "other"))]


def plans(root: Path = ROOT, owner: str = "OWNER") -> dict[str, list[R.Entry]]:
    return {CODE_SLUG: plan_code(root, owner), SLUG: plan(root, owner)}      # upload order


def checked(response, what: str):
    """Kaggle's client returns some failures instead of raising them."""
    if response is None or getattr(response, "error", None) or str(getattr(response, "status", "")).lower() != "ok":
        raise SystemExit(f"{what} FAILED, stopping: {getattr(response, 'error', None) or response}")
    return response


def upload(folder: Path, public: bool) -> None:
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        raise SystemExit("the kaggle package is not installed; nothing uploaded")
    api = KaggleApi()
    api.authenticate()
    ref = json.loads((folder / "dataset-metadata.json").read_text(encoding="utf-8"))["id"]
    if ref in {d.ref for d in api.dataset_list(mine=True, search=folder.name)}:      # a new version; title and description are kept
        licence = json.loads((folder / "dataset-metadata.json").read_text(encoding="utf-8"))["licenses"]
        with tempfile.TemporaryDirectory() as tmp:
            api.dataset_metadata(ref, tmp)
            meta_file = Path(tmp) / "dataset-metadata.json"
            info = json.loads(meta_file.read_text(encoding="utf-8"))["info"]
            checked(api.dataset_create_version(folder=str(folder), version_notes=VERSION_NOTE, dir_mode="zip"), f"new version of {ref}")
            print(f"added a version of {ref}: {VERSION_NOTE}")
            if public:
                keep = {k: info[k] for k in ("title", "subtitle", "description", "keywords") if info.get(k)}
                meta_file.write_text(json.dumps({**keep, "isPrivate": False, "licenses": licence}), encoding="utf-8")
                api.dataset_metadata_update(ref, tmp)
                print(f"{ref} is set to public")
        return
    checked(api.dataset_create_new(folder=str(folder), public=public, dir_mode="zip"), f"creating {folder.name}")
    print(f"created Kaggle dataset from {folder} ({'public' if public else 'private'})")


def main(argv: list[str] | None = None, root: Path = ROOT) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="the default")
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--upload", action="store_true")
    ap.add_argument("--out", default="release/kaggle")
    ap.add_argument("--owner")
    ap.add_argument("--confirm", default="")
    ap.add_argument("--public", action="store_true")
    ap.add_argument("--only", choices=(CODE_SLUG, SLUG), help="build or upload this dataset only")
    a = ap.parse_args(argv)

    if a.upload and (a.confirm != CONFIRM or not a.owner):
        print(f'refused: --upload needs --owner and --confirm "{CONFIRM}"', file=sys.stderr)
        return 1
    if a.build and not a.owner:
        print("refused: --build needs --owner (the Kaggle user that will own the dataset)", file=sys.stderr)
        return 1
    try:
        p = {n: e for n, e in plans(root, a.owner or "OWNER").items() if a.only in (None, n)}
    except R.ReleaseError as e:
        print(f"REFUSED. {e}", file=sys.stderr)
        return 1
    problems = sorted({x for entries in p.values() for x in R.preflight(root, entries)})
    if problems:
        print(f"REFUSED, nothing listed, written or uploaded. {R.ReleaseError(problems)}", file=sys.stderr)
        return 1
    if not (a.build or a.upload):
        for name, entries in p.items():
            R.print_listing(f"{name}/ (Kaggle dataset)", R.listing(entries), root)
        print("DRY RUN: nothing written, nothing uploaded.")
        return 0
    out = Path(a.out) if Path(a.out).is_absolute() else root / a.out
    try:
        for name, entries in p.items():
            rows = R.build(out / name, entries)
            print(f"built {out / name}: {len(rows)} files, every SHA-256 re-checked")
    except R.ReleaseError as e:
        print(f"REFUSED. {e}", file=sys.stderr)
        return 1
    if a.upload:
        for name in p:
            upload(out / name, public=a.public)
    else:
        print("BUILD ONLY: nothing uploaded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
