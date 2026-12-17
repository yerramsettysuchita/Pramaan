"""Hugging Face release: build the model repo folder (E3, E4 and E5 adapters) and the dataset repo folder. Dry run by default.

Usage:
  python scripts/release_hf.py                     dry run (default, same as --dry-run): checks, then prints every
                                                   file that would be uploaded with its size and SHA-256
  python scripts/release_hf.py --build [--out release/hf]
                                                   checks, then writes the two folders and RELEASE_MANIFEST.json
                                                   (the output folder must not exist or be empty); uploads nothing
  python scripts/release_hf.py --upload --model-repo OWNER/NAME --dataset-repo OWNER/NAME \\
         --confirm "UPLOAD TO HUGGING FACE" [--public] [--message TEXT]
                                                   build, then upload with huggingface_hub (repos are created
                                                   private unless --public). The token comes from HF_TOKEN or the
                                                   cached login and is never printed.

Refuses (exit 1, nothing written or uploaded) when any check in pramaan.release.preflight fails: an unfilled result
placeholder in a card (run scripts/fill_results.py first), a secret-looking file name, a file that contains a
secret value from .env or the environment, or a frozen file that no longer matches its SHA-256. .env is never part
of a plan; only listed files are copied.

model/ (Hugging Face model repo)
  README.md               docs/MODEL_CARD.md with Hugging Face front matter, model-index from docs/MODEL_INDEX.yaml
  DATASET_CARD.md         docs/DATASET_CARD.md
  docs/                   the documents the cards refer to, the project README and assets/ (the figures)
  LICENSE, NOTICE         Apache 2.0 (our code); which licence covers what, with the EUR-Lex reuse terms
  LICENSE-Qwen3.5-4B.txt  Apache 2.0 text of Qwen/Qwen3.5-4B at the pinned commit (docs/third_party/)
  pramaan_package/        the installable verifier, resolver, rule table data and prompt builder (release_package.py)
  e3/, e4/, e5/           adapter files (verified against the downloaded artifact) + pramaan_config.json
  examples/infer.py       minimal transformers + peft inference (generated)
dataset/ (Hugging Face dataset repo)
  README.md               docs/DATASET_CARD.md with Hugging Face front matter (license: odbl, i.e. ODbL-1.0)
  MODEL_CARD.md           docs/MODEL_CARD.md
  data/...                the released data files (pramaan.release.DATA_FILES)
  LICENSE, LICENSE-Qwen3.5-4B.txt, NOTICE, docs/, pramaan_package/    as in model/
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pramaan import release as R  # noqa: E402

CONFIRM = "UPLOAD TO HUGGING FACE"


def model_index(root: Path) -> str:
    """docs/MODEL_INDEX.yaml without its comment lines. Unfilled placeholders stay in and stop the release (preflight)."""
    text = (root / "docs" / "MODEL_INDEX.yaml").read_text(encoding="utf-8")
    return "".join(l for l in text.splitlines(keepends=True) if not l.startswith("#"))


def model_front_matter(root: Path) -> str:
    b = R.base_identity(root)
    return ("---\n"
            "license: apache-2.0\n"
            f"base_model: {b['base_model']}\n"
            "library_name: peft\n"
            "language: [en, hi, te, fr]\n"
            "tags: [lora, cosmetics, eu-cosmetics-regulation]\n"
            + model_index(root) +
            "---\n\n")


# The table Hugging Face's dataset viewer shows. Without it the viewer opened on a GPU-check JSON file. Only one file format
# works per repository (the JSONL sets failed with "Parquet magic bytes not found" when listed beside this one).
VIEWER = (("rules", "train", "data/interim/rules_eu_v1.parquet"),)


def dataset_front_matter() -> str:
    configs = "".join(f"- config_name: {name}\n" + ("  default: true\n" if name == "rules" else "") +
                      f"  data_files:\n  - split: {split}\n    path: {path}\n" for name, split, path in VIEWER)
    return ("---\n"
            f"license: {R.DATA_LICENCE_HF}\n"                     # ODbL-1.0
            "language: [en, hi, te, fr]\n"
            "tags: [cosmetics, eu-cosmetics-regulation, benchmark]\n"
            f"configs:\n{configs}"
            "---\n\n")


def plan(root: Path = ROOT) -> dict[str, list[R.Entry]]:
    model: list[R.Entry] = []
    for key in R.RELEASE_ADAPTERS:
        model += R.adapter_entries(root, key, f"{key}/")
    model += [R.doc_entry(root, "docs/MODEL_CARD.md", "README.md", front_matter=model_front_matter(root)),
              R.doc_entry(root, "docs/DATASET_CARD.md", "DATASET_CARD.md"),
              R.Entry("examples/infer.py", data=R.inference_example(root))]
    model += R.licence_entries(root) + R.package_entries(root)
    model += R.linked_doc_entries(root) + R.asset_entries(root) + [R.project_readme_entry(root, "model card")]
    return {"model": R.relink(model), "dataset": dataset_plan(root)}


def dataset_plan(root: Path = ROOT) -> list[R.Entry]:
    entries = R.data_entries(root) + R.result_entries(root) + R.evidence_entries(root) + [
        R.doc_entry(root, "docs/DATASET_CARD.md", "README.md", front_matter=dataset_front_matter()),
        R.doc_entry(root, "docs/MODEL_CARD.md", "MODEL_CARD.md")] + R.licence_entries(root) + R.package_entries(root)
    return R.relink(entries + R.linked_doc_entries(root) + R.asset_entries(root) + [R.project_readme_entry(root, "dataset card")])


def upload(folder: Path, repo_id: str, repo_type: str, private: bool, message: str) -> None:
    try:
        from huggingface_hub import HfApi
    except ImportError:
        raise SystemExit("huggingface_hub is not installed; nothing uploaded")
    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type=repo_type, private=private, exist_ok=True)
    c = api.upload_folder(folder_path=str(folder), repo_id=repo_id, repo_type=repo_type, commit_message=message)
    print(f"uploaded {folder.name}/ to {repo_type} repo {repo_id} ({'private' if private else 'public'}), commit {c.oid}")


def main(argv: list[str] | None = None, root: Path = ROOT) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="the default")
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--upload", action="store_true")
    ap.add_argument("--out", default="release/hf")
    ap.add_argument("--model-repo")
    ap.add_argument("--dataset-repo")
    ap.add_argument("--confirm", default="")
    ap.add_argument("--public", action="store_true")
    ap.add_argument("--message", default="Pramaan release", help="commit message")
    a = ap.parse_args(argv)

    if a.upload and (a.confirm != CONFIRM or not a.model_repo or not a.dataset_repo):
        print(f'refused: --upload needs --model-repo, --dataset-repo and --confirm "{CONFIRM}"', file=sys.stderr)
        return 1
    try:
        p = plan(root)
    except R.ReleaseError as e:
        print(f"REFUSED. {e}", file=sys.stderr)
        return 1
    problems = R.preflight(root, p["model"]) + R.preflight(root, p["dataset"])
    if problems:
        print(f"REFUSED, nothing listed, written or uploaded. {R.ReleaseError(sorted(set(problems)))}", file=sys.stderr)
        return 1
    if not (a.build or a.upload):
        for name, entries in p.items():
            R.print_listing(f"{name}/ (Hugging Face {name} repo)", R.listing(entries), root)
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
        upload(out / "model", a.model_repo, "model", private=not a.public, message=a.message)
        upload(out / "dataset", a.dataset_repo, "dataset", private=not a.public, message=a.message)
    else:
        print("BUILD ONLY: nothing uploaded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
