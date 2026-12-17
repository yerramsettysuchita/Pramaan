"""Fill every result placeholder in the release documents from the Kaggle results files.

Usage:
  python scripts/fill_results.py                    fill README.md and docs/*.md (strict: all or nothing)
  python scripts/fill_results.py --check            resolve everything and report problems, write nothing
  python scripts/fill_results.py --list             list every placeholder and the results key it needs
  python scripts/fill_results.py --check --allow-fake   the same check against FAKE results (template test only;
                                                       never with a fill)
  options: --results-dir DIR (default results/fp32_checked/ when it exists, else results/)

Results files (downloaded from the Kaggle notebook's output, section 10 of notebooks/pramaan_eval.ipynb):
  results/results_val.json        always needed (placeholders {{val.*}})
  results/results_test.json       needed by {{test.*}}; exists only after the one approved test_v1 run
  results/results_val_multi.json  needed by {{val_multi.*}}
  results/analysis_<mode>.json    needed by {{an_val.*}}, {{an_test.*}}, {{an_val_multi.*}} (scripts/analyse_results.py)
results/fp32_checked/ holds the same files analysed with the later float32 checks (analyse_results.py --fp32-checks).
Each file is checked first: "fake" must be false, "mode" must match, and "items_sha256" must equal the frozen
SHA-256 of the item file (data/processed/<split>.sha256). The grammar is in src/pramaan/fill.py.

Strict: if any placeholder cannot be filled (a missing file, arm, pair or key, a None value, a stray brace), the
script prints every problem, exits 1 and writes nothing. On success it writes the filled documents, keeps the
placeholder versions in docs/templates/*.tmpl (so it can be run again when results change) and records the
SHA-256 of every results file used in docs/templates/fill_state.json. No network, no git.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pramaan import fill as F  # noqa: E402


def main(argv: list[str] | None = None, root: Path = ROOT) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results-dir", default="results/fp32_checked" if (root / "results/fp32_checked").is_dir() else "results")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--check", action="store_true")
    g.add_argument("--list", action="store_true")
    ap.add_argument("--allow-fake", action="store_true", help="with --check only: accept fake results")
    a = ap.parse_args(argv)
    if a.allow_fake and not a.check:
        print("refused: --allow-fake only works with --check (fake predictions are never filled in)", file=sys.stderr)
        return 1
    results_dir = Path(a.results_dir)
    if not results_dir.is_absolute():
        results_dir = root / results_dir

    if a.list:
        rows = F.inventory(root)
        for r in rows:
            print(f"{r['file']}:{r['line']}\t{{{{{r['placeholder']}}}}}\t{r['needs']}")
        by_src = {}
        for r in rows:
            by_src.setdefault(r["placeholder"].split(".")[0], set()).add(r["placeholder"])
        print(f"{len(rows)} placeholder occurrences, {len({r['placeholder'] for r in rows})} distinct; "
              + "; ".join(f"{s}: {len(v)} distinct" for s, v in sorted(by_src.items())))
        bad = [r for r in rows if r["needs"].startswith("INVALID")]
        return 1 if bad else 0

    try:
        p = F.plan(root, results_dir, allow_fake=a.allow_fake) if a.check else F.fill(root, results_dir)
    except F.FillError as e:
        print(f"FAILED, nothing written. {e}", file=sys.stderr)
        return 1
    for name, v in p["loaded"].items():
        print(f"used {v['path'].name}  sha256 {v['sha256']}")
    for t, info in p["targets"].items():
        print(f"{'checked' if a.check else 'filled'} {t}: {info['placeholders']} placeholders")
    if a.check:
        print("check passed" + (" against FAKE results (templates only)" if a.allow_fake else "") + "; nothing written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
