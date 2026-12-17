"""Run kaggle/notebooks/pramaan_eval.ipynb (--notebook smoke: pramaan_smoke.ipynb; --notebook testA / testB: the two
frozen test-part notebooks) locally without a GPU (FAKE predictions, no installs, no HF, no vLLM).

Usage: python scripts/run_notebook_local.py [--notebook eval|smoke|testA|testB] [--mode val|val_multi]
                                            [--mode-test-guard] [--input-root DIR] [--first-cell-only]
The notebook's code cells run in order in one namespace with PRAMAAN_ENGINE=fake and PRAMAAN_INPUT_ROOT pointing at a
folder arranged like /kaggle/input. Without --input-root, kaggle/datasets/pramaan-code.zip, pramaan-adapters.zip and
(if built) pramaan-adapters-e5.zip are unpacked into a scratch folder as <root>/<slug>/... (make_input_root); testA /
testB also unpack pramaan-test.zip (FAKE predictions: a dry run of the test path, no model). --first-cell-only runs
only the first code cell (configuration + dataset discovery + SHA-256 check). --mode-test-guard runs test part A
WITHOUT pramaan-test attached and checks that the first cell stops.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASETS_DIR, NOTEBOOKS_DIR = ROOT / "kaggle" / "datasets", ROOT / "kaggle" / "notebooks"
NB = NOTEBOOKS_DIR / "pramaan_eval.ipynb"
NB_SMOKE = NOTEBOOKS_DIR / "pramaan_smoke.ipynb"
NB_TEST = {p: NOTEBOOKS_DIR / f"pramaan_eval_test{p}.ipynb" for p in ("A", "B")}
NOTEBOOKS = {"eval": NB, "smoke": NB_SMOKE, "testA": NB_TEST["A"], "testB": NB_TEST["B"]}
ZIPS = {"pramaan-code": DATASETS_DIR / "pramaan-code.zip", "pramaan-adapters": DATASETS_DIR / "pramaan-adapters.zip"}
TEST_ZIP = DATASETS_DIR / "pramaan-test.zip"      # attached only for the test parts (or with_test=True)
E5_ZIP = DATASETS_DIR / "pramaan-adapters-e5.zip"   # optional third adapters dataset: attached whenever it was built


def code_cells(nb_path: Path) -> list[str]:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def make_input_root(dest: Path, nested: bool = False, with_test: bool = False) -> Path:
    """Unpack both zips as dest/<slug>/... (nested=True: dest/<slug>/<slug>-v1/..., one level deeper, like a
    Kaggle mount with an extra folder); with_test=True also unpacks pramaan-test.zip. Returns dest."""
    zips = {**ZIPS, **({"pramaan-test": TEST_ZIP} if with_test else {}),
            **({"pramaan-adapters-e5": E5_ZIP} if E5_ZIP.exists() else {})}
    for name, z in zips.items():
        target = dest / name / (f"{name}-v1" if nested else "")
        with zipfile.ZipFile(z) as zf:
            zf.extractall(target)
    return dest


def run(mode_test_guard: bool = False, mode: str = "val", notebook: str = "eval", input_root: Path | None = None,
        first_cell_only: bool = False) -> int:
    work = Path(os.environ.get("PRAMAAN_LOCAL_WORK") or tempfile.mkdtemp(prefix="pramaan_nb_"))
    work.mkdir(parents=True, exist_ok=True)
    if mode_test_guard:
        notebook = "testA"
    if notebook in ("testA", "testB"):
        mode = "test"
    elif mode == "test":
        raise SystemExit("--mode test: test_v1 runs only in the test-part notebooks (--notebook testA / testB)")
    if input_root is None:
        input_root = Path(os.environ.get("PRAMAAN_INPUT_ROOT")
                          or make_input_root(work / "kaggle_input", with_test=(mode == "test" and not mode_test_guard)))
    os.environ.update({"PRAMAAN_ENGINE": "fake", "PRAMAAN_WORK_DIR": str(work), "PRAMAAN_INPUT_ROOT": str(input_root)})
    cells = code_cells(NOTEBOOKS[notebook])
    if first_cell_only:
        cells = cells[:1]
    saved_path, saved_mods = list(sys.path), set(sys.modules)
    try:      # the notebook puts the unpacked src/ on sys.path; undo that so a caller (pytest) keeps its own pramaan
        return _run_cells(cells, notebook, mode, mode_test_guard, first_cell_only, work, input_root)
    finally:
        sys.path[:] = saved_path
        for m in set(sys.modules) - saved_mods:
            if m == "pramaan" or m.startswith("pramaan."):
                del sys.modules[m]


def _run_cells(cells: list[str], notebook: str, mode: str, mode_test_guard: bool, first_cell_only: bool, work: Path,
               input_root: Path) -> int:
    ns: dict = {"__name__": "__main__"}
    for i, src in enumerate(cells):
        if notebook == "eval" and mode != "val":
            src = src.replace('MODE = "val"', f'MODE = "{mode}"')
        try:
            exec(compile(src, f"<{notebook} cell {i}>", "exec"), ns)
        except SystemExit as e:
            if mode_test_guard and "not attached: pramaan-test" in str(e):
                print(f"\nOK: cell {i} of test part A refused to run without the pramaan-test dataset: {e}")
                return 0
            raise
    if mode_test_guard:
        print("FAIL: MODE='test' ran without the pramaan-test dataset")
        return 1
    if first_cell_only:
        print(f"\nfirst cell passed: {sorted(ns['DATASETS'])} verified under {input_root}")
        return 0
    if notebook == "smoke":
        print(f"\nsmoke notebook finished; summary in {work / 'smoke' / 'smoke_summary.json'}")
        return 0
    name = f"results_test_{notebook[-1]}.json" if mode == "test" else f"results_{mode}.json"
    res = json.loads((work / name).read_text())
    print(f"\n{name} written to {work}; fake={res['fake']}; "
          + ", ".join(f"{a} exact {v['summary']['exact_accuracy']:.3f}" for a, v in res["arms"].items()))
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode-test-guard", action="store_true")
    ap.add_argument("--mode", default="val", choices=["val", "val_multi"])
    ap.add_argument("--notebook", default="eval", choices=["eval", "smoke", "testA", "testB"])
    ap.add_argument("--input-root", default=None)
    ap.add_argument("--first-cell-only", action="store_true")
    a = ap.parse_args()
    raise SystemExit(run(a.mode_test_guard, a.mode, a.notebook, Path(a.input_root) if a.input_root else None,
                         a.first_cell_only))
