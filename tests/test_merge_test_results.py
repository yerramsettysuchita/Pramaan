"""scripts/merge_test_results.py: merges the two FAKE test parts and refuses parts that differ (no GPU, no model)."""
import json
import re
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
ENV_KEYS = ("PRAMAAN_ENGINE", "PRAMAAN_WORK_DIR", "PRAMAAN_DATA_DIR", "PRAMAAN_INPUT_ROOT", "PRAMAAN_ADAPTERS_ROOT",
            "PRAMAAN_ADAPTERS_E5_ROOT", "PRAMAAN_FAKE_GPU_USED_GIB", "PRAMAAN_FAKE_GATE_FAIL", "PRAMAAN_FAKE_LOAD_FAIL",
            "PRAMAAN_RUN_PLAN_B", "PRAMAAN_LOCAL_WORK")


@pytest.fixture(scope="module")
def parts(tmp_path_factory):
    """Both test parts run once (FAKE) on the kaggle/datasets zips; returns the folder holding testA/ and testB/."""
    import os
    import run_notebook_local as rnl
    if not (all(z.exists() for z in rnl.ZIPS.values()) and rnl.TEST_ZIP.exists() and rnl.NB_TEST["A"].exists()):
        pytest.skip("run scripts/build_kaggle_upload.py first")
    saved = {k: os.environ.get(k) for k in ENV_KEYS}
    base = tmp_path_factory.mktemp("parts")
    root = rnl.make_input_root(base / "in", with_test=True)
    try:
        for part in ("A", "B"):
            for k in ENV_KEYS:
                os.environ.pop(k, None)
            os.environ["PRAMAAN_LOCAL_WORK"] = str(base / f"test{part}")
            assert rnl.run(notebook=f"test{part}", input_root=root) == 0
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return base


def _copy(parts, tmp_path):
    for p in ("testA", "testB"):
        shutil.copytree(parts / p, tmp_path / p)
    return tmp_path / "testA", tmp_path / "testB"


def _edit(path: Path, fn):
    d = json.loads(path.read_text(encoding="utf-8"))
    fn(d)
    path.write_text(json.dumps(d), encoding="utf-8")


def test_merge_writes_results_once(parts, tmp_path):
    import merge_test_results as mtr
    out = tmp_path / "results_test.json"
    assert mtr.main([str(parts / "testA"), str(parts / "testB"), "--out", str(out)]) == 0
    res = json.loads(out.read_text(encoding="utf-8"))
    assert res["mode"] == "test" and res["fake"] is True and len(res) == 16
    assert set(res["test_protocol"]["parts"]) == {"A", "B"}
    with pytest.raises(SystemExit, match="already exists"):
        mtr.main([str(parts / "testA"), str(parts / "testB"), "--out", str(out)])


@pytest.mark.parametrize("case", ["settings", "code", "items_sha", "run_setting", "pred_bytes", "swapped", "overlap"])
def test_merge_refuses_parts_that_differ(parts, tmp_path, case):
    import merge_test_results as mtr
    a, b = _copy(parts, tmp_path)
    pa, ra = a / "test_protocol_A.json", a / "results_test_A.json"

    def both(fn):                       # keep results.test_protocol == the protocol file, so the deeper check fires
        _edit(pa, fn)
        _edit(ra, lambda d: fn(d["test_protocol"]))
    if case == "settings":
        both(lambda d: d["frozen_before_run"]["sampling"].update(temperature=0.7))
        match = "frozen settings differ: \\['sampling'\\]"
    elif case == "code":
        both(lambda d: d["frozen_before_run"]["datasets_manifest_sha256"].update({"pramaan-code": "0" * 64}))
        match = "frozen settings differ: \\['datasets_manifest_sha256'\\]"
    elif case == "items_sha":
        _edit(ra, lambda d: d.update(items_sha256="0" * 64))
        match = "items SHA-256 is not the frozen test_v1"
    elif case == "run_setting":
        _edit(ra, lambda d: d.update(engine="hf"))
        match = "run setting 'engine' differs"
    elif case == "pred_bytes":
        f = next((a / "predictions" / "test").glob("E3.jsonl"))
        f.write_bytes(f.read_bytes() + b"\n")
        match = "E3.jsonl does not match its recorded SHA-256"
    elif case == "swapped":
        a, b = b, a
        match = "expected exactly one results_test_A.json"
    else:
        _edit(b / "results_test_B.json", lambda d: d["arms"].update({"E3": d["arms"]["E2"]}))
        match = "ran arms outside its frozen part"
    with pytest.raises(SystemExit, match=match):
        mtr.merge(a, b)


def test_merge_pairs_equal_the_notebook_pairs():
    import merge_test_results as mtr
    from build_notebook import CELLS
    code = "\n".join("".join(c["source"]) for c in CELLS if c["cell_type"] == "code")
    m = re.search(r"PAIRS = \[\(a, b\) for a, b in (\(\(.*?\)\))\n", code, re.S)
    assert m and eval(m.group(1)) == mtr.PAIRS
