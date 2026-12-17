"""The LOCAL_FP8 guard in pramaan.fill (docs/RELEASE_TODO.md): the real Kaggle results_val.json passes; any
LOCAL_FP8-only key, at the top level or per arm, is refused by name and nothing is written."""
import copy
import hashlib
import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from pramaan import fill as F  # noqa: E402

FIXTURE = ROOT / "tests/fixtures/kaggle_results_val.json"
FIXTURE_SHA = "e1bc791e26b8ab198e841e73414a042dda8c79d440fc0e7ca79c75980f3bf5a5"   # results_val.json in the Kaggle val output
LOCAL_FP8 = ROOT / "_local/results/dryrun_val_fake/results_val.LOCAL_FP8.json"


def _real():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def _write(d: Path, data) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    (d / "results_val.json").write_text(json.dumps(data), encoding="utf-8")
    return d


def _docs_state():
    return {t: hashlib.sha256((ROOT / t).read_bytes()).hexdigest() for t in F.TARGETS}, \
        (ROOT / "docs/templates").exists()


def test_fixture_is_the_unchanged_kaggle_file_with_the_confirmed_keys():
    assert hashlib.sha256(FIXTURE.read_bytes()).hexdigest() == FIXTURE_SHA
    r = _real()
    assert sorted(r) == sorted(["arms", "base_model", "base_revision", "cross_lingual", "engine", "failed_arms", "fake",
                                "items", "items_sha256", "max_new_tokens", "mode", "n_boot", "paired", "skipped_arms",
                                "tokenizer_check", "test_protocol"])
    for v in r["arms"].values():
        assert sorted(v) == ["bootstrap", "by_task", "dtype", "engine", "gate", "output", "predictions_sha256", "summary"]


def test_real_kaggle_file_passes_the_guard(tmp_path):
    assert F.local_only_keys(_real()) == []
    loaded, problems = F.load_results(ROOT, _write(tmp_path, _real()))
    assert problems == [] and "val" in loaded


@pytest.mark.parametrize("where,key", [("top", "label"), ("top", "local_run"),
                                       ("arm", "label"), ("arm", "local_gate"), ("arm", "quantization")])
def test_each_local_key_is_refused_by_name_and_nothing_is_written(tmp_path, where, key):
    data = copy.deepcopy(_real())
    if where == "top":
        data[key] = "x"
        named = key
    else:
        data["arms"]["E3"][key] = "x"
        named = f"arms.E3.{key}"
    d = _write(tmp_path, data)
    loaded, problems = F.load_results(ROOT, d, allow_fake=True)          # --allow-fake does not open this door
    assert "val" not in loaded and len(problems) == 1 and named in problems[0] and "LOCAL_FP8" in problems[0]
    before = _docs_state()
    with pytest.raises(F.FillError) as e:
        F.fill(ROOT, d)
    assert any(named in p for p in e.value.problems)
    assert _docs_state() == before


def test_renamed_local_fp8_file_is_refused(tmp_path):
    if not LOCAL_FP8.exists():
        pytest.skip("_local/ LOCAL_FP8 dry-run file is not on this machine")
    d = tmp_path / "r"
    d.mkdir()
    shutil.copyfile(LOCAL_FP8, d / "results_val.json")
    loaded, problems = F.load_results(ROOT, d, allow_fake=True)
    assert "val" not in loaded
    msg = [p for p in problems if "LOCAL_FP8" in p]
    assert msg and all(k in msg[0] for k in ("label", "local_run", "local_gate", "quantization"))
    before = _docs_state()
    with pytest.raises(F.FillError):
        F.fill(ROOT, d)
    assert _docs_state() == before


def test_analyse_results_refuses_a_local_results_file_before_copying_it(tmp_path):
    import zipfile
    import analyse_results as AR
    data = copy.deepcopy(_real())
    data["local_run"] = {"x": 1}
    z = tmp_path / "out.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("results_val.json", json.dumps(data))
    out = tmp_path / "res"
    with pytest.raises(AR.AnalysisError) as e:
        AR.main(["--val", str(z), "--out", str(out)])
    assert "local_run" in str(e.value)
    assert not (out / "results_val.json").exists() and not (out / "analysis_val.json").exists()
    with pytest.raises(AR.AnalysisError):
        AR.analyse_mode("val", data, {}, "0" * 64)
