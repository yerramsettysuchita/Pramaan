"""Arm E5 (retrieval-grounded adapter): arm definition, training set (scripts/build_e5.py) and the optional
pramaan-adapters-e5 dataset in the notebooks' discovery cell."""
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from pramaan import eval_infer as ei  # noqa: E402

P = ROOT / "data" / "processed"


def jl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def test_e5_arm_is_e1_user_message_without_system_message():
    assert ei.ARMS["E5"]["adapter"] == "e5" and ei.ARMS["E5"]["system"] is None and ei.ARMS["E5"]["retrieval"] is True
    assert ei.arm_tokenizer("E5") == {"kind": "training", "file": ei.ADAPTERS["e5"] / "tokenizer.json"}
    item = next(i for i in jl(P / "val_v1.jsonl") if i["task"] == "T2")
    assert ei.user_message(item, "E5") == ei.user_message(item, "E1")
    assert ei.build_prompt(item, "E5") == ei.render_chat(ei.user_message(item, "E1"))
    assert ei.build_prompt(item, "E1") == ei.render_chat(ei.user_message(item, "E1"), ei.FORMAT_SPEC)
    assert ei.FORMAT_SPEC not in ei.build_prompt(item, "E5")
    assert len({ei.adapter_int_id(k) for k in ei.ADAPTERS}) == len(ei.ADAPTERS)        # one LoRA id per adapter


def test_e5_training_rows_render_exactly_as_inference_and_are_clean():
    if not (P / "e5_train.jsonl").exists():
        pytest.skip("run scripts/build_e5.py first")
    import build_e5
    rows, summary = build_e5.build()
    stored = jl(P / "e5_train.jsonl")
    assert [{k: r[k] for k in ("row_id", "lang", "task", "prompt", "completion")} for r in rows] == stored
    e3 = jl(P / "e3_train.jsonl")
    assert [r["completion"] for r in stored] == [r["completion"] for r in e3]
    assert summary["rendering_identical_to_build_prompt_E5"] == 2000
    assert summary["heldout_rule_rows_in_context"] == 0 and summary["rows_with_heldout_rule_in_context"] == 0
    assert all(v == 0 for c in summary["overlap"].values() for v in c.values())
    assert set(summary["overlap"]) == {"test_v1", "val_v1", "val_multi_v1"}
    checks = json.loads((P / "e5_train_checks.json").read_text(encoding="utf-8"))
    for name, sha in checks["files"].items():
        assert hashlib.sha256((P / name).read_bytes()).hexdigest() == sha


def test_context_rule_parser_sees_every_rule_line():
    import build_e5
    item = next(i for i in jl(P / "val_v1.jsonl") if i["task"] == "T1")
    msg = ei.user_message(item, "E5")
    lines = [l for l in msg.split("\n\nQuestion:\n")[0].splitlines()[1:] if "(no rule rows" not in l]
    assert len(build_e5.context_rule_ids(msg)) == len(lines)


@pytest.fixture
def input_root_with_fake_e5(tmp_path):
    import run_notebook_local as rnl
    if not all(z.exists() for z in rnl.ZIPS.values()):
        pytest.skip("run scripts/build_kaggle_upload.py first")
    root = rnl.make_input_root(tmp_path / "in")
    d = root / "pramaan-adapters-e5"
    if d.exists():                       # the real pramaan-adapters-e5.zip was built: make_input_root attached it
        return root
    f = d / "models" / "e5_v1" / "adapter" / "adapter_config.json"
    f.parent.mkdir(parents=True)
    f.write_text("{}", encoding="utf-8")
    man = {"dataset_name": "pramaan-adapters-e5", "built_utc": "test", "provenance": {},
           "files": {"models/e5_v1/adapter/adapter_config.json": {"sha256": hashlib.sha256(b"{}").hexdigest(), "bytes": 2}}}
    (d / "MANIFEST.json").write_text(json.dumps(man), encoding="utf-8")
    return root


@pytest.mark.parametrize("which", ["eval", "smoke"])
def test_optional_e5_dataset_is_verified_and_exported(monkeypatch, tmp_path, input_root_with_fake_e5, which):
    import run_notebook_local as rnl
    for k in ("PRAMAAN_ENGINE", "PRAMAAN_WORK_DIR", "PRAMAAN_INPUT_ROOT", "PRAMAAN_ADAPTERS_ROOT", "PRAMAAN_ADAPTERS_E5_ROOT"):
        monkeypatch.setenv(k, "")
    monkeypatch.setenv("PRAMAAN_LOCAL_WORK", str(tmp_path / "w"))
    assert rnl.run(notebook=which, input_root=input_root_with_fake_e5, first_cell_only=True) == 0
    assert os.environ["PRAMAAN_ADAPTERS_E5_ROOT"] == str(input_root_with_fake_e5 / "pramaan-adapters-e5")
    f = input_root_with_fake_e5 / "pramaan-adapters-e5" / "models" / "e5_v1" / "adapter" / "adapter_config.json"
    f.write_bytes(f.read_bytes() + b" ")                                       # one added byte: stop
    monkeypatch.setenv("PRAMAAN_LOCAL_WORK", str(tmp_path / "w2"))
    with pytest.raises(SystemExit, match="pramaan-adapters-e5: SHA-256 differs"):
        rnl.run(notebook=which, input_root=input_root_with_fake_e5, first_cell_only=True)
