"""The bigger-model baseline on val_v1 (scripts/build_large_notebook.py, analyse_large_baseline.py), with the fake engine and
with the stored E1 answers as a stand-in. No model is run, and nothing here is a result."""
import json
import os
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import analyse_large_baseline as A  # noqa: E402
import build_large_notebook as N  # noqa: E402


def test_the_notebook_is_the_build_private_and_validation_only(tmp_path):
    p = tmp_path / "n.ipynb"
    N.B.write_notebook(p, N.build_cells())
    assert p.read_bytes() == N.OUT.read_bytes()
    src = "\n".join("".join(c["source"]) for c in json.loads(p.read_text(encoding="utf-8"))["cells"])
    assert "test_v1" not in src and N.METADATA["is_private"] and N.METADATA["dataset_sources"] == ["suchitayerramsetty/pramaan-code"]


def test_the_notebook_runs_with_the_fake_engine(tmp_path, monkeypatch):
    inputs, work = tmp_path / "in", tmp_path / "w"
    shutil.copytree(ROOT / "release/v1.1/kaggle/pramaan-code", inputs / "pramaan-code", copy_function=os.link if inputs.drive == ROOT.drive else shutil.copy2)
    for k, v in (("PRAMAAN_ENGINE", "fake"), ("PRAMAAN_WORK_DIR", str(work)), ("PRAMAAN_INPUT_ROOT", str(inputs))):
        monkeypatch.setenv(k, v)
    mods, path = {m: sys.modules[m] for m in list(sys.modules) if m == "pramaan" or m.startswith("pramaan.")}, list(sys.path)
    for m in mods:
        del sys.modules[m]
    ns = {"__name__": "__large__"}
    try:
        for c in json.loads(N.OUT.read_text(encoding="utf-8"))["cells"]:
            if c["cell_type"] == "code":
                exec(compile("".join(c["source"]), "<cell>", "exec"), ns)
    finally:
        sys.path[:] = path
        for m in [m for m in sys.modules if m == "pramaan" or m.startswith("pramaan.")]:
            del sys.modules[m]
        sys.modules.update(mods)
    assert (work / "baseline_large.zip").is_file()
    run = json.loads((work / "baseline_large/run.json").read_text(encoding="utf-8"))
    meta = json.loads((work / "baseline_large/qwen3.5-9b_E1.meta.json").read_text(encoding="utf-8"))
    assert run["fake"] and run["items"] == 200 and meta["vllm_settings"]["tensor_parallel_size"] == 2 and meta["base_model_commit"] == N.REVISION
    with pytest.raises(SystemExit, match="dry run"):
        A.analyse(work / "baseline_large")


@pytest.fixture
def stand_in(tmp_path):
    """E1's own answers under the name of the bigger model: every difference to E1 must be exactly zero."""
    meta = json.loads((A.STORED / "E1.meta.json").read_text(encoding="utf-8"))
    meta.update(base_model_repo=N.MODEL, base_model_commit=N.REVISION)
    shutil.copyfile(A.STORED / "E1.jsonl", tmp_path / "qwen3.5-9b_E1.jsonl")
    (tmp_path / "qwen3.5-9b_E1.meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (tmp_path / "run.json").write_text(json.dumps({"fake": False, "model": N.MODEL, "revision": N.REVISION, "predictions_sha256": meta["predictions_sha256"]}), encoding="utf-8")
    return tmp_path


def test_the_analysis_uses_the_published_scoring(stand_in):
    d = A.analyse(stand_in)
    assert d["arms"]["Qwen3.5-9B"] == d["arms"]["E1"] and d["pairs"]["Qwen3.5-9B-E1"]["exact_accuracy"] == [0, 0, 0]
    old = json.loads(A.PUBLISHED.read_text(encoding="utf-8"))["paired"]["E5-E1"]["exact_accuracy"]
    new = d["pairs"]["E5-Qwen3.5-9B"]["exact_accuracy"]
    assert new == pytest.approx(old)
    assert d["lenient"]["rewritten"] == {"Qwen3.5-9B": 0, "E1": 0, "E5": 0} and d["lenient"]["arms"] == d["arms"]
    assert d["content"]["rewritten"] == {"Qwen3.5-9B": 0, "E1": 0, "E5": 0} and d["content"]["arms"] == d["arms"]
    with pytest.raises(ValueError, match="the parse audit has answers"):       # the text of the real run is refused for other numbers
        A.markdown(d)


def test_the_lenient_parser_accepts_a_bare_list_and_nothing_else():
    from pramaan.score import parse_verdict
    flag = '{"inci":"X","rule_id":"EU-II-1","verdict":"not_allowed"}'
    new = A.lenient_text(f"<verdict>[{flag}]</verdict>\nWhy.")
    assert parse_verdict(new) == {"flags": [json.loads(flag)], "label_warnings": [], "cannot_verify": []} and new.endswith("</verdict>\nWhy.")
    whole = f'{{"flags":[{flag}],"label_warnings":[],"cannot_verify":[]}}'
    for same in (f"<verdict>{whole}</verdict>", f"<verdict>{whole}\nWhy.\n</verdict>", f"<verdict>{whole}\nWhy.", f"<verdict>[{flag}]",
                 f'<verdict>[{flag}],"label_warnings":[]}}</verdict>', f"[{flag}]", "<verdict>3</verdict>", ""):
        assert A.lenient_text(same) == same


def test_the_third_parser_also_reads_a_complete_object_and_nothing_else():
    from pramaan.score import parse_verdict
    flag = '{"inci":"X","rule_id":"EU-II-1","verdict":"not_allowed"}'
    whole = f'{{"flags":[{flag}],"label_warnings":["Y"],"cannot_verify":[]}}'
    for text in (f"<verdict>{whole}\nWhy.\n</verdict>", f"<verdict>{whole}\nWhy."):
        assert parse_verdict(A.content_text(text, "invalid_json")) == json.loads(whole)
    assert parse_verdict(A.content_text(f"<verdict>[{flag}]</verdict>", "invalid_json"))["flags"] == [json.loads(flag)]
    for same, status in ((f"<verdict>{whole}</verdict>\nWhy.", "ok"), (f'<verdict>[{flag}],"label_warnings":[]}}</verdict>', "invalid_json"), (f"<verdict>{whole}", "truncated"),
                         ('<verdict>{"flags":[]}\nWhy.', "invalid_json"), (whole, "no_verdict"), ("", "no_verdict")):
        assert A.content_text(same, status) == same


@pytest.mark.parametrize("text,status,kind", [
    ("<verdict>[]</verdict>", "invalid_json", A.BARE), ('<verdict>[],"label_warnings":[]}</verdict>', "invalid_json", A.BROKEN),
    ('<verdict>{"flags":[],"label_warnings":[],"cannot_verify":[]}\nWhy.', "invalid_json", A.TAG), ('<verdict>{"flags":[]}\nWhy.', "invalid_json", A.MISSING),
    ("<verdict>[", "truncated", A.TRUNCATED), ("no answer", "no_verdict", A.OTHER), ('<verdict>{"flags":[}', "invalid_json", A.OTHER)])
def test_the_audit_names_the_reason(text, status, kind):
    assert A.why_unreadable(text, status)[0] == kind


@pytest.mark.skipif(not (A.FOLDER / "run.json").is_file(), reason="the Kaggle run is not in this copy")
def test_the_stored_analysis_is_what_the_answers_give():
    d = json.loads(json.dumps(A.analyse()))
    assert d == json.loads((A.FOLDER / "analysis.json").read_text(encoding="utf-8")) and A.markdown(d) == (A.FOLDER / "analysis.md").read_text(encoding="utf-8")
    assert d["predictions_sha256"].startswith("7dafe9e3") and d["items_sha256"].startswith("c73eb1fc")
    a = d["parse_audit"]["Qwen3.5-9B"]
    assert a["parse_status"]["invalid_json"] == 126 and {k: v["answers"] for k, v in a["unreadable"].items()} == {A.BARE: 79, A.TAG: 35, A.BROKEN: 12, A.TRUNCATED: 1}
    from pramaan.readme_facts import facts
    f = facts(ROOT)
    for doc in ("README.md", "docs/MODEL_CARD.md"):
        text = (ROOT / doc).read_text(encoding="utf-8")
        assert 0 < text.index(f["large.strict"]) < text.index(f["large.lenient"]) < text.index(f["large.content"]) < text.index(f["large.meaning"])


@pytest.mark.parametrize("key,value", [("prompt_sha256", "0"), ("sampling", {}), ("dtype", "float32")])
def test_another_prompt_or_decoding_is_refused(stand_in, key, value):
    p = stand_in / "qwen3.5-9b_E1.meta.json"
    meta = json.loads(p.read_text(encoding="utf-8"))
    meta[key] = value
    p.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(SystemExit, match=f"{key} differs"):
        A.analyse(stand_in)
