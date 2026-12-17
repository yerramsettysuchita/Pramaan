"""scripts/analyse_results.py on FAKE Kaggle outputs (zips shaped like a /kaggle/working download); no GPU, no model."""
import json
import os
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
ENV_KEYS = ("PRAMAAN_ENGINE", "PRAMAAN_WORK_DIR", "PRAMAAN_DATA_DIR", "PRAMAAN_INPUT_ROOT", "PRAMAAN_ADAPTERS_ROOT",
            "PRAMAAN_ADAPTERS_E5_ROOT", "PRAMAAN_FAKE_GPU_USED_GIB", "PRAMAAN_FAKE_GATE_FAIL", "PRAMAAN_FAKE_LOAD_FAIL",
            "PRAMAAN_RUN_PLAN_B", "PRAMAAN_LOCAL_WORK")


def _zip_work(work: Path, dest: Path) -> Path:
    """Zip a local notebook work folder the way Kaggle's output download looks (plus a file that is not needed)."""
    with zipfile.ZipFile(dest, "w") as z:
        for p in work.rglob("*"):
            if p.is_file() and "kaggle_input" not in p.parts:
                z.write(p, "kaggle/working/" + p.relative_to(work).as_posix())
        z.writestr("kaggle/working/_unzipped/ignored.txt", "not extracted")
    return dest


@pytest.fixture(scope="module")
def outputs(tmp_path_factory):
    import run_notebook_local as rnl
    if not (all(z.exists() for z in rnl.ZIPS.values()) and rnl.TEST_ZIP.exists() and rnl.NB_TEST["A"].exists()):
        pytest.skip("run scripts/build_kaggle_upload.py first")
    saved = {k: os.environ.get(k) for k in ENV_KEYS}
    base = tmp_path_factory.mktemp("outputs")
    root, root_t = rnl.make_input_root(base / "in"), rnl.make_input_root(base / "in_t", with_test=True)
    zips = {}
    try:
        for name, kw in (("val", {"mode": "val"}), ("val_multi", {"mode": "val_multi"}),
                         ("test_A", {"notebook": "testA"}), ("test_B", {"notebook": "testB"})):
            for k in ENV_KEYS:
                os.environ.pop(k, None)
            os.environ["PRAMAAN_LOCAL_WORK"] = str(base / name)
            assert rnl.run(input_root=root_t if name.startswith("test") else root, **kw) == 0
            zips[name] = _zip_work(base / name, base / f"{name}.zip")
    finally:
        for k, v in saved.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    return zips


def test_val_and_val_multi_from_zips(outputs, tmp_path):
    import analyse_results as ar
    out = tmp_path / "res"
    ar.main(["--val", str(outputs["val"]), "--val-multi", str(outputs["val_multi"]), "--out", str(out)])
    assert not (out / "kaggle_outputs" / "val" / "_unzipped").exists()           # only the needed members
    an = json.loads((out / "analysis_val.json").read_text(encoding="utf-8"))
    res = json.loads((out / "results_val.json").read_text(encoding="utf-8"))
    assert an["fake"] is True and an["items_sha256"] == res["items_sha256"]
    for a, v in res["arms"].items():                                             # re-scored == the notebook's numbers
        assert an["arms"][a]["summary"]["exact_accuracy"] == v["summary"]["exact_accuracy"]
        assert an["arms"][a]["summary"]["flag_f1"] == v["summary"]["flag_f1"]
        assert an["arms"][a]["bootstrap"]["exact_accuracy"] == v["bootstrap"]["exact_accuracy"]
    assert set(an["arms"]) >= {"E3_certified", "E4_certified"} and "certified_note" in an
    assert all(m in an["arms"]["E3"]["bootstrap"] for m in ar.HEADLINE)
    assert set(an["arms"]["E3"]["groups"]["rules"]) == {"seen"}                 # val_v1 has no held-out items
    assert "E3_certified-E3" in an["paired"] and "E3-E0" in an["paired"]
    vm = json.loads((out / "analysis_val_multi.json").read_text(encoding="utf-8"))
    assert set(vm["arms"]["E3"]["groups"]["script"]) == {"en+fr", "hi+te"}
    assert set(vm["cross_lingual"]["E3"]["per_lang"]) == {"en", "fr", "hi", "te"}
    md = (out / "analysis_val_multi.md").read_text(encoding="utf-8")
    assert "### hi, te" in md and "FAKE predictions" in md
    ar.main(["--val", str(outputs["val"]), "--out", str(out)])                   # same inputs again: unchanged, no error
    (out / "analysis_val.md").write_text("edited", encoding="utf-8")
    with pytest.raises(SystemExit, match="different content"):
        ar.main(["--val", str(outputs["val"]), "--out", str(out)])


def test_test_parts_from_zips_are_merged_and_analysed(outputs, tmp_path):
    import analyse_results as ar
    out = tmp_path / "res"
    ar.main(["--test-a", str(outputs["test_A"]), "--test-b", str(outputs["test_B"]), "--out", str(out)])
    res = json.loads((out / "results_test.json").read_text(encoding="utf-8"))
    an = json.loads((out / "analysis_test.json").read_text(encoding="utf-8"))
    assert res["test_protocol"]["merged_from"] == ["A", "B"] and len(res) == 16
    assert list(an["arms"])[:len(res["arms"])] == list(res["arms"])
    assert set(an["arms"]["E3"]["groups"]["rules"]) == {"seen", "unseen"}
    assert an["arms"]["E5_certified"]["note"] == ar.CERT_NOTE
    with pytest.raises(SystemExit, match="go together"):
        ar.main(["--test-a", str(outputs["test_A"]), "--out", str(tmp_path / "x")])


def test_certified_answer_keeps_only_what_the_verifier_confirms():
    import analyse_results as ar
    item = next(json.loads(l) for l in (ROOT / "data/processed/val_v1.jsonl").read_text(encoding="utf-8").splitlines()
                if json.loads(l)["gold"]["flags"] and json.loads(l)["gold"]["label_warnings"])
    g = item["gold"]
    wrong = {"flags": g["flags"] + [{"inci": "NOT IN THE LIST", "rule_id": "EU-II-1", "verdict": "not_allowed"},
                                    {**g["flags"][0], "rule_id": "EU-II-999999"}],
             "label_warnings": g["label_warnings"] + ["AQUA"], "cannot_verify": g["cannot_verify"] + ["AQUA"]}
    rec = {"id": item["id"], "text": "<verdict>" + json.dumps(wrong) + "</verdict>", "parse_status": "ok"}
    out, c = ar.certify_record(rec, item)
    kept = json.loads(out["text"][len("<verdict>"):-len("</verdict>")])
    assert kept == g                                                    # every wrong claim removed, the right ones kept
    assert (c["flag_rejected"], c["label_warning_rejected"], c["cannot_verify_rejected"], c["hallucinated_ingredients"]) \
        == (2, 1, 1, 1)
    none, c0 = ar.certify_record({"id": item["id"], "text": "no verdict", "parse_status": "no_verdict"}, item)
    assert c0["parsed"] == 0 and none["text"] == "no verdict"


def test_unsafe_zip_member_is_refused(tmp_path):
    import analyse_results as ar
    z = tmp_path / "bad.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("../results_val.json", "{}")
    with pytest.raises(SystemExit, match="unsafe member"):
        ar.extract(z, tmp_path / "x")


TORCHAO = ("ImportError: Found an incompatible version of torchao. Found version 0.10.0, but only versions above "
           "0.16.0 are supported")


def _fail_arm(src: Path, dest: Path, results_name: str, arm: str, status="check_failed", sha=None) -> Path:
    """A copy of a fake output zip in which `arm` moved from results.arms to failed_arms, the way run_eval records a
    float32 check that raised (history = the float16 run with its predictions SHA-256)."""
    with zipfile.ZipFile(src) as zi, zipfile.ZipFile(dest, "w") as zo:
        for info in zi.infolist():
            data = zi.read(info)
            if info.filename.endswith("/" + results_name):
                r = json.loads(data)
                a = r["arms"].pop(arm)
                r["failed_arms"][arm] = {"status": status, "engine": "hf", "dtype": "float32", "reason": TORCHAO,
                                         "error_file": "error_hf-fp32.txt",
                                         "history": [{"status": "pending_fp32_check", "engine": "vllm", "dtype": "float16",
                                                      "predictions_sha256": sha or a["predictions_sha256"],
                                                      "pending_fp32_check": ["x"]}]}
                data = json.dumps(r).encode("utf-8")
            zo.writestr(info, data)
    return dest


def test_failed_arm_scored_from_float16_and_marked_val_and_val_multi(outputs, tmp_path):
    import analyse_results as ar
    val = _fail_arm(outputs["val"], tmp_path / "v.zip", "results_val.json", "S0")
    vm = _fail_arm(outputs["val_multi"], tmp_path / "vm.zip", "results_val_multi.json", "E4")
    out = tmp_path / "res"
    ar.main(["--val", str(val), "--val-multi", str(vm), "--out", str(out)])
    an = json.loads((out / "analysis_val.json").read_text(encoding="utf-8"))
    s0 = an["arms"]["S0"]
    assert s0["status"] == "fp32_check_not_run" and s0["summary"]["n"] == 200
    assert s0["note"].startswith("† fp32 check not run (torchao 0.10.0 vs peft >0.16.0 in Kaggle image); "
                                 "degenerate items scored as wrong")
    assert all(an["arms"][a]["status"] == "ok" for a in an["arms"] if a != "S0")
    assert an["unchecked_arms"]["S0"]["failure"]["status"] == "check_failed" and an["not_scored_arms"] == {}
    md = (out / "analysis_val.md").read_text(encoding="utf-8")
    assert "| S0 † |" in md and "## Arms scored without the float32 check" in md and "| S0 |" not in md
    v2 = json.loads((out / "analysis_val_multi.json").read_text(encoding="utf-8"))
    assert v2["arms"]["E4"]["status"] == v2["arms"]["E4_certified"]["status"] == "fp32_check_not_run"
    assert v2["paired_status"]["E4-E3"] == "fp32_check_not_run" and v2["paired_status"]["E3_certified-E3"] == "ok"
    assert "E4" in v2["cross_lingual"]
    assert "| E4-E3 † |" in (out / "analysis_val_multi.md").read_text(encoding="utf-8")


def test_failed_arm_with_wrong_sha_or_other_status_is_not_scored(outputs, tmp_path):
    import analyse_results as ar
    bad = _fail_arm(outputs["val"], tmp_path / "bad.zip", "results_val.json", "S0", sha="0" * 64)
    out = tmp_path / "r1"
    ar.main(["--val", str(bad), "--out", str(out)])
    an = json.loads((out / "analysis_val.json").read_text(encoding="utf-8"))
    assert "S0" not in an["arms"] and "does not match" in an["not_scored_arms"]["S0"]["reason"]
    assert "**S0**: " in (out / "analysis_val.md").read_text(encoding="utf-8")
    gf = _fail_arm(outputs["val"], tmp_path / "gf.zip", "results_val.json", "S0", status="gate_failed")
    out = tmp_path / "r2"
    ar.main(["--val", str(gf), "--out", str(out)])
    an = json.loads((out / "analysis_val.json").read_text(encoding="utf-8"))
    assert "S0" not in an["arms"] and an["not_scored_arms"]["S0"]["status"] == "gate_failed"


def test_failed_arm_in_a_test_part_is_scored_after_the_merge(outputs, tmp_path):
    import analyse_results as ar
    b = _fail_arm(outputs["test_B"], tmp_path / "b.zip", "results_test_B.json", "S0")
    out = tmp_path / "res"
    ar.main(["--test-a", str(outputs["test_A"]), "--test-b", str(b), "--out", str(out)])
    res = json.loads((out / "results_test.json").read_text(encoding="utf-8"))
    an = json.loads((out / "analysis_test.json").read_text(encoding="utf-8"))
    assert "S0" not in res["arms"] and "S0" in res["failed_arms"]
    assert an["arms"]["S0"]["status"] == "fp32_check_not_run" and an["arms"]["S0"]["summary"]["n"] == 2000
    assert an["paired_status"]["E3-S0"] == "fp32_check_not_run"


def _checks_file(path: Path, results: dict, split: str, outcomes: dict, **change) -> Path:
    """A fp32_repeat_checks.json as pramaan_gpu_checks.ipynb writes it. outcomes: {arm: repeats in float32 (None: not run)}"""
    from pramaan import eval_infer as ei, run_eval as rv
    rows = [{"split": split, "arm": a, "id": "x", "float16_repeats": True, "float32_repeats": v, "verdict": "?", "report_sha256": "ab",
             "fp16_predictions_sha256": results["failed_arms"][a]["history"][-1]["predictions_sha256"]} for a, v in outcomes.items()]
    data = {"fake": results["fake"], "repetition_rule": rv.REPETITION_RULE, "prompt_builder": ei.PROMPT_BUILDER_VERSION,
            "base_model": results["base_model"], "base_revision": results["base_revision"], "checks": rows, **change}
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _results_in(z: Path, name: str) -> dict:
    with zipfile.ZipFile(z) as f:
        return json.loads(f.read("kaggle/working/" + name))


def test_fp32_checks_lift_the_mark_or_reject_the_arm(outputs, tmp_path):
    """Both outcomes of the later float32 check, in one test split: S0 repeats in float32 too, E4 does not."""
    import analyse_results as ar
    from pramaan import fill as F
    b = _fail_arm(outputs["test_B"], tmp_path / "b1.zip", "results_test_B.json", "S0")
    b = _fail_arm(b, tmp_path / "b2.zip", "results_test_B.json", "E4")
    args = ["--test-a", str(outputs["test_A"]), "--test-b", str(b)]
    ar.main([*args, "--out", str(tmp_path / "plain")])
    plain = json.loads((tmp_path / "plain/analysis_test.json").read_text(encoding="utf-8"))
    f = _checks_file(tmp_path / "c.json", _results_in(b, "results_test_B.json"), "test", {"S0": True, "E4": False})
    ar.main([*args, "--fp32-checks", str(f), "--out", str(tmp_path / "res")])
    an = json.loads((tmp_path / "res/analysis_test.json").read_text(encoding="utf-8"))
    s0 = an["arms"]["S0"]                                                     # repeats: model behaviour, no mark, same numbers
    assert s0["status"] == "ok" and s0["fp32_check"]["model_behaviour"] == ["x"] and not s0["note"].startswith("†")
    assert s0["summary"] == plain["arms"]["S0"]["summary"] and s0["bootstrap"] == plain["arms"]["S0"]["bootstrap"]
    assert an["paired_status"]["E3-S0"] == "ok" and an["unchecked_arms"] == {}
    e4 = an["not_scored_arms"]["E4"]                                          # float16 only: the gate rejects the arm
    assert e4["status"] == "gate_failed" and "float16 only" in e4["reason"]
    assert "E4" not in an["arms"] and "E4_certified" not in an["arms"] and "E4-E3" not in an["paired"]
    md = (tmp_path / "res/analysis_test.md").read_text(encoding="utf-8")
    assert "| S0 |" in md and "| S0 † |" not in md and "## Arms whose float32 check ran later" in md and "**E4**: float16 gate failed" in md
    apart = an["not_scored_float16"]                                          # its float16 numbers: in their own table only
    assert set(apart) == {"E4", "E4_certified"} and "not_scored_float16" not in plain
    for a, v in apart.items():
        assert v == {m: plain["arms"][a]["bootstrap"][m] for m in an["headline_metrics"]}, a
    before, table = md.split("## Not scored: float16 numbers of arms that failed the float32 check")
    assert "| E4 |" in table and "| E4_certified |" in table and "These are not results." in table
    assert "| E4" not in before and "Not scored: float16" not in (tmp_path / "plain/analysis_test.md").read_text(encoding="utf-8")
    loaded = {"an_test": {"data": an, "sha256": "x"}}
    with pytest.raises(Exception, match="E4"):                                # a document cannot quote them as a result by accident
        F.resolve("an_test.E4.exact_accuracy", loaded)
    assert F.resolve("an_test.S0.exact_accuracy", loaded).endswith("%") and len(F.resolve("an_test.S0.predictions_sha256", loaded)) == 64
    assert (tmp_path / "res/results_test.json").read_bytes() == (tmp_path / "plain/results_test.json").read_bytes()
    with pytest.raises(SystemExit, match="nothing was overwritten"):          # never on top of the existing analysis
        ar.main([*args, "--fp32-checks", str(f), "--out", str(tmp_path / "plain")])
    assert json.loads((tmp_path / "plain/analysis_test.json").read_text(encoding="utf-8")) == plain


def test_fp32_checks_that_did_not_run_or_do_not_belong(outputs, tmp_path):
    import analyse_results as ar
    v = _fail_arm(outputs["val"], tmp_path / "v.zip", "results_val.json", "S0")
    res = _results_in(v, "results_val.json")
    f = _checks_file(tmp_path / "none.json", res, "val", {"S0": None})        # the check did not run: the mark stays
    ar.main(["--val", str(v), "--fp32-checks", str(f), "--out", str(tmp_path / "r")])
    an = json.loads((tmp_path / "r/analysis_val.json").read_text(encoding="utf-8"))
    assert an["arms"]["S0"]["status"] == "fp32_check_not_run" and "S0" in an["unchecked_arms"]
    for name, change, match in (("fake", {"fake": not res["fake"]}, "fake="), ("rule", {"repetition_rule": "x"}, "repetition_rule"),
                                ("base", {"base_revision": "x"}, "base_revision")):
        f = _checks_file(tmp_path / f"{name}.json", res, "val", {"S0": True}, **change)
        with pytest.raises(SystemExit, match=match):
            ar.main(["--val", str(v), "--fp32-checks", str(f), "--out", str(tmp_path / name)])
    f = _checks_file(tmp_path / "sha.json", res, "val", {"S0": True})
    f.write_text(f.read_text(encoding="utf-8").replace(res["failed_arms"]["S0"]["history"][-1]["predictions_sha256"], "0" * 64), encoding="utf-8")
    with pytest.raises(SystemExit, match="another float16 predictions file"):
        ar.main(["--val", str(v), "--fp32-checks", str(f), "--out", str(tmp_path / "sha")])


def test_cited_exact_needs_the_gold_rule_ids():
    import analyse_results as ar
    from pramaan import eval_report as er
    item = next(json.loads(l) for l in (ROOT / "data/processed/val_v1.jsonl").read_text(encoding="utf-8").splitlines()
                if json.loads(l)["task"] == "T2" and json.loads(l)["gold"]["flags"])
    g = item["gold"]
    right = {**g}
    wrong = {**g, "flags": [{**g["flags"][0], "rule_id": "EU-II-999999"}] + g["flags"][1:]}
    recs = [{"id": item["id"], "text": "<verdict>" + json.dumps(x) + "</verdict>", "parse_status": "ok"}
            for x in (right, wrong)]
    rows = [ar.add_cited_exact(er.score_predictions([item], [r]), [item], [r])[0] for r in recs]
    assert rows[0]["exact"] and rows[0]["cited_exact"]
    assert rows[1]["exact"] and not rows[1]["cited_exact"]                # exact ignores rule_id; cited_exact does not
    assert ar.metric(rows, "cited_exact") == 0.5 and ar.metric(rows, "exact_accuracy") == 1.0
    assert "cited_exact" in ar.METRICS and "cited_exact" not in ar.HEADLINE


def test_fill_marks_unchecked_arms_and_requires_the_footnote():
    from pramaan import fill as F
    arm = {"status": "fp32_check_not_run", "summary": {"exact_accuracy": 0.25}, "bootstrap": {}, "engine": "vllm"}
    loaded = {"an_val": {"data": {"arms": {"S0": arm, "E3": {**arm, "status": "ok"}},
                                  "paired": {"E3-S0": {"exact_accuracy": [0.1, 0.0, 0.2]}},
                                  "paired_status": {"E3-S0": "fp32_check_not_run"}}, "sha256": "x", "path": None}}
    assert F.resolve("an_val.S0.exact_accuracy", loaded) == "25.0% †"
    assert F.resolve("an_val.E3.exact_accuracy", loaded) == "25.0%"
    assert F.resolve("an_val.E3-S0.exact_accuracy", loaded).endswith(" †")
    assert F.resolve("an_val.S0.engine", loaded) == "vllm"
    _, probs = F.render("S0: {{an_val.S0.exact_accuracy}}\n", loaded, "doc")
    assert probs and F.UNCHECKED_FOOTNOTE in probs[0]
    text, probs = F.render("S0: {{an_val.S0.exact_accuracy}}\n\n† fp32 check not run: scored from float16.\n", loaded, "doc")
    assert probs == [] and "25.0% †" in text
