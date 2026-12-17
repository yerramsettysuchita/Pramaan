"""kaggle/notebooks/pramaan_eval.ipynb (+ the test-part notebooks) and pramaan_smoke.ipynb: structure, style, dataset discovery + SHA-256 check,
the test_v1 guarantees (only from pramaan-test, only with MODE = "test", scored once) and FAKE end-to-end runs (no GPU)
against the upload zips (kaggle/datasets/) unpacked like /kaggle/input. The notebooks are in kaggle/notebooks/."""
import ast
import hashlib
import json
import os
import re
import shutil
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
DATASETS_DIR, NOTEBOOKS_DIR = ROOT / "kaggle" / "datasets", ROOT / "kaggle" / "notebooks"
NB = NOTEBOOKS_DIR / "pramaan_eval.ipynb"
NB_SMOKE = NOTEBOOKS_DIR / "pramaan_smoke.ipynb"
NB_TEST = {p: NOTEBOOKS_DIR / f"pramaan_eval_test{p}.ipynb" for p in ("A", "B")}
ZIPS = {"pramaan-code": DATASETS_DIR / "pramaan-code.zip", "pramaan-adapters": DATASETS_DIR / "pramaan-adapters.zip"}
TEST_ZIP = DATASETS_DIR / "pramaan-test.zip"
TEST_V1_SHA = "ae339e52032f6725becc7cac1a928dcda56d01d62f5a3951d989e122d45811d6"
E5_ZIP = DATASETS_DIR / "pramaan-adapters-e5.zip"
ARMS7 = ["E0", "E0-3shot", "E1", "E3", "S0", "E2", "E4"]
ARMS_ALL = ARMS7 + (["E5"] if E5_ZIP.exists() else [])          # E5 runs when its dataset was built and attached
ARCHIVED = "kaggle_inputs/ (pramaan-eval-v1b, -v2) was moved to _archive/kaggle_superseded_2026-12-16/ on 2026-12-16: " \
    "superseded by kaggle/ (scripts/build_kaggle_upload.py); its files and sha256 are listed in that folder's MANIFEST.md"
PKG_V1 = ROOT / "_archive" / "kaggle_v1_superseded" / "pramaan-eval-v1"   # frozen and archived; must stay untouched
ENV_KEYS = ("PRAMAAN_ENGINE", "PRAMAAN_WORK_DIR", "PRAMAAN_DATA_DIR", "PRAMAAN_INPUT_ROOT", "PRAMAAN_ADAPTERS_ROOT",
            "PRAMAAN_FAKE_GPU_USED_GIB", "PRAMAAN_FAKE_GATE_FAIL", "PRAMAAN_FAKE_LOAD_FAIL", "PRAMAAN_RUN_PLAN_B")


@pytest.fixture(scope="module")
def input_root(tmp_path_factory):
    """Both upload zips unpacked as <root>/<slug>/..., the way Kaggle mounts attached datasets."""
    if not all(z.exists() for z in ZIPS.values()):
        pytest.skip("run scripts/build_kaggle_upload.py first")
    import run_notebook_local as rnl
    return rnl.make_input_root(tmp_path_factory.mktemp("kaggle_input"))


@pytest.fixture(scope="module")
def input_root_with_test(tmp_path_factory):
    """The three upload zips (code, adapters, test) unpacked like /kaggle/input."""
    if not (all(z.exists() for z in ZIPS.values()) and TEST_ZIP.exists()):
        pytest.skip("run scripts/build_kaggle_upload.py first")
    import run_notebook_local as rnl
    return rnl.make_input_root(tmp_path_factory.mktemp("kaggle_input_test"), with_test=True)


@pytest.fixture
def clean_env(monkeypatch):
    """run_notebook_local and the discovery cell write os.environ; monkeypatch restores every key afterwards."""
    for k in ENV_KEYS:
        monkeypatch.setenv(k, "")
    return monkeypatch


@pytest.fixture(scope="module")
def nb():
    if not NB.exists():
        pytest.skip("run scripts/build_notebook.py first")
    return json.loads(NB.read_text(encoding="utf-8"))


def _src(nb, kind):
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == kind]


def test_cells_are_valid_python_and_defaults_are_safe(nb):
    assert nb["nbformat"] == 4 and nb["metadata"]["kaggle"]["accelerator"] == "gpu"
    code = _src(nb, "code")
    for c in code:
        ast.parse(c)
    allsrc = "\n".join(code)
    assert 'MODE = "val"' in allsrc and "CONFIRM_TEST" not in allsrc
    assert 'if MODE not in ("val", "val_multi", "test"):' in allsrc and f'TEST_V1_SHA256 = "{TEST_V1_SHA}"' in allsrc


def test_research_style_and_numbered_sections(nb):
    text = "\n".join(_src(nb, "markdown") + _src(nb, "code"))
    for colour in ("#111B31", "#193D56", "#116A70", "#F6FAFC", "#CEDFE7", "#177D79", "#19485C"):
        assert colour in text
    assert "letter-spacing:0.22em;text-transform:uppercase" in text and "border-radius:12px" in text
    heads = re.findall(r'<a id="(s\d\d)"></a>\s+## (\d\d)\. ([^·\n]+) · ([^\n]+)', "\n".join(_src(nb, "markdown")))
    assert [h[1] for h in heads] == [f"{i:02d}" for i in range(1, 11)]
    assert all(a == f"s{n}" for a, n, *_ in heads)
    assert "<svg" in text and "oracle retrieval" in text.lower()


def test_fake_end_to_end_and_test_guard(clean_env, tmp_path, input_root):
    import run_notebook_local as rnl
    clean_env.setenv("PRAMAAN_FAKE_GATE_FAIL", "E1")          # E1 fails the fp16 gate -> fp32 transformers rerun
    clean_env.setenv("PRAMAAN_LOCAL_WORK", str(tmp_path / "run"))
    assert rnl.run(input_root=input_root) == 0
    res = json.loads((tmp_path / "run" / "results_val.json").read_text())
    assert res["fake"] is True and res["mode"] == "val" and res["max_new_tokens"] == 2048
    assert (res["arms"]["E1"]["engine"], res["arms"]["E1"]["dtype"]) == ("fake:hf", "float32")
    assert (res["arms"]["E3"]["engine"], res["arms"]["E3"]["dtype"]) == ("fake:vllm", "float16")
    assert {"vllm-gpu0.log", "vllm-gpu1.log", "hf-fp32.log"} <= {p.name for p in (tmp_path / "run" / "logs" / "val").iterdir()}
    assert res["arms"]["E3"]["summary"]["exact_accuracy"] == 1.0
    assert res["arms"]["E0"]["summary"]["parse_rate"] == 0.0
    lo, hi = res["arms"]["E1"]["bootstrap"]["exact_accuracy"][1:]
    assert lo < 0.5 < hi
    clean_env.setenv("PRAMAAN_LOCAL_WORK", str(tmp_path / "guard"))
    assert rnl.run(mode_test_guard=True, input_root=input_root) == 0


def test_notebook_stops_when_gpu_is_busy(clean_env, tmp_path, input_root):
    import run_notebook_local as rnl
    clean_env.setenv("PRAMAAN_FAKE_GPU_USED_GIB", "12.4")
    clean_env.setenv("PRAMAAN_LOCAL_WORK", str(tmp_path / "busy"))
    with pytest.raises(SystemExit, match="GPU busy: Run > Restart & clear outputs, then Run All"):
        rnl.run(input_root=input_root)
    assert not (tmp_path / "busy" / "predictions" / "val" / "E0.jsonl").exists()


def test_kernel_never_imports_torch_or_vllm(nb):
    code = "\n".join(_src(nb, "code"))
    assert "import torch" not in code and "from vllm" not in code and "make_vllm" not in code
    assert "rv.evaluate(" in code and "rv.gpu_check(" in code


def test_max_model_len_8192_in_every_mode_asserted_on_the_workers_encoding(nb):
    code = "\n".join(_src(nb, "code"))
    assert "MAX_MODEL_LEN = 8192" in code and "rv.MAX_MODEL_LEN" in code
    assert "LONGEST[g] = max(map(len, w))" in code and "worst = max(LONGEST.values())" in code
    assert "assert worst + ei.MAX_NEW_TOKENS <= MAX_MODEL_LEN" in code


V1_MANIFEST_SHA = "49ef158277bfd7036d1419cb12fef8ffeb2fbc1162cf46e238f9e1a5e0ea45d0"   # v1 as packaged; kept untouched


def _sha(p):
    import hashlib
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def test_v1_package_is_untouched():
    if not (PKG_V1 / "MANIFEST.json").exists():
        pytest.skip("run scripts/package_kaggle.py --version v1 first")
    assert _sha(PKG_V1 / "MANIFEST.json") == V1_MANIFEST_SHA
    man = json.loads((PKG_V1 / "MANIFEST.json").read_text(encoding="utf-8"))
    assert all(_sha(PKG_V1 / rel) == f["sha256"] for rel, f in man["files"].items())


def test_v1b_package_is_v1_data_with_current_code():
    pytest.skip(ARCHIVED)


def test_v2_package_manifest_adapters_and_val_multi():
    pytest.skip(ARCHIVED)


def test_fake_val_multi_run_reports_cross_lingual_consistency(clean_env, tmp_path, input_root):
    """Option A (per-arm tokenizer) is packaged, so MODE = "val_multi" runs again."""
    import run_notebook_local as rnl
    clean_env.setenv("PRAMAAN_LOCAL_WORK", str(tmp_path / "multi"))
    assert rnl.run(mode="val_multi", input_root=input_root) == 0
    res = json.loads((tmp_path / "multi" / "results_val_multi.json").read_text())
    assert res["mode"] == "val_multi" and list(res["arms"]) == ["E0-3shot", "E3", "E4"]
    assert set(res["cross_lingual"]) == {"E0-3shot", "E3", "E4"} and res["test_protocol"] is None
    tc = res["tokenizer_check"]
    assert tc["split"] == "val_multi_v1" and tc["policy"] == "per-arm-v1"
    assert sum(tc["texts"].values()) == 753 * len(ARMS_ALL) + 2 * 2000


def test_tokenizer_cell_checks_each_arms_worker_encoder_against_its_intended_tokenizer(nb):
    code = "\n".join(_src(nb, "code"))
    assert 'TRAINING_TOKENIZER_SHA256 = "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523"' in code
    assert "WORKER_TOKS = rv.ArmTokenizers(str(LOCAL_BASE))" in code and "w = [WORKER_TOKS.encoder(arm)(t) for t in ts]" in code
    assert '(enc_train if ei.arm_tokenizer(arm)["kind"] == "training" else enc_base)' in code
    assert 'tk_base(t, truncation=True, max_length=MAX_MODEL_LEN + 1, add_special_tokens=True)' in code   # vLLM's text path
    assert "assert n_bad == 0" in code and '"tokenizer_check": TOK_CHECK' in code
    assert code.index('(WORK / "tokenizer_check.json").write_text') < code.index("assert n_bad == 0")
    assert "blocked" not in code


def test_fake_val_run_records_the_tokenizer_check(clean_env, tmp_path, input_root):
    import run_notebook_local as rnl
    clean_env.setenv("PRAMAAN_LOCAL_WORK", str(tmp_path / "val"))
    assert rnl.run(mode="val", input_root=input_root) == 0
    tc = json.loads((tmp_path / "val" / "tokenizer_check.json").read_text())
    res = json.loads((tmp_path / "val" / "results_val.json").read_text())
    assert res["tokenizer_check"] == tc and tc["mode"] == "val" and tc["split"] == "val_v1"
    assert list(tc["texts"]) == [f"val_v1 · {a}" for a in ARMS_ALL] + ["e3_train · prompt", "e3_train · full example"]
    assert sum(tc["texts"].values()) == 200 * len(ARMS_ALL) + 2 * 2000
    assert tc["intended"] == {a: ("AutoTokenizer(base)" if a in ("E0", "E0-3shot", "E1") else "training tokenizer.json")
                              for a in ARMS_ALL}
    assert len(tc["training_tokenizer_sha256"]) == len(ARMS_ALL) - 3
    assert tc["skipped"].startswith("FAKE:") and res["test_protocol"] is None


TEST_PART_ARMS = {"A": ["E0-3shot", "E3", "E0", "E1"], "B": ["S0", "E2", "E4"] + (["E5"] if "E5" in ARMS_ALL else [])}


def test_fake_test_parts_end_to_end_run_once_and_merge(clean_env, tmp_path, input_root, input_root_with_test, capsys):
    import run_notebook_local as rnl
    import merge_test_results as mtr
    res, proto = {}, {}
    for part in ("A", "B"):
        work = tmp_path / f"test{part}"
        clean_env.setenv("PRAMAAN_LOCAL_WORK", str(work))
        assert rnl.run(notebook=f"test{part}", input_root=input_root_with_test) == 0
        out = capsys.readouterr().out
        assert not (work / "results_test.json").exists()
        res[part] = json.loads((work / f"results_test_{part}.json").read_text())
        proto[part] = json.loads((work / f"test_protocol_{part}.json").read_text())
        r, pr = res[part], proto[part]
        assert r["mode"] == "test" and r["items"] == "test_v1.jsonl" and r["items_sha256"] == TEST_V1_SHA
        assert sorted(r["arms"]) == sorted(TEST_PART_ARMS[part])
        assert r["test_protocol"] == pr and pr["part"] == part and pr["frozen_before_run"]["test_v1_sha256"] == TEST_V1_SHA
        assert pr["frozen_before_run"]["arms"] == ARMS_ALL                 # the full plan in both parts
        assert pr["frozen_before_run"]["tokenizer_policy"] == "per-arm-v1" and "scored once" in pr["statement"]
        assert f"test part {part}: GPU workers {pr['part_worker_groups']}" in out
        assert r["tokenizer_check"]["split"] == "test_v1"
        assert "wrong answers are counted, not shown" in out and "PROMPT\n" not in out and "GOLD\n" not in out
        with pytest.raises(SystemExit, match=f"test part {part} is run once"):   # same session again: refused
            rnl.run(notebook=f"test{part}", input_root=input_root_with_test)
    assert proto["A"]["frozen_before_run"] == proto["B"]["frozen_before_run"]   # same frozen settings and code
    groups = proto["B"]["part_worker_groups"]
    if "E5" in ARMS_ALL:                                                 # E5 and E4 on different GPUs
        assert [g for g in groups if "E5" in g] != [g for g in groups if "E4" in g]
    assert [sorted(g) for g in proto["A"]["part_worker_groups"]] == [["E0-3shot", "E3"], ["E0", "E1"]]
    val = tmp_path / "val_keys"
    clean_env.setenv("PRAMAAN_LOCAL_WORK", str(val))
    assert rnl.run(mode="val", input_root=input_root) == 0            # a val run (code + adapters, no pramaan-test)
    val_keys = sorted(json.loads((val / "results_val.json").read_text()))
    assert sorted(res["A"]) == sorted(res["B"]) == val_keys            # same schema in every mode and part
    merged = mtr.merge(tmp_path / "testA", tmp_path / "testB")
    assert sorted(merged) == val_keys and list(merged["arms"]) == ARMS_ALL
    assert merged["items_sha256"] == TEST_V1_SHA and merged["test_protocol"]["missing_arms"] == []
    for part in ("A", "B"):                                            # recomputed scores equal each part's own
        for a, v in res[part]["arms"].items():
            assert merged["arms"][a]["summary"] == v["summary"] and merged["arms"][a]["predictions_sha256"] == v["predictions_sha256"]
            assert json.loads(json.dumps(merged["arms"][a]["bootstrap"])) == v["bootstrap"]
    assert "E3-E0" in merged["paired"] and "E4-E3" in merged["paired"]   # pairs across the two parts


def test_eval_notebook_refuses_mode_test_without_a_test_part(nb):
    code = "\n".join(_src(nb, "code"))
    assert 'TEST_PART = None' in code and "raise SystemExit('MODE = \"test\" runs only in pramaan_eval_testA.ipynb" in code
    for part, path in NB_TEST.items():
        if not path.exists():
            pytest.skip("run scripts/build_kaggle_upload.py first")
        t = "\n".join(_src(json.loads(path.read_text(encoding="utf-8")), "code"))
        assert f'TEST_PART = "{part}"' in t and 'MODE = "test"           # "val" (default)' in t
        assert t.replace(f'TEST_PART = "{part}"         #', "TEST_PART = None        #").replace('MODE = "test"           #', 'MODE = "val"            #') == code


@pytest.mark.parametrize("which,mode", [("eval", "val"), ("eval", "val_multi"), ("smoke", "val")])
def test_pramaan_test_attached_outside_mode_test_stops_the_first_cell(clean_env, tmp_path, which, mode, input_root_with_test):
    import run_notebook_local as rnl
    clean_env.setenv("PRAMAAN_LOCAL_WORK", str(tmp_path / "w"))
    with pytest.raises(SystemExit, match="pramaan-test is attached"):
        rnl.run(notebook=which, mode=mode, input_root=input_root_with_test, first_cell_only=True)


def test_test_zip_layout():
    if not TEST_ZIP.exists():
        pytest.skip("run scripts/build_kaggle_upload.py first")
    names, man = _zip_manifest(TEST_ZIP)
    assert names[0] == "MANIFEST.json" and man["dataset_name"] == "pramaan-test"
    assert sorted(names) == ["MANIFEST.json", "test_v1.jsonl", "test_v1.sha256"]
    with zipfile.ZipFile(TEST_ZIP) as zf:
        assert hashlib.sha256(zf.read("test_v1.jsonl")).hexdigest() == TEST_V1_SHA == man["provenance"]["test_v1_sha256"]
        assert zf.read("test_v1.sha256").decode().split()[0] == TEST_V1_SHA
        assert zf.read("test_v1.jsonl") == (ROOT / "data" / "processed" / "test_v1.jsonl").read_bytes()

def test_notebook_finds_datasets_by_manifest_name_not_by_slug(nb):
    code = "\n".join(_src(nb, "code"))
    assert 'NEEDED = ("pramaan-code", "pramaan-adapters") + ((TEST_DATASET,) if globals().get("MODE") == "test" else ())' in code
    assert 'rglob("MANIFEST.json")' in code
    assert '"dataset_name"' in code and "/kaggle/input/pramaan" not in code and "pramaan-eval-v" not in code
    assert "error_*.txt" in code and "[:300]" not in code and "[:240]" not in code      # errors shown in full


@pytest.fixture(scope="module")
def smoke_nb():
    if not NB_SMOKE.exists():
        pytest.skip("run scripts/build_smoke_notebook.py first")
    return json.loads(NB_SMOKE.read_text(encoding="utf-8"))


def test_smoke_notebook_structure(smoke_nb):
    assert smoke_nb["metadata"]["kaggle"]["accelerator"] == "gpu"
    code = _src(smoke_nb, "code")
    for c in code:
        ast.parse(c)
    allsrc = "\n".join(code)
    assert 'SMOKE_ARMS = ["E0", "E3"]' in allsrc and "N_ITEMS = 5" in allsrc and "TARGET_MIN = 15" in allsrc
    assert "rv.smoke(" in allsrc and "val_v1.jsonl" in allsrc
    from build_notebook import DISCOVER
    body = allsrc.replace(DISCOVER.strip("\n"), "")
    assert len(body) < len(allsrc)                                     # the shared discovery block is there
    assert "test_v1" not in body                                       # outside it: never reads the frozen benchmark
    assert "import torch" not in allsrc and "from vllm" not in allsrc  # the kernel never touches CUDA
    assert 'NEEDED = ("pramaan-code", "pramaan-adapters") + ((TEST_DATASET,) if globals().get("MODE") == "test"' in allsrc
    assert not re.search(r"\bMODE\b", body) and "pramaan-eval-v" not in allsrc   # no MODE: discovery refuses pramaan-test
    # the first code cell is configuration + discovery + SHA-256 check; the link test is the next step
    assert "def find_datasets(" in code[0] and "kd.diagnose(" in code[1] + code[2]


def test_fake_smoke_notebook_run(clean_env, tmp_path, smoke_nb, input_root):
    import run_notebook_local as rnl
    clean_env.setenv("PRAMAAN_LOCAL_WORK", str(tmp_path / "smoke"))
    assert rnl.run(notebook="smoke", input_root=input_root) == 0
    summ = json.loads((tmp_path / "smoke" / "smoke" / "smoke_summary.json").read_text())
    assert summ["problems"] == [] and set(summ["smoke"]["workers"]) == {"vllm-gpu0", "vllm-gpu1"}


def test_fake_smoke_notebook_fails_loudly_when_an_engine_does_not_load(clean_env, tmp_path, smoke_nb, input_root):
    import run_notebook_local as rnl
    clean_env.setenv("PRAMAAN_FAKE_LOAD_FAIL", "vllm-gpu1")
    clean_env.setenv("PRAMAAN_LOCAL_WORK", str(tmp_path / "smoke"))
    with pytest.raises(SystemExit, match="SMOKE FAILED"):
        rnl.run(notebook="smoke", input_root=input_root)
    summ = json.loads((tmp_path / "smoke" / "smoke" / "smoke_summary.json").read_text())
    assert "vllm-gpu1: engine did not load" in summ["problems"]
    assert summ["smoke"]["workers"]["vllm-gpu0"]["loaded"] is True


def test_smoke_notebook_runs_linker_diagnosis_before_vllm_and_plan_b_after(smoke_nb):
    allsrc = "\n".join(_src(smoke_nb, "code"))
    assert allsrc.index("kd.diagnose(") < allsrc.index("SMOKE = rv.smoke(") < allsrc.index('engine="hf16"')
    assert "worker_env=WORKER_ENV" in allsrc and 'PLAN_B_ARMS = ["E0"]' in allsrc
    assert 'RUN_PLAN_B = os.environ.get("PRAMAAN_RUN_PLAN_B", "0") == "1"' in allsrc   # off by default (11.9 tok/s)
    # fail fast: the link check comes before pip install vllm and before the model download
    assert allsrc.index("kd.require_link_ok(") < allsrc.index("\"install\", \"-q\", VLLM_SPEC") < allsrc.index("snapshot_download(")
    assert "PLAN_B_BUILD_CAUSAL_CONV1D = False" in allsrc and "rv.PLAN_B_PIP" in allsrc


def test_eval_notebook_plan_b_is_off_by_default(nb):
    code = "\n".join(_src(nb, "code"))
    assert 'ENGINE = os.environ.get("PRAMAAN_ENGINE", "vllm")' in code and '"hf16"' in code
    assert 'engine=ENGINE if ENGINE in ("hf", "hf16") else "vllm"' in code and "worker_env=WORKER_ENV" in code
    assert code.index("kd.diagnose(") < code.index("RUN = rv.evaluate(")


def test_fake_smoke_notebook_reports_plan_b(clean_env, tmp_path, smoke_nb, input_root):
    import run_notebook_local as rnl
    clean_env.setenv("PRAMAAN_LOCAL_WORK", str(tmp_path / "s"))
    clean_env.setenv("PRAMAAN_RUN_PLAN_B", "1")
    assert rnl.run(notebook="smoke", input_root=input_root) == 0
    summ = json.loads((tmp_path / "s" / "smoke" / "smoke_summary.json").read_text())
    assert summ["plan_b_problems"] == [] and set(summ["plan_b"]["workers"]) == {"hf16-gpu0"}
    assert summ["diag"]["skipped"].startswith("FAKE")


# ---------------------------------------------------------------------------------------------------------------------
# kaggle/datasets: the zips and the discovery / SHA-256 cell


def _zip_manifest(z):
    with zipfile.ZipFile(z) as zf:
        return zf.namelist(), json.loads(zf.read("MANIFEST.json"))


@pytest.mark.parametrize("name", sorted(ZIPS))
def test_upload_zip_layout(name):
    if not ZIPS[name].exists():
        pytest.skip("run scripts/build_kaggle_upload.py first")
    names, man = _zip_manifest(ZIPS[name])
    assert names[0] == "MANIFEST.json" and man["dataset_name"] == name and man["built_utc"]
    assert not any("\\" in n for n in names)                      # forward slashes only
    assert not any("test_v1" in n for n in names)
    assert sorted(n for n in names if n != "MANIFEST.json") == sorted(man["files"])
    with zipfile.ZipFile(ZIPS[name]) as zf:
        for rel, f in man["files"].items():
            assert hashlib.sha256(zf.read(rel)).hexdigest() == f["sha256"], rel
    if name == "pramaan-code":
        assert not any(n.startswith("models/") for n in names)
        assert {"data/processed/val_v1.jsonl", "data/processed/val_multi_v1.jsonl", "src/pramaan/run_eval.py"} <= set(names)
    else:
        assert {n.split("/")[1] for n in names if n.startswith("models/")} == {"e3_v1", "s0_v1", "e2_v1", "e4_v1"}
        assert all(n.startswith("models/") for n in names if n != "MANIFEST.json")


@pytest.mark.parametrize("which", ["eval", "smoke"])
def test_test_v1_is_read_only_from_pramaan_test_in_mode_test(which):
    path = NB if which == "eval" else NB_SMOKE
    if not path.exists():
        pytest.skip("run scripts/build_kaggle_upload.py first")
    code = "\n".join(_src(json.loads(path.read_text(encoding="utf-8")), "code"))
    assert 'stop(f"{n} contains test_v1; these notebooks must not see it")' in code
    assert '{TEST_DATASET} is attached, but test_v1 is read only by pramaan_eval_testA.ipynb / pramaan_eval_testB.ipynb' in code
    assert "data/processed/test_v1" not in code                   # never from pramaan-code
    if which == "smoke":
        from build_notebook import DISCOVER
        body = code.replace(DISCOVER.strip("\n"), "")
        assert "test_v1" not in body and 'MODE = "test"' not in body   # only the shared discovery block names them
    else:
        assert code.count('DATASETS["pramaan-test"]') == 2               # section 04 texts + section 05 items, MODE test only
        assert 'ITEMS_PATH = DATASETS["pramaan-test"] / ITEM_FILES[MODE]' in code
        assert 'if MODE == "test":                       # test_v1: only from pramaan-test' in code
        assert "test_v1 is scored once" in code


@pytest.mark.parametrize("which", ["eval", "smoke"])
def test_discovery_cell_passes_on_clean_copy_and_nested_layout(clean_env, tmp_path, which, input_root):
    import run_notebook_local as rnl
    clean_env.setenv("PRAMAAN_LOCAL_WORK", str(tmp_path / "w"))
    assert rnl.run(notebook=which, input_root=input_root, first_cell_only=True) == 0
    nested = rnl.make_input_root(tmp_path / "nested", nested=True)
    clean_env.setenv("PRAMAAN_LOCAL_WORK", str(tmp_path / "w2"))
    assert rnl.run(notebook=which, input_root=nested, first_cell_only=True) == 0


@pytest.mark.parametrize("which", ["eval", "smoke"])
def test_discovery_cell_stops_on_a_changed_byte(clean_env, tmp_path, which, input_root, capsys):
    import run_notebook_local as rnl
    broken = tmp_path / "broken"
    shutil.copytree(input_root, broken)
    f = broken / "pramaan-code" / "data" / "processed" / "val_v1.jsonl"
    b = bytearray(f.read_bytes())
    b[100] ^= 1
    f.write_bytes(bytes(b))
    clean_env.setenv("PRAMAAN_LOCAL_WORK", str(tmp_path / "w"))
    with pytest.raises(SystemExit, match="SHA-256 differs from MANIFEST.json for 1 file"):
        rnl.run(notebook=which, input_root=broken, first_cell_only=True)
    out = capsys.readouterr().out
    assert "data/processed/val_v1.jsonl" in out and "What is under" in out


def test_discovery_cell_stops_when_a_dataset_is_missing(clean_env, tmp_path, input_root, capsys):
    import run_notebook_local as rnl
    only_code = tmp_path / "only_code"
    shutil.copytree(input_root / "pramaan-code", only_code / "pramaan-code")
    clean_env.setenv("PRAMAAN_LOCAL_WORK", str(tmp_path / "w"))
    with pytest.raises(SystemExit, match="not attached: pramaan-adapters"):
        rnl.run(notebook="smoke", input_root=only_code, first_cell_only=True)
    assert "What is under" in capsys.readouterr().out
