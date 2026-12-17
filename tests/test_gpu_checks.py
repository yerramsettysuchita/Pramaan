"""scripts/build_gpu_checks.py and kaggle/notebooks/pramaan_gpu_checks.ipynb: structure, cell order, verbatim quick start,
and a run of every cell with stand-in models (no GPU, no network; only the two named test items are written out)."""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_gpu_checks as B  # noqa: E402
import run_notebook_local as L  # noqa: E402

ZIPS = [*L.ZIPS.values(), L.TEST_ZIP, L.E5_ZIP]


@pytest.fixture(scope="module")
def built():
    return B.OUT                       # the notebook that ran on Kaggle on 17 Dec 2026, kept as the record of that run


@pytest.fixture(scope="module")
def cells(built):
    return json.loads(built.read_text(encoding="utf-8"))["cells"]


def src(c):
    return "".join(c["source"])


@pytest.fixture(scope="module")
def payload(cells):
    ns = {"json": json}
    text = src(next(c for c in cells if "PAYLOAD = json.loads" in src(c)))
    line = text[text.index("PAYLOAD = json.loads"):]
    exec(line[:line.index("\n")], ns)
    return ns["PAYLOAD"]


def test_the_notebook_is_the_one_that_ran_and_is_not_overwritten(capsys):
    ran = hashlib.sha256(B.OUT.read_bytes()).hexdigest()
    assert ran == "1d2716eb20a379cc83af3f1be9357ea68916bb6f37e6a77cba4c3a289ae30e01"
    assert ran in (ROOT / "docs/LIMITATIONS.md").read_text(encoding="utf-8")
    assert B.main() == 1 and "kept as it was" in capsys.readouterr().err
    assert hashlib.sha256(B.OUT.read_bytes()).hexdigest() == ran


def test_the_outcome_in_the_limitations_is_the_one_of_the_run():
    d = ROOT / "results/gpu_checks"
    out, text = json.loads((d / "fp32_repeat_checks.json").read_text(encoding="utf-8")), (ROOT / "docs/LIMITATIONS.md").read_text(encoding="utf-8")
    assert out["fake"] is False and len(out["checks"]) == 3
    for c in out["checks"]:
        raw = (d / c["report"]).read_bytes()
        assert c["float32_repeats"] is True and hashlib.sha256(raw).hexdigest() == c["report_sha256"]
        assert f"../results/gpu_checks/{c['report']}" in text and c["report_sha256"] in text
        stored = B.PRED_DIRS[c["split"]] / f"{c['arm']}.jsonl"                 # same text: the adapter was applied
        fp16 = next(json.loads(l) for l in stored.read_text(encoding="utf-8").splitlines() if json.loads(l).get("id") == c["id"])
        assert json.loads(raw)["outputs"][0]["text"] == fp16["text"]


def test_notebook_json(built, cells):
    nb = json.loads(built.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and nb["metadata"]["kernelspec"]["name"] == "python3"
    assert nb["metadata"]["kaggle"]["isGpuEnabled"] is True and nb["metadata"]["kaggle"]["isInternetEnabled"] is True
    for i, c in enumerate(cells):
        assert c["cell_type"] in ("markdown", "code")
        if c["cell_type"] == "code":
            assert c["outputs"] == [] and c["execution_count"] is None
            compile(src(c), f"cell {i}", "exec")


def test_cell_order(cells):
    kinds = "".join(c["cell_type"][0] for c in cells)
    assert kinds == "mmmcmccccmccccmcmccmc"
    order = [next(i for i, c in enumerate(cells) if c["cell_type"] == k and mark in src(c)) for k, mark in (
        ("markdown", "linear-gradient"), ("markdown", "Contents"), ("code", "nvidia-smi"), ("code", "find_datasets(INPUT_ROOT)"),
        ("code", "PAYLOAD = json.loads"), ("code", "snapshot_download"), ("code", "CARD_E4 = "), ("code", "infer.load = _checked_load"), ("code", "run_quickstart.py"),
        ("code", "canonical_verdict"), ("code", "--check-arms"), ("code", "fp32_repeat_checks.json"), ("code", "GPU CHECKS DONE"))]
    assert order == sorted(order) and len(set(order)) == len(order)
    first = src(next(c for c in cells if c["cell_type"] == "code"))
    places = [first.index(x) for x in ('["nvidia-smi"]', "STOP: NO GPU", '"torchao>=0.16.1"', '"uninstall", "-y", "torchao"',
                                       "import peft, torch\n")]
    assert places == sorted(places)
    anchors = [a for a, _, _ in B.SECTIONS]
    assert [a for c in cells for a in anchors if f'<a id="{a}">' in src(c)] == anchors


def test_the_first_cell_stops_without_a_gpu(cells, monkeypatch):
    monkeypatch.delenv("PRAMAAN_ENGINE", raising=False)

    def no_gpu(cmd, **kw):
        raise FileNotFoundError(cmd[0])
    monkeypatch.setattr(subprocess, "run", no_gpu)
    with pytest.raises(RuntimeError, match="NO GPU"):
        exec(compile(src(cells[3]), "cell 3", "exec"), {"__name__": "__main__"})


def fake_pip(cells, monkeypatch, probes):
    """Run the first code cell with scripted subprocess answers. Returns (namespace, pip commands)."""
    monkeypatch.delenv("PRAMAAN_ENGINE", raising=False)
    probes, pips = iter(probes), []

    def run(cmd, **kw):
        out = ""
        if cmd[0] == "nvidia-smi":
            out = "Tesla T4\nTesla T4\n"
        elif "pip" in cmd:
            pips.append(cmd[3:])
        else:
            out = "PROBE" + json.dumps({"errors": {}, **next(probes)})
        return subprocess.CompletedProcess(cmd, 0, out, "")
    monkeypatch.setattr(subprocess, "run", run)
    for name in ("peft", "torch"):
        mod = type(sys)(name)
        mod.__version__ = "0"
        monkeypatch.setitem(sys.modules, name, mod)
    ns = {"__name__": "__main__"}
    exec(compile(src(cells[3]), "cell 3", "exec"), ns)
    return ns, pips


OLD = {"torch": True, "peft_lora": False, "vllm": True}
GOOD = {"torch": True, "peft_lora": True, "vllm": True}


def test_torchao_is_upgraded_and_kept_when_nothing_breaks(cells, monkeypatch):
    ns, pips = fake_pip(cells, monkeypatch, [OLD, GOOD])
    assert ns["TORCHAO_FIX"] == "upgraded" and not any(p[0] == "uninstall" for p in pips)


@pytest.mark.parametrize("after", [{**GOOD, "vllm": False}, {**GOOD, "torch": False}, {**GOOD, "peft_lora": False}])
def test_torchao_is_uninstalled_when_the_upgrade_breaks_something(cells, monkeypatch, after):
    ns, pips = fake_pip(cells, monkeypatch, [OLD, after, GOOD])
    assert ns["TORCHAO_FIX"] == "uninstalled" and pips[-1] == ["uninstall", "-y", "torchao"]


def test_the_first_cell_stops_when_neither_fix_works(cells, monkeypatch):
    with pytest.raises(RuntimeError, match="with or without torchao"):
        fake_pip(cells, monkeypatch, [OLD, OLD, OLD])


def test_the_quick_start_is_verbatim(cells):
    card = B.CARD.read_text(encoding="utf-8")
    ns = {}
    exec(src(next(c for c in cells if "CARD_E4 = " in src(c))), ns)
    assert f"```\n{ns['CARD_SHELL']}```" in card
    for k in ("CARD_E4", "CARD_E5"):
        assert f"```python\n{ns[k]}```" in card


STAND_INS = {"torch.py": "float16 = float32 = 'x'\nclass cuda:\n    is_available = staticmethod(lambda: True)\n", "peft.py": """
class PeftModel:
    from_pretrained = staticmethod(lambda base, adapter: base)
""", "transformers.py": """
import os
class W:
    def detach(self): return self
    def any(self): return os.environ["LORA"] != "zero"
class Layer:
    lora_A = None
class Model:
    def named_modules(self): return [("", self)] + ([("m.q_proj", Layer())] if os.environ["LORA"] != "none" else [])
    def named_parameters(self): return [("m.q_proj.lora_B.default.weight", W())] if os.environ["LORA"] != "none" else []
    def get_base_model(self): return self
    def eval(self): pass
class AutoTokenizer:
    from_pretrained = staticmethod(lambda *a, **k: None)
class AutoModelForImageTextToText:
    from_pretrained = classmethod(lambda cls, *a, **k: Model())
class AutoModelForCausalLM(AutoModelForImageTextToText):
    pass
"""}


@pytest.mark.parametrize("lora,error", [("ok", None), ("none", "0 modules with lora_A"), ("zero", "every lora_B is zero")])
@pytest.mark.parametrize("fallback", [False, True])
def test_the_load_check_on_both_paths_of_the_infer_py_that_ran(cells, payload, tmp_path, fallback, lora, error):
    """examples/infer.py as carried by the notebook, with stand-ins for torch, peft and transformers; e4/ holds the real key names."""
    ns = {}
    exec(src(next(c for c in cells if "infer.load = _checked_load" in src(c))), ns)
    (tmp_path / "examples").mkdir()
    (tmp_path / "examples/infer.py").write_text(payload["infer_py"], encoding="utf-8")
    for name, text in STAND_INS.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    (tmp_path / "e4").mkdir()
    with open(ROOT / "models/e4_v1/adapter/adapter_model.safetensors", "rb") as f:      # the header only
        n = f.read(8)
        (tmp_path / "e4/adapter_model.safetensors").write_bytes(n + f.read(int.from_bytes(n, "little")))
    script = 'WATCH = True\nLOADS_FILE = "loads.json"\n' + ns["LOAD_CHECK"] + (ns["FALLBACK"] if fallback else 'infer.load("e4")\n')
    (tmp_path / "s.py").write_text(script, encoding="utf-8")
    p = subprocess.run([sys.executable, "s.py"], cwd=tmp_path, env={**os.environ, "LORA": lora}, capture_output=True, text=True)
    rec, = json.loads((tmp_path / "loads.json").read_text(encoding="utf-8"))
    assert rec["path"] == ("AutoModelForCausalLM" if fallback else "AutoModelForImageTextToText")
    assert rec["modules_with_lora_A"] == (0 if lora == "none" else 1) and len(rec["first_adapter_keys"]) == 3
    assert all(k in p.stdout and "lora_A" in k or "lora_B" in k for k in rec["first_adapter_keys"])
    assert (p.returncode == 0) is (error is None) and (error or "") in p.stderr, p.stderr


def test_only_the_named_items_are_carried(payload):
    p = payload
    assert [(s["split"], s["arm"], s["id"]) for s in p["sentinels"]] == [
        ("test", "S0", "test-T3-1300"), ("test", "E4", "test-T5-1600"), ("val", "S0", "val-T1-0000")]
    for s in p["sentinels"]:
        rec = json.loads(s["record_line"])
        assert rec["id"] == s["id"] and rec["degenerate_repetition"] is True and "gold" not in rec


def test_every_cell_runs_with_stand_in_models(built, tmp_path):
    if not all(z.exists() for z in ZIPS):
        pytest.skip("the Kaggle dataset zips are not on this machine")
    root, work = L.make_input_root(tmp_path / "input", with_test=True), tmp_path / "work"
    runner = tmp_path / "run.py"
    runner.write_text("import json, sys\nns = {'__name__': '__main__'}\n"
                      "for c in json.load(open(sys.argv[1], encoding='utf-8'))['cells']:\n"
                      "    if c['cell_type'] == 'code':\n        exec(compile(''.join(c['source']), 'cell', 'exec'), ns)\n",
                      encoding="utf-8")
    env = {**os.environ, "PRAMAAN_ENGINE": "fake", "PRAMAAN_WORK_DIR": str(work), "PRAMAAN_INPUT_ROOT": str(root),
           "PRAMAAN_FAKE_REPEAT_FP32": "S0", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8"}
    env.pop("PYTHONPATH", None)
    p = subprocess.run([sys.executable, str(runner), str(built)], env=env, capture_output=True, text=True,
                       encoding="utf-8", timeout=600)
    assert p.returncode == 0 and p.stdout.rstrip().endswith("GPU CHECKS DONE"), (p.stdout + p.stderr)[-5000:]

    quick = json.loads((work / "quickstart_check.json").read_text(encoding="utf-8"))
    assert quick["fake"] is True and quick["exit_code"] == 0
    assert [(r["arm"], r["id"]) for r in quick["rows"]] == [(a, i) for a in ("E4", "E5") for i in B.VAL_IDS]
    assert all(r["same_verdict"] and r["same_text"] for r in quick["rows"])      # the stand-in returns the vLLM answers

    assert [x["adapter"] for x in quick["adapter_loads"]] == ["e4", "e5", "e5"] and quick["fallback_ok"] is None

    out = json.loads((work / "fp32_repeat_checks.json").read_text(encoding="utf-8"))
    assert out["fake"] is True
    assert [(c["arm"], c["id"], c["float32_repeats"], c["verdict"]) for c in out["checks"]] == [
        ("S0", "test-T3-1300", True, "passed"), ("E4", "test-T5-1600", False, "failed"), ("S0", "val-T1-0000", True, "passed")]
    known = json.loads(next((B.OUTPUTS / "test_A").rglob("E0-3shot.repeat-check.*.json")).read_text(encoding="utf-8"))
    for c in out["checks"]:
        raw = (work / c["report"]).read_bytes()
        assert B.sha(raw) == c["report_sha256"] and set(json.loads(raw)) == set(known)     # the existing gate's format
        want, entry = B.recorded_sha(c["split"], c["arm"])
        status = out["arm_status"][c["split"]][c["arm"]]
        assert status["predictions_sha256"] == want and status["history"] == [entry]
        assert status["status"] == ("ok" if c["float32_repeats"] else "gate_failed")
    assert not (work / "fp32_check" / "items_test.jsonl").exists()


def test_the_estimate_comes_from_the_kaggle_log():
    low, high, why = B.estimate()
    assert 10 <= low < high <= 90 and "test A log" in why[0] and any("NOT in any log" in w for w in why)
