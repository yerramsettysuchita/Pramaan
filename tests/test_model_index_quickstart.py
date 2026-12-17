"""The Hugging Face model-index (docs/MODEL_INDEX.yaml -> README front matter) and the model card's quick start.
CPU only: the quick start runs with a stand-in for load() and answer(); no model is loaded here."""
import json
import re
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import release_hf  # noqa: E402
from pramaan import eval_infer as ei, fill as F, release as R, verifier as V  # noqa: E402


def _loaded(status="ok"):
    arm = {"status": status, "summary": {"exact_accuracy": 0.2485, "n": 7, "flag_f1": None}, "bootstrap": {}}
    return {"an_test": {"sha256": "x", "data": {"arms": {"E4": arm}, "unchecked_arms":
                                                {"E4": {"predictions_sha256": "abc"}} if status != "ok" else {}}}}


def test_num_is_a_bare_number_and_still_needs_the_footnote():
    bad = _loaded("fp32_check_not_run")
    assert F.resolve("an_test.E4.exact_accuracy.num", _loaded()) in ("24.8", "24.9")
    assert F.resolve("an_test.E4.exact_accuracy", bad).endswith("% †")
    assert re.fullmatch(r"\d+\.\d", F.resolve("an_test.E4.exact_accuracy.num", bad))
    assert F.resolve("an_test.E4.predictions_sha256", bad) == "abc"
    text = "value: {{an_test.E4.exact_accuracy.num}}"
    assert F.render(text, bad, "t")[1] and not F.render(text + "\n" + F.UNCHECKED_FOOTNOTE, bad, "t")[1]
    for body in ("an_test.E4.n.num", "an_test.E4.flag_f1.num"):           # not a rate; None
        with pytest.raises(KeyError):
            F.resolve(body, bad)


def test_model_index_covers_the_released_adapters_and_is_in_the_front_matter():
    fm = release_hf.model_front_matter(ROOT)
    assert fm.startswith("---\n") and fm.endswith("---\n\n") and "\n#" not in fm
    blocks = re.split(r"(?m)^- name: ", fm.split("model-index:\n")[1])[1:]
    assert [b.split()[1].lower() for b in blocks] == list(R.RELEASE_ADAPTERS)
    for b in blocks:
        for m in ("exact_match", "f1", "rule_consistency", "hallucinated_rate", "parse_rate", "cited_exact"):
            assert f"- type: {m}\n" in b
        assert "cited_exact, % (secondary, not pre-declared)" in b and "exact answer, % (primary)" in b
    assert "oracle rule rows" in blocks[2]


def test_fp32_mark_in_the_model_index_matches_the_test_analysis():
    an = json.loads((ROOT / R.CHECKED_RESULTS / "analysis_test.json").read_text(encoding="utf-8"))
    blocks = re.split(r"(?m)^- name: ", release_hf.model_index(ROOT))[1:]
    for arm, b in zip(("E3", "E4", "E5"), blocks):
        assert b.count(F.UNCHECKED_FOOTNOTE) == (0 if an["arms"][arm]["status"] == "ok" else 6), arm


@pytest.fixture
def infer(monkeypatch):
    """examples/infer.py as released, with torch / peft / transformers replaced by empty stand-ins."""
    for name, attrs in (("torch", ()), ("peft", ("PeftModel",)), ("transformers", ("AutoTokenizer", "AutoModelForImageTextToText"))):
        m = types.ModuleType(name)
        for a in attrs:
            setattr(m, a, object)
        monkeypatch.setitem(sys.modules, name, m)
    mod = types.ModuleType("infer")
    exec(compile(R.inference_example(ROOT).decode("utf-8"), "infer.py", "exec"), mod.__dict__)
    monkeypatch.setitem(sys.modules, "infer", mod)
    return mod


class _W:
    def __init__(self, on, device="cuda"):
        self.on, self.device = on, types.SimpleNamespace(type=device)

    def detach(self):
        return self

    def any(self):
        return self.on


@pytest.mark.parametrize("weights,works", [([_W(True)], True), ([_W(False), _W(True)], True), ([_W(False)], False), ([], False),
                                           ([_W(True, "meta")], False)])
def test_load_uses_one_class_and_stops_when_the_adapter_was_dropped(infer, monkeypatch, weights, works):
    assert b"from transformers import AutoModelForImageTextToText, AutoTokenizer" in R.inference_example(ROOT)
    assert not hasattr(infer, "AutoModelForCausalLM") and b"import AutoModelForCausalLM" not in R.inference_example(ROOT)
    named = [(f"model.language_model.layers.{i}.q_proj.lora_B.default.weight", w) for i, w in enumerate(weights)]
    model = types.SimpleNamespace(named_parameters=lambda: [("base.weight", _W(True)), *named], eval=lambda: None)
    get = lambda value: types.SimpleNamespace(from_pretrained=lambda *a, **k: value)
    for name, value in (("AutoTokenizer", get("tok")), ("AutoModelForImageTextToText", get("base")), ("PeftModel", get(model))):
        monkeypatch.setattr(infer, name, value)
    monkeypatch.setattr(infer, "torch", types.SimpleNamespace(float16="f16", float32="f32", cuda=types.SimpleNamespace(is_available=lambda: True)))
    if works:
        assert infer.load("e4") == ("tok", model)
    else:
        with pytest.raises(RuntimeError, match="no lora_B weight is non-zero"):
            infer.load("e4")


def test_example_prompt_is_the_evaluation_prompt(infer):
    for line in (ROOT / "data/processed/val_v1.jsonl").read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        for arm in ("E3", "E4"):
            assert infer.render(item["prompt"]) == ei.build_prompt(item, arm)


def test_quick_start_snippet_runs_with_a_stand_in_model(infer, monkeypatch, capsys):
    card = (ROOT / "docs/MODEL_CARD.md").read_text(encoding="utf-8")
    snippet = re.search(r"## Quick start.*?```python\n(.*?)```", card, re.S).group(1)
    assert "**not run**" not in card and "**Load with `AutoModelForImageTextToText`.**" in card
    q = json.loads((ROOT / "results/gpu_checks/quickstart_check.json").read_text(encoding="utf-8"))
    assert q["fake"] is False and all(q["agreement"][a][k] == 5 for a in ("E4", "E5") for k in ("items", "same_text", "same_verdict"))
    assert "identical to the vLLM answers of our evaluation on 5 of 5 validation items for E4 and 5 of 5 for E5" in " ".join(card.split())
    lost, = json.loads((ROOT / "results/gpu_checks/quickstart/loads_fallback.json").read_text(encoding="utf-8"))
    assert (lost["path"], lost["modules_with_lora_A"], lost["lora_B_not_zero"]) == ("AutoModelForCausalLM", 128, 0)
    asked = []

    def answer(tok, model, question):
        asked.append(question)
        inci = re.search(r"Ingredients: (.*?)\. Is everything", question).group(1)
        gold = V.analyse(inci, "leave_on", "face cream")["flags"]
        assert gold, "the example list must have at least one flag"
        flags = [{k: f[k] for k in ("inci", "rule_id", "verdict")} for f in gold] + \
                [{"inci": "GLYCERIN", "rule_id": "EU-II-1", "verdict": "prohibited"}, {"inci": "AQUA"}, "not a dict"]
        return "<verdict>" + json.dumps({"flags": flags, "label_warnings": [], "cannot_verify": []}) + "</verdict> Text."
    monkeypatch.setattr(infer, "load", lambda adapter: (None, None))
    monkeypatch.setattr(infer, "answer", answer)
    monkeypatch.setattr(sys, "path", list(sys.path))
    ns = {}
    exec(compile(snippet, "quickstart", "exec"), ns)
    assert len(asked) == 1 and "HYDROQUINONE" in asked[0]
    assert len(ns["result"]["certified"]["flags"]) == len(V.analyse(ns["inci"], "leave_on", "face cream")["flags"])
    assert len([c for c in ns["result"]["claims"] if c[3]]) == 2
    assert ns["result"]["missed"] == [("label declaration", "LINALOOL", "")]
    e5 = re.search(r"\*\*E5\*\* expects.*?```python\n(.*?)```", card, re.S).group(1)
    exec(compile(e5, "quickstart-e5", "exec"), ns)
    item = {**ns["item"], "prompt": ns["question"]}
    assert infer.render(asked[1]) == ei.build_prompt(item, "E5") and ei.RULE_CONTEXT_HEADER in asked[1]
    assert "certified:" in capsys.readouterr().out
