"""Evaluation pipeline without a GPU: val_v1 build, prompt builder, parsing, scoring and bootstrap."""
import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pramaan import eval_infer as ei  # noqa: E402
from pramaan.bench import TEST_JSONL, TEST_SHA, VAL_JSONL, VAL_SHA, completion  # noqa: E402
from pramaan.eval_report import (bootstrap, by_group, error_examples, explanation_failures,  # noqa: E402
                                 score_predictions, summarize)

ADAPTER_TEMPLATE = ROOT / "models" / "e3_v1" / "adapter" / "chat_template.jinja"


def jl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


@pytest.fixture(scope="module")
def val():
    if not VAL_JSONL.exists():
        pytest.skip("run scripts/build_val.py first")
    return jl(VAL_JSONL)


# --------------------------------------------------------------------------- data files

def test_val_and_test_hashes_are_recorded(val):
    assert hashlib.sha256(VAL_JSONL.read_bytes()).hexdigest() == VAL_SHA.read_text().split()[0]
    assert hashlib.sha256(TEST_JSONL.read_bytes()).hexdigest() == TEST_SHA.read_text().split()[0]
    assert TEST_SHA.read_text().startswith("ae339e52")


def test_val_mix_and_disjointness(val):
    from collections import Counter
    assert Counter(i["task"] for i in val) == {"T1": 80, "T2": 50, "T3": 30, "T5": 40}
    test = jl(TEST_JSONL)
    assert not {i["prompt"] for i in val} & {t["prompt"] for t in test}
    assert not any(i["heldout_rule_ids"] for i in val)
    assert len({i["id"] for i in val}) == 200 and all(i["id"].startswith("val-") for i in val)


# --------------------------------------------------------------------------- prompt builder

ITEM = {"id": "x-T2-0000", "task": "T2", "inci_text": "PHENOXYETHANOL",
        "prompt": "  A leave-on product contains PHENOXYETHANOL at 0.5%. Is that within the EU limit?\n"}


def test_e3_prompt_is_exact_training_rendering():
    p = ei.build_prompt(ITEM, "E3")
    assert p == ("<|im_start|>user\nA leave-on product contains PHENOXYETHANOL at 0.5%. Is that within the EU "
                 "limit?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_base_arms_share_the_renderer_and_state_the_schema():
    e0, e1 = ei.build_prompt(ITEM, "E0"), ei.build_prompt(ITEM, "E1")
    for p in (e0, e1):
        assert p.startswith("<|im_start|>system\n" + ei.FORMAT_SPEC + "<|im_end|>\n<|im_start|>user\n")
        assert p.endswith(ei.THINK_OFF_PREFIX) and p.count("<|im_start|>") == 3
    assert "EU rule rows" not in e0
    assert ei.RULE_CONTEXT_HEADER in e1 and "PHENOXYETHANOL -> EU-V-" in e1 and "Question:\nA leave-on" in e1


def test_rule_context_lists_only_resolved_names_in_fixed_format():
    ctx = ei.rule_context("AQUA, PHENOXYETHANOL, ZORBLEXINE QX")
    lines = ctx.splitlines()
    assert lines[0] == ei.RULE_CONTEXT_HEADER
    assert all(l.startswith("- PHENOXYETHANOL -> EU-") and " | Annex " in l for l in lines[1:])
    assert "AQUA" not in ctx and "ZORBLEXINE" not in ctx
    assert ei.rule_context("ZORBLEXINE QX").endswith("- (no rule rows found for these names)")
    assert all(len(l) <= ei.RULE_ROW_MAX_CHARS + 2 for l in lines)


def test_template_assistant_turn_matches_generation_prefix():
    """The artifact template renders a trained assistant turn after this exact prefix (thinking off)."""
    if not ADAPTER_TEMPLATE.exists():
        pytest.skip("E3 adapter not extracted")
    t = ADAPTER_TEMPLATE.read_text(encoding="utf-8")
    assert "'<|im_start|>' + message.role + '\\n<think>\\n' + reasoning_content + '\\n</think>\\n\\n' + content" in t
    assert "{{- '<think>\\n\\n</think>\\n\\n' }}" in t and "enable_thinking is false" in t
    assert "'<|im_start|>' + message.role + '\\n' + content + '<|im_end|>' + '\\n'" in t
    assert ei.THINK_OFF_PREFIX == "<|im_start|>assistant\n" + "<think>\n" + "" + "\n</think>\n\n"


def test_arms_and_decoding_settings():
    assert set(ei.ARMS) == {"E0", "E0-3shot", "E1", "E3", "S0", "E2", "E4", "E5"} and ei.ARMS["E3"]["system"] is None
    assert ei.sampling_settings() == {"temperature": 0.0, "max_tokens": 2048, "stop": ["<|im_end|>"], "seed": 0}


# --------------------------------------------------------------------------- parsing

@pytest.mark.parametrize("text, finish, status", [
    ('<verdict>{"flags":[],"label_warnings":[],"cannot_verify":[]}</verdict>\nFine.', "stop", "ok"),
    ('<think>hmm</think>\n<verdict>{"flags":[],"label_warnings":[],"cannot_verify":[]}</verdict>', "stop", "ok"),
    ('<verdict>{"flags":[]}</verdict>', "stop", "ok_partial_schema"),
    ('<verdict>{"flags":[</verdict>', "stop", "invalid_json"),
    ('<verdict>["a"]</verdict>', "stop", "invalid_json"),
    ("No restrictions apply.", "stop", "no_verdict"),
    ('<verdict>{"flags":[{"inci":"A"', "length", "truncated"),
    (None, "stop", "no_verdict"),
])
def test_parse_status(text, finish, status):
    assert ei.parse_status(text, finish) == status


def test_strip_think_and_answer_text():
    assert ei.strip_think("<think>\nx\n</think>\n\nanswer") == ("answer", True)
    assert ei.strip_think("answer") == ("answer", False)
    assert ei.answer_text({"text": "<think>a</think>\n<verdict>{}</verdict>"}) == "<verdict>{}</verdict>"


def test_write_and_read_predictions(tmp_path, val):
    items = val[:3]
    outputs = [{"text": completion(it["gold_full"]), "finish_reason": "stop", "n_output_tokens": 50} for it in items]
    outputs[2] = {"text": "<verdict>{", "finish_reason": "length", "n_output_tokens": 2048}
    path = tmp_path / "preds_E3.jsonl"
    sha = ei.write_predictions(path, items, "E3", outputs, {"base_model": "m", "revision": "r"})
    assert sha == hashlib.sha256(path.read_bytes()).hexdigest()
    recs = ei.read_predictions(path)
    assert [r["parse_status"] for r in recs] == ["ok", "ok", "truncated"]
    meta = json.loads(path.with_suffix(".meta.json").read_text(encoding="utf-8"))
    assert meta["predictions_sha256"] == sha and meta["arm"] == "E3" and meta["n_items"] == 3


# --------------------------------------------------------------------------- scoring on hand-made predictions

def _hand_made(val):
    """Four hand-made answers on known items: perfect, wrong verdict, missed allergen + extra name, unparsed."""
    t2 = next(i for i in val if i["task"] == "T2" and i["gold"]["flags"])
    t3 = next(i for i in val if i["task"] == "T3" and i["gold"]["label_warnings"])
    t5 = next(i for i in val if i["task"] == "T5")
    t1 = next(i for i in val if i["task"] == "T1")
    wrong = json.loads(json.dumps(t2["gold"]))
    wrong["flags"][0]["verdict"] = "not_allowed" if wrong["flags"][0]["verdict"] != "not_allowed" else "within_limit"
    t3_bad = json.loads(json.dumps(t3["gold"]))
    t3_bad["label_warnings"] = t3_bad["label_warnings"][1:]
    t3_bad["cannot_verify"] = t3_bad["cannot_verify"] + ["AQUA"]
    v = lambda g: "<verdict>" + json.dumps(g) + "</verdict>\nShort explanation."  # noqa: E731
    items = [t1, t2, t3, t5]
    recs = [{"id": t1["id"], "text": completion(t1["gold_full"]), "parse_status": "ok"},
            {"id": t2["id"], "text": v(wrong), "parse_status": "ok"},
            {"id": t3["id"], "text": v(t3_bad), "parse_status": "ok"},
            {"id": t5["id"], "text": "I am not sure.", "parse_status": "no_verdict"}]
    return items, recs


def test_score_hand_made_predictions(val):
    items, recs = _hand_made(val)
    rows = score_predictions(items, recs)
    assert [r["exact"] for r in rows] == [True, False, False, False]
    assert rows[1]["flag_fp"] == 1 and rows[1]["flag_fn"] == 1 and not rows[1]["flags_exact"]
    assert rows[2]["lw_fn"] == 1 and rows[2]["cv_fp"] >= 1 and rows[2]["flags_exact"]
    assert rows[3]["parsed"] is False and rows[3]["invented_caught"] == 0 and rows[3]["invented_total"] >= 1
    assert rows[0]["expl_pass"] and rows[1]["expl_checked"] and not rows[3]["expl_checked"]
    s = summarize(rows)
    assert s["n"] == 4 and s["parse_rate"] == 0.75 and s["exact_accuracy"] == 0.25
    assert s["invented_name_recall"] == 0.0 and s["false_cannot_verify_per_item"] >= 0.25
    tasks = by_group(rows, "task")
    assert tasks["T1"]["exact_accuracy"] == 1.0 and tasks["T5"]["parse_rate"] == 0.0
    ex = error_examples(items, recs, rows, k=1)
    assert {e["task"] for e in ex} == {"T2", "T3", "T5"} and ex[-1]["parse_status"] == "no_verdict"


def test_explanation_checks_catch_wrong_annex_and_medical_wording(val):
    it = next(i for i in val if i["task"] == "T2" and i["gold"]["flags"])
    text = ("<verdict>" + json.dumps(it["gold"]) + "</verdict>\n" + f"{it['inci_text']} is listed in Annex II/9999 "
            "and treats acne.")
    rows = score_predictions([it], [{"id": it["id"], "text": text, "parse_status": "ok"}])
    assert rows[0]["exact"] and not rows[0]["expl_pass"]
    assert {"annex_entry", "medical"} <= set(rows[0]["expl_fail_types"])
    assert explanation_failures(rows)["medical"] == 1


def test_missing_prediction_raises(val):
    with pytest.raises(ValueError):
        score_predictions(val[:2], [{"id": val[0]["id"], "text": "", "parse_status": "no_verdict"}])


def test_bootstrap_is_paired_reproducible_and_brackets_point(val):
    items = val[:40]
    good = [{"id": it["id"], "text": completion(it["gold_full"]), "parse_status": "ok"} for it in items]
    half = [g if i % 2 else {"id": g["id"], "text": "no", "parse_status": "no_verdict"} for i, g in enumerate(good)]
    rows = {"A": score_predictions(items, good), "B": score_predictions(items, half)}
    b1 = bootstrap(rows, n_boot=200, pairs=[("A", "B")])
    b2 = bootstrap(rows, n_boot=200, pairs=[("A", "B")])
    assert b1 == b2
    point, lo, hi = b1["B"]["exact_accuracy"]
    assert point == 0.5 and lo <= point <= hi and 0.2 < lo < 0.5 < hi < 0.8
    assert b1["A"]["exact_accuracy"] == (1.0, 1.0, 1.0)
    d, dlo, dhi = b1["A-B"]["exact_accuracy"]
    assert d == 0.5 and 0 < dlo <= d <= dhi
    with pytest.raises(AssertionError):
        bootstrap({"A": rows["A"], "B": list(reversed(rows["B"]))})
