"""score.py: gold answers score perfectly; deliberately broken answers lose the right metrics."""
import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pramaan.bench import TEST_JSONL  # noqa: E402
from pramaan.score import gold_answer, parse_verdict, score  # noqa: E402


@pytest.fixture(scope="module")
def items():
    if not TEST_JSONL.exists():
        pytest.skip("run scripts/build_bench.py first")
    return [json.loads(line) for line in TEST_JSONL.read_text(encoding="utf-8").splitlines()]


def _answer(gold):
    return "<verdict>" + json.dumps(gold) + "</verdict>\nSome explanation."


def test_gold_answers_score_perfectly(items):
    s = score([gold_answer(it) for it in items], items)
    for k in ("parse_rate", "flag_f1", "flag_precision", "flag_recall", "rule_consistency", "label_warning_f1",
              "cannot_verify_precision", "cannot_verify_recall"):
        assert s[k] == 1.0, k
    assert s["hallucinated_rate"] == 0.0


def test_parse_verdict():
    assert parse_verdict('x <verdict>{"flags": []}</verdict> y') == {"flags": []}
    assert parse_verdict("<verdict>{not json}</verdict>") is None
    assert parse_verdict("no tags") is None
    assert parse_verdict("<verdict>[1, 2]</verdict>") is None


def test_broken_flipped_verdicts(items):
    sel = [it for it in items if it["task"] == "T2"][:50]
    flip = {"within_limit": "over_limit", "over_limit": "within_limit"}
    answers = []
    for it in sel:
        g = copy.deepcopy(it["gold"])
        for f in g["flags"]:
            f["verdict"] = flip.get(f["verdict"], f["verdict"])
        answers.append(_answer(g))
    s = score(answers, sel)
    assert s["flag_f1"] < 0.6 and s["rule_consistency"] == 1.0 and s["hallucinated_rate"] == 0.0


def test_broken_hallucinated_and_wrong_rules(items):
    sel = [it for it in items if it["task"] == "T1" and it["gold"]["flags"]][:50]
    answers = []
    for it in sel:
        g = copy.deepcopy(it["gold"])
        g["flags"].append({"inci": "MADE UP INGREDIENT", "rule_id": "EU-II-1", "verdict": "not_allowed"})
        g["flags"][0]["rule_id"] = "EU-II-99999"
        answers.append(_answer(g))
    s = score(answers, sel)
    assert s["hallucinated_rate"] > 0 and s["rule_consistency"] < 1.0 and s["flag_precision"] < 1.0
    assert s["flag_recall"] == 1.0


def test_broken_unparseable_and_dropped_lists(items):
    sel = [it for it in items if it["task"] in ("T3", "T5")][:60]
    answers = []
    for i, it in enumerate(sel):
        if i % 2:
            answers.append("I think everything is fine.")            # no verdict at all
        else:
            g = copy.deepcopy(it["gold"])
            g["label_warnings"], g["cannot_verify"] = [], []
            answers.append(_answer(g))
    s = score(answers, sel)
    assert s["parse_rate"] == 0.5
    assert s["label_warning_recall"] < 0.5 and s["cannot_verify_recall"] == 0.0
