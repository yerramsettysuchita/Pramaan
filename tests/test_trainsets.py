"""S0 control-arm builder and the shared training-set overlap checks."""
import json
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pramaan.bench import SEED_JSONL, SEED_META, SEED_V3_JSONL, TEST_JSONL  # noqa: E402
from pramaan.certify_adapted import verdict_block  # noqa: E402
from pramaan.templates import render  # noqa: E402
from pramaan.trainsets import build_s0, first_tokens, overlap_checks, s0_completion  # noqa: E402

P = ROOT / "data" / "processed"


def jl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


@pytest.fixture(scope="module")
def seed():
    if not (SEED_JSONL.exists() and SEED_META.exists()):
        pytest.skip("seed files not built")
    rows = jl(SEED_JSONL)[:20]
    meta = {m["row_id"]: m for m in jl(SEED_META)[:20]}
    return rows, meta


def test_s0_uses_original_prompt_and_gold_template(seed):
    rows, meta = seed
    e3 = [{"row_id": r["row_id"], "task": meta[r["row_id"]]["task"], "prompt": "ADAPTED " + r["prompt"],
           "completion": "anything"} for r in reversed(rows)]
    s0 = build_s0(e3, {r["row_id"]: r["prompt"] for r in rows}, meta)
    assert [x["row_id"] for x in s0] == [x["row_id"] for x in e3]           # same rows, same order
    for x in s0:
        m = meta[x["row_id"]]
        assert x["prompt"] == next(r["prompt"] for r in rows if r["row_id"] == x["row_id"])
        assert x["completion"] == verdict_block(m["gold"]) + "\n" + render(m["gold_full"], m["product_type"], "en")
        assert x["completion"].startswith("<verdict>") and x["lang"] == "en" and x["task"] == m["task"]


def test_s0_completion_matches_seed_completion(seed):
    """The seed completion is built the same way, so with unchanged gold the two are identical."""
    rows, meta = seed
    for r in rows:
        assert s0_completion(meta[r["row_id"]]) == r["completion"]


def test_s0_missing_seed_row_or_task_mismatch_raises(seed):
    rows, meta = seed
    rid = rows[0]["row_id"]
    with pytest.raises(KeyError):
        build_s0([{"row_id": "nope", "task": "T1"}], {rid: rows[0]["prompt"]}, meta)
    wrong = "T5" if meta[rid]["task"] != "T5" else "T1"
    with pytest.raises(ValueError):
        build_s0([{"row_id": rid, "task": wrong}], {rid: rows[0]["prompt"]}, meta)


def _meta(rid, task="T2", code="c1", inci="A, B", conc=None, rules=("EU-V-1",)):
    return {rid: {"task": task, "source_product_code": code, "inci_text": inci, "concentrations": conc,
                  "rule_ids": list(rules)}}


def test_overlap_checks_clean_is_all_zero():
    meta = _meta("r1")
    test = [{"prompt": "test prompt", "task": "T2", "source_product_code": "c9", "inci_text": "X",
             "concentrations": None}]
    check = overlap_checks([{"row_id": "r1", "prompt": "train prompt"}], meta, {"r1": "seed prompt"}, test,
                           {"c8"}, {"EU-II-1"})
    assert set(check.values()) == {0}


def test_overlap_checks_detects_each_kind():
    conc = {"X": 12.5}
    meta = _meta("r1", code="c9", inci="X", conc=conc, rules=("EU-II-1",))
    test = [{"prompt": "same", "task": "T2", "source_product_code": "c9", "inci_text": "X", "concentrations": conc}]
    check = overlap_checks([{"row_id": "r1", "prompt": "same"}], meta, {"r1": "same"}, test, {"c9"}, {"EU-II-1"})
    assert check == {"prompts_in_test": 1, "source_seed_prompts_in_test": 1,
                     "t2_ingredient_concentration_in_test": 1, "products_in_test_items": 1,
                     "products_in_test_pool": 1, "heldout_rules": 1}


def test_near_duplicate_only_counts_t2_rows():
    conc = {"X": 1}
    meta = _meta("r1", task="T1", inci="X", conc=conc)
    test = [{"prompt": "p", "task": "T2", "source_product_code": None, "inci_text": "X", "concentrations": conc}]
    check = overlap_checks([{"row_id": "r1", "prompt": "q"}], meta, {"r1": "q"}, test, set(), set())
    assert check["t2_ingredient_concentration_in_test"] == 0


def test_first_tokens():
    assert first_tokens("Here  is the\ningredient list of a rinse-off product now", 4) == "here is the ingredient"


def test_built_s0_file_matches_e3_rows():
    s0_path, e3_path = P / "s0_train.jsonl", P / "e3_train.jsonl"
    if not (s0_path.exists() and e3_path.exists() and SEED_V3_JSONL.exists()):
        pytest.skip("run scripts/build_s0.py first")
    s0, e3 = jl(s0_path), jl(e3_path)
    seed_prompts = {r["row_id"]: r["prompt"] for r in jl(SEED_JSONL) + jl(SEED_V3_JSONL)}
    assert [r["row_id"] for r in s0] == [r["row_id"] for r in e3]
    assert Counter(r["task"] for r in s0) == {"T1": 800, "T2": 500, "T3": 300, "T5": 400}
    assert all(r["prompt"] == seed_prompts[r["row_id"]] for r in s0)
    assert not {r["prompt"] for r in s0} & {t["prompt"] for t in jl(TEST_JSONL)}
