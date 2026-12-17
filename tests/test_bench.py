"""Benchmark build: frozen test split (same hash on rebuild), train/test isolation, seed format."""
import csv
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pramaan.bench import (HELDOUT_MAX_PRODUCT_SHARE, SEED_CSV, TEST_JSONL, TEST_SHA, build_all,  # noqa: E402
                           heldout_report, overlap_report, rule_product_counts, serialize_jsonl, sha256_bytes)


@pytest.fixture(scope="module")
def built():
    return build_all()


def test_rebuild_gives_same_hash_in_fresh_process():
    """Rebuild in a separate interpreter with a different hash seed and compare with the frozen file."""
    if not TEST_SHA.exists():
        pytest.skip("run scripts/build_bench.py first")
    frozen = TEST_SHA.read_text(encoding="utf-8").split()[0]
    code = ("import sys; sys.path.insert(0, 'src'); from pramaan.bench import *; "
            "b = build_all(); print(sha256_bytes(serialize_jsonl(b['test'])))")
    env = {**os.environ, "PYTHONHASHSEED": "12345"}
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == frozen
    assert sha256_bytes(TEST_JSONL.read_bytes()) == frozen


def test_in_process_rebuild_matches_file(built):
    if not TEST_JSONL.exists():
        pytest.skip("run scripts/build_bench.py first")
    assert serialize_jsonl(built["test"]) == TEST_JSONL.read_bytes()


def test_sizes_and_heldout_share(built):
    test, train = built["test"], built["train"]
    assert 1900 <= len(test) <= 2100 and 950 <= len(train) <= 1050
    assert {it["task"] for it in test} == {"T1", "T2", "T3", "T5"}
    assert sum(1 for it in test if it["heldout_rule_ids"]) / len(test) >= 0.30


def test_train_test_isolation(built):
    report = overlap_report(built)
    assert report["products_shared_test_train"] == 0
    assert report["train_products_in_test_pool"] == 0
    assert report["heldout_rules_in_train"] == 0
    assert report["prompts_shared_test_train"] == 0
    assert report["train_prompts_unique"] is True


def test_items_are_self_consistent(built):
    for it in built["test"] + built["train"]:
        if it["task"] == "T2":
            assert next(iter(it["concentrations"])) in it["prompt"]
        else:
            assert it["inci_text"] in it["prompt"]
        if it["task"] == "T5":
            assert all(n in it["gold"]["cannot_verify"] for n in it["invented_names"])


def test_t2_has_under_and_over(built):
    verdicts = [f["verdict"] for it in built["test"] if it["task"] == "T2" for f in it["gold"]["flags"]]
    assert verdicts.count("within_limit") > 150 and verdicts.count("over_limit") > 150


def test_seed_csv_format(built):
    if not SEED_CSV.exists():
        pytest.skip("run scripts/build_bench.py first")
    rows = list(csv.DictReader(open(SEED_CSV, encoding="utf-8", newline="")))
    assert list(rows[0]) == ["row_id", "prompt", "completion"]
    assert len({r["prompt"] for r in rows}) == len(rows)
    gold_by_id = {it["row_id"]: it["gold"] for it in built["train"]}
    for r in rows:
        m = re.match(r"<verdict>(.*)</verdict>\n", r["completion"], re.S)
        assert m and json.loads(m.group(1)) == gold_by_id[r["row_id"]]


def test_heldout_rules_are_not_common(built):
    rep = heldout_report(built["pool"], built["heldout"])
    counts = rule_product_counts(built["pool"])
    assert all(counts[r] <= rep["p80_count"] for r in built["heldout"])
    assert rep["product_share"] <= HELDOUT_MAX_PRODUCT_SHARE
    assert rep["n_heldout"] == round(rep["n_eligible"] * 0.20)


def test_compact_gold_and_short_explanations(built):
    for it in built["test"] + built["train"]:
        assert set(it["gold"]) == {"flags", "label_warnings", "cannot_verify"}
        assert all(set(f) == {"inci", "rule_id", "verdict"} for f in it["gold"]["flags"])
        assert all(isinstance(n, str) for n in it["gold"]["label_warnings"])
        assert len(it["gold"]["flags"]) == len(it["gold_full"]["flags"])
    for t in built["train"]:
        expl = t["completion"].split("</verdict>", 1)[1]
        assert expl.startswith(chr(10)) and chr(10) not in expl[1:]
        expl = expl[1:]
        g = t["gold_full"]
        names = [f["inci"] for f in g["flags"]] + [w["inci"] for w in g["label_warnings"]] + g["cannot_verify"]
        names += [f["branch"]["scope"] for f in g["flags"] if f.get("branch") and f["branch"]["scope"]]
        names += [n[0].lower() + n[1:] for n in names]
        for n in sorted(set(names), key=len, reverse=True):
            expl = expl.replace(n, "X")
        assert len(re.findall(r"[.!?](?:\s|$)", expl)) <= 2, t["completion"]
