"""The non-oracle retriever (pramaan.retrieve_public) and its recall report (scripts/retrieval_recall.py)."""
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import retrieval_recall as RR  # noqa: E402
from pramaan import retrieve_public as P  # noqa: E402


def test_the_retriever_imports_nothing_from_pramaan():
    src = (ROOT / "src/pramaan/retrieve_public.py").read_text(encoding="utf-8")
    assert not re.search(r"^\s*(from|import)\s+(pramaan|\.)", src, re.M)
    code = src.split('"""', 2)[2]
    assert "glossary_2025" not in code and "name_index" not in code and "synonyms_v1.json" not in code        # the synonyms of the gold resolver


def test_split_and_exact_match_only():
    assert P.split_list("Aqua,  1,2-Hexanediol , Linalool., aqua") == ["AQUA", "1,2-HEXANEDIOL", "LINALOOL"]
    for synonyms in (False, True):                                                      # the v1.1 retriever and the one with the list of v1.2
        got = dict(P.retrieve("Titanium Dioxide, TITANIUM DIOXIDE (CI 77891), NOT A REAL NAME", synonyms))
        assert "EU-VI-27" in got["TITANIUM DIOXIDE"]
        assert got["TITANIUM DIOXIDE (CI 77891)"] == () and got["NOT A REAL NAME"] == ()     # no bracket variants


def test_report_matches_a_fresh_run_and_leaves_the_frozen_sets_alone():
    paths = [ROOT / "data/processed" / f"{n}.jsonl" for n in RR.SETS]
    before = [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
    d = RR.run()
    assert [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths] == before
    assert json.loads((ROOT / "docs/retrieval_nonoracle.json").read_text(encoding="utf-8")) == json.loads(json.dumps(d))
    text = (ROOT / "docs/RETRIEVAL_NONORACLE.md").read_text(encoding="utf-8")
    assert text == RR.markdown(d)
    assert "No model was run" in text and "at least 70 %" in text and "not independent" in text
    for s in d["sets"].values():
        a = s["all"]["answer_rules"]
        assert a["found"] + sum(a["missed_why"].values()) == a["gold_rows"]
        assert sum(t["n_items"] for t in s["by_task"].values()) == s["all"]["n_items"]
