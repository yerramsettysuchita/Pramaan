"""val_multi_v1 (translated val prompts), the cross-lingual consistency report and the S0 / E2 / E4 arms."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pramaan import eval_infer as ei  # noqa: E402
from pramaan.eval_report import (canonical_verdict, cross_lingual_consistency, gold_canonical,  # noqa: E402
                                 score_predictions)
from pramaan.score import gold_answer  # noqa: E402
from pramaan.val_multi import (build_val_multi, check_translation, ingredient_tokens, multi_id,  # noqa: E402
                               percentages)

T2 = {"id": "val-T2-0080", "task": "T2", "lang": "en",
      "prompt": "A leave-on product (hair dye) contains HC YELLOW NO 7 at 0.325%. Is that within the EU limit?",
      "inci_text": "HC YELLOW NO 7", "concentrations": {"HC YELLOW NO 7": 0.325},
      "gold": {"flags": [{"inci": "HC YELLOW NO 7", "rule_id": "EU-III-260", "verdict": "over_limit"}],
               "label_warnings": [], "cannot_verify": []}}
T1 = {"id": "val-T1-0000", "task": "T1", "lang": "en",
      "prompt": "Ingredients: AQUA, 1,2-HEXANEDIOL, PARFUM, LIMONENE. Is everything allowed in the EU?",
      "inci_text": "AQUA, 1,2-HEXANEDIOL, PARFUM, LIMONENE",
      "gold": {"flags": [], "label_warnings": ["LIMONENE"], "cannot_verify": []}}


# --------------------------------------------------------------------------- translation check

def test_ingredient_tokens_keep_names_as_written():
    assert ingredient_tokens(T1["inci_text"]) == ["AQUA", "1,2-HEXANEDIOL", "PARFUM", "LIMONENE"]
    assert ingredient_tokens("AQUA (WATER), CI 77891.") == ["AQUA (WATER)", "CI 77891"]
    assert ingredient_tokens(None) == []
    assert percentages(T2["prompt"]) == ["0.325%"]


def test_check_translation_requires_names_and_percentages_verbatim():
    ok = "Un produit sans rinçage contient HC YELLOW NO 7 à 0.325%. Est-ce dans la limite de l'UE ?"
    assert check_translation(T2, ok) == []
    assert check_translation(T2, ok.replace("0.325%", "0,325 %")) == ["percentage missing: 0.325%"]
    assert check_translation(T2, ok.replace("HC YELLOW NO 7", "HC Yellow No 7")) == ["ingredient missing: HC YELLOW NO 7"]
    assert check_translation(T2, "हेयर डाई में एचसी येलो नंबर 7, 0.325%") == ["ingredient missing: HC YELLOW NO 7"]
    assert check_translation(T2, T2["prompt"]) == ["identical to the English prompt (not translated)"]
    assert check_translation(T2, "") == ["empty translation"] and check_translation(T2, None) == ["empty translation"]


def test_build_val_multi_ids_gold_and_drops():
    tr = {("val-T2-0080", "hi"): "एक लीव-ऑन उत्पाद में HC YELLOW NO 7, 0.325% है। क्या यह EU सीमा के भीतर है?",
          ("val-T2-0080", "fr"): "Le produit contient HC YELLOW NO 7 à 0,325 %. Est-ce conforme ?"}
    tr[("val-T2-0080", "te")] = "ఒక ఉత్పత్తిలో HC YELLOW NO 7, 0,325 % ఉంది."      # French style is fr-only
    items, dropped = build_val_multi([T2], tr)
    assert [i["id"] for i in items] == ["val-T2-0080-en", "val-T2-0080-hi", "val-T2-0080-fr"]
    assert all(i["gold"] == T2["gold"] and i["source_id"] == "val-T2-0080" for i in items)
    assert items[0]["prompt"] == T2["prompt"] and items[1]["prompt_en"] == T2["prompt"] and items[1]["lang"] == "hi"
    assert {(d["lang"], tuple(d["reasons"])) for d in dropped} == {("te", ("percentage missing: 0.325%",))}
    del tr[("val-T2-0080", "te")]
    assert {(d["lang"], tuple(d["reasons"])) for d in build_val_multi([T2], tr)[1]} == {
        ("te", ("no translated row returned",))}
    assert multi_id("val-T1-0000", "te") == "val-T1-0000-te"


def test_french_percentages_compare_as_numbers_names_stay_verbatim():
    from decimal import Decimal
    from pramaan.val_multi import percent_value, percent_values
    assert percent_value("0.325%") == percent_value("0,325 %") == percent_value("0,325\u00a0%") \
        == percent_value("0,325\u202f%") == Decimal("0.325")
    assert percent_values("à 0,50 % et 1,2-HEXANEDIOL") == [Decimal("0.50")] and Decimal("0.50") == Decimal("0.5")
    fr = "Le produit contient HC YELLOW NO 7 à {} . Est-ce conforme ?"
    for ok in ("0,325 %", "0,325\u00a0%", "0,325\u202f%", "0.325%", "0,3250 %"):
        assert check_translation(T2, fr.format(ok), "fr") == [], ok
    for bad in ("0,33 %", "3,25 %", "0325 %"):
        assert check_translation(T2, fr.format(bad), "fr") == ["percentage missing: 0.325%"], bad
    for lang in ("hi", "te", None):                                   # hi / te: verbatim, unchanged
        assert check_translation(T2, fr.format("0,325 %"), lang) == ["percentage missing: 0.325%"]
    renamed = {"prompt": "Ingredients: COCOMIDOPROPYL BETAINE at 1.5%.", "inci_text": "COCOMIDOPROPYL BETAINE"}
    assert check_translation(renamed, "Ingrédients : COCAMIDOPROPYL BETAINE à 1,5 %.", "fr") == [
        "ingredient missing: COCOMIDOPROPYL BETAINE"]                    # a corrected name still drops the item


# --------------------------------------------------------------------------- cross-lingual consistency

def _multi(item, langs=("en", "hi", "te", "fr")):
    return [{**item, "id": multi_id(item["id"], l), "source_id": item["id"], "lang": l} for l in langs]


def _rec(item, text):
    return {"id": item["id"], "text": text}


def test_canonical_verdict_matches_gold_exactly_when_scored_exact():
    wrong = '<verdict>{"flags":[{"inci":"HC YELLOW NO 7","rule_id":"EU-III-260","verdict":"within_limit"}],' \
            '"label_warnings":[],"cannot_verify":[]}</verdict>'
    lower = '<verdict>{"flags":[{"inci":"hc yellow no 7","rule_id":"EU-III-260","verdict":"over_limit"}],' \
            '"label_warnings":[],"cannot_verify":[]}</verdict>'
    for text in (gold_answer(T2), wrong, lower, "no verdict here"):
        row = score_predictions([T2], [_rec(T2, text)])[0]
        assert (canonical_verdict(text, T2) == gold_canonical(T2)) == row["exact"]
    assert canonical_verdict("no verdict here", T2) is None


def test_cross_lingual_consistency_counts():
    items = _multi(T2) + _multi(T1)
    wrong_t2 = gold_answer(T2).replace("over_limit", "within_limit")
    texts = {"val-T2-0080-en": gold_answer(T2), "val-T2-0080-hi": gold_answer(T2),
             "val-T2-0080-te": wrong_t2, "val-T2-0080-fr": "I cannot answer.",
             "val-T1-0000-en": "no verdict", "val-T1-0000-hi": "no verdict",      # unparsed never agrees
             "val-T1-0000-te": gold_answer(T1), "val-T1-0000-fr": gold_answer(T1)}
    res = cross_lingual_consistency(items, [{"id": k, "text": v} for k, v in texts.items()])
    assert res["langs"] == ["en", "fr", "hi", "te"]
    t2 = next(r for r in res["items"] if r["source_id"] == "val-T2-0080")["langs"]
    assert t2["hi"] == {"parsed": True, "matches_gold": True, "matches_en": True}
    assert t2["te"] == {"parsed": True, "matches_gold": False, "matches_en": False}
    assert t2["fr"]["parsed"] is False and t2["en"]["matches_en"] is None
    pl = res["per_lang"]
    assert (pl["en"]["n"], pl["en"]["matches_gold"], pl["en"]["gold_rate"]) == (2, 1, 0.5)
    assert (pl["hi"]["agree_with_en"], pl["hi"]["both_correct"], pl["hi"]["both_wrong"]) == (1, 1, 1)
    assert (pl["te"]["agree_with_en"], pl["te"]["en_only_correct"], pl["te"]["lang_only_correct"]) == (0, 1, 1)
    assert pl["fr"]["parsed"] == 1 and pl["fr"]["agree_rate"] == 0.0
    assert res["all_langs"] == {"items": 2, "all_agree": 0, "all_agree_rate": 0.0, "all_correct": 0,
                                "all_correct_rate": 0.0}
    every = {k: gold_answer(T2 if "T2" in k else T1) for k in texts}
    res = cross_lingual_consistency(items, [{"id": k, "text": v} for k, v in every.items()])
    assert res["all_langs"]["all_agree"] == 2 and res["all_langs"]["all_correct"] == 2
    assert all(res["per_lang"][l]["agree_rate"] == 1.0 for l in ("hi", "te", "fr"))


def test_cross_lingual_consistency_handles_dropped_languages_and_rejects_bad_input():
    items = _multi(T2, ("en", "hi"))
    res = cross_lingual_consistency(items, [_rec(i, gold_answer(T2)) for i in items])
    assert res["all_langs"]["items"] == 1 and res["per_lang"]["hi"]["pairs"] == 1
    with pytest.raises(ValueError, match="no prediction"):
        cross_lingual_consistency(items, [_rec(items[0], gold_answer(T2))])
    with pytest.raises(ValueError, match="source_id"):
        cross_lingual_consistency([T2], [_rec(T2, gold_answer(T2))])
    with pytest.raises(ValueError, match="more than one"):
        cross_lingual_consistency(items + items[:1], [_rec(i, gold_answer(T2)) for i in items])


def test_score_rows_carry_the_language():
    items = _multi(T2, ("en", "te"))
    rows = score_predictions(items, [_rec(i, gold_answer(T2)) for i in items])
    assert [r["lang"] for r in rows] == ["en", "te"]
    no_lang = {k: v for k, v in T2.items() if k != "lang"}            # val_v1 / test_v1 items default to en
    assert score_predictions([no_lang], [_rec(no_lang, gold_answer(T2))])[0]["lang"] == "en"


# --------------------------------------------------------------------------- new arms

def test_new_arms_are_adapter_only_like_e3():
    for arm, key in (("S0", "s0"), ("E2", "e2"), ("E4", "e4")):
        cfg = ei.ARMS[arm]
        assert (cfg["adapter"], cfg["system"], cfg["retrieval"], cfg.get("shots")) == (key, None, False, None)
        assert ei.ADAPTERS[key] == ROOT / "models" / f"{key}_v1" / "adapter"
        assert ei.build_prompt(T2, arm) == ei.build_prompt(T2, "E3")
    ids = [ei.adapter_int_id(k) for k in ei.ADAPTERS]
    assert len(set(ids)) == len(ids) and min(ids) >= 1


# --------------------------------------------------------------------------- the built file (once it exists)

VM = ROOT / "data" / "processed" / "val_multi_v1.jsonl"


def test_val_multi_file_matches_val_v1_and_its_sha():
    if not VM.exists():
        pytest.skip("run scripts/adaption_val_multi.py first")
    import hashlib
    items = [json.loads(l) for l in VM.read_text(encoding="utf-8").splitlines() if l.strip()]
    from pramaan.val_multi import VAL_MULTI_V1_SHA256
    sha = (ROOT / "data" / "processed" / "val_multi_v1.sha256").read_text(encoding="utf-8").split()[0]
    assert hashlib.sha256(VM.read_bytes()).hexdigest() == sha == VAL_MULTI_V1_SHA256     # frozen
    val = {json.loads(l)["id"]: json.loads(l) for l in
           (ROOT / "data" / "processed" / "val_v1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    assert sorted(i["source_id"] for i in items if i["lang"] == "en") == sorted(val)
    for i in items:
        src = val[i["source_id"]]
        assert i["id"] == f"{i['source_id']}-{i['lang']}" and i["gold"] == src["gold"]
        assert i["gold_full"] == src["gold_full"] and i["inci_text"] == src["inci_text"]
        if i["lang"] == "en":
            assert i["prompt"] == src["prompt"]
        else:
            assert check_translation(src, i["prompt"], i["lang"]) == []
    assert len({i["id"] for i in items}) == len(items)


def test_audit_download_reports_missing_duplicate_unknown_and_changed_rows():
    from pramaan.val_multi import audit_download
    hi = "एक लीव-ऑन उत्पाद में HC YELLOW NO 7, 0.325% है।"
    rows = [{"row_id": "val-T2-0080", "target_language_code": "original", "prompt": T2["prompt"] + " (reworded)",
             "enhanced_prompt": T2["prompt"]},
            {"row_id": "val-T2-0080", "target_language_code": "hi", "prompt": hi, "enhanced_prompt": hi},
            {"row_id": "val-T2-0080", "target_language_code": "te", "prompt": "a", "enhanced_prompt": "a"},
            {"row_id": "val-T2-0080", "target_language_code": "te", "prompt": "b", "enhanced_prompt": "b"},
            {"row_id": "val-T9-9999", "target_language_code": "fr", "prompt": "x", "enhanced_prompt": "x"}]
    rep, tr, blocked = audit_download(rows, [T2])
    assert rep["n_rows"] == 5 and rep["rows_per_language"] == {"fr": 1, "hi": 1, "original": 1, "te": 2}
    assert rep["unknown_rows"] == [{"row": 4, "row_id": "val-T9-9999", "lang": "fr"}]
    assert rep["missing"]["fr"] == ["val-T2-0080"] and rep["missing"]["hi"] == []
    assert rep["duplicates"]["te"] == {"val-T2-0080": 2}
    assert [c["row_id"] for c in rep["original_prompt_changed"]] == ["val-T2-0080"]
    assert rep["enhanced_prompt_differs_from_prompt"] == {"original": 1}
    assert tr == {("val-T2-0080", "hi"): hi}
    assert blocked == {("val-T2-0080", "te"): "duplicate rows for this language (2)"}
    items, dropped = build_val_multi([T2], tr, blocked)
    assert [i["lang"] for i in items] == ["en", "hi"]
    assert {d["lang"]: d["reasons"] for d in dropped} == {"te": ["duplicate rows for this language (2)"],
                                                          "fr": ["no translated row returned"]}
