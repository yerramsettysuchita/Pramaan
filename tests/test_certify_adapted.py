"""certify_adapted: prompt check (drop), verdict replacement, explanation check (keep / repair)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pramaan.bench import SEED_JSONL, SEED_META, compact, completion  # noqa: E402
from pramaan.certify_adapted import (adaption_verdict_status, certify_row, explanation_check,  # noqa: E402
                                     explanation_text, extract_ingredient_list, prompt_check, verdict_block)
from pramaan.verifier import analyse, parse_inci  # noqa: E402


def make_meta(task, inci, ptype, ctx, concs=None, row_id="r-1"):
    full = analyse(inci, ptype, ctx, concs)
    return {"row_id": row_id, "task": task, "inci_text": inci, "product_type": ptype, "product_context": ctx,
            "concentrations": concs, "gold": compact(full), "gold_full": full}


T1_INCI = "AQUA, GLYCERIN, SODIUM BENZOATE, PHENOXYETHANOL, LINALOOL, CETEARYL ALCOHOL"
T1 = make_meta("T1", T1_INCI, "rinse_off", "shampoo, hair")
T1_PROMPT = f"Ingredients: {T1_INCI}\nProduct: rinse-off product (shampoo, hair).\nCheck this list."
T2 = make_meta("T2", "PHENOXYETHANOL", "leave_on", "face cream, face", {"PHENOXYETHANOL": 1.5})
T2_PROMPT = "A leave-on product (face cream, face) contains PHENOXYETHANOL at 1.5%. Is that within the EU limit?"
GOOD_EXPL = "SODIUM BENZOATE is a permitted preservative (Annex V/1) up to 2.5 %; check the level."


def row(meta, prompt):
    return {"row_id": meta["row_id"], "prompt": prompt, "completion": completion(meta["gold_full"])}


# --------------------------------------------------------------------------- prompt check

def test_own_seed_prompts_pass_the_prompt_check():
    if not SEED_META.exists():
        pytest.skip("run scripts/build_bench.py first")
    meta = {m["row_id"]: m for m in map(json.loads, SEED_META.read_text(encoding="utf-8").splitlines())}
    for s in map(json.loads, SEED_JSONL.read_text(encoding="utf-8").splitlines()):
        assert prompt_check(s["prompt"], meta[s["row_id"]], s["prompt"]) == [], s["row_id"]


def test_extract_list_from_markdown_and_sentence():
    md = f"# Task\n**Ingredient List:**\n- \"{T1_INCI}.\"\n**Product:** rinse-off shampoo for hair"
    assert extract_ingredient_list(md) == parse_inci(T1_INCI)
    sentence = f"Here is the ingredient list of a rinse-off product (shampoo, hair): {T1_INCI}. Under the EU rules..."
    assert extract_ingredient_list(sentence) == parse_inci(T1_INCI)


def test_rephrased_prompt_with_same_facts_passes():
    enhanced = f"Analyse this rinse-off hair shampoo.\n\n**Ingredients:** {T1_INCI}\n\nReport restrictions."
    assert prompt_check(T1_PROMPT, T1, enhanced) == []


def test_concentration_changed_is_dropped():
    enhanced = T2_PROMPT.replace("1.5%", "0.15%")
    assert prompt_check(T2_PROMPT, T2, enhanced) == ["concentration changed: 1.5 -> 0.15"]
    res = certify_row(row(T2, T2_PROMPT), T2, enhanced, f"{verdict_block(T2['gold'])}\nFine.")
    assert res["decision"] == "drop" and res["final_completion"] is None


def test_concentration_missing():
    assert prompt_check(T2_PROMPT, T2, T2_PROMPT.replace(" at 1.5%", "")) == ["concentration missing: 1.5"]


def test_ingredient_missing_and_added():
    missing = T1_PROMPT.replace("LINALOOL, ", "")
    assert prompt_check(T1_PROMPT, T1, missing) == ["ingredient missing: LINALOOL"]
    added = T1_PROMPT.replace("LINALOOL", "LINALOOL, LIMONENE")
    assert prompt_check(T1_PROMPT, T1, added) == ["ingredient added: LIMONENE"]


def test_t2_name_punctuation_ignored_but_nano_kept():
    meta = make_meta("T2", "ZINC OXIDE (NANO)", "leave_on", "sunscreen", {"ZINC OXIDE (NANO)": 12.5})
    prompt = "A leave-on product (sunscreen) contains ZINC OXIDE (NANO) at 12.5%."
    assert prompt_check(prompt, meta, "Sunscreen, leave-on: zinc oxide (nano) at 12.5%?") == []
    assert prompt_check(prompt, meta, "Sunscreen, leave-on: zinc oxide in nano form at 12.5%?") == [
        "ingredient missing: ZINC OXIDE (NANO)"]


def test_product_type_and_context():
    assert prompt_check(T2_PROMPT, T2, T2_PROMPT.replace("leave-on", "rinse-off")) == [
        "product type changed: leave-on -> rinse-off"]
    assert prompt_check(T2_PROMPT, T2, "A leave-on facial cream contains PHENOXYETHANOL at 1.5%.") == []
    assert prompt_check(T2_PROMPT, T2, "A leave-on body lotion contains PHENOXYETHANOL at 1.5%.") == [
        "product context missing: face cream", "product context missing: face"]


# --------------------------------------------------------------------------- verdict

def test_verdict_status_and_gold_block_always_used():
    gold = T1["gold"]
    assert adaption_verdict_status(verdict_block(gold) + "\nx", gold) == "identical"
    changed = {**gold, "label_warnings": []}
    assert adaption_verdict_status(verdict_block(changed), gold) == "changed"
    assert adaption_verdict_status('<verdict>{"restrictions": []}</verdict>', gold) == "other_schema"
    assert adaption_verdict_status("<verdict>{broken</verdict>", gold) == "unparseable"
    assert adaption_verdict_status("No tags here.", gold) == "missing"
    res = certify_row(row(T1, T1_PROMPT), T1, T1_PROMPT, '<verdict>{"restrictions": []}</verdict>\n' + GOOD_EXPL)
    assert res["final_completion"].startswith(verdict_block(gold) + "\n")
    assert res["adaption_verdict"] == "other_schema"


# --------------------------------------------------------------------------- explanation check

def test_correct_explanation_is_kept():
    res = certify_row(row(T1, T1_PROMPT), T1, T1_PROMPT, verdict_block(T1["gold"]) + "\n" + GOOD_EXPL)
    assert res["decision"] == "keep" and res["final_completion"].endswith(GOOD_EXPL)


def test_wrong_annex_entry_is_repaired():
    bad = "SODIUM BENZOATE (Annex V, Entry 12) is allowed up to 2.5 % in rinse-off products."
    res = certify_row(row(T1, T1_PROMPT), T1, T1_PROMPT, verdict_block(T1["gold"]) + "\n" + bad)
    assert res["decision"] == "repair"
    [claim] = res["failed_claims"]
    assert claim["type"] == "annex_entry" and claim["claimed_rule_id"] == "EU-V-12"
    assert claim["ingredient"] == "SODIUM BENZOATE" and "EU-V-1" in claim["truth"]
    assert res["final_completion"] == f"{verdict_block(T1['gold'])}\n{completion(T1['gold_full']).split(chr(10), 1)[1]}"


def test_entry_of_annex_form_and_unattributed_claims():
    assert explanation_check(T1, "This is entry 1 of Annex V for SODIUM BENZOATE.") == []
    assert [c["claimed_rule_id"] for c in explanation_check(T1, "See Annex VI/27a.")] == ["EU-VI-27a"]
    assert explanation_check(T1, "Annex II (prohibited substances) lists none of these.") == []


def test_percentages():
    assert explanation_check(T1, "SODIUM BENZOATE: max 2.5 % in rinse-off products.") == []
    assert [c["claim"] for c in explanation_check(T1, "SODIUM BENZOATE: max 0.6 %.")] == ["0.6 %"]
    assert explanation_check(T1, "LINALOOL must be declared above 0.01 %.") == []           # allergen threshold
    assert explanation_check(T2, "PHENOXYETHANOL at 1.5 % exceeds the 1 % limit.") == []    # prompt concentration
    assert [c["claim"] for c in explanation_check(T1, "GLYCERIN is limited to 5 %.")] == ["5 %"]


def test_regulation_numbers():
    assert explanation_check(T1, "Under Regulation (EC) No 1223/2009 this is fine.") == []
    assert explanation_check(T1, "As amended by Regulation (EU) 2023/1545.") == []
    assert [c["type"] for c in explanation_check(T1, "Under Regulation (EU) No 999/2099.")] == ["regulation"]


def test_medical_words_and_length():
    assert [c["claim"] for c in explanation_check(T1, "This shampoo can cure dandruff.")] == ["cure"]
    assert [c["type"] for c in explanation_check(T1, "x" * 601)] == ["length"]
    assert explanation_check(T1, "x" * 600) == []


def test_explanation_text_variants():
    gold = verdict_block(T1["gold"])
    assert explanation_text(f"{gold}\nAfter.") == "After."
    assert explanation_text(f"Before.\n{gold}") == "Before."
    assert explanation_text('Text {"a": 1} more') == "Text  more"
    assert explanation_text("Unclosed { brace keeps the rest") == "Unclosed { brace keeps the rest"
    res = certify_row(row(T1, T1_PROMPT), T1, T1_PROMPT, gold)
    assert res["decision"] == "repair" and res["failed_claims"][0]["type"] == "missing"


# --------------------------------------------------------------------------- conclusion and medical checks

from pramaan.certify_adapted import conclusion_check  # noqa: E402

CI45396 = make_meta("T2", "CI 45396", "leave_on", None, {"CI 45396": 1.5}, row_id="seed-00576")
CI45396_PROMPT = "Can a leave-on product sold in the EU contain 1.5% CI 45396? Check it against the EU annexes."
SEED_00576_EXPL = ("Based on Regulation (EC) No 1223/2009, specifically Annex IV (List of colorants allowed in cosmetic "
                   "products), CI 45396 (Acid Red 92 / Erythrosine) is subject to strict usage limitations.\n\n"
                   "The regulation authorizes CI 45396 only for use in **rinse-off** cosmetic products. It is explicitly "
                   "**not permitted** in leave-on cosmetic products under any concentration.\n\n"
                   "Therefore, a leave-on cosmetic product containing 1.5% CI 45396 is **non-compliant** with EU "
                   "cosmetics legislation.")


def test_seed_00576_only_in_rinse_off_is_repaired():
    claims = conclusion_check(CI45396, SEED_00576_EXPL)
    only = [c for c in claims if c["claim"].startswith("only in")]
    assert only and "lip products" in only[0]["truth"]
    res = certify_row(row(CI45396, CI45396_PROMPT), CI45396, CI45396_PROMPT, SEED_00576_EXPL)
    assert res["decision"] == "repair"


def test_conclusions_agreeing_with_gold_pass():
    over = make_meta("T2", "PHENOXYETHANOL", "leave_on", "face cream, face", {"PHENOXYETHANOL": 1.5})
    assert conclusion_check(over, "PHENOXYETHANOL at 1.5 % exceeds the limit, so it is not allowed here.") == []
    assert [c["claim"] for c in conclusion_check(over, "PHENOXYETHANOL at this level is permitted.")] == ["positive"]
    within = make_meta("T2", "PHENOXYETHANOL", "leave_on", "face cream, face", {"PHENOXYETHANOL": 0.5})
    assert conclusion_check(within, "PHENOXYETHANOL is within the limit.") == []
    assert [c["claim"] for c in conclusion_check(within, "PHENOXYETHANOL exceeds the limit.")] == ["over"]
    assert [c["claim"] for c in conclusion_check(within, "PHENOXYETHANOL is prohibited.")] == ["negative"]


def test_conclusion_check_ignores_titles_labelling_hedges_and_scoped_bans():
    assert conclusion_check(T1, "None of these are listed in Annex II (Prohibited Substances).") == []
    assert conclusion_check(T1, "LINALOOL must be declared when it exceeds the 0.01 % threshold.") == []
    assert conclusion_check(T1, "If SODIUM BENZOATE exceeds 2.5 % it is not compliant.") == []
    assert conclusion_check(T1, "SODIUM BENZOATE must not be used in products for children under 3.") == []
    assert conclusion_check(T1, "The maximum authorized concentration for SODIUM BENZOATE is 2.5 %.") == []
    assert conclusion_check(T1, "SODIUM BENZOATE is not prohibited.") == []


def test_conclusion_check_only_for_english_rows():
    res = certify_row(row(CI45396, CI45396_PROMPT), CI45396, CI45396_PROMPT, SEED_00576_EXPL, lang="fr")
    assert not any(c["type"] == "conclusion" for c in res["failed_claims"])


def test_medical_phrases_not_stems():
    assert explanation_check(T1, "Benzyl Benzyl Benzoate is treated here as Benzyl Benzoate.") == []
    assert explanation_check(T1, "This hair treatment is rinsed off.") == []
    for bad in ("Used to treat acne.", "It treats dandruff.", "A treatment for eczema.", "It cures itching.",
                "Helps heal skin.", "Diagnosed eczema.", "A skin disease.", "Needs a prescription."):
        assert [c["type"] for c in explanation_check(T1, bad)] == ["medical"], bad


# --------------------------------------------------------------------------- translated rows

def test_translated_rows():
    fr_prompt = f"Liste des ingrédients : {T1_INCI}. Produit à rincer (shampooing). Vérifiez la liste."
    assert prompt_check(T1_PROMPT, T1, fr_prompt, lang="fr") == []
    translated = fr_prompt.replace("GLYCERIN", "GLYCÉRINE")
    assert prompt_check(T1_PROMPT, T1, translated, lang="fr") == ["INCI name translated: GLYCERIN"]
    fr_t2 = "Un produit sans rinçage (crème visage) peut-il contenir 0,15 % de PHENOXYETHANOL ?"
    assert prompt_check(T2_PROMPT, T2, fr_t2, lang="fr") == ["concentration changed: 1.5 -> 0.15"]
    ok_t2 = "Un produit sans rinçage (crème visage) peut-il contenir 1,5 % de PHENOXYETHANOL ?"
    assert prompt_check(T2_PROMPT, T2, ok_t2, lang="fr") == []
    bad_expl = verdict_block(T1["gold"]) + "\nSODIUM BENZOATE (Annexe V, n° 12) est autorisé."
    res = certify_row(row(T1, T1_PROMPT), T1, fr_prompt, bad_expl, lang="fr")
    assert res["decision"] == "repair"
    assert res["final_completion"] == verdict_block(T1["gold"]) + chr(10) + render(T1["gold_full"], "rinse_off", "fr")
    assert "Annexe V/1" in res["final_completion"]


# --------------------------------------------------------------------------- recovery fixes

from pramaan.templates import load_templates, render  # noqa: E402


def test_decimal_comma_and_percent_spacing_are_equal():
    for variant in ("1,5 %", "1,5%", "1.5 %", "1.5" + chr(8239) + "%", "1,5 ％"):
        enhanced = T2_PROMPT.replace("1.5%", variant)
        assert prompt_check(T2_PROMPT, T2, enhanced) == [], variant


def test_inci_translated_ignores_unresolvable_fragments():
    inci = "AQUA, GLYCERIN, PHENOXYETHANOL, MADE IN FRANCE BY LAB 42"
    meta = make_meta("T1", inci, "leave_on", "face cream, face")
    prompt = f"Ingredients: {inci}" + chr(10) + "Product: leave-on product (face cream, face)."
    fr = "Liste : AQUA, GLYCERIN, PHENOXYETHANOL, FABRIQUÉ EN FRANCE PAR LAB 42. Produit sans rinçage."
    assert prompt_check(prompt, meta, fr, lang="fr") == []
    fr_bad = fr.replace("GLYCERIN", "GLYCÉRINE")
    assert prompt_check(prompt, meta, fr_bad, lang="fr") == ["INCI name translated: GLYCERIN"]


def test_templates_english_matches_bench_and_translations_keep_facts():
    if not SEED_META.exists():
        pytest.skip("run scripts/build_bench.py first")
    from pramaan.bench import explanation
    t = load_templates()
    assert t["hi"]["needs_human_review"] and t["te"]["needs_human_review"] and not t["fr"]["needs_human_review"]
    for m in map(json.loads, SEED_META.read_text(encoding="utf-8").splitlines()):
        assert render(m["gold_full"], m["product_type"], "en") == explanation(m["gold_full"])
        for lang in ("fr", "hi", "te"):
            text = render(m["gold_full"], m["product_type"], lang)
            assert len(text) <= 600
            assert not [c for c in explanation_check(m, text)], (lang, m["row_id"])
            if m["gold_full"]["flags"]:
                top = min(m["gold_full"]["flags"], key=lambda x: ["not_allowed", "over_limit",
                          "not_allowed_for_product_type", "within_limit", "check_limit", "check_scope"].index(x["verdict"]))
                assert top["inci"] in text and f"/{top['rule_id'].split('-', 2)[2].split('#')[0]})" in text
