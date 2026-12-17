"""Tests for the EU verifier. Expected values come from the rule table (CosIng annexes)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pramaan.obf import coverage, load_products  # noqa: E402
from pramaan.verifier import analyse, certify, parse_inci  # noqa: E402


def flags_for(result, rule_id):
    return [f for f in result["flags"] if f["rule_id"] == rule_id]


# --- parse_inci ----------------------------------------------------------------------------

def test_parse_inci_rules():
    text = "Aqua, Glycerin*, 1,2-Hexanediol, Parfum 2%, Titanium Dioxide (nano), Extract (Leaf, Root); Tocopherol."
    assert parse_inci(text) == ["AQUA", "GLYCERIN", "1,2-HEXANEDIOL", "PARFUM", "TITANIUM DIOXIDE (NANO)",
                                "EXTRACT (LEAF, ROOT)", "TOCOPHEROL"]


# --- analyse -----------------------------------------------------------------------------

def test_phenoxyethanol_within_limit():
    r = analyse("AQUA, GLYCERIN, PHENOXYETHANOL", "leave_on", concentrations={"PHENOXYETHANOL": 0.8})
    [f] = flags_for(r, "EU-V-29")
    assert f["verdict"] == "within_limit" and f["annex"] == "V"
    assert r["cannot_verify"] == []


def test_phenoxyethanol_over_limit():
    r = analyse("AQUA, GLYCERIN, PHENOXYETHANOL", "leave_on", concentrations={"PHENOXYETHANOL": 1.5})
    assert flags_for(r, "EU-V-29")[0]["verdict"] == "over_limit"


def test_linalool_label_warning_and_slash_synonyms():
    r = analyse("AQUA/WATER/EAU, LINALOOL", "leave_on")
    assert [(w["inci"], w["rule_id"]) for w in r["label_warnings"]] == [("LINALOOL", "EU-III-84")]
    assert "declare if above 0.001%" in r["label_warnings"][0]["reason"]
    assert r["cannot_verify"] == []


def test_allergen_known_concentration():
    above = analyse("LINALOOL", "rinse_off", concentrations={"LINALOOL": 0.02})
    below = analyse("LINALOOL", "rinse_off", concentrations={"LINALOOL": 0.005})
    assert above["label_warnings"][0]["reason"] == "must be declared on the label"
    assert below["label_warnings"] == []


def test_unknown_name_cannot_verify():
    r = analyse("XYZOLINE-42", "leave_on")
    assert r["cannot_verify"] == ["XYZOLINE-42"] and r["flags"] == []


def test_hydrogen_peroxide_tooth_whitening_branch_e():
    r = analyse("HYDROGEN PEROXIDE", "rinse_off", "tooth whitening", {"HYDROGEN PEROXIDE": 3})
    [f] = flags_for(r, "EU-III-12")
    assert f["verdict"] == "within_limit"
    assert (f["branch"]["label"], f["branch"]["min_pct"], f["branch"]["max_pct"]) == ("e", 0.1, 6)


def test_impurity_branch_never_compared():
    for conc in (0.1, 3.0, 10.0):
        r = analyse("COCAMIDE DEA", "rinse_off", concentrations={"COCAMIDE DEA": conc})
        [f] = flags_for(r, "EU-III-60")
        assert f["verdict"] not in ("within_limit", "over_limit")
        assert f["branch"] is None
        assert "impurity" in f["limit_text"]


def test_after_mixing_only_for_hair_dye():
    plain = analyse("1-NAPHTHOL", "leave_on", concentrations={"1-NAPHTHOL": 0.5})
    dye = analyse("1-NAPHTHOL", "leave_on", "hair dye oxidative")
    dye_conc = analyse("1-NAPHTHOL", "leave_on", "hair dye oxidative", {"1-NAPHTHOL": 0.5})
    assert flags_for(plain, "EU-III-16")[0]["verdict"] == "check_scope"
    assert flags_for(dye, "EU-III-16")[0]["verdict"] == "check_limit"
    f = flags_for(dye_conc, "EU-III-16")[0]
    assert f["verdict"] == "within_limit" and f["branch"]["condition"] == "after_mixing"


def test_hair_dye_only_prohibition():
    # Annex II entry for CI 73360 applies "when used as a substance in hair dye products"
    assert flags_for(analyse("CI 73360", "leave_on", "lipstick"), "EU-II-1365") == []
    assert flags_for(analyse("CI 73360", "leave_on", "hair dye"), "EU-II-1365")[0]["verdict"] == "not_allowed"


def test_combination_entry_needs_all_components():
    assert flags_for(analyse("CITRIC ACID", "leave_on"), "EU-V-59") == []
    assert flags_for(analyse("CITRIC ACID, SILVER CITRATE", "leave_on"), "EU-V-59")


# --- certify -----------------------------------------------------------------------------

INCI = "AQUA, GLYCERIN, PHENOXYETHANOL, LINALOOL"
CONC = {"PHENOXYETHANOL": 0.8}


def test_certify_exact_answer_passes():
    truth = analyse(INCI, "leave_on", concentrations=CONC)
    report = certify(truth, INCI, "leave_on", concentrations=CONC)
    assert report["passes"] is True
    assert report["rejected_claims"] == [] and report["missed"] == []
    assert len(report["certified_claims"]) == len(truth["flags"]) + len(truth["label_warnings"])


def test_certify_rejects_hallucinated_ingredient():
    answer = analyse(INCI, "leave_on", concentrations=CONC)
    answer["flags"].append({"inci": "METHYLISOTHIAZOLINONE", "rule_id": "EU-V-57", "annex": "V",
                            "verdict": "over_limit"})
    report = certify(answer, INCI, "leave_on", concentrations=CONC)
    assert report["passes"] is False
    assert report["hallucinated_ingredients"] == ["METHYLISOTHIAZOLINONE"]
    assert report["rejected_claims"][0]["reason"] == "ingredient not in input list"


def test_certify_wrong_verdict_and_missed():
    answer = {"flags": [{"inci": "PHENOXYETHANOL", "rule_id": "EU-V-29", "annex": "V", "verdict": "over_limit"}],
              "label_warnings": []}
    report = certify(answer, INCI, "leave_on", concentrations=CONC)
    assert report["rejected_claims"][0]["reason"].startswith("wrong verdict")
    assert [(m["type"], m["inci"]) for m in report["missed"]] == [("label_warning", "LINALOOL")]
    assert report["passes"] is False


def test_certify_not_regulated_and_wrong_annex():
    answer = {"flags": [{"inci": "GLYCERIN", "rule_id": "EU-V-29", "annex": "V", "verdict": "check_limit"},
                        {"inci": "PHENOXYETHANOL", "rule_id": "EU-V-29", "annex": "III", "verdict": "within_limit"}]}
    reasons = [c["reason"] for c in certify(answer, INCI, "leave_on", concentrations=CONC)["rejected_claims"]]
    assert reasons == ["not a regulated ingredient", "wrong annex"]


# --- real products -----------------------------------------------------------------------

def test_open_beauty_facts_200_products_never_crash():
    products = load_products(columns=("code", "ingredients_text")).sample(200, random_state=42)
    for text in products["inci_text"]:
        for ptype in ("leave_on", "rinse_off"):
            r = analyse(text, ptype)
            assert set(r) == {"jurisdiction", "flags", "label_warnings", "cannot_verify", "no_restriction"}
    report = coverage(products["inci_text"])
    print(f"\nOBF 200 products: average cannot_verify share {report['avg_cannot_verify_share']:.1%}")
    for name, n in report["top_unmatched"]:
        print(f"  {n:3d}  {name}")
    assert 0.0 <= report["avg_cannot_verify_share"] < 1.0


# --- MI scope override and synonyms --------------------------------------------------------

def test_mi_leave_on_not_allowed_for_product_type():
    r = analyse("AQUA, METHYLISOTHIAZOLINONE", "leave_on")
    [f] = flags_for(r, "EU-V-57")
    assert f["verdict"] == "not_allowed_for_product_type"


def test_mi_rinse_off_within_limit():
    r = analyse("AQUA, METHYLISOTHIAZOLINONE", "rinse_off", concentrations={"METHYLISOTHIAZOLINONE": 0.001})
    [f] = flags_for(r, "EU-V-57")
    assert f["verdict"] == "within_limit"


def test_synonyms_map_to_glossary():
    from pramaan.verifier import load_synonyms
    assert load_synonyms() == {"FRAGRANCE": "PARFUM", "PERFUME": "PARFUM"}
    r = analyse("FRAGRANCE, PERFUME, NEEM, COCONUT OIL", "leave_on")
    assert r["no_restriction"] == ["FRAGRANCE", "PERFUME"]
    assert r["cannot_verify"] == ["NEEM", "COCONUT OIL"]
