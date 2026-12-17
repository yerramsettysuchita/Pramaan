"""Tests for the EU rule table. Every expected value below is taken from the CosIng exports."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pramaan.rules import (  # noqa: E402
    OVERRIDES_JSON, build_rule_table, parse_branches, parse_other_after_mixing, split_names,
)


@pytest.fixture(scope="module")
def df():
    return build_rule_table()


def rows_with_name(df, name):
    return df[df["inci_names"].map(lambda names: name in list(names))]


def test_total_and_per_annex_counts(df):
    assert len(df) == 2385
    assert df["annex"].value_counts().to_dict() == {"II": 1758, "III": 381, "IV": 154, "V": 58, "VI": 34}


def test_phenoxyethanol_annex_v_max_1_percent(df):
    rows = rows_with_name(df, "PHENOXYETHANOL")
    assert set(rows["annex"]) == {"V"}
    pcts = [b["max_pct"] for branches in rows["branches"] for b in branches]
    assert pcts == [1.0]


def test_methylisothiazolinone_annex_v(df):
    rows = df[(df["annex"] == "V") & (df["glossary_name"] == "METHYLISOTHIAZOLINONE")]
    assert len(rows) == 1
    assert "0,0015" in rows.iloc[0]["max_conc_raw"]


def test_benzophenone_3_three_branches(df):
    row = df[(df["annex"] == "VI") & (df["ref_no"] == "4")].iloc[0]
    assert "BENZOPHENONE-3" in list(row["inci_names"])
    assert [b["max_pct"] for b in row["branches"]] == [6.0, 2.2, 0.5]
    assert [b["label"] for b in row["branches"]] == ["a", "b", "c"]


@pytest.mark.parametrize("name", ["LINALOOL", "LIMONENE", "CITRAL"])
def test_fragrance_allergens(df, name):
    rows = rows_with_name(df, name)
    assert rows["is_fragrance_allergen"].any()
    flagged = rows[rows["is_fragrance_allergen"]].iloc[0]
    assert flagged["allergen_leave_on_pct"] == 0.001
    assert flagged["allergen_rinse_off_pct"] == 0.01


def test_fragrance_allergen_count(df):
    n = int(df["is_fragrance_allergen"].sum())
    assert 80 <= n <= 90


def test_rule_ids_unique(df):
    assert df["rule_id"].is_unique


# --- parser behaviour on literal strings copied from the annexes -----------------------

def test_split_keeps_locant_commas():
    assert split_names("1,2-DIOL / FOO,BAR") == ["1,2-DIOL", "FOO", "BAR"]
    assert split_names("N,N-DIETHYL-M-AMINOPHENOL,X") == ["N,N-DIETHYL-M-AMINOPHENOL", "X"]


def test_parse_basis_and_unclosed_bracket():
    branches, status = parse_branches("(a) 0,2 % (as phenol\n\n(b) 0,15 % (as phenol)",
                                      "(a) Rinse-off products\n(b) Leave-on products")
    assert status == "ok"
    assert [(b["label"], b["max_pct"], b["basis"], b["scope"]) for b in branches] == [
        ("a", 0.2, "as phenol", "Rinse-off products"),
        ("b", 0.15, "as phenol", "Leave-on products"),
    ]


def test_parse_statuses():
    assert parse_branches(None, None) == ([], "not_applicable")
    assert parse_branches("100 mg/kg", None) == ([], "raw_only")
    assert parse_branches("0 15%", None)[1] == "partial"  # malformed number is never guessed


# --- FIX 0: ids --------------------------------------------------------------------------

def test_rule_ids_have_no_spaces(df):
    assert not df["rule_id"].str.contains(r"\s").any()
    assert "EU-V-12a" in set(df["rule_id"])


# --- FIX 1: branch schema ----------------------------------------------------------------

BRANCH_KEYS = {"label", "scope", "max_pct", "min_pct", "basis", "alt_pct", "alt_basis",
               "user", "condition", "limit_type", "source", "note"}


def test_branch_schema(df):
    for branches in df["branches"]:
        for b in branches:
            assert set(b) == BRANCH_KEYS
            assert b["limit_type"] in {"product", "impurity"}
            assert b["source"] in {"parsed", "override"}
            assert b["user"] in {None, "general", "professional"}


@pytest.mark.parametrize("rule_id", ["EU-III-60", "EU-III-61"])
def test_secondary_amine_is_impurity(df, rule_id):
    branches = df.loc[df["rule_id"] == rule_id, "branches"].iloc[0]
    assert (0.5, "impurity") in [(b["max_pct"], b["limit_type"]) for b in branches]


# --- FIX 2: Annex IV column shift ----------------------------------------------------------

def annex_iv(df, ref):
    return df[(df["annex"] == "IV") & (df["ref_no"] == ref)].iloc[0]


def test_annex_iv_ref1_rinse_off_no_max(df):
    row = annex_iv(df, "1")
    assert "Rinse-off" in row["product_scope_raw"]
    assert len(row["branches"]) == 0


@pytest.mark.parametrize("ref,pct", [("9", 3.0), ("74", 6.0)])
def test_annex_iv_single_max(df, ref, pct):
    assert [b["max_pct"] for b in annex_iv(df, ref)["branches"]] == [pct]


def test_annex_iv_ref142_already_aligned(df):
    row = annex_iv(df, "142")
    assert not row["column_shift_fixed"]
    assert "0,2" in row["max_conc_raw"]
    assert "Lip products" in row["product_scope_raw"]


def test_annex_iv_raw_only_far_fewer(df):
    assert ((df["annex"] == "IV") & (df["parse_status"] == "raw_only")).sum() < 10


# --- FIX 3: after-mixing limits in "Other" -------------------------------------------------

def test_iii_226_after_mixing(df):
    branches = df.loc[df["rule_id"] == "EU-III-226", "branches"].iloc[0]
    hits = [b for b in branches if b["label"] == "a" and b["condition"] == "after_mixing"]
    assert len(hits) == 1
    assert hits[0]["max_pct"] == 1.2 and hits[0]["alt_pct"] == 1.8


def test_parse_other_after_mixing_text():
    # literal Other text of Annex III entry 226 (the table row itself is overridden)
    other = ("(a)  After mixing under oxidative conditions the maximum concentration applied to hair "
             "must not exceed 1,2 % calculated as free base (1,8 % as tetrahydrochloride salt).\n")
    scope = "(a)  Hair dye substance in oxidative hair dye products\n(b)  Hair dye substance in non-oxidative hair dye products"
    [b] = parse_other_after_mixing(other, scope)
    assert (b["label"], b["condition"], b["max_pct"], b["basis"], b["alt_pct"], b["alt_basis"], b["source"]) == \
        ("a", "after_mixing", 1.2, "free base", 1.8, "tetrahydrochloride salt", "parsed")


def test_parse_other_group_labels():
    other = ("For (a) and (c): After mixing under oxidative conditions the maximum use concentration applied "
             "to hair or eyeslashes  must not exceed 0.68% calculated as free base (1.0% as dihydrochloride).")
    assert [b["label"] for b in parse_other_after_mixing(other, None)] == ["a", "c"]


# --- FIX 4: curated overrides ---------------------------------------------------------------

def test_override_ids_exist(df):
    with open(OVERRIDES_JSON, encoding="utf-8") as f:
        ids = [e["rule_id"] for e in json.load(f)]
    assert len(ids) == 17
    assert set(ids) <= set(df["rule_id"])
    curated = df[df["rule_id"].isin(ids)]
    assert (curated["parse_status"] == "curated").all()
    assert all(b["source"] == "override" for bs in curated["branches"] for b in bs)


def test_iii_235_override(df):
    branches = df.loc[df["rule_id"] == "EU-III-235", "branches"].iloc[0]
    assert [b["max_pct"] for b in branches] == [0.15]


def test_iii_12_branch_e(df):
    branches = df.loc[df["rule_id"] == "EU-III-12", "branches"].iloc[0]
    [e] = [b for b in branches if b["label"] == "e"]
    assert (e["min_pct"], e["max_pct"]) == (0.1, 6)


def test_no_partial_rows_left(df):
    assert not (df["parse_status"] == "partial").any()


# --- follow-ups: III-60/61 raw-material impurity limits, user from "General/Professional use" ---

@pytest.mark.parametrize("rule_id,raw_pct", [("EU-III-60", 5.0), ("EU-III-61", 0.5)])
def test_secondary_amine_raw_material_limit(df, rule_id, raw_pct):
    branches = df.loc[df["rule_id"] == rule_id, "branches"].iloc[0]
    raw = [b for b in branches if b["note"] == "applies to raw materials"]
    assert [(b["max_pct"], b["limit_type"], b["source"]) for b in raw] == [(raw_pct, "impurity", "override")]
    assert all(b["limit_type"] == "impurity" for b in branches)


def test_user_from_general_professional_use(df):
    branches = df.loc[df["rule_id"] == "EU-III-8", "branches"].iloc[0]
    assert {(b["label"], b["user"]) for b in branches} == {("a", "general"), ("b", "professional")}


def test_annex_iv_when_used_in_becomes_branch_scope(df):
    """EU-IV-77: "1%, when used in lip products" -> the 1 % branch applies to lip products only."""
    [b] = list(df.set_index("rule_id").at["EU-IV-77", "branches"])
    assert b["scope"] == "lip products" and b["max_pct"] == 1.0
