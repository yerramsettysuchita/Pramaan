"""Training-set helpers: the S0 control arm and the overlap checks shared by every training set.

S0 = the same English source rows as E3, but with the ORIGINAL seed prompt (no Adaption rewrite) and
the completion = gold verdict block + the English template explanation (pramaan.templates.render).
Gold must be recomputed from the current rule table by the caller (meta[row_id]["gold"/"gold_full"]).
"""
from __future__ import annotations

from pramaan.certify_adapted import verdict_block
from pramaan.templates import render


def s0_completion(meta_row: dict) -> str:
    expl = render(meta_row["gold_full"], meta_row["product_type"], "en")
    return verdict_block(meta_row["gold"]) + (f"\n{expl}" if expl else "")


def build_s0(e3_rows: list[dict], seed_prompts: dict[str, str], meta: dict[str, dict]) -> list[dict]:
    """One S0 row per E3 row, same row_id / task / order. Raises if a row has no seed prompt or meta."""
    out = []
    for r in e3_rows:
        rid = r["row_id"]
        if rid not in seed_prompts or rid not in meta:
            raise KeyError(f"no seed prompt or meta for {rid}")
        m = meta[rid]
        if m["task"] != r["task"]:
            raise ValueError(f"task mismatch for {rid}: E3 {r['task']} vs seed {m['task']}")
        out.append({"row_id": rid, "lang": "en", "task": m["task"], "prompt": seed_prompts[rid],
                    "completion": s0_completion(m)})
    return out


def _inci_conc(m: dict) -> str:
    return f"{m['inci_text']}|{m['concentrations']}"


def overlap_checks(rows: list[dict], meta: dict[str, dict], seed_prompts: dict[str, str], test: list[dict],
                   test_pool: set[str], heldout: set[str]) -> dict[str, int]:
    """Overlap of one training set with the frozen test set. Every value must be 0."""
    ids = {r["row_id"] for r in rows}
    test_prompts = {t["prompt"] for t in test}
    test_codes = {t["source_product_code"] for t in test if t["source_product_code"]}
    test_t2 = {_inci_conc(t) for t in test if t["task"] == "T2"}
    codes = {meta[i]["source_product_code"] for i in ids if meta[i]["source_product_code"]}
    return {
        "prompts_in_test": len({r["prompt"] for r in rows} & test_prompts),
        "source_seed_prompts_in_test": len({seed_prompts[i] for i in ids} & test_prompts),
        "t2_ingredient_concentration_in_test": len({_inci_conc(meta[i]) for i in ids if meta[i]["task"] == "T2"}
                                                   & test_t2),
        "products_in_test_items": len(codes & test_codes),
        "products_in_test_pool": len(codes & test_pool),
        "heldout_rules": len({rr for i in ids for rr in meta[i]["rule_ids"]} & heldout),
    }


def first_tokens(text: str, k: int = 8) -> str:
    return " ".join(text.split()[:k]).lower()


def train_overlap_checks(rows: list[dict], meta: dict[str, dict], train_prompts: set[str], train_codes: set[str],
                         train_t2: set[str]) -> dict[str, int]:
    """Overlap of an evaluation set (e.g. val_v1) with the training data. Every value must be 0.

    train_t2 holds "inci_text|concentrations" keys of training T2 rows (the same key overlap_checks uses)."""
    ids = {r["row_id"] for r in rows}
    codes = {meta[i]["source_product_code"] for i in ids if meta[i]["source_product_code"]}
    return {
        "prompts_in_train": len({r["prompt"] for r in rows} & train_prompts),
        "products_in_train": len(codes & train_codes),
        "t2_ingredient_concentration_in_train": len({_inci_conc(meta[i]) for i in ids if meta[i]["task"] == "T2"}
                                                    & train_t2),
    }
