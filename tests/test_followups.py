"""Follow-ups: explanation length cap, the E0-3shot arm, tokenizer-check texts and HF batching (no GPU)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from pramaan import eval_infer as ei  # noqa: E402
from pramaan.certify_adapted import explanation_text  # noqa: E402
from pramaan.templates import MAX_EXPLANATION_CHARS, languages, render  # noqa: E402

P = ROOT / "data" / "processed"


def jl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def test_every_gold_explanation_fits_in_600_chars_in_every_language():
    for name in ("val_v1", "test_v1"):
        for it in jl(P / f"{name}.jsonl"):
            for lang in languages():
                assert len(render(it["gold_full"], it["product_type"], lang)) <= MAX_EXPLANATION_CHARS


def test_cap_only_shortens_the_name_lists_of_the_long_val_item():
    it = next(i for i in jl(P / "val_v1.jsonl") if i["id"] == "val-T3-0159")
    text = render(it["gold_full"], it["product_type"], "en")
    assert len(text) <= 600 and "5 more restricted-ingredient flag(s)" in text and "and 2 more cannot be verified" in text
    assert text.startswith("BENZYL SALICYLATE is a restricted substance (Annex III/75)")


def test_cap_falls_back_to_counts_then_first_sentence():
    gold = {"flags": [], "label_warnings": [], "cannot_verify": ["X" * 700]}
    assert render(gold, "leave_on", "en") == "No ingredient is prohibited or restricted under EU Annexes II to VI."


def test_template_trained_sets_were_already_within_the_limit():
    for name in ("s0_train", "e3_train", "e4_train"):
        assert max(len(explanation_text(r["completion"])) for r in jl(P / f"{name}.jsonl")) <= 600


def test_s0_completions_unchanged_by_the_cap():
    from pramaan.certify_adapted import verdict_block
    from certify_pilot import load_meta_with_current_gold
    meta = {}
    for f in ("seed_train_v1_meta.jsonl", "seed_train_v3_extra_meta.jsonl"):
        meta.update(load_meta_with_current_gold(P / f)[0])
    for r in jl(P / "s0_train.jsonl"):
        m = meta[r["row_id"]]
        assert r["completion"] == verdict_block(m["gold"]) + "\n" + render(m["gold_full"], m["product_type"], "en")


def test_fewshot_file_is_three_fixed_s0_rows():
    import build_fewshot
    data = json.loads((P / "fewshot_e0_v1.json").read_text(encoding="utf-8"))
    s0 = {r["row_id"]: r for r in jl(P / "s0_train.jsonl")}
    assert data["row_ids"] == ["seedx-00446", "seedx-01104", "seedx-01733"]
    assert [e["task"] for e in data["examples"]] == ["T1", "T2", "T5"]
    for e in data["examples"]:
        assert (e["prompt"], e["completion"]) == (s0[e["row_id"]]["prompt"], s0[e["row_id"]]["completion"])
    assert [r["row_id"] for r in build_fewshot.select(list(s0.values()))] == data["row_ids"]


def test_e0_3shot_prompt_is_identical_prefix_for_every_item():
    items = jl(P / "val_v1.jsonl")[:5]
    shots = ei.load_shots(ei.FEWSHOT_JSON)
    prefix = ei.render_chat("Q", ei.FORMAT_SPEC, shots).rsplit("<|im_start|>user\nQ", 1)[0]
    for it in items:
        p = ei.build_prompt(it, "E0-3shot")
        assert p.startswith(prefix) and p.endswith(ei.THINK_OFF_PREFIX)
        assert p == prefix + f"<|im_start|>user\n{it['prompt'].strip()}<|im_end|>\n" + ei.THINK_OFF_PREFIX
        assert p.count("<|im_start|>assistant\n") == 4 and p.count("<think>") == 1
    msgs = ei.chat_messages(items[0], "E0-3shot")
    assert [m["role"] for m in msgs] == ["system"] + ["user", "assistant"] * 3 + ["user"]
    assert ei.build_prompt(items[0], "E0") == ei.render_chat(items[0]["prompt"], ei.FORMAT_SPEC)


def test_tokenizer_check_texts_and_mismatch_counter():
    texts = ei.tokenizer_check_texts()
    assert len(texts["val_v1 · E3"]) == 200 and len(texts["test_v1 · E3"]) == 2000
    assert len(texts["e3_train · full example"]) == 2000
    assert all(t.endswith("<|im_end|>\n") for t in texts["e3_train · full example"])
    enc = lambda t: [ord(c) for c in t]
    enc2 = lambda t: [ord(c) for c in t.replace("ü", "u")]
    assert ei.tokenizer_mismatches(enc, enc, ["a", "b"]) == []
    assert ei.tokenizer_mismatches(enc, enc2, ["a", "ü", "b"]) == [1]


def test_one_token_cap_of_2048_for_every_arm():
    from pramaan import run_eval as rv
    import inspect
    assert ei.MAX_NEW_TOKENS == 2048 and ei.sampling_settings()["max_tokens"] == 2048
    assert "max_new_tokens=ei.MAX_NEW_TOKENS" in inspect.getsource(rv.HfEngine.generate)
    assert all("max_new_tokens" not in cfg for cfg in ei.ARMS.values())


def test_output_stats_split_truncated_and_malformed():
    from pramaan.eval_report import output_stats
    recs = ([{"n_output_tokens": 100, "finish_reason": "stop", "parse_status": "ok"}] * 17
            + [{"n_output_tokens": 2048, "finish_reason": "length", "parse_status": "truncated"}]
            + [{"n_output_tokens": 2048, "finish_reason": "length", "parse_status": "ok"}]
            + [{"n_output_tokens": 50, "finish_reason": "stop", "parse_status": "invalid_json"}]
            + [{"n_output_tokens": 40, "finish_reason": "stop", "parse_status": "no_verdict"}]
            + [{"n_output_tokens": 120, "finish_reason": "stop", "parse_status": "ok_partial_schema"}])
    st = output_stats(recs, 2048)
    assert st["n"] == 22 and st["hit_cap"] == 2 and st["parse_fail_truncated"] == 1
    assert st["parse_fail_malformed"] == 2 and st["partial_schema"] == 1
    assert st["p95_output_tokens"] == 2048 and st["max_output_tokens"] == 2048
    assert abs(st["mean_output_tokens"] - (1700 + 4096 + 90 + 120) / 22) < 1e-9


