"""Release documents as fill templates, the fill grammar additions, and the release plan (no network, no upload)."""
import hashlib
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from pramaan import eval_infer as ei, fill as F, release as R  # noqa: E402


def test_known_arms_are_the_eval_arms_plus_the_certified_rows():
    assert set(F.KNOWN_ARMS) == set(ei.ARMS) | {"E3_certified", "E4_certified", "E5_certified"}


def test_every_document_placeholder_is_valid_and_covers_all_eight_arms():
    rows = F.inventory(ROOT)
    assert rows and not [r for r in rows if r["needs"].startswith("INVALID")]
    used = {r["placeholder"] for r in rows}
    for arm in ei.ARMS:                                            # every arm is reported on test_v1
        src = "an_test" if arm in ("S0", "E4") else "test"         # S0, E4: fp32 check not run, only in the analysis
        assert f"{src}.{arm}.exact_accuracy" in used and f"{src}.{arm}.exact_accuracy.ci" in used
    for arm in ("E3", "E4", "E5"):
        assert f"an_test.{arm}_certified.exact_accuracy" in used
    card = (ROOT / "docs/MODEL_CARD.md").read_text(encoding="utf-8")
    assert "## Finding: trainer tokenizer drift for Qwen3.5 on Indic scripts" in card
    words = " ".join(card.replace("*", "").lower().split())
    assert "0.0284" in card and "oracle" in words and "the verifier is the engine that computed the gold answers" in words
    for t in F.TARGETS:
        assert not F.stray_braces((ROOT / t).read_text(encoding="utf-8")), t


def _results(tmp_path, fake):
    d = tmp_path / "r"
    d.mkdir()
    sha = (ROOT / "data/processed/val_v1.sha256").read_text().split()[0]
    arm = {"summary": {"exact_accuracy": 0.5, "rule_consistency": None, "flag_precision": None},
           "groups": {"rules": {"seen": {"exact_accuracy": 0.25, "n": 7}}}, "bootstrap": {}}
    (d / "analysis_val.json").write_text(json.dumps({"mode": "val", "fake": fake, "items_sha256": sha,
                                                     "arms": {"E3_certified": arm}}), encoding="utf-8")
    return d


def test_group_path_none_text_and_fake_only_for_checks(tmp_path):
    d = _results(tmp_path, fake=True)
    loaded, probs = F.load_results(ROOT, d)
    assert "an_val" not in loaded and any("FAKE predictions are not results" in p for p in probs)
    loaded, probs = F.load_results(ROOT, d, allow_fake=True)
    assert not probs
    assert F.resolve("an_val.E3_certified.group.rules.seen.exact_accuracy", loaded) == "25.0%"
    assert F.resolve("an_val.E3_certified.group.rules.seen.n", loaded) == "7"
    assert F.resolve("an_val.E3_certified.rule_consistency", loaded) == "n/a (no flags predicted)"
    assert F.resolve("an_val.E3_certified.flag_precision", loaded) == "n/a (no flags predicted)"
    with pytest.raises(KeyError):
        F.resolve("an_val.E3_certified.group.rules.unseen.exact_accuracy", loaded)
    import fill_results
    assert fill_results.main(["--allow-fake", "--results-dir", str(d)]) == 1   # never fills from fake results


def test_release_plans_e3_e4_e5_and_e5_states_oracle_rendering():
    assert R.RELEASE_ADAPTERS == ("e3", "e4", "e5")
    assert "data/processed/e5_train.jsonl" in R.DATA_FILES
    assert "{rule_rows}" in R.prompt_spec("E5")["rendering"] and "ORACLE" in R.prompt_spec("E5")["rule_rows"] and R.retrieval_wording(ROOT) in R.prompt_spec("E5")["rule_rows"]
    assert R.prompt_spec("E3")["rendering"].startswith("<|im_start|>user\n{question}")


def _plans():
    import release_hf
    import release_kaggle
    return {**release_hf.plan(ROOT), **release_kaggle.plans(ROOT)}


def test_the_dataset_licence_is_odbl_with_attribution():
    import release_hf
    import release_kaggle
    plans = _plans()
    assert R.DATA_LICENCE == "ODbL-1.0"
    hf = {e.dest: e for e in plans["dataset"]}["README.md"].read().decode("utf-8")
    assert "license: odbl" in hf.split("---\n")[1].splitlines()                  # Hugging Face's identifier of ODbL-1.0
    meta = json.loads({e.dest: e for e in plans[release_kaggle.SLUG]}["dataset-metadata.json"].read())
    assert meta["licenses"] == [{"name": "ODbL-1.0"}]
    assert "\nlicense: apache-2.0\n" in release_hf.model_front_matter(ROOT)              # the adapters
    for name, entries in plans.items():
        notice = " ".join({e.dest: e for e in entries}["NOTICE"].read().decode("utf-8").split())
        assert "They contain information from Open Beauty Facts" in notice and "ODbL-1.0" in notice, name
        assert "weights delta (the LoRA tensors): Apache License 2.0" in notice, name
    card = " ".join((ROOT / "docs/DATASET_CARD.md").read_text(encoding="utf-8").split())
    assert "(ODbL-1.0)" in card and "information from [Open Beauty Facts](https://world.openbeautyfacts.org)" in card


def test_the_dataset_viewer_opens_the_rules_and_every_listed_table_is_released():
    import release_hf
    import yaml
    entries = {e.dest: e for e in _plans()["dataset"]}
    configs = yaml.safe_load(entries["README.md"].read().decode("utf-8").split("---\n")[1])["configs"]
    assert [c["config_name"] for c in configs if c.get("default")] == ["rules"]
    paths = [f["path"] for c in configs for f in c["data_files"]]
    assert len(paths) == len(release_hf.VIEWER) and all(p in entries for p in paths)
    assert len({p.rsplit('.', 1)[1] for p in paths}) == 1            # the viewer reads one file format per repository


def test_no_released_text_links_to_a_private_page_and_linked_docs_are_released():
    for name, entries in _plans().items():
        dests = {e.dest for e in entries}
        for e in entries:
            if Path(e.dest).suffix in (".md", ".py", ".yaml", ".toml", ".json", ".txt") and "tokenizer" not in e.dest or e.dest == "NOTICE":
                assert not R.PRIVATE_LINK.search(e.read().decode("utf-8", errors="replace")), (name, e.dest)
        if name != "pramaan-code":
            assert {"docs/LIMITATIONS.md", "docs/ADAPTION_FINDINGS.md", "docs/ADAPTION_RUNS.md"} <= dests, name
        assert "docs/ADAPTION_RUNS.json" not in dests, name
        assert (set(R.RESULT_FILES + R.GPU_CHECK_FILES) <= dests) == (name in ("dataset", "pramaan-eu-cosmetic-rules")), name
    for t in F.TARGETS:
        for p in (ROOT / t, F.template_path(ROOT, t)):
            assert not R.PRIVATE_LINK.search(p.read_text(encoding="utf-8")), p
    bad = [R.Entry("x.md", data=b"see https://claude.ai/artifact/abc")]
    assert any("cannot open" in x for x in R.preflight(ROOT, bad))


def test_documents_agree_with_the_wording_and_the_post_hoc_files():
    text = {t: " ".join((ROOT / t).read_text(encoding="utf-8").split()) for t in F.TARGETS}
    for t in ("README.md", "docs/MODEL_CARD.md", "docs/DATASET_CARD.md"):
        assert R.retrieval_wording(ROOT) in text[t], t
        assert text[t].count("perfect by construction") == text[t].count("97.2% (val) and 96.6% (test)"), t
    r = json.loads((ROOT / "docs/retrieval_nonoracle.json").read_text(encoding="utf-8"))["sets"]
    assert [f"{100 * r[s]['all']['answer_rules']['recall']:.1f}" for s in ("val_v1", "test_v1")] == ["97.2", "96.6"]
    for t in ("docs/MODEL_CARD.md", "docs/HACKCULTURE_SUBMISSION.md", "docs/ADAPTION_FINDINGS.md"):
        assert "share of head-to-head comparisons" in text[t] and "the judge is not documented" in text[t], t
        assert "not documented to us" not in text[t] and "has not told us" not in text[t], t
    ph = lambda n: json.loads((ROOT / f"results/posthoc/{n}.json").read_text(encoding="utf-8"))
    pp = lambda v: f"{100 * v[0]:+.1f} pp [{100 * v[1]:+.1f}, {100 * v[2]:+.1f}]"
    s0, shot = (ph("paired_extra")["splits"][s]["pairs"][p]["metrics"] for s, p in (("test", "E4-S0"), ("val_multi", "E4-E0-3shot")))
    sub = text["docs/HACKCULTURE_SUBMISSION.md"]
    assert pp(s0["exact_accuracy"]) + " exact answer" in sub and "flag F1 " + pp(s0["flag_f1"]) + ")" in sub
    sc = ph("scope_exceptions")["splits"]["test_v1"]
    e5 = sc["arms"]["E5"]
    count = (f"{sc['gold_flags_with_open_exception']} of {sc['gold_flags']:,} gold flags are such cases; E5 said `not_allowed` for "
             f"{e5['said_not_allowed']} of them, and accepting those would make {e5['misses_that_become_exact']} more of its")
    assert all(sc["arms"][a]["said_not_allowed_any_rule"] == 0 for a in ("E3", "E4"))
    for t in ("docs/MODEL_CARD.md", "docs/HACKCULTURE_SUBMISSION.md"):
        assert count in text[t] and "hydroquinone in a face cream" in text[t], t
        assert pp(shot["exact_accuracy"]) in text[t] and "below E0-3shot" in text[t].replace("*", ""), t


def test_the_submitted_text_stays_as_it_was_and_later_numbers_are_labelled():
    """The form was submitted on 17 Dec 2026. The hash is that of the file in the commit of that day (c7dc886a, LF line ends)."""
    text = (ROOT / "docs/HACKCULTURE_SUBMISSION.md").read_text(encoding="utf-8")
    submitted, later = text.split("\n## Post-hoc, added after submission (v1.2, 18 Dec 2026)\n")
    assert hashlib.sha256(submitted.encode("utf-8")).hexdigest() == "ec8e9887e6777cdbfe5793103d63222c68abb26b1f4d2b86d2d02c4f7d79fac3"
    from pramaan.readme_facts import facts
    f = facts(ROOT)
    for k in ("synonyms.n", "coverage12.fresh.before.resolved", "coverage12.fresh.after.resolved",
              "large.model", "large.exact"):
        assert f[k] in later and f[k] not in submitted, k
    lead = f"{f['large.lead.min']} to {f['large.lead.max']} points more exact answers"
    assert lead in later and lead not in submitted and "test_v1 was not used" in later
    assert "v1.2" not in submitted


def test_no_mark_is_left_after_the_float32_checks_and_no_number_changed():
    for t in F.TARGETS:
        for p in (ROOT / t, F.template_path(ROOT, t)):
            assert "†" not in p.read_text(encoding="utf-8"), p
    for m in ("val", "test", "val_multi"):
        old, new = (json.loads((ROOT / d / f"analysis_{m}.json").read_text(encoding="utf-8")) for d in ("results", R.CHECKED_RESULTS))
        assert new["unchecked_arms"] == {} and all(a["status"] == "ok" for a in new["arms"].values())
        assert old["paired"] == new["paired"] and list(old["arms"]) == list(new["arms"])
        for a in old["arms"]:
            assert all(old["arms"][a][k] == new["arms"][a][k] for k in ("summary", "bootstrap", "groups", "by_task", "output")), (m, a)


def test_documents_state_where_e4s_translations_come_from_and_the_fixed_recipe():
    text = {t: " ".join((ROOT / t).read_text(encoding="utf-8").split()) for t in F.TARGETS}
    runs = json.loads((ROOT / "docs/ADAPTION_RUNS.json").read_text(encoding="utf-8"))
    rows = runs["e4_translation_evidence"]["e4_rows"].values()
    n, same, kept, fixed = (sum(r[k] for r in rows) for k in ("rows", "prompt_identical_to_enhanced_prompt", "kept", "repaired"))
    said = (f"come from an Adaption translate job: {same:,} of {n:,} are identical to Adaption's output. Certification kept {kept} "
            f"of Adaption's answers and repaired the other {fixed:,}")
    for t in ("README.md", "docs/MODEL_CARD.md", "docs/HACKCULTURE_SUBMISSION.md"):
        assert said in text[t] and "docs/ADAPTION_RUNS.md" in text[t], t
    arms = {m["run_id"]: m["arm"] for m in runs["mapping"] if m["arm"]}
    recipe = {(r["iterations_completed"], r["max_iterations"], *(r["best_hyperparams"][k] for k in
               ("learning_rate", "n_epochs", "lora_r", "lora_alpha", "lora_trainable_modules"))) for r in runs["runs"] if r["id"] in arms}
    assert sorted(arms.values()) == ["E2", "E3", "E4", "E5", "S0"]
    assert len(recipe) == 1 and next(iter(recipe))[:6] == (1, 1, 1e-4, 2, 16, 32)
    for t in ("docs/MODEL_CARD.md", "docs/HACKCULTURE_SUBMISSION.md"):
        assert "learning rate 1e-4, 2 epochs, LoRA rank 16 / alpha 32" in text[t] and "not from tuning" in text[t], t


@pytest.mark.parametrize("name,secret", [("e5/tokenizer.json", False), ("e3/special_tokens_map.json", False),
                                         ("e4/tokenizer_config.json", False), ("hf_token.txt", True),
                                         ("api_token.json", True), ("tokenizer.json.bak", True), (".env", True),
                                         ("tokens/tokenizer.json", True)])
def test_secret_name_exempts_only_the_standard_tokenizer_files(name, secret):
    assert R.secret_name(name) is secret


def test_release_dry_run_refuses_while_documents_are_unfilled(capsys):
    import release_hf
    if (ROOT / "docs/templates/fill_state.json").exists():
        pytest.skip("documents are filled")
    assert release_hf.main([]) == 1
    err = capsys.readouterr().err
    assert "unfilled placeholder" in err and "looks like a secret" not in err


def test_readme_facts_come_from_the_files_and_the_quick_start_is_the_model_cards():
    from pramaan.readme_facts import facts
    f = facts(ROOT)
    tmpl, readme, card = (p.read_text(encoding="utf-8") for p in (F.template_path(ROOT, "README.md"), ROOT / "README.md", ROOT / "docs/MODEL_CARD.md"))
    used = set(re.findall(r"\{\{facts\.([^}]+)\}\}", tmpl))
    assert len(used) > 40 and used <= set(f) and all(f[k] in readme for k in used)
    runs = (ROOT / "docs/ADAPTION_RUNS.md").read_text(encoding="utf-8")
    assert all(f[f"run.{a}.{k}"] in runs for a in ("S0", "E2", "E3", "E4", "E5") for k in ("id", "dataset", "win", "rows"))
    start = card[card.index("## Quick start"):card.index("## What did not work")]
    code = re.findall(r"```[a-z]*\n.*?\n```", start, re.S)
    assert len(code) == 3 and all(c in readme for c in code)


def test_hard_label_coverage_and_the_adaption_screenshots():
    """The quoted coverage is the measured one, and the captions agree with the pictures' readings and our own files."""
    c = json.loads((ROOT / "results/posthoc/coverage_hard_labels.json").read_text(encoding="utf-8"))
    r = c["shares"]["resolved"]
    quoted = f"On {c['n_products']} products that this rule left out, the resolver recognised {100 * r['share']:.1f}% [{100 * r['ci95'][0]:.1f}, {100 * r['ci95'][1]:.1f}] of the ingredient names"
    assert quoted in R.retrieval_wording(ROOT) and R.retrieval_wording(ROOT).endswith("correctness on such labels is still unmeasured.")
    assert c["note"].startswith("POST-HOC, coverage only") and c["note"] in (ROOT / "results/posthoc/coverage_hard_labels.md").read_text(encoding="utf-8")
    assert abs(r["share"] + c["shares"]["cannot_verify"]["share"] - 1) < 1e-12 and len(set(c["sample_codes"])) == c["n_products"] == 300
    frozen = {json.loads(l)["source_product_code"] for s in ("val_v1", "test_v1") for l in (ROOT / f"data/processed/{s}.jsonl").read_text(encoding="utf-8").splitlines()}
    assert not frozen & set(c["sample_codes"])

    d = ROOT / "docs/assets/adaption"
    shots = json.loads((d / "readings.json").read_text(encoding="utf-8"))["screenshots"]
    assert {p.stem for p in d.glob("*.png")} == set(shots)
    for name, x in shots.items():
        assert R.sha256_file(d / x["file"]) == x["sha256"], name
        for t, rel in (("README.md", "docs/assets/adaption/"), ("docs/MODEL_CARD.md", "assets/adaption/"), ("docs/ADAPTION_FINDINGS.md", "assets/adaption/")):
            assert f"]({rel}{x['file']})" in (ROOT / t).read_text(encoding="utf-8"), (t, name)
    for name in ("model", "dataset"):
        assert {f"docs/assets/adaption/{x['file']}" for x in shots.values()} <= {e.dest for e in _plans()[name]}
    v = shots["visualize_chat"]["read"]                                  # the chat covered the first 1,000 uploaded rows
    rows = lambda p: [json.loads(l) for l in (ROOT / p).read_text(encoding="utf-8").splitlines()]
    full = {x["prompt"]: x for x in rows("data/processed/full_v3_extra.jsonl")}
    pairs = [full[x["prompt"]] for x in rows("data/processed/seed_train_v3_extra.jsonl")[:v["rows"]]]
    a, b = ([len(x[k]) for x in pairs] for k in ("completion", "enhanced_completion"))
    assert (round(sum(a) / len(a), 1), round(sum(b) / len(b), 1), sum(y > x for x, y in zip(a, b)), sum(y > 4000 for y in b)) == \
        (v["mean_original"], v["mean_enhanced"], v["longer"], v["over_4000_characters"])
