"""Facts for the README that are not in a results file: run and dataset IDs, certification totals, file hashes, dates.

Every value is read from a file of the project when the documents are filled, so none of them is typed by hand.
Placeholder: {{facts.<key>}}. facts(root) returns {key: text}; a missing file or an unexpected value is an error.
"""
from __future__ import annotations

import json
import re
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

IST = timezone(timedelta(hours=5, minutes=30))
RUNS = "docs/ADAPTION_RUNS.json"
ADAPTED = {"v2": "0109892e", "v3": "50e5b29c", "val": "975481c7"}        # datasets that Adaption rewrote or translated
# the archives downloaded from Kaggle after each run; their members carry the time of the download in UTC
ZIPS = {"val": "Pramaan Evaluation.zip", "test_a": "Evaluation - Test A.zip", "test_b": "Evaluation - Test B.zip",
        "val_multi": "Pramaan Evaluation 2.zip", "gpu": "gpu checks.zip"}


def _json(root: Path, rel: str):
    return json.loads((root / rel).read_text(encoding="utf-8"))


def _num(v: float) -> str:
    return f"{v:g}"


def _one(values, what: str):
    s = set(values)
    if len(s) != 1:
        raise ValueError(f"{what}: expected one value, found {sorted(map(str, s))}")
    return s.pop()


def share(s: dict) -> str:
    return f"{100 * s['share']:.1f}% [{100 * s['ci95'][0]:.1f}, {100 * s['ci95'][1]:.1f}]"


def retrieval_wording(root: Path) -> str:
    """What we know about finding the rule rows. The cards, the README, pramaan_config.json and the notebook use this text."""
    recall = _json(root, "docs/retrieval_nonoracle.json")["sets"]
    val, test = (f"{100 * recall[s]['all']['answer_rules']['recall']:.1f}%" for s in ("val_v1", "test_v1"))
    hard = _json(root, "results/posthoc/coverage_hard_labels.json")
    new = _json(root, "results/posthoc/coverage_hard_labels_v12.json")["samples"]["fresh"]
    return ("Rule rows come from our deterministic name resolver, the same one that computed the gold answers, so retrieval recall on this "
            "benchmark is perfect by construction. It runs on any ingredient list, but its recall on real-world labels is not yet measured. "
            f"Simple name matching, without that resolver, recovers {val} (val) and {test} (test) of the rule rows the gold answers need. "
            "The benchmark kept only lists the resolver could read at 70% or more. "
            f"On {hard['n_products']} products that this rule left out, the resolver recognised {share(hard['shares']['resolved'])} of the ingredient names "
            "(post-hoc, coverage only). For v1.2 (18 Dec 2026, post-hoc) we added a curated list of everyday and other-language names to public "
            f"retrieval only. On {new['products']} other such products it raises this share from {share(new['before']['resolved'])} to "
            f"{share(new['after']['resolved'])}. No evaluated arm used that list, and correctness on such labels is still unmeasured.")


LARGE_NAMES = {"E1": "E1, Qwen3.5-4B, untrained", "E5": "E5, Qwen3.5-4B with our adapter"}
LARGE_METRICS = ("exact_accuracy", "flag_f1", "hallucinated_rate")


def large_table(d: dict, arms: dict, pairs: dict) -> str:
    """One Markdown table of the bigger-model comparison. Differences are in points."""
    pc = lambda t: f"{100 * t[0]:.1f}% [{100 * t[1]:.1f}, {100 * t[2]:.1f}]"
    pp = lambda t: f"{100 * t[0]:+.1f} [{100 * t[1]:+.1f}, {100 * t[2]:+.1f}]"
    big = d["model"].split("/")[1]
    rows = ["| Model | Exact answers | Flag F1 | Ingredients not in the list |", "|---|---|---|---|"]
    rows += ["| " + " | ".join([LARGE_NAMES.get(a, f"{a}, untrained"), *(pc(arms[a][m]) for m in LARGE_METRICS)]) + " |" for a in ("E1", big, "E5")]
    rows += ["| " + " | ".join([f"{x} minus {y}, in points", *(pp(pairs[f"{x}-{y}"][m]) for m in LARGE_METRICS)]) + " |" for x, y in ((big, "E1"), ("E5", big))]
    return "\n".join(rows)


def large_facts(d: dict) -> dict[str, str]:
    """Tables, counts and the three sentences on results/baseline_large/analysis.json. A sentence that the numbers do not support is an error."""
    big, loose, content = d["model"].split("/")[1], d["lenient"], d["content"]
    a, un = d["parse_audit"], {x: sum(k["answers"] for k in d["parse_audit"][x]["unreadable"].values()) for x in (d["model"].split("/")[1], "E1", "E5")}
    kinds = a[big]["unreadable"]
    part = lambda start: next((v for k, v in kinds.items() if k.startswith(start)), {"answers": 0, "content_exact": 0})
    bare, tag, broken, cut = (part(s) for s in ("bare list", "complete object", "starts as a bare list", "cut off"))
    invalid = a[big]["parse_status"].get("invalid_json", 0)
    if bare["answers"] + tag["answers"] + broken["answers"] != invalid or invalid + cut["answers"] != un[big]:
        raise ValueError("the parse audit has answers that the text does not name")
    if loose["rewritten"] != {big: bare["answers"], "E1": 0, "E5": 0}:
        raise ValueError("the lenient parser changed other answers than the bare lists of the bigger model")
    if content["rewritten"] != {big: bare["answers"] + tag["answers"], "E1": 0, "E5": 0}:
        raise ValueError("the third parser changed other answers than the bare lists and complete objects of the bigger model")
    strict1, loose1, content1 = (x["pairs"][f"{big}-E1"] for x in (d, loose, content))
    if not (strict1["exact_accuracy"][2] < 0 and loose1["exact_accuracy"][2] < 0 and loose1["flag_f1"][1] < 0 < loose1["flag_f1"][2]
            and all(content1[m][1] < 0 < content1[m][2] for m in ("exact_accuracy", "flag_f1"))
            and all(x["pairs"][f"E5-{big}"][m][1] > 0 for x in (d, loose, content) for m in ("exact_accuracy", "flag_f1"))):
        raise ValueError("the sentences on the bigger model do not fit the numbers any more")
    f1 = [f"{100 * x['arms'][big]['flag_f1'][0]:.1f}%" for x in (d, loose)]
    gap = lambda t: f"{100 * t[0]:+.1f} [{100 * t[1]:+.1f}, {100 * t[2]:+.1f}]"
    meaning = [
        f"With the official scorer {big} gives fewer exact answers than E1, and {un[big]} of its {d['items']} answers cannot be read because they do not keep the required format.",
        f"When a bare list is accepted, its flag F1 rises from {f1[0]} to {f1[1]} and is no longer clearly different from that of E1, and when the complete objects are read too, the gap in exact answers is not clear either, "
        f"at {gap(content1['exact_accuracy'])} points.",
        "E5 leads clearly in exact answers and flag F1 in all three tables, so size without training did not replace its training on this prompt, but with the format set aside there is no evidence that the bigger model handles the rules less well than E1."]
    leads = [100 * x["pairs"][f"E5-{big}"]["exact_accuracy"][0] for x in (d, loose, content)]
    exact = d["arms"][big]["exact_accuracy"]
    return {"exact": f"{100 * exact[0]:.1f}% [{100 * exact[1]:.1f}, {100 * exact[2]:.1f}]", "lead.min": f"{min(leads):.1f}", "lead.max": f"{max(leads):.1f}",
            "model": big, "n": str(d["items"]), "strict": large_table(d, d["arms"], d["pairs"]), "lenient": large_table(d, loose["arms"], loose["pairs"]),
            "content": large_table(d, content["arms"], content["pairs"]),
            "unreadable": str(un[big]), "unreadable.E1": str(un["E1"]), "unreadable.E5": str(un["E5"]), "invalid": str(invalid), "cut": str(cut["answers"]),
            "bare": str(bare["answers"]), "tag": str(tag["answers"]), "tag.exact": str(tag["content_exact"]), "broken": str(broken["answers"]),
            "repeats": str(d["repeats_itself"]), "meaning": " ".join(meaning), **{f"meaning.{i}": s for i, s in enumerate(meaning, 1)}}


def facts(root: Path) -> dict[str, str]:
    f: dict[str, str] = {}
    f["glossary.n"] = f"{len(_json(root, 'data/interim/glossary_2025_1175.json')):,}"
    for s in ("val_v1", "val_multi_v1", "test_v1"):
        f[f"sha.{s}"] = (root / f"data/processed/{s}.sha256").read_text(encoding="utf-8").split()[0][:12]

    fig = _json(root, "docs/assets/figure_data.json")["figures"]["funnel"]["values"]
    for k in ("keep", "repair", "drop"):
        f[f"certified.{k}"] = f"{fig['v2.' + k]['value'] + fig['v3.' + k]['value']:,}"

    d = _json(root, RUNS)
    runs = {r["id"]: r for r in d["runs"]}
    data = {x["dataset_id"]: x for x in d["datasets"]}
    used = []
    for m in d["mapping"]:
        if not m["arm"]:                 # a run of the account that is in no arm (the Gemma run)
            continue
        if m["status"] != "confirmed":
            raise ValueError(f"run mapping of {m['arm']} is {m['status']}")
        r = runs[m["run_id"]]
        used.append(r)
        f[f"run.{m['arm']}.id"], f[f"run.{m['arm']}.dataset"] = r["id"], r["dataset_id"]
        f[f"run.{m['arm']}.rows"] = f"{data[r['dataset_id']]['get']['row_count']:,}"
        f[f"run.{m['arm']}.win"] = f"{r['best_win_rate']:.4f}"
    f["runs.n"] = str(len(used))
    f["runs.all"] = str(len(runs))
    f["recipe.iterations"] = _num(_one((r["max_iterations"] for r in used), "iterations"))
    for k, name in (("learning_rate", "lr"), ("n_epochs", "epochs"), ("lora_r", "r"), ("lora_alpha", "alpha")):
        f[f"recipe.{name}"] = _num(_one((r["best_hyperparams"][k] for r in used), k))
    for name, start in ADAPTED.items():
        x = data[_one((i for i in data if i.startswith(start)), start)]
        q, gains = x["evaluation"]["quality"], x["evaluation"]["raw_results"]["gains"]
        f[f"adapted.{name}.id"], f[f"adapted.{name}.run"] = x["dataset_id"], x["get"]["run_id"]
        f[f"adapted.{name}.rows"] = f"{x['get']['row_count']:,}"
        f[f"adapted.{name}.out"] = f"{x['get']['progress']['processed_rows']:,}"
        f[f"adapted.{name}.before"], f[f"adapted.{name}.after"] = _num(q["score_before"]), _num(q["score_after"])
        f[f"adapted.{name}.headline"] = f"{q['improvement_percent']:+g}%"
        f[f"adapted.{name}.detailed"] = f"{gains['overall_percentage_gain']:+g}%"

    # screenshots of the Adaption app: what a picture shows must agree with the API record before a caption may quote it
    shot = {k: v for k, v in _json(root, "docs/assets/adaption/readings.json")["screenshots"].items()}
    for arm, gain in shot["autoscientist_runs"]["read"]["gain_percent"].items():
        win = next(r["best_win_rate"] for r in used if r["id"] == f[f"run.{arm}.id"])
        if f"{100 * win:.1f}" != f"{gain:.1f}":
            raise ValueError(f"the app shows {gain} for {arm}, the API {win}")
        f[f"run.{arm}.gain"] = f"{gain:.1f}%"
    for arm in ("E4", "E5"):
        x = shot[f"run_{arm.lower()}"]
        if x["dataset_id"] != f[f"run.{arm}.dataset"] or f"{100 * float(f[f'run.{arm}.win']):.0f}" != str(x["read"]["win_rate_adapted"]):
            raise ValueError(f"the screenshot of {arm} does not agree with {RUNS}")
        f[f"shot.{arm}.base"], f[f"shot.{arm}.adapted"] = (f"{x['read'][k]}%" for k in ("win_rate_base", "win_rate_adapted"))
    q = shot["quality_eval_valmulti"]
    if (q["dataset_id"], f"{q['read']['rows']:,}", _num(q["read"]["quality_before"]), _num(q["read"]["quality_after"])) != tuple(f[f"adapted.val.{k}"] for k in ("id", "out", "before", "after")):
        raise ValueError(f"the quality screenshot does not agree with {RUNS}")
    f["shot.val.version"] = q["read"]["id_on_screen"]
    v = shot["visualize_chat"]
    if v["dataset_id"] != f["adapted.v3.id"]:
        raise ValueError("the Visualize chat is not about the second dataset")
    f["viz.rows"], f["viz.longer"] = f"{v['read']['rows']:,}", f"{v['read']['times_as_long']:g}"
    f["viz.fact"] = f"{v['read']['rows_with_different_or_additional_fact']:,}"
    f["viz.fact_share"] = f"{100 * v['read']['rows_with_different_or_additional_fact'] / v['read']['rows']:.1f}%"
    f["run.other.id"] = _one((r["id"] for r in d["runs"] if r not in used), "runs in no arm")

    c = _json(root, "results/posthoc/coverage_hard_labels.json")
    f["coverage.products"] = str(c["n_products"])
    for k in ("resolved", "with_eu_rule", "cannot_verify"):
        s = c["shares"][k]
        f[f"coverage.{k}"] = f"{100 * s['share']:.1f}%"
        f[f"coverage.{k}.ci"] = f"[{100 * s['ci95'][0]:.1f}, {100 * s['ci95'][1]:.1f}]"

    v12 = _json(root, "results/posthoc/coverage_hard_labels_v12.json")["samples"]
    for k in ("same", "fresh"):
        for w in ("before", "after"):
            for m in ("resolved", "cannot_verify"):
                f[f"coverage12.{k}.{w}.{m}"] = share(v12[k][w][m])
    f["retrieval"] = retrieval_wording(root)
    syn = _json(root, "data/curation/synonyms_public_v1.json")
    f["synonyms.n"], f["synonyms.inci"] = str(len(syn["entries"])), str(len({e["inci"] for e in syn["entries"]}))
    f["synonyms.rejected"] = str(len(syn["rejected"]))

    f.update({f"large.{k}": v for k, v in large_facts(_json(root, "results/baseline_large/analysis.json")).items()})

    bad, = _json(root, "results/gpu_checks/quickstart/loads_fallback.json")
    f["fallback.modules"], f["fallback.nonzero"] = str(bad["lora_B_tensors"]), str(bad["lora_B_not_zero"])
    q = _json(root, "results/gpu_checks/quickstart_check.json")
    for arm in ("E4", "E5"):
        f[f"quickstart.{arm}"] = f"{q['agreement'][arm]['same_text']} of {q['agreement'][arm]['items']}"
    f["quickstart.transformers"], f["quickstart.peft"] = q["versions"]["used"]["transformers"], q["versions"]["used"]["peft"]
    checks = _json(root, "results/gpu_checks/fp32_repeat_checks.json")["checks"]
    f["fp32.passed"], f["fp32.n"] = str(sum(c["verdict"] == "passed" for c in checks)), str(len(checks))

    s = _json(root, "results/posthoc/scope_exceptions.json")["splits"]["test_v1"]
    f["scope.open"], f["scope.gold"] = f"{s['gold_flags_with_open_exception']:,}", f"{s['gold_flags']:,}"
    f["scope.said"] = f"{s['arms']['E5']['said_not_allowed']:,}"

    for name, z in ZIPS.items():
        t = max(i.date_time for i in zipfile.ZipFile(root / "results" / z).infolist())
        ist = datetime(*t, tzinfo=timezone.utc).astimezone(IST)
        f[f"when.{name}"] = f"{ist.day} {ist:%b %Y, %H.%M} IST"          # a dot, because Mermaid's timeline splits at ":"
    rule = re.search(r"\(written (\d+ \w+ \d{4}), (\d\d):(\d\d) IST, before they were run\)",
                     (root / "docs/LIMITATIONS.md").read_text(encoding="utf-8"))
    f["when.rule"], f["rule.time"] = f"{rule[1]}, {rule[2]}.{rule[3]} IST", f"{rule[2]}:{rule[3]} IST on {rule[1]}"

    ex = _json(root, "results/try_run/try_results.json")[0]
    if ex["fake"] is not False:
        raise ValueError("the example answer is fake")
    from pramaan.certify_text import certify_answer
    ex = certify_answer(ex["model_text"], ex["item"])                    # the groups, as in the example figure
    open_ = {x["inci"] for x in ex["needs_check"]}
    say = lambda c: f"{c[1]}, " + (f"`{c[2]}`" if c[2] else c[0])
    f["example.confirmed"] = "<br>".join(say(c) for c in ex["claims"] if c[3] is None)
    f["example.open"] = "<br>".join(say(c) for c in ex["claims"] if c[3] is not None and c[1] in open_)
    f["example.rejected"] = "<br>".join(say(c) for c in ex["claims"] if c[3] is not None and c[1] not in open_) or "none in this answer"
    return f
