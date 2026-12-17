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
