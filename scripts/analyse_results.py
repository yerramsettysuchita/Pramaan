"""Re-score every arm from the Kaggle prediction files and write the analysis the release documents quote.

Usage:
  python scripts/analyse_results.py [--val OUT] [--val-multi OUT] [--test-a OUT --test-b OUT] [--out results]
                                     [--fp32-checks fp32_repeat_checks.json]
OUT is a Kaggle notebook output: the downloaded zip of /kaggle/working, or a folder holding it. From a zip only the
files the analysis needs are extracted (results_*.json, test_protocol_*.json, tokenizer_check.json and
predictions/<mode>/*), into <out>/kaggle_outputs/<val|val_multi|test_A|test_B>/; member names are checked (no
absolute paths, no "..") and nothing is executed.

For each mode given:
  1. results_<mode>.json is copied to <out>/ (the file scripts/fill_results.py reads). Test: the two parts are merged
     with scripts/merge_test_results.py into <out>/results_test.json (refused if the parts differ).
  2. The frozen item file (data/processed/<split>.jsonl) must match the results' items_sha256 and the frozen
     SHA-256; every predictions file must match its recorded SHA-256 and hold exactly the items' ids.
  3. <out>/analysis_<mode>.json and <out>/analysis_<mode>.md are written:
     - every arm re-scored (pramaan.eval_report.score_predictions): exact accuracy, flag F1, rule-ID consistency,
       hallucination rate, parse rate and the other summary metrics, with 95% bootstrap intervals; paired
       differences use the same resampled items for every arm (eval_report.bootstrap_indices, seed 2026);
     - groups per arm: by task, seen vs unseen rules (items with held-out rule ids are "unseen"; val_v1 has none),
       and for val_multi by language and by script group (en+fr vs hi+te);
     - "Certified Pramaan" rows E3_certified / E4_certified / E5_certified: the model's answer filtered by
       pramaan.verifier (verifier.certify for flags; label warnings and cannot-verify names kept only when
       verifier.analyse agrees). THE VERIFIER IS THE GOLD ENGINE: these rows show what verification-gated output
       keeps (precision is high by construction, recall is the model's), not independent accuracy;
     - val_multi: cross-lingual consistency per arm (eval_report.cross_lingual_consistency), hi / te reported in
       their own rows, with the per-arm count of texts on which the training tokenizer and vLLM's default text
       tokenization differ (from tokenizer_check; the runs encode with the training tokenizer, policy per-arm-v1).
     - SECONDARY metric cited_exact (not pre-declared; exact_accuracy stays primary): exact AND every predicted
       flag's rule_id is one of the item's gold-flag rule IDs (score.py matches flags on (inci, verdict) only), with
       bootstrap intervals and paired differences;
     - failed arms (results "failed_arms") whose float32 repetition check did not run (status check_failed /
       engine_failed, e.g. torchao 0.10 vs peft in the Kaggle image) are scored from their float16 predictions when
       the file matches the recorded SHA-256. They get status "fp32_check_not_run", a † on every row and pair, and
       their own section; any other failed arm is listed as not scored. Works for val, val_multi and the test parts.
--fp32-checks FILE: the float32 repetition checks that kaggle/notebooks/pramaan_gpu_checks.ipynb ran later for such arms.
  The gate rule of the evaluation (run_eval.gate_decision) is applied to them, per arm and only when every item the arm
  still waited for was checked against the same float16 predictions file (SHA-256):
     - every item repeats in float32 too: model behaviour. The arm is status "ok", without †, scored from the same
       float16 predictions (its repeating answers still count as wrong), with the check recorded under "fp32_check";
     - an item repeats in float16 only: the gate rejects the float16 answers, so the arm is listed as not scored;
     - the check did not run: nothing changes, the arm keeps its †.
  The analysis then differs from the one without the checks, so it needs its own --out (default results/fp32_checked);
  existing files are never overwritten. Fill from it with scripts/fill_results.py --results-dir.
A results file with a LOCAL_FP8-only key (pramaan.fill.local_only_keys) is refused before anything is copied.
A file that exists in <out> with different bytes is never overwritten (SystemExit). FAKE results are analysed (the
"fake" flag is carried through) so the pipeline can be tested; scripts/fill_results.py refuses them for writing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from pramaan import eval_infer as ei, eval_report as er, verifier as V  # noqa: E402
from pramaan.score import _as_list, _input_tokens, _resolve, parse_verdict  # noqa: E402
from pramaan.rules import normalize_name  # noqa: E402
from pramaan.fill import local_only_keys  # noqa: E402
from pramaan.run_eval import REPETITION_RULE, gate_decision  # noqa: E402

SPLITS = {"val": "val_v1", "val_multi": "val_multi_v1", "test": "test_v1"}
HEADLINE = ("exact_accuracy", "flag_f1", "rule_consistency", "hallucinated_rate", "parse_rate")
# SECONDARY, not pre-declared (added 17 Dec 2026 after the val run): exact_accuracy stays the primary metric.
# cited_exact = exact AND every predicted flag's rule_id is one of the rule IDs of the item's gold flags. score.py
# matches flags on (inci, verdict) only, so exact_accuracy accepts a right verdict with a wrong rule ID.
SECONDARY = ("cited_exact",)
METRICS = HEADLINE + ("flags_exact_accuracy", "label_warning_f1", "cannot_verify_recall", "explanation_pass_rate") \
    + SECONDARY
# failed_arms statuses meaning "the float32 repetition check did not run" (run_eval.worker): the float16 predictions
# are intact. gate_failed (float32 disagreed; the float16 file was moved to .fp16-rejected) is never scored from fp16.
UNCHECKED_STATUSES = ("check_failed", "engine_failed")
UNCHECKED_STATUS = "fp32_check_not_run"
MARK = "†"
CERTIFIED = ("E3", "E4", "E5")
PAIRS = (("E3", "E0"), ("E3", "E0-3shot"), ("E3", "E1"), ("E0-3shot", "E0"), ("E1", "E0"),
         ("E3", "S0"), ("E3", "E2"), ("E4", "E3"), ("E5", "E1"), ("E5", "E3"))
SCRIPT_GROUPS = {"en+fr": ("en", "fr"), "hi+te": ("hi", "te")}
KEEP = re.compile(r"^(results_[a-z_AB]+\.json|test_protocol_[AB]\.json|tokenizer_check\.json|predictions/[a-z_]+/[^/]+)$")
CERT_NOTE = ("model answer filtered by the verifier (pramaan.verifier); the verifier is the gold engine, so this row "
             "shows what verification-gated output keeps, not independent accuracy")


class AnalysisError(SystemExit):
    pass


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_once(path: Path, data: bytes) -> None:
    if path.exists():
        if path.read_bytes() != data:
            raise AnalysisError(f"{path} exists with different content; nothing was overwritten")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


# --------------------------------------------------------------------------- Kaggle outputs

def extract(src: Path, dest: Path) -> Path:
    """A Kaggle output zip -> dest (needed members only); a folder is used as it is. Returns the folder."""
    src = Path(src)
    if src.is_dir():
        return src
    with zipfile.ZipFile(src) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            name = info.filename.replace("\\", "/")
            parts = PurePosixPath(name).parts
            if name.startswith("/") or ".." in parts or ":" in name:
                raise AnalysisError(f"{src.name}: unsafe member name {info.filename!r}")
            # the output may sit under a top folder (e.g. kaggle/working/...): match on the tail
            tail = next((("/".join(parts[i:])) for i in range(len(parts)) if KEEP.match("/".join(parts[i:]))), None)
            if tail is None:
                continue
            write_once(dest / tail, zf.read(info))
    return dest


def find_one(folder: Path, name: str) -> Path:
    hits = sorted(Path(folder).rglob(name))
    if len(hits) != 1:
        raise AnalysisError(f"{folder}: expected exactly one {name}, found {len(hits)}")
    return hits[0]


def load_items(mode: str, items_sha: str) -> list[dict]:
    split = SPLITS[mode]
    path = ROOT / "data" / "processed" / f"{split}.jsonl"
    frozen = (ROOT / "data" / "processed" / f"{split}.sha256").read_text(encoding="utf-8").split()[0]
    if not (sha256_file(path) == frozen == items_sha):
        raise AnalysisError(f"{split}: the item file, its frozen SHA-256 and the results' items_sha256 differ")
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_records(pred_dir: Path, arm: str, want_sha: str, items: list[dict]) -> list[dict]:
    path = pred_dir / f"{arm}.jsonl"
    if not path.exists():
        raise AnalysisError(f"{path} is missing")
    if sha256_file(path) != want_sha:
        raise AnalysisError(f"{arm}: {path.name} does not match the results' predictions_sha256")
    recs = ei.read_predictions(path)
    if sorted(r["id"] for r in recs) != sorted(i["id"] for i in items):
        raise AnalysisError(f"{arm}: {path.name} does not hold exactly the {len(items):,} item ids")
    return recs


# --------------------------------------------------------------------------- metrics

def metric(rows: list[dict], m: str):
    if m == "rule_consistency":
        pf = sum(r["pred_flags"] for r in rows)
        return sum(r["consistent_flags"] for r in rows) / pf if pf else None
    if m == "hallucinated_rate":
        mentioned = sum(r["mentioned"] for r in rows)
        return (sum(r["hallucinated"] for r in rows) / mentioned) if mentioned else 0.0
    if m == "cited_exact":
        return sum(bool(r["cited_exact"]) for r in rows) / len(rows) if rows else None
    return er._metric_from_sums(rows, m)


def add_cited_exact(rows: list[dict], items: list[dict], records: list[dict]) -> list[dict]:
    """Adds row["cited_exact"]: exact, and every predicted flag cites a rule ID of the item's gold flags. The answer
    text is read exactly as eval_report.score_predictions reads it (degenerate repetition = no answer)."""
    by_item = {i["id"]: i for i in items}
    by_rec = {r["id"]: r for r in records}
    for row in rows:
        rec = by_rec[row["id"]]
        pred = parse_verdict("" if rec.get("degenerate_repetition") else ei.answer_text(rec)) or {}
        gold_rules = {f["rule_id"] for f in by_item[row["id"]]["gold"]["flags"]}
        flags = [f for f in _as_list(pred.get("flags")) if isinstance(f, dict)]
        row["cited_exact"] = bool(row["exact"]) and all(f.get("rule_id") in gold_rules for f in flags)
    return rows


def fp16_of_failed(entry: dict) -> tuple[str | None, str]:
    """(float16 predictions SHA-256, note) for a failed arm whose float32 check did not run; (None, why not) else."""
    status = entry.get("status")
    if status not in UNCHECKED_STATUSES:
        return None, f"status {status!r}: not a float32 check that failed to run; not scored"
    fp16 = [h for h in entry.get("history") or [] if h.get("status") == "pending_fp32_check" and h.get("predictions_sha256")]
    if not fp16:
        return None, f"status {status!r} but no float16 predictions recorded in its history; not scored"
    reason = entry.get("reason") or ""
    m = re.search(r"incompatible version of torchao\. Found version (\S+?),? but only versions above (\S+?) are", reason)
    why = (f"torchao {m.group(1)} vs peft >{m.group(2)} in Kaggle image" if m else reason or status)
    return fp16[-1]["predictions_sha256"], f"fp32 check not run ({why}); degenerate items scored as wrong"


def load_fp32_checks(path: Path) -> dict:
    """fp32_repeat_checks.json of the GPU check notebook, after checking it was made with this evaluation's rules."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    for key, want in (("repetition_rule", REPETITION_RULE), ("prompt_builder", ei.PROMPT_BUILDER_VERSION)):
        if data.get(key) != want:
            raise AnalysisError(f"{path}: {key} is {data.get(key)!r}, this evaluation used {want!r}")
    if not isinstance(data.get("checks"), list) or not isinstance(data.get("fake"), bool):
        raise AnalysisError(f"{path}: not a fp32_repeat_checks.json of the GPU check notebook")
    return {**data, "sha256": sha256_file(Path(path))}


def fp32_decision(mode: str, arm: str, entry: dict, fp16_sha: str, results: dict, checks: dict) -> dict | None:
    """run_eval.gate_decision for an arm that still waited for its float32 check, or None when that check did not run."""
    if checks["fake"] != bool(results.get("fake")):
        raise AnalysisError(f"the float32 checks are fake={checks['fake']} but results_{mode} is fake={results.get('fake')}")
    for k in ("base_model", "base_revision"):
        if checks.get(k) != results.get(k):
            raise AnalysisError(f"the float32 checks used {k} {checks.get(k)!r}, results_{mode} {results.get(k)!r}")
    waiting = [h for h in entry["history"] if h.get("status") == "pending_fp32_check"][-1]["pending_fp32_check"]
    rows = {c["id"]: c for c in checks["checks"] if (c["split"], c["arm"]) == (mode, arm)}
    wrong = [i for i, c in rows.items() if c["fp16_predictions_sha256"] != fp16_sha]
    if wrong:
        raise AnalysisError(f"{mode} {arm}: the float32 check of {', '.join(wrong)} belongs to another float16 predictions file")
    if any(i not in rows or not isinstance(rows[i].get("float32_repeats"), bool) for i in waiting):
        return None
    d = gate_decision("float16", [{"id": i, "kind": "repetition", "reason": f"{i}: degenerate repetition"} for i in waiting],
                      {i for i in waiting if rows[i]["float32_repeats"]})
    return {**d, "checked_ids": waiting, "checks_sha256": checks["sha256"],
            "reports_sha256": {i: rows[i].get("report_sha256") for i in waiting}}


def bootstrap(rows_by_arm: dict[str, list[dict]], pairs, n_boot: int) -> dict:
    arms = list(rows_by_arm)
    ids = [r["id"] for r in rows_by_arm[arms[0]]]
    for a in arms:
        assert [r["id"] for r in rows_by_arm[a]] == ids, f"{a}: rows are not in the same item order"
    idx = er.bootstrap_indices(len(ids), n_boot)
    out = {}
    for a in arms:
        rows = rows_by_arm[a]
        out[a] = {m: (metric(rows, m), *er._ci([metric([rows[i] for i in s], m) for s in idx])) for m in METRICS}
    for a, b in pairs:
        ra, rb = rows_by_arm[a], rows_by_arm[b]
        out[f"{a}-{b}"] = {}
        for m in METRICS:
            pa, pb = metric(ra, m), metric(rb, m)
            diffs = []
            for s in idx:
                va, vb = metric([ra[i] for i in s], m), metric([rb[i] for i in s], m)
                diffs.append(None if va is None or vb is None else va - vb)
            out[f"{a}-{b}"][m] = (None if pa is None or pb is None else pa - pb, *er._ci(diffs))
    return out


def summary(rows: list[dict]) -> dict:
    s = er.summarize(rows)
    return {**s, "rule_consistency": metric(rows, "rule_consistency"), "hallucinated_rate": metric(rows, "hallucinated_rate"),
            "cited_exact": metric(rows, "cited_exact")}


def groups(rows: list[dict], mode: str) -> dict:
    """{group: {value: summary}}: task, rules (seen / unseen), and for val_multi lang and script (en+fr / hi+te)."""
    def by(key):
        d: dict = {}
        for r in rows:
            d.setdefault(key(r), []).append(r)
        return {k: summary(v) for k, v in sorted(d.items())}
    g = {"task": by(lambda r: r["task"]), "rules": by(lambda r: "unseen" if r["heldout"] else "seen")}
    if mode == "val_multi":
        g["lang"] = by(lambda r: r["lang"])
        g["script"] = by(lambda r: next((n for n, ls in SCRIPT_GROUPS.items() if r["lang"] in ls), "other"))
    return g


# --------------------------------------------------------------------------- Certified Pramaan

def _annex(rule_id) -> str | None:
    m = re.match(r"^EU-([IVX]+)-", rule_id or "")
    return m.group(1) if m else None


def certify_record(rec: dict, item: dict) -> tuple[dict, dict]:
    """(a record whose text is the verifier-filtered answer, claim counts)."""
    text = "" if rec.get("degenerate_repetition") else ei.answer_text(rec)
    pred = parse_verdict(text)
    counts = {"parsed": int(pred is not None), "flag_claims": 0, "flag_rejected": 0, "label_warning_claims": 0,
              "label_warning_rejected": 0, "cannot_verify_claims": 0, "cannot_verify_rejected": 0,
              "hallucinated_ingredients": 0}
    if pred is None:
        return {**rec, "text": text}, counts
    flags = [f for f in _as_list(pred.get("flags")) if isinstance(f, dict)]
    claim = {"flags": [{**f, "annex": _annex(f.get("rule_id"))} for f in flags], "label_warnings": []}
    cert = V.certify(claim, item["inci_text"], item["product_type"], item.get("product_context"),
                     item.get("concentrations"))
    truth = V.analyse(item["inci_text"], item["product_type"], item.get("product_context"), item.get("concentrations"))
    to_token, _ = _input_tokens(item["inci_text"])

    def tok(n):
        return _resolve(n, to_token) or (normalize_name(n) if isinstance(n, str) else str(n))
    lw_truth = {t["inci"] for t in truth["label_warnings"]}
    cv_truth = {tok(n) for n in truth["cannot_verify"]}
    lws = [n for n in _as_list(pred.get("label_warnings")) if isinstance(n, str)]
    cvs = [n for n in _as_list(pred.get("cannot_verify")) if isinstance(n, str)]
    kept = {"flags": [{k: v for k, v in c["claim"].items() if k != "annex"}
                      for c in cert["certified_claims"] if c["type"] == "flag"],
            "label_warnings": [n for n in lws if tok(n) in lw_truth],
            "cannot_verify": [n for n in cvs if tok(n) in cv_truth]}
    counts.update(flag_claims=len(flags), flag_rejected=len(flags) - len(kept["flags"]),
                  label_warning_claims=len(lws), label_warning_rejected=len(lws) - len(kept["label_warnings"]),
                  cannot_verify_claims=len(cvs), cannot_verify_rejected=len(cvs) - len(kept["cannot_verify"]),
                  hallucinated_ingredients=len(cert["hallucinated_ingredients"]))
    return {**rec, "text": "<verdict>" + json.dumps(kept, ensure_ascii=False) + "</verdict>",
            "degenerate_repetition": False}, counts


def certified_records(records: list[dict], items: list[dict]) -> tuple[list[dict], dict]:
    by_id = {i["id"]: i for i in items}
    out, total = [], {}
    for r in records:
        rec, c = certify_record(r, by_id[r["id"]])
        out.append(rec)
        for k, v in c.items():
            total[k] = total.get(k, 0) + v
    return out, total


# --------------------------------------------------------------------------- one mode

def analyse_mode(mode: str, results: dict, pred_dirs: dict[str, Path], results_sha: str, fp32_checks: dict | None = None) -> dict:
    local = local_only_keys(results)
    if local:
        raise AnalysisError(f"results_{mode}: has LOCAL_FP8-only key(s) {', '.join(local)}; a local run is not a "
                            f"Kaggle result and is not analysed")
    items = load_items(mode, results["items_sha256"])
    ok_arms = list(results["arms"])
    records = {a: load_records(pred_dirs[a], a, results["arms"][a]["predictions_sha256"], items) for a in ok_arms}
    # failed arms whose float32 check did not run: scored from their float16 predictions (SHA-256 checked), marked
    unchecked, not_scored, checked, rejected = {}, {}, {}, {}
    for a, entry in (results.get("failed_arms") or {}).items():
        sha, note = fp16_of_failed(entry)
        path = pred_dirs[a] / f"{a}.jsonl" if a in pred_dirs else None
        if sha is None:
            not_scored[a] = {"status": entry.get("status"), "reason": note}
        elif path is None or not path.exists():
            not_scored[a] = {"status": entry.get("status"), "reason": f"float16 predictions {a}.jsonl not found; not scored"}
        elif sha256_file(path) != sha:
            not_scored[a] = {"status": entry.get("status"),
                             "reason": f"{a}.jsonl does not match the recorded float16 SHA-256 {sha}; not scored"}
        elif (d := fp32_decision(mode, a, entry, sha, results, fp32_checks) if fp32_checks else None) and d["verdict"] == "failed":
            not_scored[a] = {"status": "gate_failed", "reason": "float16 gate failed after the float32 check: " + "; ".join(d["reasons"])
                             + "; its float16 answers are not scored", "fp32_check": d}
            rejected[a] = load_records(pred_dirs[a], a, sha, items)
        elif d:
            records[a] = load_records(pred_dirs[a], a, sha, items)
            checked[a] = {**d, "predictions_sha256": sha}
        else:
            records[a] = load_records(pred_dirs[a], a, sha, items)
            unchecked[a] = {"status": UNCHECKED_STATUS, "note": note, "predictions_sha256": sha,
                            "failure": {k: entry.get(k) for k in ("status", "engine", "dtype", "reason", "error_file")}}
    arms = ok_arms + list(checked) + list(unchecked)
    rows = {a: add_cited_exact(er.score_predictions(items, records[a]), items, records[a]) for a in arms}
    output = {a: er.output_stats(records[a], ei.MAX_NEW_TOKENS) for a in arms}
    for a in CERTIFIED:
        if a in records:
            recs, counts = certified_records(records[a], items)
            crows = add_cited_exact(er.score_predictions(items, recs), items, recs)
            for r in crows:                 # the certified answer is the filtered verdict only: no explanation to check
                r["expl_checked"], r["expl_pass"], r["expl_fail_types"] = False, False, []
            rows[f"{a}_certified"] = crows
            output[f"{a}_certified"] = counts
    float16_only = {}                       # arms the float32 check rejected: kept apart from every result, and never in a pair
    for a, recs in rejected.items():
        sets = {a: recs, **({f"{a}_certified": certified_records(recs, items)[0]} if a in CERTIFIED else {})}
        rr = {k: add_cited_exact(er.score_predictions(items, v), items, v) for k, v in sets.items()}
        b = bootstrap(rr, [], results.get("n_boot", er.BOOTSTRAP_N))
        float16_only.update({k: {m: b[k][m] for m in HEADLINE} for k in sets})
    status = {a: (UNCHECKED_STATUS if a.replace("_certified", "") in unchecked else "ok") for a in rows}
    tc = results.get("tokenizer_check") or {}
    drift = {}
    if mode == "val_multi":
        diff = tc.get("training_tokenizer_vs_vllm_text_tokenization") or {}
        for a in arms:
            drift[a] = diff.get(f"val_multi_v1 · {a}")
            if drift[a] is not None:
                output[a]["tokenizer_drift_texts"] = drift[a]
    pairs = [(a, b) for a, b in PAIRS if a in rows and b in rows]
    pairs += [(f"{a}_certified", a) for a in CERTIFIED if f"{a}_certified" in rows]
    boot = bootstrap(rows, pairs, results.get("n_boot", er.BOOTSTRAP_N))
    out_arms = {}
    for a, r in rows.items():
        base = a.replace("_certified", "")
        gr = groups(r, mode)
        note = CERT_NOTE if a.endswith("_certified") else ei.ARMS[base]["note"]
        if status[a] != "ok":
            note = f"{MARK} {unchecked[base]['note']}; {note}"
        out_arms[a] = {"status": status[a], "summary": summary(r), "bootstrap": boot[a], "by_task": gr["task"],
                       "groups": gr, "output": output[a], "note": note}
        if base in checked:
            out_arms[a]["fp32_check"] = checked[base]
            out_arms[a].update({"predictions_sha256": checked[base]["predictions_sha256"]} if a == base else {})
    xling = {}
    if mode == "val_multi":
        for a in arms:
            x = er.cross_lingual_consistency(items, records[a])
            xling[a] = {"per_lang": x["per_lang"], "all_langs": x["all_langs"]}
    return {"mode": mode, "fake": results.get("fake"), "items": results["items"], "items_sha256": results["items_sha256"],
            "source_results_sha256": results_sha, "n_boot": results.get("n_boot"), "base_model": results.get("base_model"),
            "base_revision": results.get("base_revision"), "engine": results.get("engine"),
            "max_new_tokens": results.get("max_new_tokens"), "tokenizer_policy": (tc.get("policy") if tc else None),
            "headline_metrics": list(HEADLINE),
            "secondary_metrics": list(SECONDARY), "arms": out_arms,
            "paired": {f"{a}-{b}": boot[f"{a}-{b}"] for a, b in pairs},
            "paired_status": {f"{a}-{b}": ("ok" if status[a] == status[b] == "ok" else UNCHECKED_STATUS) for a, b in pairs},
            "unchecked_arms": unchecked, "not_scored_arms": not_scored, "cross_lingual": xling,
            "tokenizer_drift": drift, "certified_note": CERT_NOTE, **({"fp32_checks_sha256": fp32_checks["sha256"]} if fp32_checks else {}),
            **({"not_scored_float16": float16_only} if float16_only else {})}


# --------------------------------------------------------------------------- report

def _pct(v):
    return "–" if v is None else f"{100 * v:.1f}%"


def _ci(t):
    return "–" if t[0] is None else f"{100 * t[0]:.1f}% [{_pct(t[1])}, {_pct(t[2])}]"


def _dci(t):
    return "–" if t[0] is None else f"{100 * t[0]:+.1f} pp [{100 * t[1]:+.1f}, {100 * t[2]:+.1f}]"


def markdown(an: dict) -> str:
    n = next(iter(an["arms"].values()))["summary"]["n"]
    L = [f"# Analysis: {an['mode']} ({an['items']}, {n:,} items, SHA-256 {an['items_sha256'][:16]}…)", ""]
    if an["fake"]:
        L += ["**FAKE predictions: these are not results.**", ""]
    arms = list(an["arms"])
    unchecked = an.get("unchecked_arms") or {}

    def lab(a):                                   # arm label; † = float32 check not run (see the section below)
        return f"{a} {MARK}" if an["arms"][a].get("status", "ok") != "ok" else a

    def plab(p):
        return f"{p} {MARK}" if (an.get("paired_status") or {}).get(p, "ok") != "ok" else p

    head = an["headline_metrics"]
    L += ["## Headline (95% bootstrap interval)", "", "| Arm | " + " | ".join(head) + " |", "|---|" + "---|" * len(head)]
    L += [f"| {lab(a)} | " + " | ".join(_ci(an["arms"][a]["bootstrap"][m]) for m in head) + " |" for a in arms]
    L += ["", f"Certified rows: {an['certified_note']}."]
    if unchecked or an.get("not_scored_arms"):
        L += ["", f"{MARK} Not comparable with the ok arms as they stand: see \"Arms scored without the float32 check\"."]
    L += ["", "## Paired differences", "", "| Pair | " + " | ".join(head) + " |", "|---|" + "---|" * len(head)]
    L += [f"| {plab(p)} | " + " | ".join(_dci(v[m]) for m in head) + " |" for p, v in an["paired"].items()]
    more = [m for m in METRICS if m not in head and m not in (an.get("secondary_metrics") or [])]
    L += ["", "## Other pre-declared metrics (95% bootstrap interval)", "",
          "flags_exact_accuracy: the flags match gold on (inci, verdict); label warnings and cannot_verify are ignored.",
          "", "| Arm | " + " | ".join(more) + " |", "|---|" + "---|" * len(more)]
    L += [f"| {lab(a)} | " + " | ".join(_ci(an["arms"][a]["bootstrap"][m]) for m in more) + " |" for a in arms]
    sec = an.get("secondary_metrics") or []
    if sec:
        L += ["", "## Secondary metric (not pre-declared; exact_accuracy stays primary)", "",
              "cited_exact = exact AND every predicted flag's rule_id is one of the rule IDs of the item's gold flags "
              "(exact_accuracy matches flags on (inci, verdict) only).", "",
              "| Arm | exact_accuracy | " + " | ".join(sec) + " |", "|---|---|" + "---|" * len(sec)]
        L += [f"| {lab(a)} | {_ci(an['arms'][a]['bootstrap']['exact_accuracy'])} | "
              + " | ".join(_ci(an["arms"][a]["bootstrap"][m]) for m in sec) + " |" for a in arms]
        L += ["", "| Pair | " + " | ".join(sec) + " |", "|---|" + "---|" * len(sec)]
        L += [f"| {plab(p)} | " + " | ".join(_dci(v[m]) for m in sec) + " |" for p, v in an["paired"].items()]
    for g in ("task", "rules", "script", "lang"):
        vals = sorted({v for a in arms for v in an["arms"][a]["groups"].get(g, {})})
        if not vals:
            continue
        L += ["", f"## By {g} (exact accuracy / flag F1, n)", "", "| Arm | " + " | ".join(vals) + " |", "|---|" + "---|" * len(vals)]
        for a in arms:
            gg = an["arms"][a]["groups"].get(g, {})
            L.append(f"| {lab(a)} | " + " | ".join(
                f"{_pct(gg[v]['exact_accuracy'])} / {_pct(gg[v]['flag_f1'])} (n={gg[v]['n']})" if v in gg else "–"
                for v in vals) + " |")
    if an["cross_lingual"]:
        L += ["", "## Cross-lingual consistency (same verdict as English / matches gold)", ""]
        for label, langs in (("en, fr", ("en", "fr")), ("hi, te (scripts with combining marks; tokenizer drift "
                                                          "counted separately)", ("hi", "te"))):
            L += [f"### {label}", "", "| Arm | " + " | ".join(f"{l} agree / gold" for l in langs) + " | tokenizer drift texts |",
                  "|---|" + "---|" * (len(langs) + 1)]
            for a, x in an["cross_lingual"].items():
                cells = []
                for l in langs:
                    d = x["per_lang"].get(l)
                    cells.append("–" if not d else f"{_pct(d.get('agree_rate'))} / {_pct(d.get('gold_rate'))}")
                L.append(f"| {lab(a)} | " + " | ".join(cells)
                         + f" | {'–' if an['tokenizer_drift'].get(a) is None else an['tokenizer_drift'][a]} |")
            L.append("")
        L.append(f"Tokenizer policy of the run: {an['tokenizer_policy']} (drift texts: the training tokenizer and vLLM's "
                 "default text tokenization differ; the run encoded with the training tokenizer).")
    if unchecked or an.get("not_scored_arms"):
        L += ["", "## Arms scored without the float32 check", ""]
        for a, u in unchecked.items():
            deg = an["arms"][a]["output"].get("degenerate_repetition")
            L.append(f"- {MARK} **{a}**: {u['note']}. Scored from its float16 predictions (SHA-256 "
                     f"{u['predictions_sha256'][:16]}…, checked); {deg} items with degenerate repetition. Run status: "
                     f"{u['failure'].get('status')} ({u['failure'].get('engine')} {u['failure'].get('dtype')}).")
        for a, u in (an.get("not_scored_arms") or {}).items():
            L.append(f"- **{a}**: {u['reason']} (run status {u['status']}).")
    if an.get("not_scored_float16"):
        L += ["", "## Not scored: float16 numbers of arms that failed the float32 check", "",
              "These are not results. The float32 check rejected these float16 answers, so the arms are in no other table and no comparison.",
              "", "| Arm (not scored) | " + " | ".join(head) + " |", "|---|" + "---|" * len(head)]
        L += [f"| {a} | " + " | ".join(_ci(v[m]) for m in head) + " |" for a, v in an["not_scored_float16"].items()]
    done = {a: v["fp32_check"] for a, v in an["arms"].items() if "fp32_check" in v and not a.endswith("_certified")}
    if done:
        L += ["", "## Arms whose float32 check ran later", ""]
        L += [f"- **{a}**: {'; '.join(d['reasons'])}. Scored from its float16 predictions (SHA-256 {d['predictions_sha256'][:16]}…, checked)."
              for a, d in done.items()]
    return "\n".join(L) + "\n"


# --------------------------------------------------------------------------- main

def run(args) -> dict:
    checks = load_fp32_checks(args.fp32_checks) if args.fp32_checks else None
    where = Path(args.out or ("results/fp32_checked" if checks else "results"))
    out = where if where.is_absolute() else ROOT / where
    work = out / "kaggle_outputs"
    done = {}
    for mode, src in (("val", args.val), ("val_multi", args.val_multi)):
        if not src:
            continue
        d = extract(Path(src), work / mode)
        rp = find_one(d, f"results_{mode}.json")
        data = rp.read_bytes()
        res = json.loads(data)
        if res.get("mode") != mode:
            raise AnalysisError(f"{rp}: mode is {res.get('mode')!r}")
        if local_only_keys(res):
            raise AnalysisError(f"{rp}: has LOCAL_FP8-only key(s) {', '.join(local_only_keys(res))}; a local run is "
                                f"not a Kaggle result and is not analysed")
        write_once(out / rp.name, data)
        pdir = rp.parent / "predictions" / mode
        done[mode] = analyse_mode(mode, res, {a: pdir for a in [*res["arms"], *(res.get("failed_arms") or {})]},
                                  hashlib.sha256(data).hexdigest(), checks)
    if args.test_a or args.test_b:
        if not (args.test_a and args.test_b):
            raise AnalysisError("--test-a and --test-b go together")
        import merge_test_results as mtr
        da, db = extract(Path(args.test_a), work / "test_A"), extract(Path(args.test_b), work / "test_B")
        merged = mtr.merge(da, db)
        data = json.dumps(merged, indent=2, default=str).encode("utf-8")
        write_once(out / "results_test.json", data)
        pdirs = {}
        for d, part in ((da, "A"), (db, "B")):
            rp = find_one(d, f"results_test_{part}.json")
            pdir = rp.parent / "predictions" / "test"
            for a, v in merged["arms"].items():
                if v["test_part"] == part:
                    pdirs[a] = pdir
            for a in json.loads(rp.read_bytes()).get("failed_arms") or {}:   # merge() does not record their part
                pdirs[a] = pdir
        done["test"] = analyse_mode("test", json.loads(data), pdirs, hashlib.sha256(data).hexdigest(), checks)
    if not done:
        raise AnalysisError("nothing to analyse: give --val, --val-multi and/or --test-a with --test-b")
    for mode, an in done.items():
        write_once(out / f"analysis_{mode}.json", (json.dumps(an, indent=2, default=str) + "\n").encode("utf-8"))
        write_once(out / f"analysis_{mode}.md", markdown(an).encode("utf-8"))
        print(f"{mode}: {len(an['arms'])} rows ({', '.join(an['arms'])}); fake={an['fake']}; wrote "
              f"analysis_{mode}.json (sha256 {sha256_file(out / f'analysis_{mode}.json')[:16]}…) and analysis_{mode}.md")
    return done


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--val")
    ap.add_argument("--val-multi")
    ap.add_argument("--test-a")
    ap.add_argument("--test-b")
    ap.add_argument("--out", help="default results, or results/fp32_checked with --fp32-checks")
    ap.add_argument("--fp32-checks", metavar="FILE", help="fp32_repeat_checks.json of the GPU check notebook")
    run(ap.parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
