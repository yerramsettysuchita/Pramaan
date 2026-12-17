"""Merge the two frozen test parts into results_test.json (local; no model, no inference).

Usage: python scripts/merge_test_results.py PART_A_DIR PART_B_DIR [--out results/results_test.json]
PART_A_DIR / PART_B_DIR: the downloaded /kaggle/working output of pramaan_eval_testA.ipynb / _testB.ipynb. Each holds
results_test_<part>.json, test_protocol_<part>.json and predictions/test/<arm>.jsonl (+ .meta.json); the files may
sit one or more folders deeper (Kaggle output downloads), they are found by name.

Refuses (SystemExit, nothing written) when:
  - a part's results / protocol is missing, names the other part, or its results do not embed its own protocol;
  - the two protocols' frozen settings differ (arms, the test-part split, prompt builder, tokenizer policy, sampling,
    max_model_len, base model and revision, N_BOOT, max_new_tokens, every dataset's built_utc and MANIFEST.json
    SHA-256, i.e. the code) or the results' run settings differ (base model, revision, engine, n_boot, fake);
  - either part's items SHA-256 differs from the frozen test_v1 SHA-256 or from the local data/processed/test_v1.jsonl;
  - a part ran an arm outside its TEST_PARTS entry, or the parts overlap;
  - a predictions file does not match its meta / its part's recorded SHA-256, was made from other items, or does not
    hold exactly the 2,000 test_v1 ids.
Every metric is recomputed from the prediction files over the same 2,000 items in test_v1 order; the bootstrap is the
notebook's (eval_report.bootstrap, same seed and N_BOOT), so the paired differences use the same resampled items for
arms from both parts. The output has the notebook's 16 top-level keys; test_protocol holds both parts' protocols.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pramaan import eval_infer as ei, eval_report as er  # noqa: E402

TEST_V1 = ROOT / "data" / "processed" / "test_v1.jsonl"
TEST_V1_SHA256 = (ROOT / "data" / "processed" / "test_v1.sha256").read_text(encoding="utf-8").split()[0]
# the notebook's section 08 pairs (tests/test_merge_test_results.py checks they equal the notebook's PAIRS)
PAIRS = (("E3", "E0"), ("E3", "E0-3shot"), ("E3", "E1"), ("E0-3shot", "E0"), ("E1", "E0"),
         ("E3", "S0"), ("E3", "E2"), ("E4", "E3"), ("E5", "E1"), ("E5", "E3"))
RUN_KEYS = ("base_model", "base_revision", "engine", "n_boot", "fake", "max_new_tokens", "items", "mode")


class MergeError(SystemExit):
    pass


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def find_one(folder: Path, name: str) -> Path:
    hits = sorted(Path(folder).rglob(name))
    if len(hits) != 1:
        raise MergeError(f"{folder}: expected exactly one {name}, found {len(hits)}")
    return hits[0]


def load_part(folder: Path, part: str) -> dict:
    res_path = find_one(folder, f"results_test_{part}.json")
    work = res_path.parent
    proto_path = work / f"test_protocol_{part}.json"
    if not proto_path.exists():
        raise MergeError(f"{work}: test_protocol_{part}.json is missing")
    res = json.loads(res_path.read_text(encoding="utf-8"))
    proto = json.loads(proto_path.read_text(encoding="utf-8"))
    if proto.get("part") != part or res.get("test_protocol") != proto:
        raise MergeError(f"part {part}: the protocol is not part {part}'s, or the results do not embed it")
    if res.get("mode") != "test":
        raise MergeError(f"part {part}: results mode is {res.get('mode')!r}, not 'test'")
    return {"part": part, "work": work, "results": res, "protocol": proto, "pred_dir": work / "predictions" / "test"}


def check_parts(a: dict, b: dict, items_sha: str) -> list[str]:
    fa, fb = a["protocol"]["frozen_before_run"], b["protocol"]["frozen_before_run"]
    if fa != fb:
        diff = sorted(k for k in set(fa) | set(fb) if fa.get(k) != fb.get(k))
        raise MergeError(f"the two parts' frozen settings differ: {diff}")
    for k in RUN_KEYS:
        if a["results"].get(k) != b["results"].get(k):
            raise MergeError(f"the two parts' run setting {k!r} differs: {a['results'].get(k)!r} vs {b['results'].get(k)!r}")
    for p in (a, b):
        if not (p["results"]["items_sha256"] == fa["test_v1_sha256"] == TEST_V1_SHA256 == items_sha):
            raise MergeError(f"part {p['part']}: items SHA-256 is not the frozen test_v1 SHA-256")
    plan, parts = fa["arms"], fa["test_parts"]
    split = [x for groups in parts.values() for g in groups for x in g]
    if sorted(split) != sorted(plan) or len(set(split)) != len(split) or sorted(parts) != ["A", "B"]:
        raise MergeError(f"the frozen test_parts {parts} do not split the frozen arms {plan}")
    for p in (a, b):
        allowed = {x for g in parts[p["part"]] for x in g}
        ran = set(p["results"]["arms"]) | set(p["results"].get("failed_arms") or {})
        if not ran <= allowed:
            raise MergeError(f"part {p['part']} ran arms outside its frozen part: {sorted(ran - allowed)}")
    if set(a["results"]["arms"]) & set(b["results"]["arms"]):
        raise MergeError("the two parts share an arm")
    return plan


def merge(dir_a: Path, dir_b: Path) -> dict:
    items = [json.loads(l) for l in TEST_V1.read_text(encoding="utf-8").splitlines() if l.strip()]
    items_sha = sha256_file(TEST_V1)
    a, b = load_part(dir_a, "A"), load_part(dir_b, "B")
    plan = check_parts(a, b, items_sha)
    ids = [i["id"] for i in items]
    records, meta, pred_sha, owner = {}, {}, {}, {}
    for p in (a, b):
        for arm, ar in p["results"]["arms"].items():
            path = p["pred_dir"] / f"{arm}.jsonl"
            if not path.exists():
                raise MergeError(f"part {p['part']}: {path} is missing")
            m = json.loads(path.with_suffix(".meta.json").read_text(encoding="utf-8"))
            sha = sha256_file(path)
            if not (sha == m["predictions_sha256"] == ar["predictions_sha256"]):
                raise MergeError(f"part {p['part']}: {arm}.jsonl does not match its recorded SHA-256")
            if m.get("dataset_sha256") != items_sha:
                raise MergeError(f"part {p['part']}: {arm}.jsonl was made from other items")
            recs = ei.read_predictions(path)
            if sorted(r["id"] for r in recs) != sorted(ids):
                raise MergeError(f"part {p['part']}: {arm}.jsonl does not hold exactly the {len(ids):,} test_v1 ids")
            records[arm], meta[arm], pred_sha[arm], owner[arm] = recs, m, sha, p
    arms = [x for x in plan if x in records]                      # the frozen order
    rows = {x: er.score_predictions(items, records[x]) for x in arms}
    n_boot = a["results"]["n_boot"]
    pairs = [(x, y) for x, y in PAIRS if x in rows and y in rows]
    boot = er.bootstrap(rows, n_boot=n_boot, pairs=pairs)
    res_a = a["results"]
    out = {"mode": "test", "items": res_a["items"], "items_sha256": items_sha, "base_model": res_a["base_model"],
           "base_revision": res_a["base_revision"], "engine": res_a["engine"], "fake": res_a["fake"], "n_boot": n_boot,
           "arms": {x: {"predictions_sha256": pred_sha[x], "summary": er.summarize(rows[x]),
                        "by_task": er.by_group(rows[x], "task"),
                        "output": er.output_stats(records[x], ei.MAX_NEW_TOKENS), "bootstrap": boot[x],
                        "engine": meta[x]["engine"], "dtype": meta[x]["dtype"], "gate": meta[x].get("gate"),
                        "test_part": owner[x]["part"]} for x in arms},
           "failed_arms": {**(a["results"].get("failed_arms") or {}), **(b["results"].get("failed_arms") or {})},
           "max_new_tokens": res_a["max_new_tokens"],
           "tokenizer_check": {"A": a["results"].get("tokenizer_check"), "B": b["results"].get("tokenizer_check")},
           "paired": {f"{x}-{y}": boot[f"{x}-{y}"] for x, y in pairs},
           "skipped_arms": {**(a["results"].get("skipped_arms") or {}), **(b["results"].get("skipped_arms") or {})},
           "test_protocol": {"statement": a["protocol"]["statement"], "merged_from": ["A", "B"],
                             "frozen_before_run": a["protocol"]["frozen_before_run"],
                             "parts": {"A": a["protocol"], "B": b["protocol"]},
                             "missing_arms": [x for x in plan if x not in records]},
           "cross_lingual": {}}
    return out


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("part_a")
    ap.add_argument("part_b")
    ap.add_argument("--out", default=str(ROOT / "results" / "results_test.json"))
    args = ap.parse_args(argv)
    out_path = Path(args.out)
    if out_path.exists():
        raise MergeError(f"{out_path} already exists; nothing was overwritten")
    res = merge(Path(args.part_a), Path(args.part_b))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    print(f"wrote {out_path} (sha256 {sha256_file(out_path)}); arms {', '.join(res['arms'])}; fake={res['fake']}"
          + (f"; missing {res['test_protocol']['missing_arms']}" if res["test_protocol"]["missing_arms"] else ""))
    for x, v in res["arms"].items():
        print(f"  {x:9s} part {v['test_part']}  exact {v['summary']['exact_accuracy']:.3f}  "
              f"[{v['bootstrap']['exact_accuracy'][1]:.3f}, {v['bootstrap']['exact_accuracy'][2]:.3f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
