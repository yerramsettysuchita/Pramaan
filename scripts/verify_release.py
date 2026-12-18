"""Check our numbers yourself: recompute the headline test table from the public files and compare it with ours.

Usage: python scripts/verify_release.py          (CPU, no GPU, no account; needs pandas and pyarrow)

Post-hoc, added in v1.2 (18 Dec 2026). It runs no model and changes no result. It reads
  - the eight files of model answers, test_v1.jsonl and the rule table from our public Hugging Face dataset, at a fixed
    commit. Files that are already here with the right SHA-256 are not downloaded again;
  - the numbers we published: results/fp32_checked/analysis_test.json, and results/posthoc/paired_extra.json for the two
    E4 pairs, which are not in the analysis file;
then it scores every answer with the released scorer (pramaan.score), repeats the 1,000 bootstrap resamples with the same
seed, and prints PASS or FAIL for every number. The tolerance is 0: a difference in the last digit is a FAIL.

Exit code 0 = every number matches, 1 = a number or a file differs, 2 = the check could not run (for example no internet).

The gold answers come from our own rule engine. A PASS means that our numbers follow from our files. It does not mean that
the gold answers are right. The Results notebook on Kaggle runs this same file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = "yerramsettysuchita/pramaan-certified-inci"
REVISION = "87159cab73e7fde6e01cc031ebcbd2349ff9158f"          # the public commit that holds all the files below
PREDICTIONS = {"E0": "test_A", "E0-3shot": "test_A", "E1": "test_A", "E3": "test_A",
               "E2": "test_B", "E4": "test_B", "E5": "test_B", "S0": "test_B"}
ORDER = ("E0", "E0-3shot", "E1", "S0", "E2", "E3", "E4", "E5")
METRICS = (("exact_accuracy", "exact answers"), ("flag_f1", "flag F1"), ("hallucinated_rate", "hallucinated names"))
PAIRS = (("E5", "E1"), ("E4", "E0-3shot"), ("E4", "S0"))
PAIR_METRICS = METRICS[:2]
TEST, RULES = "data/processed/test_v1.jsonl", "data/interim/rules_eu_v1.parquet"
TEST_SHA256 = "ae339e52032f6725becc7cac1a928dcda56d01d62f5a3951d989e122d45811d6"


class CannotRun(Exception):
    pass


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def first(folders: list[Path], *names: str) -> Path:
    for f in folders:
        for n in names:
            if (f / n).is_file():
                return f / n
    raise CannotRun(f"{names[0]} was not found in {', '.join(map(str, folders))}")


def get(rel: str, want: str, look_in: list[Path], cache: Path, offline: bool) -> tuple[Path, str]:
    """(path, where it came from). A local copy counts only when its SHA-256 is the recorded one."""
    for f in [cache, *look_in]:
        for p in (f / rel, f / rel.replace("results/", "results/fp32_checked/", 1)):
            if p.is_file() and sha256(p) == want:
                return p, "here"
    if offline:
        raise CannotRun(f"{rel} is not here, and --offline forbids the download")
    url, dest = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{rel}", cache / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for attempt in (1, 2, 3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "pramaan-verify"}), timeout=60) as r:
                part.write_bytes(r.read())
            break
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if attempt == 3:
                raise CannotRun(f"could not download {url}: {e}") from e
            time.sleep(2 * attempt)
    if sha256(part) != want:
        raise ValueError(f"{rel}: the downloaded file does not have the SHA-256 we recorded")
    os.replace(part, dest)
    return dest, "downloaded"


def score_arm(path: Path, items: list[dict]) -> list[dict]:
    """One row of counts per item, from the released scorer. An answer that repeats itself counts as no answer."""
    from pramaan.eval_infer import answer_text, read_predictions
    from pramaan.score import score_item
    recs = {r["id"]: r for r in read_predictions(path)}
    if set(recs) != {i["id"] for i in items}:
        raise ValueError(f"{path.name} does not hold exactly the test items")
    rows = []
    for it in items:
        r = recs[it["id"]]
        s = score_item("" if r.get("degenerate_repetition") else answer_text(r), it)
        s["exact"] = s["parsed"] and not any(s[k] for k in ("flag_fp", "flag_fn", "lw_fp", "lw_fn", "cv_fp", "cv_fn"))
        rows.append(s)
    return rows


def metric(rows: list[dict], name: str) -> float:
    if name == "exact_accuracy":
        return sum(r["exact"] for r in rows) / len(rows)
    if name == "flag_f1":
        tp, fp, fn = (sum(r[k] for r in rows) for k in ("flag_tp", "flag_fp", "flag_fn"))
        return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0
    said = sum(r["mentioned"] for r in rows)
    return sum(r["hallucinated"] for r in rows) / said if said else 0.0


def recompute(rows: dict[str, list[dict]]) -> tuple[dict, dict]:
    from pramaan.eval_report import _ci, bootstrap_indices
    n = len(next(iter(rows.values())))
    point, boot = {}, {(a, m): [] for a in rows for m, _ in METRICS}
    for a, r in rows.items():
        point.update({(a, m): metric(r, m) for m, _ in METRICS})
    for s in bootstrap_indices(n):                                          # the same resampled items for every arm
        for a, r in rows.items():
            pick = [r[i] for i in s]
            for m, _ in METRICS:
                boot[a, m].append(metric(pick, m))
    arms = {a: {m: [point[a, m], *_ci(boot[a, m])] for m, _ in METRICS} for a in rows}
    pairs = {f"{a}-{b}": {m: [point[a, m] - point[b, m], *_ci([x - y for x, y in zip(boot[a, m], boot[b, m])])] for m, _ in PAIR_METRICS}
             for a, b in PAIRS}
    return arms, pairs


def published(look_in: list[Path]) -> tuple[dict, dict, dict]:
    """(arms, pairs, SHA-256 of the answers per arm) as we published them."""
    read = lambda *n: json.loads(first(look_in, *n).read_text(encoding="utf-8"))
    an = read("results/fp32_checked/analysis_test.json", "results/analysis_test.json")
    extra = read("results/posthoc/paired_extra.json")["splits"]["test"]["pairs"]
    res = read("results/fp32_checked/results_test.json", "results/results_test.json")
    if an["items_sha256"] != TEST_SHA256 or res["items_sha256"] != TEST_SHA256:
        raise ValueError("the published results belong to another test set")
    arms = {a: {m: an["arms"][a]["bootstrap"][m] for m, _ in METRICS} for a in ORDER}
    pairs = {}
    for a, b in PAIRS:
        k = f"{a}-{b}"
        src = an["paired"].get(k) or extra[k]["metrics"]
        pairs[k] = {m: src[m] for m, _ in PAIR_METRICS}
    shas = {}
    for a in ORDER:
        shas[a] = an["arms"][a].get("predictions_sha256") or res["arms"][a]["predictions_sha256"]
    return arms, pairs, shas


def show(title: str, names: tuple, got: dict, want: dict, metrics: tuple, pct=lambda v: f"{100 * v:.1f}%") -> int:
    """Print one table and return how many numbers differ."""
    bad = 0
    print(f"\n{title}\n" + " " * 14 + "".join(f"{label:<34}" for _, label in metrics))
    for n in names:
        cells = []
        for m, _ in metrics:
            same = list(got[n][m]) == list(want[n][m])
            bad += sum(x != y for x, y in zip(got[n][m], want[n][m]))
            p, lo, hi = map(pct, got[n][m])
            cells.append(f"{p} [{lo}, {hi}]".ljust(27) + ("PASS" if same else "FAIL").ljust(7))
            if not same:
                cells.append(f"<- we published {want[n][m]}, recomputed {got[n][m]} ")
        print(f"{n:<14}" + "".join(cells))
    return bad


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]) if "__file__" in globals() else ".",
                    help="the folder that holds src/ and data/interim/ (default: this repository)")
    ap.add_argument("--look-in", action="append", default=[], help="another folder that may hold results/ and data/ (repeatable)")
    ap.add_argument("--cache", default=str(Path(tempfile.gettempdir()) / "pramaan_verify"), help="where downloads are kept")
    ap.add_argument("--offline", action="store_true", help="never download; stop when a file is missing")
    ap.add_argument("--download-all", action="store_true", help="ignore local copies and download every public file")
    a = ap.parse_args(argv)
    t0, root, cache = time.time(), Path(a.root).resolve(), Path(a.cache)
    sys.path.insert(0, str(root / "src"))
    here = [Path(x) for x in a.look_in] + [root]
    local = [] if a.download_all else here
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        want_arms, want_pairs, shas = published(here)
        files = {}
        rules_sha = sha256(root / RULES)                # the copy the scorer reads; the public file must be the same bytes
        for key, rel, want in (("test", TEST, TEST_SHA256), ("rules", RULES, rules_sha),
                               *((arm, f"results/kaggle_outputs/{part}/predictions/test/{arm}.jsonl", shas[arm]) for arm, part in PREDICTIONS.items())):
            files[key], how = get(rel, want, local, cache, a.offline)
            print(f"{how:<11}{rel}  sha256 {want[:16]} matches")
        items = [json.loads(line) for line in files["test"].read_text(encoding="utf-8").splitlines() if line.strip()]
        rows = {arm: score_arm(files[arm], items) for arm in ORDER}
        arms, pairs = recompute(rows)
    except (CannotRun, ImportError) as e:
        print(f"\nCOULD NOT RUN. {e}")
        return 2
    except ValueError as e:
        print(f"\nFAIL. {e}")
        return 1
    bad = show(f"Test set, {len(items):,} items, recomputed value [95% interval]", ORDER, arms, want_arms, METRICS)
    bad += show("Paired differences in points", tuple(pairs), pairs, want_pairs, PAIR_METRICS, lambda v: f"{100 * v:+.1f}")
    n = 3 * (len(ORDER) * len(METRICS) + len(PAIRS) * len(PAIR_METRICS))
    print(f"\n{'PASS' if not bad else 'FAIL'}. {n - bad} of {n} numbers are identical to the published ones (tolerance 0), in {time.time() - t0:.0f} seconds.")
    return int(bool(bad))


if __name__ == "__main__":
    raise SystemExit(main())
