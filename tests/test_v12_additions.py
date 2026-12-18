"""The additions of v1.2 (18 Dec 2026): the one-command check, the synonym list of public retrieval, the expert label sheet
and the changelogs. No network, no model, nothing is written into the project."""
import csv
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import build_results_notebook as N  # noqa: E402
import build_spot_check_sheet as B  # noqa: E402
import coverage_hard_labels as C  # noqa: E402
import score_spot_check as Q  # noqa: E402
import verify_release as V  # noqa: E402
from pramaan import release as R, retrieve_public as P, verifier  # noqa: E402
from pramaan.readme_facts import facts, retrieval_wording  # noqa: E402

ANSWERS = [ROOT / f"results/kaggle_outputs/{p}/predictions/test/{a}.jsonl" for a, p in V.PREDICTIONS.items()]
needs_answers = pytest.mark.skipif(not all(p.exists() for p in ANSWERS), reason="the model answers are not in this copy")


# ---- verify_release.py

@needs_answers
def test_every_published_number_is_recomputed(capsys, tmp_path):
    assert V.main(["--offline", "--cache", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "PASS. 90 of 90 numbers are identical" in out and "FAIL" not in out
    assert all(re.search(rf"^{re.escape(a)} .*PASS", out, re.M) for a in (*V.ORDER, "E5-E1", "E4-E0-3shot", "E4-S0"))


def _results(tmp_path) -> Path:
    for rel in ("results/fp32_checked/analysis_test.json", "results/fp32_checked/results_test.json", "results/posthoc/paired_extra.json"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, tmp_path / rel)
    return tmp_path


@needs_answers
def test_one_changed_digit_fails(capsys, tmp_path):
    p = _results(tmp_path) / "results/fp32_checked/analysis_test.json"
    a = json.loads(p.read_text(encoding="utf-8"))
    a["arms"]["E5"]["bootstrap"]["exact_accuracy"][0] += 1e-15
    p.write_text(json.dumps(a), encoding="utf-8")
    assert V.main(["--offline", "--cache", str(tmp_path / "c"), "--look-in", str(tmp_path)]) == 1
    assert "FAIL. 89 of 90" in capsys.readouterr().out


def test_missing_answers_without_internet_say_so(capsys, tmp_path, monkeypatch):
    monkeypatch.setattr(V, "PREDICTIONS", {"E0": "test_X"})            # a folder that is nowhere
    assert V.main(["--offline", "--cache", str(tmp_path)]) == 2
    assert "COULD NOT RUN" in capsys.readouterr().out


def test_a_download_with_another_hash_is_refused(tmp_path, monkeypatch):
    import io
    monkeypatch.setattr(V.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"other"))
    with pytest.raises(ValueError, match="SHA-256"):
        V.get("x/y.jsonl", "0" * 64, [], tmp_path, False)
    good = hashlib.sha256(b"other").hexdigest()
    assert V.get("x/y.jsonl", good, [], tmp_path, False)[1] == "downloaded" and V.get("x/y.jsonl", good, [], tmp_path, True)[1] == "here"


# ---- the same file in the Results notebook

def test_the_notebook_carries_the_same_script():
    cell = next("".join(c["source"]) for c in N.build_cells() if c["cell_type"] == "code" and "def check_numbers" in "".join(c["source"]))
    ns = {}
    exec(cell[:cell.index("def check_numbers")], ns)
    assert ns["VERIFY"] == Path(V.__file__).read_text(encoding="utf-8")
    assert [c[0] for c in N.CONTENTS][0] == "check"


# ---- the synonym list

SYN = json.loads(P.SYNONYMS_JSON.read_text(encoding="utf-8"))


def test_every_synonym_has_one_known_target_and_a_reason():
    names = [P.fold(e["name"]) for e in SYN["entries"]]
    assert len(names) == len(set(names))
    rules, index, glossary = verifier.load_data()
    for e in SYN["entries"]:
        (_, ids, known), = verifier.resolve_ingredients([e["inci"]])
        assert ids or known, e                                            # an INCI name that exists
        assert e["why"].strip() and e["lang"] in ("en", "fr", "es", "de", "pt", "it", "en-US", "spelling", "mixed"), e
    rejected = {P.fold(e["name"]) for e in SYN["rejected"]}
    assert not rejected & set(names) and all(e["reason"].strip() for e in SYN["rejected"])
    assert (len(SYN["entries"]), len(SYN["rejected"]), sum(len(b["names"]) for b in SYN["borderline"])) == (595, 152, 48)
    assert {P.fold(n) for b in SYN["borderline"] for n in b["names"]} <= set(names)
    for n in ("YELLOW 5", "TITANDIOXID", "PARFUMS", "ETHANOL", "VITAMIN B2", "PEPPERMINT OIL", "OLIVE OIL", "VITAMIN E"):
        assert P.fold(n) in rejected and P.to_inci(n) == P.normalise(n)          # more than one INCI name fits
    assert SYN["label"] == "post-hoc, added in v1.2 (18 Dec 2026)" and "No chemist or translator has reviewed it" in SYN["review"]


def test_the_layer_never_replaces_a_name_of_the_rule_table_and_never_loses_a_row():
    printed = {n for n, ids in P.retrieve(", ".join(["SALICYLIC ACID", "LIMONENE", "PHENOXYETHANOL"])) if ids}
    assert printed == {"SALICYLIC ACID", "LIMONENE", "PHENOXYETHANOL"}
    for text in ("EAU, GLYCÉRINE, FENOXIETANOL", "PURIFIED WATER, VITAMIN E"):
        old, new = P.retrieve(text, synonyms=False), P.retrieve(text)
        assert all(set(a[1]) <= set(b[1]) for a, b in zip(old, new))
    assert P.to_inci("EAU") == P.to_inci("eau") == "AQUA" and P.to_inci("VITAMIN E") == "VITAMIN E"


def test_the_list_is_read_by_public_retrieval_only():
    for p in (ROOT / "src/pramaan").glob("*.py"):
        if p.name not in ("retrieve_public.py", "readme_facts.py", "release.py"):
            assert "synonyms_public" not in p.read_text(encoding="utf-8") and "retrieve_public" not in p.read_text(encoding="utf-8"), p.name


def test_the_recall_report_shows_no_lost_row_and_no_changed_gold_answer():
    d = json.loads((ROOT / "docs/retrieval_nonoracle.json").read_text(encoding="utf-8"))
    assert d["synonyms_sha256"] == hashlib.sha256(P.SYNONYMS_JSON.read_bytes()).hexdigest()
    for name in ("val_v1", "test_v1"):
        s, w = d["sets"][name], d["sets"][name]["with_synonyms"]
        assert w["answer_rules"]["recall"] >= s["all"]["answer_rules"]["recall"]
        assert w["rows_lost"] == 0 and w["gold_answers_changed"] == 0


def test_the_coverage_report_and_the_quoted_numbers():
    d = json.loads((ROOT / "results/posthoc/coverage_hard_labels_v12.json").read_text(encoding="utf-8"))["samples"]
    old = json.loads(C.OUT.with_suffix(".json").read_text(encoding="utf-8"))
    assert d["same"]["sample_codes"] == old["sample_codes"] and not set(d["same"]["sample_codes"]) & set(d["fresh"]["sample_codes"])
    assert d["same"]["before"]["resolved"] == old["shares"]["resolved"]
    w, f = retrieval_wording(ROOT), facts(ROOT)
    for k in ("before", "after"):
        assert f[f"coverage12.fresh.{k}.resolved"] in w
    assert "No evaluated arm used that list" in w and f["coverage12.same.after.resolved"] not in w      # the kinder number is not the headline
    md = (ROOT / "results/posthoc/coverage_hard_labels_v12.md").read_text(encoding="utf-8")
    assert all(f[f"coverage12.{s}.{k}.{m}"] in md for s in ("same", "fresh") for k in ("before", "after") for m in ("resolved", "cannot_verify"))


# ---- the expert sheet

def _labels(tmp_path, marks) -> Path:
    data, p = B.rows(), tmp_path / "l.csv"
    with open(p, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sheet", "n", "row_id", "label", "notes", "labeller_background", "exported_at"])
        w.writerows([B.sheet_id(data), r["n"], r["row_id"], marks.get(r["n"], "agree"), "why" if marks.get(r["n"]) else "", "", ""] for r in data)
    return p


def test_the_sheet_is_the_build_has_no_marks_and_loads_nothing():
    html = (ROOT / "docs/spot_check_40_labelsheet.html").read_text(encoding="utf-8")
    assert html == B.build() and "http" not in html.replace("http-equiv", "") and "connect-src" not in html and "default-src 'none'" in html
    data = json.loads(re.search(r'<script id="data"[^>]*>(.*?)</script>', html, re.S).group(1))
    assert len(data["rows"]) == 40 and not any(k in r for r in data["rows"] for k in ("label", "notes"))
    assert all(i["says"] for r in data["rows"] for i in r["ingredients"])
    assert all(s["entry"].startswith("Annex ") for r in data["rows"] for i in r["ingredients"] for s in i["says"] if s["kind"] not in ("none", "unknown"))


def test_the_scorer_counts_and_lists(tmp_path, capsys):
    assert Q.main(["--labels", str(_labels(tmp_path, {3: "disagree", 5: "unsure", 7: ""}))]) == 0
    out = capsys.readouterr().out
    assert "Agree 37, Disagree 1, Unsure 1, no mark 1" in out and "37 of 38" in out and "**Product 3**" in out
    assert Q.main(["--labels", str(tmp_path / "none.csv")]) == 2


def test_wilson_interval():
    for k, n in ((38, 40), (1, 39), (20, 40)):                   # each end solves |k/n - p| = z * sqrt(p(1-p)/n), the definition
        for end in Q.wilson(k, n):
            assert abs(k / n - end) == pytest.approx(1.959963984540054 * (end * (1 - end) / n) ** 0.5)
    assert Q.wilson(0, 10)[0] == pytest.approx(0) and Q.wilson(10, 10)[1] == pytest.approx(1)


def test_a_foreign_label_file_is_refused(tmp_path):
    p = _labels(tmp_path, {1: "maybe"})
    with pytest.raises(SystemExit, match="unknown mark"):
        Q.main(["--labels", str(p)])
    p.write_text(p.read_text(encoding="utf-8-sig").replace(B.sheet_id(B.rows()), "0" * 16), encoding="utf-8")
    with pytest.raises(SystemExit, match="another version"):
        Q.main(["--labels", str(p)])


# ---- documents

def test_the_three_changelogs_and_the_two_adaption_sections_agree():
    docs = {n: (ROOT / n).read_text(encoding="utf-8") for n in ("README.md", "docs/MODEL_CARD.md", "docs/DATASET_CARD.md")}
    logs = {re.search(r"## Changelog\n(.*?)\n## ", t, re.S).group(1) for t in docs.values()}
    assert len(logs) == 1
    assert re.findall(r"^- \*\*(v1\.\d) ", logs.pop(), re.M) == ["v1.0", "v1.1", "v1.2"]
    part = lambda t: t[t.index("## How we used Adaption, in its own app"):t.index("## Full detail")]
    assert part(docs["docs/MODEL_CARD.md"]) == part(docs["docs/DATASET_CARD.md"])
    assert "## Check our numbers yourself" in docs["README.md"] and "python scripts/verify_release.py" in docs["README.md"]


def test_the_release_holds_the_new_files():
    import release_hf
    dests = {e.dest for e in release_hf.plan(ROOT)["dataset"]}
    assert {"data/curation/synonyms_public_v1.json", "results/posthoc/coverage_hard_labels_v12.json", "results/posthoc/coverage_hard_labels_v12.md"} <= dests
    assert not any("spot_check" in d for d in dests)
    assert R.check_frozen(ROOT) == []
