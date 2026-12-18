"""kaggle/notebooks/pramaan_results.ipynb (scripts/build_results_notebook.py): the paper notebook. Runs on the files of the
release plan (the same bytes that go to Kaggle), checks the guards, the caveats and the writing rules."""
import json
import re
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import build_results_notebook as B  # noqa: E402
import release_kaggle  # noqa: E402
from pramaan.readme_facts import retrieval_wording  # noqa: E402


@pytest.fixture(scope="module")
def nb(tmp_path_factory):
    p = tmp_path_factory.mktemp("nb") / "pramaan_results.ipynb"
    B.write_notebook(p, B.build_cells())
    return p


@pytest.fixture(scope="module")
def released(tmp_path_factory):
    d = tmp_path_factory.mktemp("released") / "rules"
    for e in release_kaggle.plan(ROOT):
        if e.dest.startswith(("results/", "docs/", "data/interim/rules_eu_v1.csv", "data/processed/")) and "_train" not in e.dest or e.dest == "MODEL_CARD.md":
            p = d / e.dest
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(e.read())
    return d


@pytest.fixture(scope="module")
def shown(nb, released):
    return "\n".join(B.execute(nb, released))


@pytest.fixture
def copy(released, tmp_path):
    return Path(shutil.copytree(released, tmp_path / "rules"))


def _text(h):
    h = re.sub(r"<style>.*?</style>|data:image/png;base64,[^'\"]+", " ", h, flags=re.S)
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", h)).replace("&#x27;", "'").replace("&quot;", '"')


def _change(d, rel, fn):
    a = json.loads((d / rel).read_text(encoding="utf-8"))
    fn(a)
    (d / rel).write_text(json.dumps(a), encoding="utf-8")


def test_committed_notebook_is_the_build(nb):
    assert (ROOT / "kaggle/notebooks/pramaan_results.ipynb").read_bytes() == nb.read_bytes()


def test_cells_are_hidden_and_standard_library_only(nb):
    cells = [c for c in json.loads(nb.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
    assert cells and all(c["metadata"]["jupyter"]["source_hidden"] and not c["outputs"] for c in cells)
    src = "\n".join("".join(c["source"]) for c in cells)
    assert (verify := B.source(B.VERIFY)) in src
    src = src.replace(verify, "")                                    # the script runs in its own process and needs pandas
    mods = set(re.findall(r"^\s*(?:from\s+([\w.]+)\s+import|import\s+([\w, ]+))", src, flags=re.M))
    names = {m.strip() for a, b in mods for m in (a or b).split(",")}
    assert names <= {"base64", "csv", "hashlib", "html", "io", "json", "os", "platform", "re", "time", "subprocess", "sys", "tempfile", "pathlib", "IPython.display"}


def test_numbers_come_from_the_analysis(shown):
    t = json.loads((ROOT / "results/fp32_checked/analysis_test.json").read_text(encoding="utf-8"))
    for arm in ("E0", "E0-3shot", "E1", "S0", "E2", "E3", "E4", "E5"):
        e, lo, hi = t["arms"][arm]["bootstrap"]["exact_accuracy"]
        assert f">{arm}</td><td>{100 * e:.1f}% <span style='color:#4C6579'>[{100 * lo:.1f}, {100 * hi:.1f}]</span></td>" in shown, arm
    txt = _text(shown)
    assert "Training with rule rows lifts exact answers from 11.3% to 24.8%" in txt
    assert "0 of them receive trained weights" in txt and "5 of 5 validation items for E4 and 5 of 5 validation items for E5" in txt


def test_no_typed_results_in_the_source(nb):
    """The measured percentages are never written in the notebook itself."""
    src = "\n".join("".join(c["source"]) for c in json.loads(nb.read_text(encoding="utf-8"))["cells"])
    src = re.sub(r"<style>.*?</style>", "", src.replace(B.source(B.VERIFY), ""), flags=re.S)
    assert not re.findall(r"\b\d+\.\d%|\b0\.\d{4}\b|[+-]\d+\.\d pp", src)
    assert not re.findall(r"\b(24\.8|76\.8|11\.3|2,000|2,385|4,804|753|383|2,804|6,505)\b", src)


TABLES = [*[str(i) for i in range(1, 7)], *(["11", "12", "13"] if B.WITH_LARGE else []), *[str(i) for i in range(7, 11)], *(["14"] if B.WITH_PHOTO else [])]
ANSWERS = [ROOT / f"results/kaggle_outputs/{p}/predictions/test" for p in ("test_A", "test_B")]


@pytest.mark.skipif(not all(p.is_dir() for p in ANSWERS), reason="the model answers are not in this copy")
def test_the_check_section_passes_on_the_public_code_and_says_when_it_cannot_run(nb, released, tmp_path, monkeypatch):
    monkeypatch.setenv("PRAMAAN_CHECK", "on")
    monkeypatch.setenv("PRAMAAN_WORK_DIR", str(tmp_path))
    monkeypatch.setenv("PRAMAAN_CODE_DIR", str(tmp_path / "nothing"))
    t = _text("".join(B.execute(nb, released)))
    assert "The check did not run here" in t and "Add the public dataset pramaan-code" in t and "turn Internet on" in t
    monkeypatch.setenv("PRAMAAN_CODE_DIR", str(ROOT / "release/v1.1/kaggle/pramaan-code"))
    for p in ANSWERS:
        shutil.copytree(p, tmp_path / "answers" / p.relative_to(ROOT))
    t = _text("".join(B.execute(nb, released)))
    assert "PASS. The published test numbers follow from the published answers" in t and "90 of 90 numbers are identical" in t
    assert "turn Internet on" not in t


def test_structure_figures_and_tables(shown):
    for a, n, title, subs in B.sections():
        for x in ((a, n, title), *subs):
            assert f'<a id="{x[0]}"></a>' in shown and f'href="#{x[0]}"' in shown
    assert re.findall(r"<b>Figure (\w+)\.</b>", shown) == ["M1", "M2", "1", "2", "3", "4", "5", *(["6"] if B.WITH_PHOTO else [])]
    assert re.findall(r"<b>Table (\w+)\.</b>", shown) == [*[f"M{i}" for i in range(1, 8)], *TABLES, "A1", "A2", "A3", "A4"]
    for cap in re.findall(r"<(?:figcaption|div) class='cap'>(.*?)</(?:figcaption|div)>", shown, flags=re.S):
        assert "Source" in cap or "Computed at run time" in cap, cap[:80]
    assert shown.count("data:image/png;base64,") == 7 + B.WITH_PHOTO


def test_the_bigger_model_and_the_photo_section(released, tmp_path, monkeypatch):
    """The real bigger-model result and a made-up photo result. Without its file a section does not exist."""
    if not B.WITH_PHOTO:
        assert "Photo demo" not in B.results_hero()
    d = Path(shutil.copytree(released, tmp_path / "rules"))
    large = json.loads((ROOT / B.LARGE_FILE).read_text(encoding="utf-8"))
    (d / "docs/assets/photo_demo.png").write_bytes(b"picture")
    row = {"photo": "photo_01.jpg", "true_names": 5, "read_names": 5, "matched": 4, "same_model_verdict": True, "same_verifier_verdict": False}
    photo = {"totals": {"photos": 2, "true_names": 10, "read_names": 10, "matched": 8, "same_model_verdict": 2}, "photos": [row, {**row, "photo": "photo_02.jpg"}],
             "figure_photos": ["photo_01.jpg", "photo_02.jpg"], "figure_rule": "the first two photos by number, whatever their result", "figure_sha256": B.hashlib.sha256(b"picture").hexdigest()}
    for rel, x in ((B.LARGE_FILE, large), (B.PHOTO_FILE, photo)):
        (d / rel).parent.mkdir(parents=True, exist_ok=True)
        (d / rel).write_text(json.dumps(x), encoding="utf-8")
    monkeypatch.setattr(B, "WITH_LARGE", True)
    monkeypatch.setattr(B, "WITH_PHOTO", True)
    B.write_notebook(tmp_path / "n.ipynb", B.build_cells())
    h = "".join(B.execute(tmp_path / "n.ipynb", d))
    t = _text(h)
    assert "misses the answer format in 127 of 200 answers, and E5 stays ahead" in t and "Post-hoc, v1.2 (18 Dec 2026), validation only" in t
    assert t.index("strict scoring. Validation set") < t.index("with the lenient parser. Post-hoc") < t.index("missing or misplaced closing tag. Post-hoc")
    assert "no evidence that the bigger model handles the rules less well than E1" in t and "E5 leads clearly in both measures in all three tables" in t
    assert "read 8 of 10 ingredient names correctly from 2 label photos" in t and "no benchmark" in t
    assert B.PHOTO_LINK in h and 'href="#s47"' in h and 'href="#s57"' in h
    large["items_sha256"] = "0"
    (d / B.LARGE_FILE).write_text(json.dumps(large), encoding="utf-8")
    with pytest.raises(SystemExit, match="does not belong"):
        B.execute(tmp_path / "n.ipynb", d)


def test_caveats_are_all_there(shown):
    t = _text(shown)
    assert retrieval_wording(ROOT) in t
    for s in ("rule IDs are not compared", "It was not declared in advance", "it is not independent accuracy", "test_v1 was run once on Kaggle",
              "nothing was changed after we saw the numbers", "The judge is not documented", "so our numbers are not affected",
              "Agreement does not mean that the answer is right", "E4 repeats its English verdict on 25.3%", "Certified rows carry our template explanations",
              "Pairs marked post-hoc were computed after the test run", "it is not medical, legal or safety advice", "Each arm was trained once",
              "not independent accuracy", "Try notebook", "Full limitations text", "We then ran the checks once, and all 3 answers repeated"):
        assert s in t, s
    assert "†" not in t and "FAKE DATA" not in t


def test_writing_rules(shown):
    t = _text(shown)
    assert "—" not in re.sub(r"product_scope_raw.*", "", t)
    assert not re.search(r"\b(best-in-class|state of the art|revolutionary|outperforms)\b", t, flags=re.I)
    assert "None" not in t.split() and "nan" not in t.split() and "WindowsPath" not in t
    body = " ".join(a or b for a, b in re.findall(r"<p>(.*?)</p>|<div class='claim'>(.*?)</div>", shown, flags=re.S))
    assert not re.search(r"[a-z]: [a-z]", _text(body))


def test_fake_shows_the_banner(nb, copy):
    _change(copy, "results/analysis_test.json", lambda a: a.update(fake=True))
    assert "".join(B.execute(nb, copy)).count("FAKE DATA") >= 20


def test_unchecked_arm_gets_the_mark(nb, copy):
    def f(a):
        a["arms"]["S0"]["status"] = "fp32_check_not_run"
        a["unchecked_arms"] = {"S0": {"status": "fp32_check_not_run", "note": "check did not start", "predictions_sha256": "0" * 64}}
    _change(copy, "results/analysis_test.json", f)
    t = _text("".join(B.execute(nb, copy)))
    assert "S0 †" in t and "† fp32 check not run" in t and "check did not start" in t


@pytest.mark.parametrize("change,match", [
    (lambda d: _change(d, "results/analysis_val.json", lambda a: a.update(items_sha256="0" * 64)), "not the frozen val"),
    (lambda d: (d / "data/processed/test_v1.jsonl").open("ab").write(b"\n"), "is not the frozen file"),
    (lambda d: (d / "docs/assets/results_test.png").write_bytes(b"x"), "is not the file"),
    (lambda d: (d / "docs/LIMITATIONS.md").unlink(), "LIMITATIONS.md is missing"),
    (lambda d: _change(d, "results/analysis_test.json", lambda a: a["arms"]["E5"]["summary"].update(exact_accuracy=0.3)), "figure banner"),
    (lambda d: shutil.copytree(d, d / "copy"), "two data folders"),
])
def test_guards_stop_the_notebook(nb, copy, change, match):
    change(copy)
    with pytest.raises(SystemExit, match=match):
        B.execute(nb, copy)


def test_an_unsupported_statement_stops(nb, copy):
    """Swap two arms everywhere the figures do not look: the claim() guards must notice."""
    _change(copy, "results/posthoc/scope_exceptions.json", lambda a: a["splits"]["test_v1"]["arms"]["E3"].update(said_not_allowed=1))
    with pytest.raises(SystemExit, match="does not support this statement"):
        B.execute(nb, copy)


def test_no_data_folder_stops(nb, tmp_path):
    with pytest.raises(SystemExit, match="no data folder"):
        B.execute(nb, tmp_path)
