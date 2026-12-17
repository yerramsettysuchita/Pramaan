"""docs/assets (scripts/build_card_figures.py): every number in a figure is in its source file, the files are the ones that
were built, and every image and link in the released cards resolves."""
import hashlib
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import build_card_figures as F  # noqa: E402
import release_hf  # noqa: E402
import release_kaggle  # noqa: E402

ASSETS = ROOT / "docs/assets"
DATA = json.loads((ASSETS / "figure_data.json").read_text(encoding="utf-8"))
FIGS = DATA["figures"]
DRAWN = [n for n in FIGS if n != "facts"]
SHA = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _at(src, path):
    """The value at a path, read here from the source file and not through the builder."""
    file = ROOT / DATA["sources"][src]["file"]
    text = file.read_text(encoding="utf-8-sig")
    if path[0] == "count":
        import csv
        import io
        rows = list(csv.DictReader(io.StringIO(text)))
        return sum(1 for r in rows if len(path) == 1 or r[path[1]] == path[2])
    d = [json.loads(l) for l in text.splitlines()] if file.suffix == ".jsonl" else json.loads(text)
    for k in path:
        d = d[k]
    return d


def test_sources_are_current():
    assert set(DATA["sources"]) == set(F.SOURCES)
    for name, s in DATA["sources"].items():
        assert SHA(ROOT / s["file"]) == s["sha256"], name


@pytest.mark.parametrize("fig", list(FIGS))
def test_every_value_is_in_its_source(fig):
    assert FIGS[fig]["values"]
    for key, v in FIGS[fig]["values"].items():
        if "derived" in v:
            continue
        got = [_at(v["source"], p) for p in v["paths"]]
        got = got[0] if len(got) == 1 else sum(got)
        assert got == v["value"], (fig, key)
        assert F.FORMATS[v["format"]](got) == v["shown"], (fig, key)


def test_derived_values():
    v = FIGS["winrate_vs_accuracy"]["values"]
    arms = ("S0", "E2", "E3", "E4", "E5")
    rank = lambda xs: [sorted(xs).index(x) + 1 for x in xs]
    d2 = sum((a - b) ** 2 for a, b in zip(rank([v[f"{a}.win"]["value"] for a in arms]), rank([v[f"{a}.exact"]["value"] for a in arms])))
    assert v["rho"]["value"] == pytest.approx(1 - 6 * d2 / (5 * 24)) and v["rho"]["shown"] == f"{v['rho']['value']:+.1f}"
    derived = {(f, k) for f in FIGS for k, x in FIGS[f]["values"].items() if "derived" in x}
    assert derived == {("winrate_vs_accuracy", "rho"), ("example", "groups")}


def test_example_groups_are_the_verifiers():
    """Recomputed with the released package function on the stored answer."""
    from pramaan.certify_text import certify_answer
    r = json.loads((ROOT / "results/try_run/try_results.json").read_text(encoding="utf-8"))[0]
    assert r["fake"] is False
    c = certify_answer(r["model_text"], r["item"])
    open_ = {x["inci"] for x in c["needs_check"]}
    n = [sum(x[3] is None for x in c["claims"]), len(open_), sum(x[3] is not None and x[1] not in open_ for x in c["claims"])]
    assert n == FIGS["example"]["values"]["groups"]["value"]


@pytest.mark.parametrize("fig", DRAWN)
def test_png(fig):
    from PIL import Image
    f, p = FIGS[fig], ASSETS / FIGS[fig]["png"]
    assert SHA(p) == f["png_sha256"]
    with Image.open(p) as im:
        assert list(im.size) == f["size"]
    assert f["size"] == ([1600, 500] if fig.startswith("banner") else [1600, 700] if fig == "pipeline" else [1600, 900])
    assert p.stat().st_size < 300_000
    assert len(f["alt"]) > 60 and "Source" in f["caption"]
    assert "—" not in f["title"] + f["caption"] + f["alt"] and not set("[]") & set(f["alt"])


def test_titles_hold_for_the_data():
    """The builder stops when a title is not supported; build every figure body again without drawing it."""
    for make in F.FIGURES:
        f, _ = make()
        assert (f.title, f.caption, f.alt) == tuple(FIGS[f.name][k] for k in ("title", "caption", "alt"))


def test_font_is_pinned_and_not_released():
    assert F.FONT.suffix == ".woff2" and ".venv" in F.FONT.parts and len(F.FONT_SHA) == 64
    for entries in _plans().values():
        assert not [e.dest for e in entries if e.dest.endswith((".woff2", ".ttf", ".otf"))]


def _plans():
    return {**release_hf.plan(ROOT), **release_kaggle.plans(ROOT)}


def test_links_and_images_resolve_in_every_release():
    import posixpath
    seen = 0
    for repo, entries in _plans().items():
        dests = {e.dest for e in entries}
        for e in entries:
            if not e.dest.endswith(".md") or "/" in e.dest and not e.dest.startswith("docs/"):
                continue
            text = re.sub(r"```.*?```", "", e.read().decode("utf-8"), flags=re.S)
            for target in re.findall(r"\]\(([^)\s]+)\)", text):
                if re.match(r"(https?:|mailto:|#)", target):
                    continue
                path = posixpath.normpath(posixpath.join(posixpath.dirname(e.dest), target.split("#")[0]))
                assert path in dests or any(d.startswith(path + "/") for d in dests), (repo, e.dest, target)
                seen += target.endswith(".png")
    assert seen >= 20


@pytest.mark.parametrize("doc,names", [
    ("docs/MODEL_CARD.md", ["banner", "pipeline", "results_test", "paired_test", "languages", "example", "winrate_vs_accuracy"]),
    ("docs/DATASET_CARD.md", ["banner_dataset", "pipeline", "funnel"]),
    ("README.md", ["banner", "funnel", "results_test", "paired_test", "languages", "winrate_vs_accuracy"])])
def test_cards_show_the_figures_in_order(doc, names):
    text = (ROOT / doc).read_text(encoding="utf-8")
    assert re.findall(r"assets/(\w+)\.png\)", text) == names
    for n in names:
        assert FIGS[n]["alt"] in text and (n.startswith("banner") or FIGS[n]["caption"] in text)
    assert text.count("<details>") == text.count("</details>") >= 5
