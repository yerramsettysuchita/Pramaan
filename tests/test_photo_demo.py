"""From a label photo to a verdict (scripts/photo_demo.py, photo_lib.py, build_photo_notebook.py), on drawn test pictures and
with a stand-in model. Nothing here says how well the real model reads a label."""
import json
import os
import shutil
import sys
from pathlib import Path

import pytest
from PIL import Image, ImageCms

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import build_photo_notebook as N  # noqa: E402
import photo_demo as D  # noqa: E402
import photo_lib as L  # noqa: E402
from pramaan import eval_infer as ei, retrieve_public as P, verifier as V  # noqa: E402

KAGGLE = ROOT / "release/v1.1/kaggle"
LISTS = ("EAU, GLYCERIN, SALICYLIC ACID, LIMONENE, PARFUM", "AQUA, SODIUM LAURETH SULFATE, HYDROQUINONE, NOTANAME EXTRACT, CITRIC ACID")


@pytest.fixture
def raw(tmp_path):
    """Two pictures with a place, a camera name and a colour profile in their metadata."""
    d = tmp_path / "raw"
    d.mkdir()
    for n, size in (("IMG_2.jpg", (400, 200)), ("a home photo.png", (300, 300))):
        im, exif = Image.new("RGB", size, "white"), Image.Exif()
        exif[0x0112], exif[0x010F] = 6, "SecretCamera"                                # turned by 90 degrees
        exif.get_ifd(0x8825)[1] = "N"
        im.save(d / n, exif=exif, icc_profile=ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes())
    review = {p.name: {"sha256": D.sha256(p), "personal_data": "none", "seen": "a drawn test picture"} for p in d.iterdir()}
    (d / "review.json").write_text(json.dumps(review), encoding="utf-8")
    return d


def fill(folder):
    t = json.loads((folder / "truth.json").read_text(encoding="utf-8"))
    for (name, e), (names, kind, what) in zip(t["photos"].items(), ((LISTS[0], "leave_on", "face cream"), (LISTS[1], "rinse_off", "shampoo"))):
        e.update(ingredients=names, product_type=kind, product=what)
    (folder / "truth.json").write_text(json.dumps(t), encoding="utf-8")


def test_clean_drops_all_metadata_and_writes_an_empty_truth(raw, tmp_path):
    out = tmp_path / "clean"
    assert D.clean(raw, out) == ["photo_01.jpg", "photo_02.jpg"]
    for p in out.glob("*.jpg"):
        b = p.read_bytes()
        assert b"SecretCamera" not in b and b"Exif" not in b and b"ICC_PROFILE" not in b and not len(Image.open(p).getexif())
    assert Image.open(out / "photo_02.jpg").size == (200, 400)                             # IMG_2.jpg, upright now
    t = json.loads((out / "truth.json").read_text(encoding="utf-8"))["photos"]
    assert all(v == {"ingredients": "", "product_type": "", "product": ""} for v in t.values())
    assert "IMG_2" not in (out / "truth.json").read_text(encoding="utf-8")
    fill(out)
    D.clean(raw, out)
    assert D.filled_truth(out)["photo_01.jpg"]["product"] == "face cream"                   # a second run keeps the typed lists


@pytest.mark.parametrize("change,match", [
    (lambda r: r["IMG_2.jpg"].update(personal_data="a face"), "shows personal data"),
    (lambda r: r["IMG_2.jpg"].update(sha256="0" * 64), "no personal-data review"),
    (lambda r: r.pop("IMG_2.jpg"), "no personal-data review")])
def test_clean_stops_without_a_clean_review(raw, tmp_path, change, match):
    r = json.loads((raw / "review.json").read_text(encoding="utf-8"))
    change(r)
    (raw / "review.json").write_text(json.dumps(r), encoding="utf-8")
    with pytest.raises(SystemExit, match=match):
        D.clean(raw, tmp_path / "clean")
    assert not (tmp_path / "clean").exists()


def test_a_new_photo_after_the_lists_were_typed_stops(raw, tmp_path):
    out = tmp_path / "clean"
    D.clean(raw, out)
    fill(out)
    shutil.copyfile(raw / "IMG_2.jpg", raw / "IMG_1.jpg")
    r = json.loads((raw / "review.json").read_text(encoding="utf-8"))
    r["IMG_1.jpg"] = r["IMG_2.jpg"]
    (raw / "review.json").write_text(json.dumps(r), encoding="utf-8")
    with pytest.raises(SystemExit, match="photos changed"):
        D.clean(raw, out)


def test_the_reading_is_parsed_and_not_repaired():
    r = L.parse_reading("INGREDIENTS: Aqua, Glycerin,\nParfum.\nPRODUCT TYPE: Shower gel")
    assert r == {"ingredients": "Aqua, Glycerin, Parfum", "product": "Shower gel", "problems": []}
    assert L.product_type("Shower gel") == ("rinse_off", True) and L.product_type("") == ("leave_on", False) and L.product_type("Face cream") == ("leave_on", True)
    assert L.parse_reading("INGREDIENTS: none\nPRODUCT TYPE: unknown")["problems"] == ["no ingredient list was read"]
    assert "the reading does not have the asked form" in L.parse_reading("Aqua, Glycerin")["problems"]


def test_names_are_compared_like_the_resolver_reads_them():
    c = L.compare_names("AQUA, Parfum, LIMONEN, CI 77891", "Aqua (Water), PARFUM, LIMONENE, CI 77891, TALC", V)
    assert (c["true_names"], c["read_names"], c["matched"]) == (5, 4, 3) and c["missed"] == ["LIMONENE", "TALC"] and c["extra"] == ["LIMONEN"]


def test_public_rows_have_the_format_of_the_evaluation():
    text = "AQUA, SALICYLIC ACID, LIMONENE"
    context, info = L.public_context(text, P, ei, V)
    assert context == ei.rule_context(text) and not info["only_resolver"] and info["rows"]


def _run(tmp_path, clean, fake=True):
    """The notebook with the stand-in model, on the released datasets and the packaged photos."""
    inputs, work = tmp_path / "in", tmp_path / "w"
    D.package(clean, tmp_path / "pk")
    for slug in ("pramaan-code", "pramaan-eu-cosmetic-rules"):
        shutil.copytree(KAGGLE / slug, inputs / slug, copy_function=os.link if inputs.drive == ROOT.drive else shutil.copy2)
    shutil.copytree(tmp_path / "pk/dataset", inputs / D.DATASET)
    old, mods = dict(os.environ), {m: sys.modules[m] for m in list(sys.modules) if m == "pramaan" or m.startswith("pramaan.")}
    path = list(sys.path)
    os.environ.update(PRAMAAN_ENGINE="fake", PRAMAAN_WORK_DIR=str(work), PRAMAAN_INPUT_ROOT=str(inputs))
    for m in mods:
        del sys.modules[m]
    shown, ns = [], {"__name__": "__photo__"}
    try:
        for c in json.loads(N.OUT.read_text(encoding="utf-8"))["cells"]:
            if c["cell_type"] == "code":
                exec(compile("".join(c["source"]), "<cell>", "exec"), ns)
                if "show" in ns:
                    ns["show"] = shown.append
    finally:
        os.environ.clear()
        os.environ.update(old)
        sys.path[:] = path
        for m in [m for m in sys.modules if m == "pramaan" or m.startswith("pramaan.")]:
            del sys.modules[m]
        sys.modules.update(mods)
    return json.loads((work / "photo_results.json").read_text(encoding="utf-8")), shown, work


def test_the_notebook_runs_end_to_end_with_the_stand_in_and_the_report_follows(raw, tmp_path):
    clean = tmp_path / "clean"
    D.clean(raw, clean)
    with pytest.raises(SystemExit, match="ingredients is empty"):
        D.package(clean, tmp_path / "pk")
    fill(clean)
    run, shown, work = _run(tmp_path, clean)
    assert run["fake"] and run["totals"]["photos"] == 2 and run["totals"]["true_names"] == 10 and run["totals"]["matched"] == 8      # the stand-in drops one name
    assert any("These are counts for a few photos" in h for h in shown) and not (work / "public_retrieval").exists()
    assert [p["from_photo"]["parsed"] for p in run["photos"]] == [True, True]
    assert "EU-III-98" in run["photos"][0]["from_truth"]["rule_rows"]["rows"]
    res = tmp_path / "res"
    res.mkdir()
    (res / "photo_results.json").write_text(json.dumps(run), encoding="utf-8")
    with pytest.raises(SystemExit, match="dry run"):
        D.report(res, clean)
    (res / "photo_results.json").write_text(json.dumps({**run, "fake": False}), encoding="utf-8")
    r = D.report(res, clean, tmp_path / "f.png")
    md = (res / "report.md").read_text(encoding="utf-8")
    assert "8 of 10 ingredient names" in md and "%" not in md and (tmp_path / "f.png").stat().st_size > 10_000
    assert r["figure_photos"] == ["photo_01.jpg", "photo_02.jpg"]


def test_the_notebook_is_the_build_private_and_never_reads_the_test_set(tmp_path):
    p = tmp_path / "n.ipynb"
    N.B.write_notebook(p, N.build_cells())
    assert p.read_bytes() == N.OUT.read_bytes()
    src = "\n".join("".join(c["source"]) for c in json.loads(p.read_text(encoding="utf-8"))["cells"])
    assert "test_v1" not in src and "pramaan-test" not in src
    m = N.METADATA
    assert m["is_private"] and m["enable_gpu"] and m["enable_internet"] and m["machine_shape"] == "NvidiaTeslaT4"
    for part in ("AutoModelForImageTextToText", "lora_B", "enable_thinking=False"):
        assert part in src


def test_the_raw_photos_stay_out_of_git():
    ignored = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "data/photos_demo/" in ignored and "data/photos_demo_clean/" in ignored
