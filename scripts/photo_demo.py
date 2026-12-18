"""From a label photo to a verdict, the local steps. Post-hoc, added in v1.2 (18 Dec 2026). CPU only, nothing is uploaded.

  python scripts/photo_demo.py clean      data/photos_demo/ -> data/photos_demo_clean/photo_01.jpg and so on, plus an empty truth.json
  python scripts/photo_demo.py package    release/kaggle_photo/dataset (the private dataset pramaan-photos-demo) and .../notebook
  python scripts/photo_demo.py report     results/photo_demo/photo_results.json (from Kaggle) -> report.json, report.md and the figure

clean needs data/photos_demo/review.json, {"file name": {"sha256": ..., "personal_data": "none", "seen": "what the photo shows"}}.
Someone has to look at every photo before that entry is written. A photo without an entry, with another SHA-256 or with
personal data stops the step. The copies keep the pixels only. Place, time, camera and colour-profile data are dropped.
The original file names go into data/photos_demo/names.json and not into the clean folder.

truth.json is filled in by hand from the product itself, before anyone looks at what the model read. package stops while it
has an empty field, because the notebook also answers the true text and that needs the GPU.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import photo_lib as L  # noqa: E402

RAW, CLEAN, RESULTS = ROOT / "data/photos_demo", ROOT / "data/photos_demo_clean", ROOT / "results/photo_demo"
FIGURE = ROOT / "docs/assets/photo_demo.png"
OUT = ROOT / "release/kaggle_photo"
DATASET, OWNER = "pramaan-photos-demo", "suchitayerramsetty"
KINDS = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"}
MAX_SIDE = 3000
NOTE = "Post-hoc, added in v1.2 (18 Dec 2026). A few photos of our own products. This is a demonstration and not a benchmark."


def stop(msg: str):
    raise SystemExit(f"STOP: {msg}")


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write_json(p: Path, data) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def read_json(p: Path):
    if not p.is_file():
        stop(f"{p} does not exist")
    return json.loads(p.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- clean

def pixels_only(path: Path):
    """The upright picture in sRGB as a new image, so no metadata can come along."""
    from PIL import Image, ImageCms, ImageOps
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        profile = im.info.get("icc_profile")
        im = im.convert("RGB")
        if profile:
            im = ImageCms.profileToProfile(im, ImageCms.ImageCmsProfile(io.BytesIO(profile)), ImageCms.createProfile("sRGB"))
        im.thumbnail((MAX_SIDE, MAX_SIDE))
        return Image.frombytes("RGB", im.size, im.tobytes())


def clean(raw: Path = RAW, out: Path = CLEAN) -> list[str]:
    from PIL import Image
    photos = sorted((p for p in raw.iterdir() if p.suffix.lower() in KINDS), key=lambda p: p.name.lower()) if raw.is_dir() else []
    if not photos:
        stop(f"no photo in {raw}")
    if heic := [p.name for p in photos if p.suffix.lower() in (".heic", ".heif")]:
        stop(f"{heic} cannot be read here. Export these photos as JPG and put the JPG files into the folder")
    review = read_json(raw / "review.json")
    for p in photos:
        r = review.get(p.name)
        if not r or r.get("sha256") != sha256(p):
            stop(f"{p.name} has no personal-data review for exactly this file")
        if r.get("personal_data") != "none":
            stop(f"{p.name} shows personal data ({r.get('personal_data')}). Take it out of the folder or take a new photo")
    origin = {f"photo_{n:02d}.jpg": p.name for n, p in enumerate(photos, 1)}
    old = read_json(out / "truth.json")["photos"] if (out / "truth.json").exists() else {}
    before = read_json(raw / "names.json") if (raw / "names.json").exists() else {}
    if any(any(t.values()) for t in old.values()) and {k: v["original"] for k, v in before.items()} != origin:
        stop("the photos changed after truth.json was filled in, so the lists may belong to other photos. Move truth.json away and run this again")
    out.mkdir(parents=True, exist_ok=True)
    for name, source in origin.items():
        pixels_only(raw / source).save(out / name, "JPEG", quality=92)
        with Image.open(out / name) as c:
            left = set(c.info) - {"jfif", "jfif_version", "jfif_unit", "jfif_density"}
            if len(c.getexif()) or left:
                stop(f"{name} still has metadata {sorted(left)}")
    write_json(raw / "names.json", {k: {"original": v, "sha256": sha256(out / k)} for k, v in origin.items()})
    write_json(out / "truth.json", {"how_to_fill": "Type each list from the product itself, as printed, names separated by commas. Do it before you look at what the "
                                    "model read. product_type is leave_on or rinse_off. product is the kind of product in a few words, for example face cream.",
                                    "photos": {k: old.get(k, {"ingredients": "", "product_type": "", "product": ""}) for k in origin}})
    return list(origin)


def filled_truth(folder: Path = CLEAN) -> dict:
    from pramaan import verifier as V
    truth, bad = read_json(folder / "truth.json")["photos"], []
    photos = {p.name for p in folder.glob("photo_*.jpg")}
    if not photos or set(truth) != photos:
        stop("truth.json and the photos in the folder do not match. Run clean again")
    for name, t in truth.items():
        if not V.parse_inci(t["ingredients"]):
            bad.append(f"{name}: ingredients is empty")
        if t["product_type"] not in V.PRODUCT_TYPES:
            bad.append(f"{name}: product_type must be leave_on or rinse_off")
        if not t["product"].strip():
            bad.append(f"{name}: product is empty")
    if bad:
        stop("truth.json is not complete. " + "; ".join(bad))
    return truth


# --------------------------------------------------------------------------- package

def package(folder: Path = CLEAN, out: Path = OUT) -> dict:
    """The folders for the two Kaggle commands. The dataset is private unless somebody asks Kaggle for --public."""
    import build_photo_notebook as N
    truth = filled_truth(folder)
    if out.exists() and any(out.iterdir()):
        stop(f"{out} is not empty. Move it away first")
    data, nb = out / "dataset", out / "notebook"
    data.mkdir(parents=True)
    nb.mkdir()
    for name in truth:
        shutil.copyfile(folder / name, data / name)
    write_json(data / "truth.json", {"photos": truth})
    files = {p.name: sha256(p) for p in sorted(data.iterdir())}
    write_json(data / "photos_manifest.json", {"dataset_name": DATASET, "files": files})
    write_json(data / "dataset-metadata.json", {"title": "Pramaan photos demo", "id": f"{OWNER}/{DATASET}", "licenses": [{"name": "other"}]})
    shutil.copyfile(N.OUT, nb / N.OUT.name)
    write_json(nb / "kernel-metadata.json", N.METADATA)
    return files


# --------------------------------------------------------------------------- report

def report(results: Path = RESULTS, folder: Path = CLEAN, figure_path: Path = FIGURE) -> dict:
    from pramaan import verifier as V
    run, truth = read_json(results / "photo_results.json"), filled_truth(folder)
    if run["fake"]:
        stop("this file comes from a dry run without a model")
    if run["truth"] != truth or run["photos_sha256"] != {n: sha256(folder / n) for n in truth}:
        stop("the run used other photos or another truth.json than the ones here")
    scores = [L.score_photo(p, truth[p["photo"]], V) for p in run["photos"]]
    if scores != run["scores"]:
        stop("the counts of the notebook and the counts computed here differ")
    out = {"note": NOTE, "model": run["model"], "versions": run["versions"], "totals": L.totals(scores), "photos": scores,
           "figure_photos": sorted(truth)[:2], "figure_rule": "the first two photos by number, whatever their result"}
    figure(run, out, folder, figure_path)
    out["figure_sha256"] = sha256(figure_path)
    write_json(results / "report.json", out)
    (results / "report.md").write_text(markdown(out), encoding="utf-8", newline="\n")
    return out


def markdown(r: dict) -> str:
    t, yes = r["totals"], lambda b: "yes" if b else "no"
    md = ["# From a label photo to a verdict", "", r["note"], "",
          f"The base model read {t['matched']} of {t['true_names']} ingredient names correctly from {t['photos']} photos. It wrote {t['read_names']} names in all, and "
          f"{t['read_names'] - t['matched']} of them are not on the label in that form.",
          f"The sorted answer of E5 was the same for the photo and for the typed text in {t['same_model_verdict']} of {t['photos']} photos. The verifier's own answer "
          f"was the same in {t['same_verifier_verdict']} of {t['photos']}.",
          "These are counts. With so few photos a percentage or an interval would claim more than we know.", "",
          "| Photo | Names on the label | Names read | Right | Missed | Not on the label | Same E5 verdict | Same verifier answer | Product type |",
          "|---|---|---|---|---|---|---|---|---|"]
    for p in r["photos"]:
        kind = ("right" if p["product_type_read"] == p["product_type_true"] else "wrong") + ("" if p["product_type_shown"] else ", assumed")
        md.append(f"| {p['photo']} | {p['true_names']} | {p['read_names']} | {p['matched']} | {', '.join(p['missed']) or 'none'} | {', '.join(p['extra']) or 'none'} | "
                  f"{yes(p['same_model_verdict'])} | {yes(p['same_verifier_verdict'])} | {kind} |")
    return "\n".join(md) + "\n"


def figure(run: dict, rep: dict, folder: Path, out: Path) -> None:
    """Two photos, each beside the list that was read and the sorted verdict. Drawn in Chrome, like the screenshots."""
    import base64
    import html

    import build_results_notebook as B
    from playwright.sync_api import sync_playwright
    from pramaan import verifier as V
    esc, blocks = html.escape, []
    for name in rep["figure_photos"]:
        p = next(x for x in run["photos"] if x["photo"] == name)
        s = next(x for x in rep["photos"] if x["photo"] == name)
        img = base64.b64encode((folder / name).read_bytes()).decode()
        groups = L.verdict_groups(p["from_photo"], None, V) if p.get("from_photo") else {}
        rows = ""
        for key, label, color in (("confirmed", "Confirmed", B.TEAL), ("needs a check", "Needs a check", B.MID), ("rejected", "Rejected", "#8FA5B3"),
                                  ("added", "Added by the verifier", "#B26B00")):
            items = groups.get(key, [])
            rows += f"<div class='g'><b><i style='background:{color}'></i>{label}, {len(items)}</b><span>{'; '.join(f'{esc(a)}, {esc(b)}' for a, b in items)}</span></div>"
        blocks.append(f"<section><img src='data:image/jpeg;base64,{img}'><div><h2>Photo {int(name[6:8])}, {s['matched']} of {s['true_names']} names read correctly</h2>"
                      f"<h3>What Qwen3.5-4B read</h3><p>{esc(p['reading']['ingredients']) or 'No list was read.'}</p>"
                      f"<h3>What E5 said, sorted by the verifier</h3>{rows}</div></section>")
    css = (f"*{{box-sizing:border-box}}body{{margin:0;width:1600px;background:#fff;color:{B.NAVY};font:22px/32px Inter,'Segoe UI',sans-serif;padding:40px}}"
           f"section{{display:grid;grid-template-columns:560px 1fr;gap:40px;background:{B.CARD_BG};border:1px solid {B.CARD_BORDER};border-radius:16px;padding:32px;margin-bottom:32px}}"
           "section:last-child{margin:0}img{width:100%;max-height:760px;object-fit:contain;border-radius:8px}h2{font-size:30px;line-height:40px;margin:0 0 16px;letter-spacing:-.02em}"
           "h3{font-size:22px;margin:16px 0 4px}p{margin:0;overflow-wrap:anywhere}.g{margin:8px 0}.g b{display:block}"
           ".g i{display:inline-block;width:14px;height:14px;border-radius:50%;margin-right:10px}.g span{display:block;padding-left:24px;overflow-wrap:anywhere}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        b = pw.chromium.launch(channel="chrome")
        t = b.new_page(viewport={"width": 1600, "height": 900})
        t.set_content(f"<!doctype html><meta charset='utf-8'><style>{css}</style><body>{''.join(blocks)}")
        t.locator("body").screenshot(path=str(out))
        b.close()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=("clean", "package", "report"))
    step = ap.parse_args(argv).step
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if step == "clean":
        print(f"wrote {', '.join(clean())} into {CLEAN}. Now fill in {CLEAN / 'truth.json'}")
    elif step == "package":
        for n, s in package().items():
            print(s, n)
        print(f"wrote {OUT}. Nothing was uploaded")
    else:
        print(markdown(report()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
