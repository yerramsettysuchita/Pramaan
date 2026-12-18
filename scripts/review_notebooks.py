"""Render both public notebooks to HTML with nbconvert and check the text a reader sees.

Usage: python scripts/review_notebooks.py [--out results/notebook_review] [--no-run]        (CPU, no model, nothing is uploaded)

1. Results notebook: runs on the built public dataset (--data) in a real kernel.
2. Try notebook: the code runs with the fake engine, and the answers of the saved Kaggle run (results/try_run_v1) take the
   place of the stand-in answers, so the page shows what the model really said. No model is run.
3. Looks in the rendered text for ** and __, for Markdown links and for a sentence that appears twice.
4. Looks in the source for a cell that mixes an HTML block with Markdown, which Kaggle shows as plain characters.
5. Checks the header (no underline, every link is a button) and takes screenshots at 1440 and 390 px.
Exit 1 when a check fails.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import build_results_notebook as B  # noqa: E402
import build_try_notebook as T  # noqa: E402

BLOCK = ["p", "div", "li", "td", "th", "h1", "h2", "h3", "h4", "pre", "summary", "figcaption", "tr", "table", "ul", "ol"]
MIXED = re.compile(r"\*\*|__|\]\(|^\s*(?:[-*]|\d+\.|#+) ", re.M)


def mixed_cells(nb: dict) -> list[int]:
    """Markdown cells that start an HTML block and also hold Markdown marks."""
    src = ["".join(c["source"]) if c["cell_type"] == "markdown" else "" for c in nb["cells"]]
    return [i for i, s in enumerate(src) if re.match(r"\s*<(div|p|table|ul|ol)\b", s) and MIXED.search(re.sub(r"<code>.*?</code>|<[^>]+>", "", s))]


def rendered(html: str) -> list[str]:
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    for t in soup(["style", "script", "head", "title"]):
        t.decompose()
    for t in soup.select(".jp-InputArea-editor, .jp-Cell-inputArea .highlight"):      # the code itself, hidden on the page
        t.decompose()
    for t in soup.find_all(BLOCK):
        t.insert_before("\n")
        t.append("\n")
    return [x for x in (" ".join(l.split()) for l in soup.get_text().splitlines()) if x]


def check_text(lines: list[str]) -> dict:
    text = "\n".join(lines)
    sentences = Counter(s.strip() for l in lines for s in re.split(r"(?<=[.!?])\s+", l) if len(s.split()) >= 6 and s.strip().endswith((".", "!", "?")))
    return {"asterisks": text.count("**"), "underscores": text.count("__"), "markdown_links": len(re.findall(r"\]\(", text)),
            "repeated_sentences": {s: n for s, n in sentences.items() if n > 1}}


def try_html(out: Path) -> None:
    """The Try notebook with the output of its last cell, made from the saved answers."""
    import shutil

    import nbformat
    from nbconvert import HTMLExporter
    saved = {a["item"]["id"]: a["model_text"] for a in json.loads((ROOT / "results/try_run_v1/try_results.json").read_text(encoding="utf-8"))}
    nb, shown = nbformat.read(str(T.OUT), as_version=4), []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        for slug in ("pramaan-code", "pramaan-eu-cosmetic-rules"):
            shutil.copytree(ROOT / "release/v1.1/kaggle" / slug, Path(tmp) / "in" / slug, copy_function=os.link if Path(tmp).drive == ROOT.drive else shutil.copy2)
        os.environ.update(PRAMAAN_ENGINE="fake", PRAMAAN_WORK_DIR=str(Path(tmp) / "w"), PRAMAAN_INPUT_ROOT=str(Path(tmp) / "in"))
        for m in [m for m in sys.modules if m == "pramaan" or m.startswith("pramaan.")]:
            del sys.modules[m]                                                        # the notebook uses the dataset's own copy
        ns = {"__name__": "__try__", "_cap": shown.append, "_saved": saved}
        for c in (c for c in nb.cells if c.cell_type == "code"):
            src = c.source.replace("\nRESULTS = []", "\nshow, FAKE = _cap, False\nANSWERS = {i: {'text': _saved[i]} for i in ANSWERS}\nRESULTS = []")
            exec(compile(src, "<cell>", "exec"), ns)
    assert [r["item"]["id"] for r in ns["RESULTS"]] == list(saved)
    nb.cells[-1].outputs = [nbformat.v4.new_output("display_data", data={"text/html": h}) for h in shown]
    body, _ = HTMLExporter(exclude_input_prompt=True, exclude_output_prompt=True).from_notebook_node(nb, resources={"metadata": {"name": "Pramaan try"}})
    out.write_text(body, encoding="utf-8")


def screenshots(out: Path, name: str) -> dict:
    from playwright.sync_api import sync_playwright
    got = {}
    with sync_playwright() as pw:
        b = pw.chromium.launch(channel="chrome")
        for width, height in ((1440, 1400), (390, 900)):
            page = b.new_page(viewport={"width": width, "height": height})
            page.goto((out / f"{name}.html").resolve().as_uri())
            page.wait_for_timeout(800)
            page.screenshot(path=str(out / f"{name}_{width}_top.png"))
            hero = page.locator("div[style*='linear-gradient']").first
            hero.screenshot(path=str(out / f"{name}_{width}_hero.png"))
            got[width] = hero.evaluate("""h => { const a=[...h.querySelectorAll('a')], r=h.getBoundingClientRect();
                return {pills:a.length, underlined:[h,...h.querySelectorAll('*')].filter(x=>getComputedStyle(x).textDecorationLine.includes('underline')).length,
                        outside:a.filter(x=>{const q=x.getBoundingClientRect();return q.right>r.right||q.left<r.left}).length,
                        broken:a.filter(x=>x.getClientRects().length!==1||x.getBoundingClientRect().height>40).length,
                        rows:new Set(a.map(x=>Math.round(x.getBoundingClientRect().top))).size, links:a.map(x=>x.innerText+' '+x.href)} }""")
        b.close()
    return got


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="results/notebook_review")
    ap.add_argument("--data", default="release/v1.1-cards/kaggle/pramaan-eu-cosmetic-rules")
    ap.add_argument("--no-run", action="store_true", help="use the HTML files that are already there")
    a = ap.parse_args(argv)
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    if not a.no_run:
        os.environ.setdefault("PRAMAAN_CODE_DIR", str(ROOT / "release/v1.1/kaggle/pramaan-code"))      # for "Check our numbers yourself", needs internet
        B.to_html(B.OUT, (ROOT / a.data).resolve(), out / "pramaan_results.html")
        try_html(out / "pramaan_try.html")
    report, bad = {}, False
    for name, nb in (("pramaan_try", T.OUT), ("pramaan_results", B.OUT)):
        r = {"mixed_cells": mixed_cells(json.loads(nb.read_text(encoding="utf-8"))), **check_text(rendered((out / f"{name}.html").read_text(encoding="utf-8"))),
             "hero": screenshots(out, name)}
        bad |= bool(r["mixed_cells"] or r["asterisks"] or r["underscores"] or r["markdown_links"]
                    or any(h["underlined"] or h["outside"] or h["broken"] or h["pills"] != 7 + (name == "pramaan_results" and B.WITH_PHOTO) for h in r["hero"].values()))
        report[name] = r
    (out / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=1, ensure_ascii=False))
    print("CHECK FAILED" if bad else "ALL OK (repeated sentences, if any, are listed above)")
    return int(bad)


if __name__ == "__main__":
    raise SystemExit(main())
