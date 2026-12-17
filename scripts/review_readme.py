"""Check the README the way GitHub shows it and write previews into results/readme_review/.

Usage: python scripts/review_readme.py --mmdc PATH_TO_MMDC
1. Posts README.md to the public GitHub Markdown API (mode gfm, no token) and counts the alerts, tables and folded sections.
2. Draws every Mermaid block with mermaid-cli to PNG, on GitHub's light and dark page colours.
3. Checks that every image and relative link exists, every #anchor has a heading and every web link returns 200 logged out.
4. Takes screenshots of the rendered page at 1440 and 390 px (needs playwright and Chrome).
Exit code 1 when a check fails. The README text is the only thing sent, and it is public."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/readme_review"
PAGE = {"light": "#ffffff", "dark": "#0d1117"}
UA = {"User-Agent": "Mozilla/5.0 (readme check)"}


def status(url: str) -> int:
    for _ in range(2):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=40) as r:
                return r.status
        except urllib.error.HTTPError as e:
            return e.code
        except OSError:
            continue
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mmdc", required=True)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    text, bad = (ROOT / "README.md").read_text(encoding="utf-8"), []

    req = urllib.request.Request("https://api.github.com/markdown", data=json.dumps({"text": text, "mode": "gfm"}).encode("utf-8"),
                                 headers={**UA, "Content-Type": "application/json", "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        page = r.read().decode("utf-8")
    alerts = re.findall(r"markdown-alert markdown-alert-(\w+)", page)
    blocks = re.findall(r"```mermaid\n(.*?)\n```", text, re.S)
    print("GitHub API: alerts", alerts, "| tables", page.count("<table"), "| folded sections", page.count("<details"))
    if len(alerts) != len(re.findall(r"^> \[!\w+\]", text, re.M)):
        bad.append("an alert did not render")

    (OUT / "config.json").write_text("{}", encoding="utf-8")
    chrome = OUT / "puppeteer.json"
    chrome.write_text(json.dumps({"executablePath": "C:/Program Files/Google/Chrome/Application/chrome.exe"}), encoding="utf-8")
    pics = []
    for n, b in enumerate(blocks, 1):
        kind = next(x for x in b.splitlines() if not x.startswith("%%")).split()[0]
        src = OUT / f"mermaid_{n}_{kind}.mmd"
        src.write_text(b, encoding="utf-8")
        for mode, colour in PAGE.items():
            png = src.with_name(f"{src.stem}_{mode}.png")
            p = subprocess.run([a.mmdc, "-i", str(src), "-o", str(png), "-b", colour, "-s", "2", "-p", str(chrome),
                                "-t", "default" if mode == "light" else "dark"], capture_output=True, text=True, encoding="utf-8")
            ok = p.returncode == 0 and png.exists()
            print("mermaid", n, kind, mode, "ok" if ok else (p.stderr or p.stdout)[-400:])
            if not ok:
                bad.append(f"mermaid block {n} does not parse")
        pics.append(src.with_name(f"{src.stem}_light.png"))
    (OUT / "config.json").unlink()
    chrome.unlink()

    prose = re.sub(r"```.*?```", "", text, flags=re.S)
    targets = sorted(set(re.findall(r"\]\(([^)\s]+)\)", prose)))
    slugs = {re.sub(r"[^\w\- ]", "", re.sub(r"[*`]", "", h)).strip().lower().replace(" ", "-") for h in re.findall(r"^#+ (.+)$", prose, re.M)}
    for t in targets:
        if t.startswith("#"):
            ok = t[1:] in slugs
        elif t.startswith("http"):
            code = status(t)
            ok = code == 200
            print(code, t)
        else:
            ok = (ROOT / t).exists()
        if not ok:
            bad.append(f"link {t}")
    print(len(targets), "targets checked")

    it = iter(pics)
    page = re.sub(r'(?s)<section[^>]*js-render-needs-enrichment.*?</section>|<div class="highlight highlight-source-mermaid">.*?</div>|<pre lang="mermaid".*?</pre>',
                  lambda m: f'<p><img src="results/readme_review/{next(it).name}" style="max-width:100%"></p>', page)
    print("diagrams placed in the preview", len(pics) - len(list(it)), "of", len(pics))
    page = re.sub(r'src="https://camo[^"]*"[^>]*data-canonical-src="([^"]+)"', r'src="\1"', page)
    html = OUT / "preview.html"
    sys.path.insert(0, str(ROOT / "scripts"))
    from design_review import CSS
    html.write_text(f'<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width"><base href="{ROOT.as_uri()}/"><style>{CSS}'
                    ".markdown-alert{border-left:4px solid #888;padding:8px 16px;margin:0 0 16px}.markdown-alert svg{display:none}"
                    ".markdown-alert-title{font-weight:600;margin:0 0 6px}.markdown-alert-note{border-color:#0969da}.markdown-alert-tip{border-color:#1a7f37}"
                    ".markdown-alert-important{border-color:#8250df}.markdown-alert-warning{border-color:#9a6700}.markdown-alert-caution{border-color:#cf222e}"
                    f"</style><main>{page}</main>", encoding="utf-8")
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        b = pw.chromium.launch(channel="chrome")
        for w in (1440, 390):
            pg = b.new_context(viewport={"width": w, "height": 900}).new_page()
            pg.goto(html.as_uri(), wait_until="networkidle")
            broken = pg.evaluate("[...document.images].filter(i=>!i.naturalWidth).map(i=>i.src)")
            over = pg.evaluate("document.documentElement.scrollWidth-innerWidth")
            h = pg.evaluate("document.documentElement.scrollHeight")
            part = 0
            for y in range(0, h, 3000):
                part += 1
                pg.screenshot(path=str(OUT / f"readme_{w}_part{part}.png"), full_page=True,
                              clip={"x": 0, "y": y, "width": w, "height": min(3000, h - y)})
            print(w, "px: height", h, "| parts", part, "| sideways scroll", max(0, over), "| broken images", broken)
            if broken or over > 0:
                bad.append(f"page at {w} px")
        b.close()
    print("README.md:", len(text.splitlines()), "lines,", len(text.split()), "words,", len(text.encode("utf-8")), "bytes")
    print("PROBLEMS:" if bad else "ALL OK", *bad, sep="\n  ")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
