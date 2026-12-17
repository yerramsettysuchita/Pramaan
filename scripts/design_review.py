"""Screenshots for the design review, at 1440 px and 390 px wide, into results/design_review/.

Usage: python scripts/design_review.py NAME SOURCE [NAME SOURCE ...]
SOURCE is a Markdown file (rendered as GitHub-flavoured Markdown), an HTML file, or an http(s) URL. A URL is opened in a
fresh browser profile, so the page is seen logged out. Prints each file, its size and whether the page scrolls sideways.
Needs playwright and an installed Chrome, and markdown-it-py for Markdown (all in .venv, nothing is released)."""
from __future__ import annotations

import io
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "results" / "design_review"
WIDTHS = (1440, 390)
CSS = """body{margin:0;background:#fff;overflow-wrap:break-word;color:#1f2328;font:16px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif}
main{max-width:900px;margin:0 auto;padding:32px}@media(max-width:600px){main{padding:16px}}
img{max-width:100%;height:auto;vertical-align:middle}h1,h2{border-bottom:1px solid #d1d9e0b3;padding-bottom:.3em}
h1{font-size:2em}h2{font-size:1.5em;margin:24px 0 16px}h3{font-size:1.25em;margin:24px 0 16px}a{color:#0969da;text-decoration:none}
table{border-collapse:collapse;display:block;max-width:100%;overflow:auto;width:max-content;margin:0 0 16px}
td,th{border:1px solid #d1d9e0;padding:6px 13px}tr:nth-child(2n){background:#f6f8fa}
code{background:#818b981f;border-radius:6px;padding:.2em .4em;font-size:85%;font-family:Consolas,monospace}
pre{background:#f6f8fa;border-radius:6px;padding:16px;overflow:auto}pre code{background:none;padding:0}
details{margin:0 0 16px}summary{cursor:pointer}li{margin:.25em 0}"""


def markdown_html(path: Path) -> str:
    from markdown_it import MarkdownIt
    text = re.sub(r"\A---\n.*?\n---\n", "", path.read_text(encoding="utf-8"), flags=re.S)
    body = MarkdownIt("commonmark", {"html": True}).enable(["table", "strikethrough"]).render(text)
    body = re.sub(r"<h([23])>(.*?)</h\1>", lambda m: f'<h{m[1]} id="{re.sub(r"[^a-z0-9 -]", "", re.sub("<.*?>", "", m[2]).lower()).replace(" ", "-")}">{m[2]}</h{m[1]}>', body)
    return (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
            f'<title>{path.name}</title><style>{CSS}</style></head><body><main>{body}</main></body></html>')


def full_page(page, width: int):
    """The whole page as one image. Chrome repeats the top of pages taller than 16,384 px, so take it in pieces."""
    from PIL import Image
    height, step = page.evaluate("document.documentElement.scrollHeight"), 4000
    page.set_viewport_size({"width": width, "height": step})
    page.wait_for_timeout(500)
    img, y = Image.new("RGB", (width, height), "white"), 0
    while y < height:
        page.evaluate(f"window.scrollTo(0,{y})")
        page.wait_for_timeout(250)
        at = round(page.evaluate("window.scrollY"))
        img.paste(Image.open(io.BytesIO(page.screenshot())).convert("RGB"), (0, at))
        y += step
    return img


def shoot(name: str, source: str, pw, chrome: str) -> list[Path]:
    made, tmp = [], None
    if not source.startswith("http"):
        p = Path(source).resolve()
        if p.suffix == ".md":
            tmp = p.with_name(f"_preview_{name}.html")
            tmp.write_text(markdown_html(p), encoding="utf-8")
            p = tmp
        source = p.as_uri()
    browser = pw.chromium.launch(executable_path=chrome)
    try:
        for w in WIDTHS:
            page = browser.new_context(viewport={"width": w, "height": 900}, device_scale_factor=1).new_page()
            page.goto(source, wait_until="load", timeout=90000)
            page.wait_for_timeout(2500)
            for img in page.locator("main img, .prose img, article img, body img").all():
                try:
                    img.scroll_into_view_if_needed(timeout=800)
                except Exception:  # hidden in a closed block
                    pass
            page.evaluate("window.scrollTo(0,0)")
            page.wait_for_timeout(800)
            broken = page.evaluate("[...document.images].filter(i=>i.complete&&!i.naturalWidth&&i.getClientRects().length).map(i=>i.src)")
            wide = page.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth")
            out, top = OUT / f"{name}_{w}.png", OUT / f"{name}_{w}_top.png"
            page.screenshot(path=str(top))
            full_page(page, w).save(out, optimize=True)
            made += [out, top]
            print(f"{made[-2].relative_to(ROOT).as_posix()}  {made[-2].stat().st_size:,} bytes  sideways scroll {wide} px  broken images {broken}")
    finally:
        browser.close()
        if tmp:
            tmp.unlink()
    return made


def main(argv: list[str]) -> int:
    from playwright.sync_api import sync_playwright
    from build_card_figures import CHROME
    if not argv or len(argv) % 2:
        raise SystemExit(__doc__)
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        for name, source in zip(argv[::2], argv[1::2]):
            shoot(name, source, pw, CHROME[0])
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
