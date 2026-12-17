"""Draw the figures of the cards, the README and the results notebook into docs/assets/.

Usage: python scripts/build_card_figures.py            (needs: playwright with Google Chrome, Node for mermaid-cli, pillow)

Every number is read from a results file by Fig.value(); docs/assets/figure_data.json records, for each figure, the shown
text, the raw value, the source file and the JSON path, plus the caption and the alt text the cards use
(pramaan.fill, placeholders fig.<name>.title|caption|alt and fig.<name>.value.<key>). tests/test_card_figures.py
re-reads each value from its source. A title that states a comparison is checked against the numbers first (claim()).
Font: Inter 4.1 (SIL OFL), read from .venv/share/fonts-inter/ and not released as a file; the script stops if it is not used.
pipeline.png is drawn by mermaid-cli (npx) from pipeline.mmd, which this script writes with the numbers filled in.
"""
from __future__ import annotations

import base64
import csv
import hashlib
import html
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pramaan import certify_text  # noqa: E402

OUT = ROOT / "docs" / "assets"
DATA = OUT / "figure_data.json"
FONT = ROOT / ".venv" / "share" / "fonts-inter" / "InterVariable.woff2"
FONT_SHA = "693b77d4f32ee9b8bfc995589b5fad5e99adf2832738661f5402f9978429a8e3"          # Inter 4.1, rsms/inter release
MERMAID = "@mermaid-js/mermaid-cli@12.2.0"
CHROME = [p for p in ("C:/Program Files/Google/Chrome/Application/chrome.exe", "/usr/bin/google-chrome") if Path(p).exists()]

INK, NAVY, SOFT = "#111B31", "#193D56", "#4C6579"             # text, headings, secondary text
TEAL, GREY, GREY2 = "#177D79", "#C2CFD8", "#8FA5B3"           # released adapters, prompting baselines, unreleased adapters
BG, LINE = "#F6FAFC", "#CEDFE7"

# name -> (file in the project, path in the released datasets)
SOURCES = {
    "test": ("results/fp32_checked/analysis_test.json", "results/analysis_test.json"),
    "val_multi": ("results/fp32_checked/analysis_val_multi.json", "results/analysis_val_multi.json"),
    "paired_extra": ("results/posthoc/paired_extra.json", "results/posthoc/paired_extra.json"),
    "runs": ("docs/ADAPTION_RUNS.json", "docs/ADAPTION_RUNS.md"),
    "funnel": ("docs/certification_funnel.json", "results/certification_funnel.json"),
    "try": ("results/try_run/try_results.json", "results/try_run/try_results.json"),
    "rules": ("data/interim/rules_eu_v1.csv", "data/interim/rules_eu_v1.csv"),
    "val": ("results/fp32_checked/analysis_val.json", "results/analysis_val.json"),
    "val_items": ("data/processed/val_v1.jsonl", "data/processed/val_v1.jsonl"),
    "val_multi_items": ("data/processed/val_multi_v1.jsonl", "data/processed/val_multi_v1.jsonl"),
}
ARMS = {"E0": "base model", "E0-3shot": "3 examples", "E1": "with rule rows", "S0": "seed rows", "E2": "uncertified",
        "E3": "certified", "E4": "with fr, hi, te", "E5": "with rule rows"}
RELEASED = ("E3", "E4", "E5")
LANGS = {"en": "English", "fr": "French", "hi": "Hindi", "te": "Telugu"}

FORMATS = {"pct": lambda v: f"{100 * v:.1f}%", "int": lambda v: f"{v:,}", "rate4": lambda v: f"{v:.4f}", "rho": lambda v: f"{v:+.1f}",
           "ci": lambda v: f"[{100 * v[1]:.1f}, {100 * v[2]:.1f}]", "pp": lambda v: f"{100 * v[0]:+.1f} pp",
           "ppci": lambda v: f"[{100 * v[1]:+.1f}, {100 * v[2]:+.1f}]", "text": str}
esc = html.escape
_cache: dict = {}


def load(src: str):
    if src not in _cache:
        raw = (ROOT / SOURCES[src][0]).read_bytes()
        text = raw.decode("utf-8-sig")
        _cache[src] = (list(csv.DictReader(io.StringIO(text))) if src == "rules" else
                       [json.loads(l) for l in text.splitlines()] if SOURCES[src][0].endswith(".jsonl") else json.loads(text))
    return _cache[src]


def dig(src: str, path: list):
    """One value. ["count"] counts the rows of a CSV source, ["count", column, value] those with this value."""
    d = load(src)
    if path[0] == "count":
        return len([r for r in d if len(path) == 1 or r[path[1]] == path[2]])
    for k in path:
        d = d[k]
    return d


class Fig:
    def __init__(self, name: str, width: int, height: int):
        self.name, self.w, self.h, self.values = name, width, height, {}
        self.title = self.caption = self.alt = ""

    def value(self, key: str, src: str, *paths: list, fmt: str = "pct") -> str:
        """The formatted text. Several paths are added up. Records where the number comes from."""
        vs = [dig(src, p) for p in paths]
        v = vs[0] if len(vs) == 1 else sum(vs)
        self.values[key] = {"shown": FORMATS[fmt](v), "value": v, "format": fmt, "source": src, "paths": list(paths)}
        return self.values[key]["shown"]

    def raw(self, key: str):
        return self.values[key]["value"]

    def s(self, key: str) -> str:
        return self.values[key]["shown"]


def claim(ok: bool, text: str) -> str:
    if not ok:
        raise SystemExit(f"the data no longer supports this statement: {text}")
    return text


def arm(*tail):
    return ["arms", *tail]


def n_test(f: Fig) -> str:
    return f.value("n", "test", arm("E5", "summary", "n"), fmt="int")


# --------------------------------------------------------------------------- page frame

CSS = f"""
@font-face {{ font-family: Inter; src: url(data:font/woff2;base64,__FONT__) format('woff2'); font-weight: 100 900; }}
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
html, body {{ background: transparent; }}
body {{ font: 400 15px/20px Inter; color: {INK}; letter-spacing: -0.011em; }}
#fig {{ background: {BG}; border: 1px solid {LINE}; border-radius: 12px; padding: 24px 32px 16px; display: flex; flex-direction: column; overflow: hidden; }}
h1 {{ font-size: 22px; line-height: 28px; font-weight: 600; letter-spacing: -0.02em; color: {INK}; }}
.sub {{ color: {SOFT}; margin-top: 4px; }}
.plot {{ flex: 1; position: relative; margin-top: 16px; }}
.src {{ font-size: 13px; line-height: 16px; color: {SOFT}; margin-top: 8px; }}
.l {{ font-size: 17px; line-height: 24px; }} b {{ font-weight: 600; }} .m {{ font-size: 15px; }} .x {{ font-size: 13px; line-height: 16px; color: {SOFT}; }}
.s {{ color: {SOFT}; }}
.a {{ position: absolute; white-space: nowrap; }}
.card {{ background: #fff; border: 1px solid {LINE}; border-radius: 12px; padding: 12px 16px; }}
.n {{ font-size: 32px; line-height: 40px; font-weight: 600; letter-spacing: -0.025em; color: {TEAL}; }}
"""


def frame(f: Fig, plot: str, sub: str = "", src: str = "") -> str:
    return (f"<div id='fig' style='width:{f.w}px;height:{f.h}px'><h1>{esc(f.title)}</h1>" + (f"<div class='sub'>{sub}</div>" if sub else "")
            + f"<div class='plot'>{plot}</div><div class='src'>{src}</div></div>")


def at(x, y, inner, cls="", style="", anchor="l"):
    tx = {"l": "0", "m": "-50%", "r": "-100%"}[anchor]
    return f"<div class='a {cls}' style='left:{x:.1f}px;top:{y:.1f}px;transform:translateX({tx});{style}'>{inner}</div>"


def rect(x, y, w, h, color, r="0"):
    return f"<div class='a' style='left:{x:.1f}px;top:{y:.1f}px;width:{w:.1f}px;height:{h:.1f}px;background:{color};border-radius:{r}'></div>"


def whisker(x0, x1, y, size=10, color=INK):
    return rect(x0, y - 1, x1 - x0, 2, color) + rect(x0 - 1, y - size / 2, 2, size, color) + rect(x1 - 1, y - size / 2, 2, size, color)


def color_of(a):
    return TEAL if a in RELEASED else GREY2 if a in ("S0", "E2") else GREY


# --------------------------------------------------------------------------- figures

def banner_body(f: Fig, tag: str, cards: str, foot: str) -> str:
    return (f"<div id='fig' style='width:{f.w}px;height:{f.h}px;justify-content:space-between;padding:20px 32px 16px'><div>"
            f"<div style='font-size:32px;line-height:40px;font-weight:600;letter-spacing:-.03em'>{f.title}</div><div class='l' style='color:{NAVY}'>{tag}</div></div>"
            f"<div style='display:flex;gap:16px'>{cards}</div><div class='m s'>{foot}</div></div>")


def card(big: str, small: str, label: str) -> str:
    return f"<div class='card' style='flex:1;padding:8px 16px'><div class='n'>{big}</div><div class='l'>{label}</div>" + (f"<div class='x'>{small}</div>" if small else "") + "</div>"


def banner() -> tuple[Fig, str]:
    f = Fig("banner", 800, 250)
    f.title = "Pramaan"
    tag = "Proof-backed EU cosmetic ingredient checks with a 4B model"
    n, cards = n_test(f), ""
    for key, label in (("exact_accuracy", "exact answers"), ("flag_f1", "flag F1"), ("hallucinated_rate", "ingredients not in the list")):
        v = f.value(f"E5.{key}", "test", arm("E5", "summary", key))
        cards += card(v, "95% interval " + f.value(f"E5.{key}.ci", "test", arm("E5", "bootstrap", key), fmt="ci"), label)
    f.caption = (f"Adapter E5 on test_v1, n = {n}. E5 reads the matching EU rule rows before each question. The last number is the share of ingredients named in the answers "
                 "that are not in the input list. Source `results/analysis_test.json`.")
    f.alt = (f"Pramaan. {tag}. On {n} test items adapter E5 gives {f.s('E5.exact_accuracy')} exact answers and {f.s('E5.flag_f1')} flag F1, and "
             f"{f.s('E5.hallucinated_rate')} of the ingredients it names are not in the list.")
    return f, banner_body(f, tag, cards, f"Adapter E5 on {n} test items. It reads the matching EU rule rows before each question.")


def banner_dataset() -> tuple[Fig, str]:
    f = Fig("banner_dataset", 800, 250)
    f.title = "Pramaan data"
    tag = "EU cosmetic rules, frozen test questions and certified training rows"
    items = ((f.value("rules", "rules", ["count"], fmt="int"), "EU annex rules"), (n_test(f), "frozen test items"),
             (f.value("e4_rows", "funnel", ["training_sets", "e4_train", "rows"], fmt="int"), "certified training rows"))
    f.caption = ("The rule table, the test set and the largest training set. Sources `data/interim/rules_eu_v1.csv`, `results/analysis_test.json` and "
                 "`results/certification_funnel.json`.")
    f.alt = f"Pramaan data. {tag}. " + ", ".join(f"{v} {l}" for v, l in items) + "."
    return f, banner_body(f, tag, "".join(card(v, "", l) for v, l in items), "English, French, Hindi and Telugu. Every gold answer is computed from the legal text.")


def results_test() -> tuple[Fig, str]:
    f = Fig("results_test", 800, 450)
    n = n_test(f)
    for a in ARMS:
        for m in ("exact_accuracy", "flag_f1"):
            f.value(f"{a}.{m}", "test", arm(a, "summary", m))
            f.value(f"{a}.{m}.ci", "test", arm(a, "bootstrap", m), fmt="ci")
    top = all(f.raw(f"E5.{m}") == max(f.raw(f"{a}.{m}") for a in ARMS) for m in ("exact_accuracy", "flag_f1"))
    f.title = claim(top, f"Trained with rule rows, E5 answers {f.s('E5.exact_accuracy')} of items exactly")
    claim(f.raw("S0.exact_accuracy") > f.raw("E3.exact_accuracy"), "S0 above E3")
    f.caption = (f"All eight arms on test_v1 with 95% intervals, n = {n}. The untrained model with the same rule rows (E1) reaches {f.s('E1.exact_accuracy')}, "
                 f"and the plain seed rows (S0) beat the certified rows (E3), {f.s('S0.exact_accuracy')} to {f.s('E3.exact_accuracy')}. Source `results/analysis_test.json`.")
    f.alt = "Bar chart of exact answers and flag F1 on test_v1. " + "; ".join(f"{a} {f.s(a + '.exact_accuracy')} and {f.s(a + '.flag_f1')}" for a in ARMS) + "."
    p, y, rh, bar_w = "", 28, 32, 168
    y0, panels = y, ((216, "exact_accuracy", "Exact answers", 0.30, (0, .1, .2, .3)), (488, "flag_f1", "Flag F1", 1.0, (0, .5, 1)))
    for x, _, name, _, _ in panels:
        p += at(x, 0, f"<b>{name}</b>", "l")
    for a, d in ARMS.items():
        if a in ("S0", "E3"):
            y += 8
        p += at(0, y + 2, f"<b>{a}</b> <span class='m s'>{d}</span>", "l")
        for x, m, _, mx, _ in panels:
            v, (_, lo, hi), k = f.raw(f"{a}.{m}"), f.raw(f"{a}.{m}.ci"), bar_w / mx
            p += rect(x, y + 4, v * k, 20, color_of(a), "0 4px 4px 0") + whisker(x + lo * k, x + hi * k, y + 14)
            p += at(x + hi * k + 8, y + 2, f"<b>{f.s(f'{a}.{m}')}</b>", "l")
        y += rh
    for x, _, _, mx, ticks in panels:
        p += rect(x - 1, y0, 1, y - y0, SOFT) + "".join(at(x + bar_w * t / mx, y + 2, f"{100 * t:.0f}%", "x", anchor="m" if t else "l") for t in ticks)
    return f, frame(f, p, "Teal bars are our released adapters. Grey bars are prompting baselines and unreleased adapters.",
                    f"test_v1, n = {n}. Whiskers are 95% intervals, and the two scales differ. results/analysis_test.json")


PAIRS = (("E5", "E0-3shot", "against three worked examples", "x"), ("E5", "E1", "trained against untrained, both with rule rows", "t"),
         ("E4", "E0-3shot", "against three worked examples", "x"), ("E4", "S0", "against plain seed rows", "x"),
         ("E3", "S0", "certified against plain seed rows", "t"), ("E3", "E2", "certified against uncertified rows", "t"))


def paired_test() -> tuple[Fig, str]:
    f = Fig("paired_test", 800, 450)
    n, rows = n_test(f), []
    for a, b, d, s in PAIRS:
        k = f"{a}-{b}"
        src, path = ("test", ["paired", k, "exact_accuracy"]) if s == "t" else ("paired_extra", ["splits", "test", "pairs", k, "metrics", "exact_accuracy"])
        f.value(k, src, path, fmt="pp")
        f.value(k + ".ci", src, path, fmt="ppci")
        _, lo, hi = f.raw(k)
        rows.append((a, b, d + (" (post-hoc)" if s == "x" else ""), k, "clear gain" if lo > 0 else "clear loss" if hi < 0 else "no clear difference"))
    res = {r[3]: r[4] for r in rows}
    f.title = claim(res["E5-E0-3shot"] == res["E5-E1"] == "clear gain" and res["E3-S0"] == "clear loss" and res["E4-S0"] == "no clear difference",
                    "E5 gains clearly, while E3 falls below the plain seed rows")
    claim(list(res.values()).count("clear gain") == 4, "four clear gains")
    f.caption = (f"Paired differences in exact answers with 95% intervals, n = {n}. Four differences are clear gains, E4 minus S0 is not clear ({f.s('E4-S0')} {f.s('E4-S0.ci')}), "
                 f"and E3 minus S0 is a clear loss ({f.s('E3-S0')} {f.s('E3-S0.ci')}). Sources `results/analysis_test.json` and `results/posthoc/paired_extra.json`.")
    f.alt = "Forest plot of paired differences in exact answers. " + "; ".join(f"{a} minus {b} {f.s(k)} ({f.s(k + '.ci')[1:-1].replace(', ', ' to ')}), {r}" for a, b, _, k, r in rows) + "."
    x0, w, lo_, hi_, rh = 304, 232, -0.08, 0.18, 49
    sx = lambda v: x0 + w * (v - lo_) / (hi_ - lo_)
    p = rect(sx(0) - 1, 0, 2, rh * len(rows), NAVY)
    for i, (a, b, d, k, r) in enumerate(rows):
        y, (v, lo, hi) = rh * i, f.raw(k)
        if i:
            p += rect(0, y, 736, 1, LINE)
        p += at(0, y + 3, f"<b>{a} minus {b}</b>", "l") + at(0, y + 26, d, "x")
        p += rect(sx(lo), y + 22, sx(hi) - sx(lo), 4, TEAL, "2px") + rect(sx(v) - 7, y + 17, 14, 14, TEAL, "7px")
        p += at(552, y + 3, f"<b>{f.s(k)}</b> <span class='m s'>{f.s(k + '.ci')}</span>", "l") + at(552, y + 26, r, "x", f"color:{INK}")
    p += "".join(at(sx(t), rh * len(rows) + 4, "0" if t == 0 else f"{100 * t:+.0f}", "x", anchor="m") for t in (-0.05, 0, 0.05, 0.10, 0.15))
    return f, frame(f, p, "Difference in exact answers, in percentage points. Right of the line favours the first arm.",
                    f"test_v1, n = {n}, 95% intervals. results/analysis_test.json, results/posthoc/paired_extra.json")


def languages() -> tuple[Fig, str]:
    f = Fig("languages", 800, 450)
    arms = ("E0-3shot", "E3", "E4")
    for l in LANGS:
        f.value(f"n.{l}", "val_multi", arm("E4", "groups", "lang", l, "n"), fmt="int")
        for a in arms:
            f.value(f"{a}.{l}", "val_multi", arm(a, "groups", "lang", l, "exact_accuracy"))
    n = f.value("n", "val_multi", arm("E4", "summary", "n"), fmt="int")
    path = ["splits", "val_multi", "pairs", "E4-E0-3shot", "metrics", "exact_accuracy"]
    d, c = f.value("E4-E0-3shot", "paired_extra", path, fmt="pp"), f.value("E4-E0-3shot.ci", "paired_extra", path, fmt="ppci")
    ok = all(f.raw(f"E4.{l}") > f.raw(f"{a}.{l}") for l in LANGS for a in ("E0-3shot", "E3")) and all(f.raw(f"E3.{l}") < 0.6 * f.raw("E3.en") for l in ("fr", "hi", "te"))
    f.title = claim(ok, "E4 leads in all four languages, and E3 drops outside English")
    claim(f.raw("E4-E0-3shot")[1] < 0 < f.raw("E4-E0-3shot")[2], "E4's lead over E0-3shot is not clear")
    f.caption = (f"Exact answers on val_multi_v1, n = {n}. E4's lead over E0-3shot is not a clear gain, {d} {c} over all items (post-hoc). "
                 "Sources `results/analysis_val_multi.json` and `results/posthoc/paired_extra.json`.")
    f.alt = "Bar chart of exact answers by language. " + "; ".join(f"{LANGS[l]} " + ", ".join(f"{a} {f.s(f'{a}.{l}')}" for a in arms) for l in LANGS) + "."
    base, k = 252, 220 / 0.17
    p = rect(0, base, 736, 1, SOFT)
    for gi, l in enumerate(LANGS):
        gx = gi * 188
        for ai, a in enumerate(arms):
            x, v = gx + ai * 58, f.raw(f"{a}.{l}")
            p += rect(x + 4, base - v * k, 48, v * k, color_of(a), "4px 4px 0 0")
            p += at(x + 28, base - v * k - 24, f"<b>{f.s(f'{a}.{l}')}</b>", "l", "letter-spacing:-.03em", anchor="m")
            p += at(x + 28, base + 6, a, "x", f"letter-spacing:-.02em;color:{INK}", anchor="m")
        p += at(gx + 86, base + 28, f"<b>{LANGS[l]}</b> <span class='x'>n = {f.s(f'n.{l}')}</span>", "l", anchor="m")
    return f, frame(f, p, f"E4's lead over the untrained E0-3shot is not a clear gain, {d} {c} over all items (post-hoc).",
                    f"Exact answers, val_multi_v1, n = {n}. No interval was computed per language. results/analysis_val_multi.json")


def spearman(xs, ys):
    if len(set(xs)) < len(xs) or len(set(ys)) < len(ys):
        raise SystemExit("ties in the rank correlation")
    rank = lambda v: [sorted(v).index(x) + 1 for x in v]
    d, n = sum((a - b) ** 2 for a, b in zip(rank(xs), rank(ys))), len(xs)
    return 1 - 6 * d / (n * (n * n - 1))


def winrate() -> tuple[Fig, str]:
    f = Fig("winrate_vs_accuracy", 800, 450)
    runs, arms = load("runs"), ("S0", "E2", "E3", "E4", "E5")
    by_id = {r["id"]: i for i, r in enumerate(runs["runs"])}
    idx = {m["arm"]: by_id[m["run_id"]] for m in runs["mapping"] if m["arm"]}
    n = n_test(f)
    for a in arms:
        f.value(f"{a}.win", "runs", ["runs", idx[a], "best_win_rate"], fmt="rate4")
        f.value(f"{a}.exact", "test", arm(a, "summary", "exact_accuracy"))
        f.value(f"{a}.exact.ci", "test", arm(a, "bootstrap", "exact_accuracy"), fmt="ci")
    win, ex = (lambda a: f.raw(f"{a}.win")), (lambda a: f.raw(f"{a}.exact"))
    rho = spearman([win(a) for a in arms], [ex(a) for a in arms])
    f.values["rho"] = {"shown": FORMATS["rho"](rho), "value": rho, "format": "rho", "derived": "Spearman rank correlation of <arm>.win and <arm>.exact"}
    f.title = claim(rho < 0 and min(arms, key=win) == max(arms, key=ex) == "E5" and max(arms, key=win) == min(arms, key=ex) == "E2",
                    "The adapter with the lowest win rate gives the most exact answers")
    f.caption = (f"Adaption's best win rate against exact answers on test_v1, n = {n}. Spearman rank correlation {f.s('rho')} over five adapters, descriptive only. "
                 "The win rate compares each adapter with the base model on evaluations derived from its training set, and its judge is not documented. "
                 "Sources `docs/ADAPTION_RUNS.md` and `results/analysis_test.json`.")
    f.alt = "Scatter plot of Adaption best win rate against exact answers on test_v1. " + "; ".join(f"{a} {f.s(a + '.win')} and {f.s(a + '.exact')}" for a in arms) + "."
    x0, w, h = 48, 640, 264
    sx, sy = (lambda v: x0 + w * v / 0.8), (lambda v: h * (1 - v / 0.30))
    p = rect(x0, h, w + 40, 1, SOFT) + rect(x0, 0, 1, h, SOFT)
    p += "".join(at(x0 - 8, sy(t) - 8, f"{100 * t:.0f}%", "x", anchor="r") for t in (0, .1, .2, .3))
    p += "".join(at(sx(t), h + 6, f"{t:.1f}", "x", anchor="m") for t in (0, .2, .4, .6, .8))
    p += at(x0 + w / 2, h + 24, "Adaption best win rate", "m s", anchor="m") + at(x0 + 12, -4, "Exact answers on test_v1", "m s")
    for a in arms:
        x, y, (_, lo, hi), c = sx(win(a)), sy(ex(a)), f.raw(f"{a}.exact.ci"), color_of(a)
        left = a in ("E3", "E2")
        p += rect(x - 1, sy(hi), 2, sy(lo) - sy(hi), INK) + rect(x - 8, y - 8, 16, 16, c, "8px")
        p += at(x + (-16 if left else 16), y - (42 if a == "E2" else 20), f"<b>{a} {f.s(a + '.exact')}</b><br><span class='m s'>win rate {f.s(a + '.win')}</span>", "l",
                f"line-height:20px;text-align:{'right' if left else 'left'}", anchor="r" if left else "l")
    return f, frame(f, p, f"Five adapters, rank correlation {f.s('rho')}, descriptive only. The two numbers measure different things.",
                    f"test_v1, n = {n}. Whiskers are 95% intervals. docs/ADAPTION_RUNS.md, results/analysis_test.json")


def funnel() -> tuple[Fig, str]:
    f = Fig("funnel", 800, 450)
    by = lambda b, what: [["batches", b, "by_lang", l, *what] for l in load("funnel")["batches"][b]["by_lang"]]
    for b, k in (("seed v2", "v2"), ("seed v3-extra", "v3")):
        f.value(f"{k}.rows", "funnel", *by(b, ["adaption_rows"]), fmt="int")
        for d in ("keep", "repair", "drop"):
            f.value(f"{k}.{d}", "funnel", *by(b, ["decision", d]), fmt="int")
    ev = ["e4_translation_evidence", "e4_rows"]
    ls = list(dig("runs", ev))
    for k, name in (("rows", "rows"), ("keep", "kept"), ("repair", "repaired")):
        f.value(f"e4.{k}", "runs", *[[*ev, l, name] for l in ls], fmt="int")
    kept, rows = (f.value(k, "funnel", *by("seed v2", w), *by("seed v3-extra", w), fmt="int") for k, w in (("kept", ["decision", "keep"]), ("rows", ["adaption_rows"])))
    f.title = claim(all(f.raw(f"{k}.repair") > 0.9 * f.raw(f"{k}.rows") for k in ("v2", "v3", "e4")), f"The verifier kept only {kept} of {rows} Adaption answers unchanged")
    claim(all(x == 1000 for x in (dig("funnel", p) for p in by("seed v2", ["adaption_rows"])))
          and f.raw("e4.rows") == sum(dig("funnel", ["batches", "seed v2", "by_lang", l, "used_in", "e4_train"]) for l in ls), "the row descriptions of the funnel")
    f.caption = (f"What certification did to Adaption's output. Seed v2 kept {f.s('v2.keep')}, repaired {f.s('v2.repair')} and dropped {f.s('v2.drop')} of {f.s('v2.rows')} rows. "
                 f"Of the {f.s('e4.rows')} translated rows in E4, {f.s('e4.keep')} kept Adaption's answer and {f.s('e4.repair')} were repaired. "
                 "Sources `results/certification_funnel.json` and `docs/ADAPTION_RUNS.md`.")
    f.alt = (f"Stacked bars of certification decisions. Seed v2, {f.s('v2.keep')} kept, {f.s('v2.repair')} repaired, {f.s('v2.drop')} dropped; seed v3-extra, {f.s('v3.keep')} kept, "
             f"{f.s('v3.repair')} repaired, {f.s('v3.drop')} dropped; translated rows in E4, {f.s('e4.keep')} kept, {f.s('e4.repair')} repaired.")
    p = ""
    for i, (k, name, d) in enumerate((("v2", "Seed v2", "rows, 1,000 questions in four languages"), ("v3", "Seed v3-extra", "rows, extra English questions"),
                                      ("e4", "E4's translated rows", "rows, the French, Hindi and Telugu part of seed v2"))):
        y, total, x = i * 104, f.raw(f"{k}.rows"), 0
        p += at(0, y, f"<b>{name}</b> <span class='m s'>{f.s(k + '.rows')} {d}</span>", "l")
        for d2, c in (("keep", TEAL), ("repair", GREY2), ("drop", NAVY)):
            if f"{k}.{d2}" in f.values:
                wd = 736 * f.raw(f"{k}.{d2}") / total
                p += rect(x, y + 28, wd - 2, 24, c, "4px")
                x += wd
        p += at(0, y + 54, f"<b style='color:{TEAL}'>{f.s(k + '.keep')}</b> kept", "l") + at(368, y + 54, f"<b>{f.s(k + '.repair')}</b> repaired", "l", anchor="m")
        if f"{k}.drop" in f.values:
            p += at(736, y + 54, f"<b>{f.s(k + '.drop')}</b> dropped", "l", anchor="r")
    return f, frame(f, p, "Repaired means that the verifier's verdict and our template text replaced the whole answer.",
                    "Bars show shares of each row count. results/certification_funnel.json, docs/ADAPTION_RUNS.md")


def example() -> tuple[Fig, str]:
    f = Fig("example", 800, 450)
    r = load("try")[0]
    inci = f.value("inci", "try", [0, "item", "inci_text"], fmt="text")
    f.value("model_text", "try", [0, "model_text"], fmt="text")
    model = json.loads(r["model_text"].split("<verdict>")[1].split("</verdict>")[0])
    res = certify_text.certify_answer(r["model_text"], r["item"])
    need, = res["needs_check"]
    good = [c for c in res["claims"] if c[3] is None]
    bad = [c for c in res["claims"] if c[3] and c[1] != need["inci"]]
    f.values["groups"] = {"shown": f"{len(good)} / 1 / {len(bad)}", "value": [len(good), 1, len(bad)], "format": "text",
                          "derived": "confirmed / needs a check / rejected, pramaan.certify_text.certify_answer on the stored answer"}
    claim(len(good) == 2 and not bad and need["claimed"] == "not_allowed" and "entry 14 in Annex III" in need["exception"], "the hydroquinone example")
    f.title = "The verifier confirms two claims and asks a person about the third"
    f.caption = ("One real answer from E5 on a Kaggle GPU, 17 Dec 2026, n = 1. E5 is right that hydroquinone is not allowed in a face cream. The verifier does not read the product "
                 "context, so it cannot rule out the exception for nail systems and leaves the claim open. Source `results/try_run/try_results.json`.")
    f.alt = ("Worked example, a leave-on face cream with hydroquinone. E5 says hydroquinone is not allowed, phenoxyethanol needs a limit check and linalool must be declared. "
             "The verifier confirms phenoxyethanol and linalool, sends hydroquinone to a person because of an exception for nail systems, and rejects nothing.")
    say = {"not_allowed": "not allowed", "check_limit": "check the limit"}
    row = lambda a, b: f"<div style='margin-top:12px'><div class='l'><b>{esc(a.capitalize())}</b></div><div class='m s'>{esc(b)}</div></div>"
    left = ("<div class='card' style='width:280px;height:100%;padding:16px'><div class='l'><b>E5 answers</b></div>"
            f"<div class='m s' style='margin-top:4px'>Leave-on face cream with {esc(', '.join(x.strip().lower() for x in inci.split(',')))}</div>"
            f"<div style='height:1px;background:{LINE};margin-top:12px'></div>"
            + "".join(row(x["inci"], f"{say[x['verdict']]}, {x['rule_id']}") for x in model["flags"]) + "".join(row(x, "declare on the label") for x in model["label_warnings"]) + "</div>")
    box = lambda t, n, b, flex, edge: (f"<div class='card' style='flex:{flex};padding:10px 16px'><div class='l'><span style='display:inline-block;width:10px;height:10px;border-radius:5px;background:{edge};margin-right:8px'></span><b>{t}</b> "
                                       f"<span class='m s'>{n} claim{'' if n == 1 else 's'}</span></div>{b}</div>")
    right = ("<div style='flex:1;display:flex;flex-direction:column;gap:12px'>"
             + box("Confirmed", len(good), f"<div class='m'>{esc(' and '.join(c[1].capitalize() for c in good))}</div>", "0 0 auto", TEAL)
             + box("Needs a check", 1, f"<div class='m' style='margin-top:4px'>{need['inci'].capitalize()}, {need['rule_id']}</div><div class='m s' style='margin-top:4px'>{esc(need['exception'])}</div>"
                   "<div class='m' style='margin-top:8px'>Entry 14 is for nail systems, so the ban does apply to a face cream. Never read this group as allowed.</div>", "1", NAVY)
             + box("Rejected", len(bad), "", "0 0 auto", GREY2) + "</div>")
    return f, frame(f, f"<div style='display:flex;gap:16px;height:100%'>{left}{right}</div>", "",
                    "One real E5 answer, Kaggle GPU, 17 Dec 2026, n = 1. results/try_run/try_results.json")


def pipeline_mmd(f: Fig) -> str:
    rules = f.value("rules", "rules", ["count"], fmt="int")
    return f"""%% Written by scripts/build_card_figures.py. The number of rules is the row count of data/interim/rules_eu_v1.csv.
block-beta
  columns 5
  law["<b>EU law</b><br/>Annexes II to VI"] table["<b>Rule table</b><br/>{rules} rules"] verifier["<b>Verifier</b><br/>built on rules"] space:2
  labels["<b>Real labels</b><br/>Open Beauty Facts"] adapt["<b>Adaptive Data</b><br/>enhance, translate"] cert["<b>Certification</b><br/>keep, repair, drop"] train["<b>AutoScientist</b><br/>LoRA, Qwen3.5-4B"] adapters["<b>Adapters</b><br/>E3, E4, E5"]
  answer["<b>Answer</b><br/>from an adapter"] check["<b>Verifier</b><br/>checks each claim"] confirmed["<b>Confirmed</b><br/>matches a rule"] open["<b>Needs a check</b><br/>a person decides"] rejected["<b>Rejected</b><br/>breaks a rule"]
  law --> table
  table --> verifier
  verifier --> cert
  labels --> adapt
  adapt --> cert
  cert --> train
  train --> adapters
  answer --> check
  check --> confirmed
  classDef box fill:#ffffff,stroke:{LINE},color:{INK},stroke-width:1px
  classDef rule fill:{NAVY},stroke:{NAVY},color:#ffffff
  classDef ours fill:{TEAL},stroke:{TEAL},color:#ffffff
  class law,table,labels,adapt,train,answer,confirmed,open,rejected box
  class verifier,cert,check rule
  class adapters ours
"""


def facts() -> Fig:
    """Numbers and example rows that the cards state in text and tables only; recorded and tested like the figures'."""
    f = Fig("facts", 0, 0)
    for s, src in (("val_v1", "val"), ("val_multi_v1", "val_multi"), ("test_v1", "test")):
        f.value(f"{s}.n", src, arm("E4", "summary", "n"), fmt="int")
        for t in ("T1", "T2", "T3", "T5"):
            f.value(f"{s}.{t}", src, arm("E4", "groups", "task", t, "n"), fmt="int")
    for s in ("s0_train", "e2_train", "e3_train", "e4_train", "e5_train"):
        f.value(f"{s}.n", "funnel", ["training_sets", s, "rows"], fmt="int")
        for t in ("T1", "T2", "T3", "T5"):
            f.value(f"{s}.{t}", "funnel", ["training_sets", s, "tasks", t], fmt="int")
    claim(len({tuple(f.s(f"{s}_train.{k}") for k in ("n", "T1", "T2", "T3", "T5")) for s in ("s0", "e2", "e3", "e5")}) == 1, "four training sets of one shape")
    for key, src, id_ in (("limit", "val_items", "val-T2-0099"), ("unknown", "val_items", "val-T5-0169"), ("telugu", "val_multi_items", "val-T2-0106-te")):
        i, = [i for i, r in enumerate(load(src)) if r["id"] == id_]
        f.value(f"{key}.prompt", src, [i, "prompt"], fmt="text")
        if load(src)[i]["gold"]["flags"]:
            f.value(f"{key}.verdict", src, [i, "gold", "flags", 0, "verdict"], fmt="text")
            f.value(f"{key}.rule", src, [i, "gold", "flags", 0, "rule_id"], fmt="text")
        else:
            f.value(f"{key}.name", src, [i, "gold", "cannot_verify", 0], fmt="text")
    claim(not any("|" in v["shown"] or "\n" in v["shown"] for v in f.values.values()), "values that fit a Markdown table")
    return f


def font_css() -> str:
    raw = FONT.read_bytes() if FONT.exists() else b""
    if hashlib.sha256(raw).hexdigest() != FONT_SHA:
        raise SystemExit(f"Inter 4.1 is not at {FONT}; stopping instead of using another font")
    return CSS.replace("__FONT__", base64.b64encode(raw).decode())


def pipeline(css: str) -> tuple[Fig, str]:
    f = Fig("pipeline", 800, 350)
    (OUT / "pipeline.mmd").write_text(pipeline_mmd(f), encoding="utf-8", newline="\n")
    f.title = "One verifier checks the training data and every answer"
    f.caption = (f"The pipeline. {f.s('rules')} rules from the EU annexes drive one verifier. It certifies the rows that Adaption's Adaptive Data enhanced and translated, and later it sorts each claim of an answer into "
                 "confirmed, needs a check or rejected. Source `docs/assets/pipeline.mmd`.")
    f.alt = (f"Pipeline diagram. EU Regulation 1223/2009 becomes a table of {f.s('rules')} rules and a verifier. Open Beauty Facts labels go through Adaption Adaptive Data, certification by the "
             "verifier and AutoScientist LoRA training on Qwen3.5-4B to give adapters E3, E4 and E5. Each answer is checked by the same verifier and its claims are confirmed, need a check or are rejected.")
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        (t / "p.json").write_text(json.dumps({"executablePath": CHROME[0], "headless": True}))
        (t / "c.json").write_text(json.dumps({"theme": "base", "themeVariables": {"fontFamily": "Inter", "fontSize": "15px", "lineColor": SOFT}, "block": {"padding": 14, "useMaxWidth": False}}))
        (t / "s.css").write_text(css + ".nodeLabel{font:400 17px/24px Inter!important;letter-spacing:-.02em} .nodeLabel b{font-weight:600;font-size:20px}")
        # mermaid measures the labels before Inter is applied: centre them on their box instead of clipping
        subprocess.run([shutil.which("npx"), "-y", MERMAID, "-p", str(t / "p.json"), "-c", str(t / "c.json"), "-C", str(t / "s.css"),
                        "-b", "transparent", "-i", str(OUT / "pipeline.mmd"), "-o", str(t / "o.svg")], check=True, env={**os.environ, "PUPPETEER_SKIP_DOWNLOAD": "1"},
                       capture_output=True, timeout=280)
        svg = (t / "o.svg").read_text(encoding="utf-8")
    return f, frame(f, f"<style>#mm svg{{overflow:visible;width:736px!important;height:100%!important;max-width:none!important}} #mm foreignObject{{overflow:visible}} #mm foreignObject>div{{display:flex!important;justify-content:center;width:100%;max-width:none!important}} #mm .node rect{{rx:12px;ry:12px}}</style>"
                    f"<div id='mm' style='position:absolute;inset:0;display:flex;align-items:center;justify-content:center'>{svg}</div>", "",
                    "Navy steps are the verifier, and teal is what we release. Diagram source docs/assets/pipeline.mmd")


FIGURES = (banner, banner_dataset, results_test, paired_test, languages, winrate, funnel, example)
OUTSIDE = """() => { const R = document.querySelector('#fig').getBoundingClientRect(), bad = [];
  for (const e of document.querySelectorAll('#fig *')) { if (!e.childElementCount && e.textContent.trim() && e.tagName !== 'style' && e.tagName !== 'STYLE') {
    const r = e.getBoundingClientRect(); if (r.left < R.left + 16 || r.right > R.right - 16 || r.top < R.top + 8 || r.bottom > R.bottom - 8) bad.push(e.textContent.slice(0, 60)); } }
  return bad; }"""


def main() -> int:
    from PIL import Image
    from playwright.sync_api import sync_playwright
    if not CHROME:
        raise SystemExit("Google Chrome was not found")
    OUT.mkdir(parents=True, exist_ok=True)
    css, out, failed = font_css(), {}, False
    with sync_playwright() as pw:
        br = pw.chromium.launch(executable_path=CHROME[0])
        for make in (*FIGURES, lambda: pipeline(css)):
            f, body = make()
            pg = br.new_page(viewport={"width": f.w, "height": f.h}, device_scale_factor=2)
            pg.set_content(f"<!DOCTYPE html><meta charset='utf-8'><style>{css}</style><body>{body}</body>")
            pg.evaluate("document.fonts.ready.then(() => 1)")
            if not pg.evaluate("[...document.fonts].some(x => x.family.replace(/\"/g, '') === 'Inter' && x.status === 'loaded')"):
                raise SystemExit(f"{f.name}: Inter was not loaded")
            outside = pg.evaluate(OUTSIDE)
            raw = pg.locator("#fig").screenshot(omit_background=True)
            pg.close()
            im, buf = Image.open(io.BytesIO(raw)).convert("RGBA"), io.BytesIO()
            im.save(buf, "PNG", optimize=True)
            png = OUT / f"{f.name}.png"
            png.write_bytes(buf.getvalue())
            out[f.name] = {"title": f.title, "caption": f.caption, "alt": f.alt, "png": png.name, "size": list(im.size),
                           "png_sha256": hashlib.sha256(buf.getvalue()).hexdigest(), "values": f.values}
            print(f"{png.name:26} {im.size} {png.stat().st_size / 1000:6.0f} kB" + (f"  OUTSIDE THE CARD: {outside}" if outside else ""))
            failed |= bool(outside)
        br.close()
    out["facts"] = {"values": facts().values}
    srcs = {s: {"file": a, "released_as": b, "sha256": hashlib.sha256((ROOT / a).read_bytes()).hexdigest()} for s, (a, b) in SOURCES.items()}
    DATA.write_text(json.dumps({"written_by": "scripts/build_card_figures.py", "sources": srcs, "figures": out}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
