"""Write _audit/translation_review.md: a native-speaker check sheet for val_multi_v1 (no API calls).

Usage: python scripts/write_translation_review.py
For te and hi separately: the kept items of that language in data/processed/val_multi_v1.jsonl, sorted by id,
sampled with random.Random(42).sample(ids, 10) (a fresh generator per language). Each row shows the English
prompt next to the translation, with an empty "Meaning correct (yes / no / note)" column.
Reads only val_multi_v1.jsonl (checked against its frozen SHA-256). Writes only the review file.
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pramaan.val_multi import VAL_MULTI_V1_SHA256  # noqa: E402

SRC = ROOT / "data" / "processed" / "val_multi_v1.jsonl"
OUT = ROOT / "_audit" / "translation_review.md"
SEED, N = 42, 10
LANG_NAMES = {"te": "Telugu", "hi": "Hindi"}


def cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\r", "").replace("\n", "<br>")


def sample(items: list[dict], lang: str) -> list[dict]:
    ids = sorted(i["id"] for i in items if i["lang"] == lang)
    picked = set(random.Random(SEED).sample(ids, N))
    return [i for i in sorted(items, key=lambda x: x["id"]) if i["id"] in picked]


def main() -> int:
    data = SRC.read_bytes()
    if hashlib.sha256(data).hexdigest() != VAL_MULTI_V1_SHA256:
        raise SystemExit("val_multi_v1.jsonl is not the frozen file")
    items = [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]
    lines = [
        "# val_multi_v1: translation review (native speaker)",
        "",
        f"Source: `data/processed/val_multi_v1.jsonl` (sha256 `{VAL_MULTI_V1_SHA256}`, frozen).",
        f"Sample: for each language separately, the kept items sorted by id, then `random.Random({SEED}).sample(ids, {N})`.",
        "Regenerate with `python scripts/write_translation_review.py`.",
        "",
        "Already checked automatically for every item shown here: each ingredient name from the item's INCI list "
        "appears in the translation exactly as written (Latin script), and each percentage appears exactly as "
        "written. Not checked by any program: whether the translation means the same as the English question.",
        "",
        "What to check: does the translation ask the same question as the English, with the same product type and "
        "the same request (flag prohibited or restricted ingredients, label declarations, names that cannot be "
        "verified, or a concentration limit)? Mark **yes**, **no**, or write a short note.",
        "",
    ]
    for lang in ("te", "hi"):
        rows = sample(items, lang)
        lines += [f"## {LANG_NAMES[lang]} ({lang}): {len(rows)} items", "",
                  "| # | Item | Task | English prompt | Translation | Meaning correct (yes / no / note) |",
                  "|---|---|---|---|---|---|"]
        for k, it in enumerate(rows, 1):
            lines.append(f"| {k} | `{it['id']}` | {it['task']} | {cell(it['prompt_en'])} | {cell(it['prompt'])} |  |")
        lines.append("")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")
    for lang in ("te", "hi"):
        print(f"  {lang}: {[i['id'] for i in sample(items, lang)]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
