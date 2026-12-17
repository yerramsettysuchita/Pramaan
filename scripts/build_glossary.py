"""Extract the 30,418 common ingredient names from the EU glossary PDF (Implementing Decision (EU) 2025/1175).

Needs the `pdftotext` tool (poppler). Output: data/interim/glossary_2025_1175.json  {entry_number: name}
Run from the project root:  python scripts/build_glossary.py
"""
import json, re, shutil, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "data/raw/eu_glossary/OJ_L_202501175_EN_TXT.pdf"
OUT = ROOT / "data/interim/glossary_2025_1175.json"
EXPECTED = 30418  # official count of entries in the annex

def main():
    if not shutil.which("pdftotext"):
        sys.exit("pdftotext not found. Install poppler (see README, step 3), or use the JSON already in data/interim.")
    text = subprocess.run(["pdftotext", "-layout", str(PDF), "-"], capture_output=True, text=True, check=True).stdout
    text = text[text.find("GLOSSARY OF COMMON INGREDIENT NAMES"):]
    entries, cur = {}, None
    for line in text.split("\n"):
        if re.search(r"Official Journal|ELI: http|^\s*EN\s*$|^\s*\d+/\d+\s*$", line):
            continue  # page headers and footers
        m = re.match(r"^\s{4,20}(\d{1,5})\s{3,}(\S.*)$", line)
        if m and (cur is None or int(m.group(1)) == cur + 1):
            cur = int(m.group(1)); entries[cur] = m.group(2).strip()
        elif cur and line.strip() and re.match(r"^\s{15,}\S", line):
            entries[cur] += " " + line.strip()  # a long name continues on the next line
    missing = [i for i in range(1, EXPECTED + 1) if i not in entries]
    OUT.write_text(json.dumps(entries, ensure_ascii=False, indent=0))
    print(f"entries {len(entries)} / expected {EXPECTED} · missing {len(missing)} -> {OUT.relative_to(ROOT)}")
    if len(entries) != EXPECTED or missing:
        sys.exit("COUNT MISMATCH: check the PDF version")

if __name__ == "__main__":
    main()
