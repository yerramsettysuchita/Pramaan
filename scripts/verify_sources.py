"""Check that every source file is present and unchanged (SHA-256 against data/SOURCES_MANIFEST.json).

Run from the project root:  python scripts/verify_sources.py
Expected last line:  ALL OK (12/12 files)
"""
import hashlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
manifest = json.loads((ROOT / "data/SOURCES_MANIFEST.json").read_text())
ok = 0
for rel, info in manifest["files"].items():
    p = ROOT / rel
    if not p.exists():
        print(f"MISSING   {rel}"); continue
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    if h != info["sha256"]:
        print(f"CHANGED   {rel}"); continue
    ok += 1; print(f"ok        {rel}")
n = len(manifest["files"])
print(f"{'ALL OK' if ok == n else 'PROBLEM'} ({ok}/{n} files)")
sys.exit(0 if ok == n else 1)
