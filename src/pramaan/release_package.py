"""The installable "pramaan" package for the releases: verifier, name resolver, rule table data and prompt builder.

package_entries(root, prefix) gives the release entries of one folder:
  <prefix>pramaan_verifier-<version>-py3-none-any.whl   install this one: pip install <path>
  <prefix>README.md, LICENSE, NOTICE, pyproject.toml
  <prefix>src/pramaan/...                                the same files, readable
The wheel is written here with the standard library (no build tool, no network): stored, not compressed, with fixed
timestamps, so the same sources always give the same bytes and the release checks can search it for secret values.

The modules are copied from src/pramaan unchanged, except one line of rules.py: ROOT points at the data bundled in the
package (pramaan/_data) instead of the repo. The replacement must match exactly once, else the build stops.
Not in the package: the evaluation engine, the training and Adaption code, the evaluation sets, and the E0-3shot
examples (they hold Open Beauty Facts prompts), so build_prompt(item, "E0-3shot") needs the full repo.
"""
from __future__ import annotations

import base64
import hashlib
import io
import zipfile
from pathlib import Path

DIST = "pramaan-verifier"
VERSION = "1.0.0"
WHEEL = f"{DIST.replace('-', '_')}-{VERSION}-py3-none-any.whl"
REQUIRES = ("pandas>=2.2", "pyarrow>=15")
REQUIRES_PYTHON = ">=3.10"
SUMMARY = "Checks cosmetic ingredient lists, and model answers about them, against Annexes II to VI of Regulation (EC) No 1223/2009"
MODULES = ("__init__.py", "rules.py", "verifier.py", "score.py", "eval_infer.py", "certify_text.py")
DATA = ("data/interim/rules_eu_v1.parquet", "data/interim/name_index_eu_v1.json",
        "data/interim/glossary_2025_1175.json", "data/curation/synonyms_v1.json", "data/curation/overrides_eu_v1.json")
ROOT_LINE = b"ROOT = Path(__file__).resolve().parents[2]"
PACKAGE_ROOT_LINE = b'ROOT = Path(__file__).resolve().parent / "_data"   # release package: the data ships inside it'

README = f'''# pramaan-verifier {VERSION}

The Pramaan rule verifier as a Python package: the EU rule table (Annexes II to VI), the ingredient name resolver, the
verifier that computed our gold answers, and the prompt builder of the evaluation (`pramaan-prompt-v2`). CPU only.

Install the wheel in this folder (it is not on PyPI):

```
pip install ./{WHEEL}
```

Certify a model answer:

```python
from pramaan.certify_text import certify_answer

item = {{"inci_text": "AQUA, GLYCERIN, HYDROQUINONE, LINALOOL", "product_type": "leave_on", "product_context": "face cream"}}
answer = '<verdict>{{"flags":[{{"inci":"HYDROQUINONE","rule_id":"EU-II-1","verdict":"not_allowed"}}],"label_warnings":["LINALOOL"],"cannot_verify":[]}}</verdict>'
result = certify_answer(answer, item)
print(result["certified"])   # the confirmed claims
print(result["claims"])      # every claim, with the reason when it was rejected
print(result["missed"])      # what the rule table requires and the answer does not say
```

Build the prompt of an arm (E5 gets the rule rows before the question):

```python
from pramaan import eval_infer
item["prompt"] = "I'm checking a leave-on product (face cream). Ingredients: ... Is everything allowed in the EU?"
eval_infer.PROMPT_BUILDER_VERSION         # 'pramaan-prompt-v2'
eval_infer.user_message(item, "E5")       # rule rows + question
eval_infer.build_prompt(item, "E5")       # the exact string the model gets
```

`build_prompt(item, "E0-3shot")` does not work here: its example file is not part of the package.

The verifier is the engine that computed our gold answers, so "certified" means "agrees with the Pramaan rule table". It
is not an independent or an official check. It can miss an ingredient whose spelling the resolver does not match.

Licences: the code is Apache 2.0 (`LICENSE`); the rule table and glossary are derived from EU legal texts, (c) European
Union, reused with attribution (`NOTICE`). Cosmetic regulatory information only, not medical or legal advice.
'''


def package_files(root: Path) -> dict[str, bytes]:
    """{path inside site-packages: bytes} of the importable package."""
    out = {}
    for m in MODULES:
        data = (root / "src" / "pramaan" / m).read_bytes()
        if m == "rules.py":
            if data.count(ROOT_LINE) != 1:
                raise ValueError(f"rules.py: expected exactly one line {ROOT_LINE.decode()!r}, found {data.count(ROOT_LINE)}")
            data = data.replace(ROOT_LINE, PACKAGE_ROOT_LINE)
        elif b"parents[2]" in data:
            raise ValueError(f"{m}: reads files relative to the repo; it cannot be packaged as it is")
        out[f"pramaan/{m}"] = data
    for d in DATA:
        out[f"pramaan/_data/{d}"] = (root / d).read_bytes()
    return out


def licence_files(root: Path) -> dict[str, bytes]:
    return {n: (root / n).read_bytes() for n in ("LICENSE", "NOTICE")}


def metadata() -> bytes:
    lines = ["Metadata-Version: 2.1", f"Name: {DIST}", f"Version: {VERSION}", f"Summary: {SUMMARY}", "License: Apache-2.0",
             f"Requires-Python: {REQUIRES_PYTHON}"] + [f"Requires-Dist: {r}" for r in REQUIRES] \
        + ["Description-Content-Type: text/markdown", ""]
    return ("\n".join(lines) + "\n" + README).encode("utf-8")


def wheel_bytes(root: Path) -> bytes:
    info = f"{DIST.replace('-', '_')}-{VERSION}.dist-info"
    files = package_files(root)
    files[f"{info}/METADATA"] = metadata()
    files[f"{info}/WHEEL"] = b"Wheel-Version: 1.0\nGenerator: pramaan.release_package\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
    files.update({f"{info}/licenses/{n}": b for n, b in licence_files(root).items()})
    record = [f"{n},sha256={base64.urlsafe_b64encode(hashlib.sha256(b).digest()).rstrip(b'=').decode()},{len(b)}" for n, b in files.items()]
    files[f"{info}/RECORD"] = ("\n".join(record + [f"{info}/RECORD,,"]) + "\n").encode("utf-8")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        for name, data in files.items():
            zi = zipfile.ZipInfo(name, date_time=(2026, 12, 17, 0, 0, 0))
            zi.create_system, zi.external_attr = 3, 0o644 << 16
            z.writestr(zi, data)
    return buf.getvalue()


def pyproject() -> bytes:
    return (f'[build-system]\nrequires = ["setuptools>=68"]\nbuild-backend = "setuptools.build_meta"\n\n'
            f'[project]\nname = "{DIST}"\nversion = "{VERSION}"\ndescription = "{SUMMARY}"\nreadme = "README.md"\n'
            f'requires-python = "{REQUIRES_PYTHON}"\nlicense = {{ text = "Apache-2.0" }}\n'
            f'dependencies = [{", ".join(repr(r).replace(chr(39), chr(34)) for r in REQUIRES)}]\n\n'
            '[tool.setuptools]\npackages = ["pramaan"]\npackage-dir = { "" = "src" }\n\n'
            '[tool.setuptools.package-data]\npramaan = ["_data/**/*"]\n').encode("utf-8")


def package_entries(root: Path, prefix: str = "pramaan_package/") -> list:
    from pramaan.release import Entry
    out = [Entry(prefix + WHEEL, data=wheel_bytes(root)), Entry(prefix + "README.md", data=README.encode("utf-8")),
           Entry(prefix + "pyproject.toml", data=pyproject())]
    out += [Entry(prefix + n, data=b) for n, b in licence_files(root).items()]
    out += [Entry(f"{prefix}src/{n}", data=b) for n, b in package_files(root).items()]
    return out
