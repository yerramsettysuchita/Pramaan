"""Release folders for Hugging Face and Kaggle: what goes in, its SHA-256, and the checks that must pass first.

A plan is a list of Entry(dest, data or src). Nothing is copied until a script asks for a build, and nothing is
uploaded unless a script is run with --upload and its exact confirmation phrase (see scripts/release_hf.py and
scripts/release_kaggle.py).

Released adapters: E3, E4 and E5 (models/<arm>_v1/adapter). Before an adapter is planned, its downloaded artifact must
match the SHA-256 in models/<arm>_v1/manifest.json and every adapter file must equal its member in that artifact.
The adapter's own README.md (the auto-generated stub) is left out; the model card takes its place.
The installable pramaan package (wheel + readable source + LICENSE + NOTICE) comes from pramaan.release_package and is
part of every repo.
Generated files (never typed by hand): <arm>/pramaan_config.json (base model and pinned revision from
data/processed/base_model_identity_v1.json; prompt rendering, decoding and stop from pramaan.eval_infer; training
facts from the manifest) and examples/infer.py.

Checks (preflight), all of which must pass before anything is listed, built or uploaded:
  - no unfilled result placeholder in any document of the plan (pramaan.fill.unfilled);
  - no file whose name looks like a secret (.env, kaggle.json, *.pem, *token*, ...);
  - no file contains the value of a secret: every value in .env and the HF / Kaggle token variables of the
    environment are searched for as bytes in every file (values are never printed), and text files are also
    searched for Hugging Face token patterns;
  - no claude.ai or localhost link in a document or script;
  - the frozen files (test_v1, val_v1, val_multi_v1) match their recorded SHA-256.
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import re
import tarfile
from dataclasses import dataclass
from pathlib import Path

from pramaan import fill as F

RELEASE_ADAPTERS = ("e3", "e4", "e5")
ADAPTER_SKIP = {"README.md"}
DATA_FILES = (
    "data/interim/rules_eu_v1.csv",
    "data/interim/rules_eu_v1.parquet",
    "data/processed/heldout_rules_v1.json",
    "data/processed/val_v1.jsonl",
    "data/processed/val_v1.sha256",
    "data/processed/val_multi_v1.jsonl",
    "data/processed/val_multi_v1.sha256",
    "data/processed/test_v1.jsonl",
    "data/processed/test_v1.sha256",
    "data/processed/s0_train.jsonl",
    "data/processed/e2_train.jsonl",
    "data/processed/e3_train.jsonl",
    "data/processed/e4_train.jsonl",
    "data/processed/e5_train.jsonl",
)
RESULT_FILES = tuple(f"results/{n}" for m in ("val", "val_multi", "test")     # merged Kaggle results and their analysis
                     for n in (f"results_{m}.json", f"analysis_{m}.json", f"analysis_{m}.md"))
CHECKED_RESULTS = "results/fp32_checked"      # released as results/: the analyses after the float32 checks of 17 Dec 2026
GPU_CHECK_FILES = tuple("results/gpu_checks/" + n for n in (
    "fp32_repeat_checks.json", "quickstart_check.json", "quickstart/loads_fallback.json",
    "fp32_check/test/S0.repeat-check.hf-float32.json", "fp32_check/test/E4.repeat-check.hf-float32.json",
    "fp32_check/val/S0.repeat-check.hf-float32.json"))
FROZEN = ("test_v1", "val_v1", "val_multi_v1")
QWEN_LICENSE = "docs/third_party/Qwen3.5-4B_LICENSE.txt"
# The evaluation and training rows derive from Open Beauty Facts, so the released data is under its licence (NOTICE).
DATA_LICENCE = "ODbL-1.0"                    # Kaggle's licence name
DATA_LICENCE_HF = "odbl"                     # the Hugging Face identifier of the same licence
LINKED_DOCS = ("docs/LIMITATIONS.md", "docs/ADAPTION_FINDINGS.md", "docs/ADAPTION_RUNS.md", "docs/RELEASE_LINKS.md")      # the cards refer to them
ASSETS = "docs/assets"                       # figures of the cards, with figure_data.json and the Mermaid source
POSTHOC_FILES = ("paired_extra", "scope_exceptions", "explanation_audit", "cannot_verify_test", "coverage_hard_labels")
PRIVATE_LINK = re.compile(r"claude\.ai|//localhost|//127\.0\.0\.1", re.I)   # a reader cannot open these
PACKAGE_PREFIX = "pramaan_package/"

SECRET_NAME_PATTERNS = (".env", ".env.*", "*.env", "kaggle.json", "*.pem", "*.key", "id_rsa*", "credentials*",
                        "*token*", "*secret*", ".netrc", ".git-credentials", ".pypirc")
SECRET_ENV_VARS = ("ADAPTION_API_KEY", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN", "KAGGLE_KEY",
                   "KAGGLE_API_TOKEN")
TEXT_SUFFIXES = {".md", ".json", ".jsonl", ".py", ".txt", ".csv", ".jinja", ".sha256", ".tmpl", ".toml",
                 ".whl"}            # the wheel is stored uncompressed, so its members can be searched
TOKEN_PATTERNS = (re.compile(rb"\bhf_[A-Za-z0-9]{30,}\b"),)


@dataclass
class Entry:
    dest: str                      # path inside the release folder (POSIX)
    src: Path | None = None        # copied from this file ...
    data: bytes | None = None      # ... or written from these bytes (generated files)
    doc: str | None = None         # project path of a document whose relative links relink() adjusts

    def read(self) -> bytes:
        return self.data if self.data is not None else self.src.read_bytes()

    @property
    def size(self) -> int:
        return len(self.data) if self.data is not None else self.src.stat().st_size

    def sha256(self) -> str:
        if self.data is not None:
            return hashlib.sha256(self.data).hexdigest()
        h = hashlib.sha256()
        with open(self.src, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    @property
    def origin(self) -> str:
        return "generated" if self.data is not None else "copy"


class ReleaseError(Exception):
    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__(f"{len(problems)} problem(s):\n" + "\n".join(f"  - {p}" for p in problems))


def sha256_file(path: Path) -> str:
    return Entry("x", src=path).sha256()


# --------------------------------------------------------------------------- adapters

def adapter_manifest(root: Path, key: str) -> dict:
    return json.loads((root / "models" / f"{key}_v1" / "manifest.json").read_text(encoding="utf-8"))


def verified_adapter_files(root: Path, key: str) -> list[Path]:
    """The adapter files, after checking artifact SHA-256 and every file against its archive member."""
    d = root / "models" / f"{key}_v1"
    man = adapter_manifest(root, key)
    if not man.get("artifact") or not man.get("artifact_sha256"):
        raise ReleaseError([f"{key}: manifest.json records no downloaded artifact"])
    art = d / man["artifact"]
    if not art.exists():
        raise ReleaseError([f"{key}: artifact {art.name} is missing"])
    if sha256_file(art) != man["artifact_sha256"]:
        raise ReleaseError([f"{key}: artifact SHA-256 differs from manifest.json"])
    adapter = d / "adapter"
    problems, members = [], {}
    with tarfile.open(art, "r:*") as t:
        for m in t.getmembers():
            if m.isfile():
                members[Path(m.name).name] = hashlib.sha256(t.extractfile(m).read()).hexdigest()
    files = sorted(p for p in adapter.iterdir() if p.is_file())
    if {p.name for p in files} != set(members):
        problems.append(f"{key}: adapter folder files {sorted(p.name for p in files)} differ from the artifact's "
                        f"{sorted(members)}")
    for p in files:
        if p.name in members and sha256_file(p) != members[p.name]:
            problems.append(f"{key}: {p.name} differs from its artifact member")
    for name, info in (man.get("adapter_files") or {}).items():
        if (adapter / name).exists() and sha256_file(adapter / name) != info["sha256"]:
            problems.append(f"{key}: {name} differs from manifest.json adapter_files")
    if problems:
        raise ReleaseError(problems)
    return [p for p in files if p.name not in ADAPTER_SKIP]


def base_identity(root: Path) -> dict:
    ident = json.loads((root / "data" / "processed" / "base_model_identity_v1.json").read_text(encoding="utf-8"))
    return {"base_model": "Qwen/Qwen3.5-4B", "base_revision": ident["repos"]["Qwen/Qwen3.5-4B"]["commit"]}


def pramaan_config(root: Path, key: str, files: list[Path]) -> dict:
    from pramaan import eval_infer as ei
    man = adapter_manifest(root, key)
    run = man.get("run") or {}
    acfg = json.loads((root / "models" / f"{key}_v1" / "adapter" / "adapter_config.json").read_text(encoding="utf-8"))
    return {
        "arm": man["arm"],
        **base_identity(root),
        "adapter_config_base_model_name_or_path": acfg.get("base_model_name_or_path"),
        "prompt": prompt_spec(man["arm"]),
        "decoding": {"greedy": True, "max_new_tokens": ei.MAX_NEW_TOKENS, "stop": list(ei.STOP)},
        "training": {"autoscientist_experiment_id": man.get("experiment_id"),
                     "adaption_dataset_id": (man.get("payload") or {}).get("dataset_id"),
                     "status": run.get("status"), "best_win_rate": run.get("best_win_rate"),
                     "target_win_rate": run.get("target_win_rate"), "best_hyperparams": run.get("best_hyperparams"),
                     "artifact": man.get("artifact"), "artifact_sha256": man.get("artifact_sha256")},
        "files_sha256": {p.name: sha256_file(p) for p in files},
        "source": f"models/{key}_v1/manifest.json, data/processed/base_model_identity_v1.json, pramaan.eval_infer",
    }


RETRIEVAL_WORDING = ('Rule rows come from our deterministic name resolver, the same one that computed the gold answers, so retrieval recall on this benchmark is perfect by construction. It runs on any ingredient list, but its recall on real-world labels is not yet measured.'
                     ' Simple name matching, without that resolver, recovers 97.2% (val) and 96.6% (test) of the rule rows the gold answers need. The benchmark kept only lists the resolver could read at 70% or more. On 300 products that this rule left out, the resolver recognised 42.6% [39.6, 45.5] of the ingredient names (post-hoc, coverage only), and correctness on such labels is still unmeasured.')   # docs/RETRIEVAL_NONORACLE.md, results/posthoc/coverage_hard_labels.md


def prompt_spec(arm: str) -> dict:
    """How the arm's prompt is rendered (from pramaan.eval_infer; E5 adds the oracle rule rows before the question)."""
    from pramaan import eval_infer as ei
    if ei.ARMS[arm]["retrieval"]:
        return {"system_message": None,
                "rendering": "<|im_start|>user\n{rule_rows}\n\nQuestion:\n{question}<|im_end|>\n" + ei.THINK_OFF_PREFIX,
                "rule_rows": f"'{ei.RULE_CONTEXT_HEADER}' then one '- <row>' line per EU rule row of every input "
                             "ingredient name the Pramaan name index resolves (pramaan.eval_infer.rule_context). ORACLE "
                             "retrieval: " + RETRIEVAL_WORDING}
    return {"system_message": None, "rendering": "<|im_start|>user\n{question}<|im_end|>\n" + ei.THINK_OFF_PREFIX}


def adapter_entries(root: Path, key: str, prefix: str) -> list[Entry]:
    files = verified_adapter_files(root, key)
    out = [Entry(f"{prefix}{p.name}", src=p) for p in files]
    cfg = json.dumps(pramaan_config(root, key, files), indent=2, ensure_ascii=False) + "\n"
    out.append(Entry(f"{prefix}pramaan_config.json", data=cfg.encode("utf-8")))
    return out


INFER_TEMPLATE = '''"""Minimal inference with a Pramaan LoRA adapter (E3 or E4; E5 needs the rule rows of its pramaan_config.json
before the question). Generated by the Pramaan release scripts.

    pip install torch transformers peft
    python examples/infer.py PATH_TO_ADAPTER_FOLDER "Here is the ingredient list of a rinse-off product ..."

The prompt is rendered exactly as in training and evaluation: one user turn, no system message, thinking off.
Decoding is greedy. The answer holds one <verdict>{{JSON}}</verdict> block and up to two sentences.
Cosmetic regulatory information only (EU Annexes II to VI). Not medical or legal advice.
"""
import json
import re
import sys

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

BASE_MODEL = {base_model!r}
BASE_REVISION = {base_revision!r}
THINK_OFF_PREFIX = {think_off!r}
MAX_NEW_TOKENS = {max_new_tokens!r}
STOP = {stop!r}


def render(question: str) -> str:
    return "<|im_start|>user\\n" + question.strip() + "<|im_end|>\\n" + THINK_OFF_PREFIX


def load(adapter_dir: str):
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION)
    dtype = torch.float32 if not torch.cuda.is_available() else torch.float16
    # Only this class fits: the adapter's keys are named model.language_model.*. With AutoModelForCausalLM peft drops
    # the adapter without an error, and the answers are the untrained base model's.
    base = AutoModelForImageTextToText.from_pretrained(BASE_MODEL, revision=BASE_REVISION, dtype=dtype, device_map="auto")
    model = PeftModel.from_pretrained(base, adapter_dir)
    if not any("lora_B" in name and p.device.type != "meta" and bool(p.detach().any()) for name, p in model.named_parameters()):
        raise RuntimeError(f"the adapter in {{adapter_dir}} was not applied: no lora_B weight is non-zero, so this would be the "
                           "untrained base model. Check the adapter folder and the transformers and peft versions.")
    model.eval()
    return tok, model


def answer(tok, model, question: str) -> str:
    enc = tok(render(question), return_tensors="pt", add_special_tokens=False)
    enc = enc.to(model.get_input_embeddings().weight.device)
    stop_id = tok.convert_tokens_to_ids(STOP[0])
    with torch.no_grad():
        out = model.generate(**enc, do_sample=False, max_new_tokens=MAX_NEW_TOKENS, eos_token_id=stop_id)
    ids = out[0, enc["input_ids"].shape[1]:].tolist()
    if stop_id in ids:
        ids = ids[:ids.index(stop_id)]
    return tok.decode(ids, skip_special_tokens=False)


def verdict(text: str):
    m = re.search(r"<verdict>(.*?)</verdict>", text, re.S)
    try:
        return json.loads(m.group(1)) if m else None
    except json.JSONDecodeError:
        return None


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    tok, model = load(sys.argv[1])
    text = answer(tok, model, sys.argv[2])
    print(text)
    print("parsed verdict:", json.dumps(verdict(text), ensure_ascii=False))
'''


def inference_example(root: Path) -> bytes:
    from pramaan import eval_infer as ei
    b = base_identity(root)
    return INFER_TEMPLATE.format(base_model=b["base_model"], base_revision=b["base_revision"],
                                 think_off=ei.THINK_OFF_PREFIX, max_new_tokens=ei.MAX_NEW_TOKENS,
                                 stop=list(ei.STOP)).encode("utf-8")


# --------------------------------------------------------------------------- documents and data

def doc_entry(root: Path, rel: str, dest: str, front_matter: str | None = None) -> Entry:
    """A document; relink() fixes its relative links once the whole plan is known."""
    return Entry(dest, data=((front_matter or "") + (root / rel).read_text(encoding="utf-8")).encode("utf-8"), doc=rel)


def relink(entries: list[Entry]) -> list[Entry]:
    """Relative links of every document point to where the target is in this release: the project path of a target is
    looked up among the documents first (a card may be README.md here), then among the files. A link to a file that is
    not in the release becomes plain text; a missing image is an error."""
    have, moved = {e.dest for e in entries}, {e.doc: e.dest for e in entries if e.doc}
    for e in entries:
        if not e.doc:
            continue

        def sub(m, e=e):
            image, text, target = m.groups()
            if re.match(r"https?:|#", target):
                return m.group(0)
            path = os.path.normpath(os.path.join(os.path.dirname(e.doc), target)).replace("\\", "/")
            path = moved.get(path, path)
            if path in have:
                return f"{image}[{text}]({os.path.relpath(path, os.path.dirname(e.dest) or '.').replace(chr(92), '/')})"
            if image:
                raise ReleaseError([f"{e.dest}: image {target} is not in the release"])
            return text
        e.data = re.sub(r"(!?)\[([^\[\]]*)\]\(([^)\s]+)\)", sub, e.data.decode("utf-8")).encode("utf-8")
    return entries


def asset_entries(root: Path) -> list[Entry]:
    return [Entry(p.relative_to(root).as_posix(), src=p) for p in sorted((root / ASSETS).rglob("*")) if p.is_file()]


def project_readme_entry(root: Path, card: str) -> Entry:
    """The project README. README.md of a release is its card (front matter, licence), so this one goes into docs/."""
    return doc_entry(root, "README.md", "docs/PROJECT_README.md", f"<!-- The project README. The {card} is README.md at the top of this repository. -->\n\n")


def evidence_entries(root: Path) -> list[Entry]:
    """Sources of the figures and the results notebook that are not results files. The post-hoc files were written before
    the float32 checks of 17 Dec 2026; fp32_check_not_run is updated from the checked analyses, no number changes."""
    for m in ("val", "val_multi", "test"):
        a = json.loads((root / CHECKED_RESULTS / f"analysis_{m}.json").read_text(encoding="utf-8"))
        if a["unchecked_arms"]:
            raise ReleaseError([f"analysis_{m}.json still has arms without a float32 check"])

    def checked(x):
        if isinstance(x, dict):
            return {k: ([] if isinstance(v, list) else False) if k == "fp32_check_not_run" else checked(v) for k, v in x.items()}
        return [checked(v) for v in x] if isinstance(x, list) else x
    out = [Entry(f"results/posthoc/{n}.json", data=(json.dumps(checked(json.loads((root / f"results/posthoc/{n}.json").read_text(encoding="utf-8"))), indent=1,
                                                              ensure_ascii=False) + "\n").encode("utf-8")) for n in POSTHOC_FILES]
    return out + [Entry("results/posthoc/coverage_hard_labels.md", src=root / "results/posthoc/coverage_hard_labels.md"),
                  Entry("results/certification_funnel.json", src=root / "docs/certification_funnel.json"),
                  Entry("results/try_run/try_results.json", src=root / "results/try_run/try_results.json")]


def linked_doc_entries(root: Path) -> list[Entry]:
    return [doc_entry(root, rel, rel) for rel in LINKED_DOCS]


def data_entries(root: Path, prefix: str = "") -> list[Entry]:
    return [Entry(prefix + rel, src=root / rel) for rel in DATA_FILES]


def result_entries(root: Path) -> list[Entry]:
    return [Entry(rel, src=root / CHECKED_RESULTS / Path(rel).name) for rel in RESULT_FILES] \
        + [Entry(rel, src=root / rel) for rel in GPU_CHECK_FILES]


def package_entries(root: Path) -> list[Entry]:
    from pramaan import release_package as P
    return P.package_entries(root, PACKAGE_PREFIX)


def licence_entries(root: Path) -> list[Entry]:
    """Our code licence, the base model's licence, and NOTICE (which licence covers what; EUR-Lex reuse terms)."""
    return [Entry("LICENSE", src=root / "LICENSE"), Entry("LICENSE-Qwen3.5-4B.txt", src=root / QWEN_LICENSE),
            Entry("NOTICE", src=root / "NOTICE")]


def check_frozen(root: Path) -> list[str]:
    problems = []
    for name in FROZEN:
        p = root / "data" / "processed" / f"{name}.jsonl"
        try:
            rec = (root / "data" / "processed" / f"{name}.sha256").read_text(encoding="utf-8").split()[0]
        except FileNotFoundError:
            problems.append(f"{name}.sha256 is missing")
            continue
        if not p.exists() or sha256_file(p) != rec:
            problems.append(f"{name}.jsonl does not match its recorded SHA-256")
    return problems


# --------------------------------------------------------------------------- checks

def secret_values(root: Path) -> dict[str, bytes]:
    """{label: value} for every .env value and secret env variable (8+ characters). Values are never printed."""
    out = {}
    env = root / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip().removeprefix("export ").strip()
            v = v.strip().strip('"').strip("'")
            if len(v) >= 8:
                out[f".env {k}"] = v.encode("utf-8")
    for k in SECRET_ENV_VARS:
        v = os.environ.get(k, "")
        if len(v) >= 8:
            out[f"environment {k}"] = v.encode("utf-8")
    return out


# standard tokenizer files of a model folder: "*token*" would match them. Exempt from the NAME check only; their
# contents are still searched for secret values and token patterns like every other file.
TOKENIZER_FILE_NAMES = frozenset({"tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"})


def secret_name(dest: str) -> bool:
    parts = dest.lower().split("/")
    if parts[-1] in TOKENIZER_FILE_NAMES:
        parts = parts[:-1]
    return any(fnmatch.fnmatch(part, pat) for part in parts for pat in SECRET_NAME_PATTERNS)


def preflight(root: Path, entries: list[Entry]) -> list[str]:
    problems = []
    dests = [e.dest for e in entries]
    dups = sorted({d for d in dests if dests.count(d) > 1})
    problems += [f"duplicate destination {d}" for d in dups]
    secrets = secret_values(root)
    for e in entries:
        if secret_name(e.dest) or (e.src is not None and secret_name(e.src.name)):
            problems.append(f"{e.dest}: file name looks like a secret; refused")
            continue
        if e.src is not None and not e.src.exists():
            problems.append(f"{e.dest}: source {e.src} is missing")
            continue
        data = e.read()
        for label, value in secrets.items():
            if value in data:
                problems.append(f"{e.dest}: contains the value of {label}; refused (value not shown)")
        if Path(e.dest).suffix in TEXT_SUFFIXES:
            if any(p.search(data) for p in TOKEN_PATTERNS):
                problems.append(f"{e.dest}: contains text shaped like a Hugging Face token; refused")
        if Path(e.dest).suffix == ".md":
            left = F.unfilled(data.decode("utf-8", errors="replace"))
            problems += [f"{e.dest}: unfilled placeholder {x}" for x in left]
        if Path(e.dest).suffix in (".md", ".py", ".yaml", ".toml") or e.dest == "NOTICE":
            problems += [f"{e.dest}: link a reader cannot open ({m.group(0)})" for m in PRIVATE_LINK.finditer(data.decode("utf-8", errors="replace"))]
    problems += check_frozen(root)
    return problems


def listing(entries: list[Entry]) -> list[dict]:
    return [{"dest": e.dest, "bytes": e.size, "sha256": e.sha256(), "origin": e.origin,
             "source": None if e.src is None else str(e.src)} for e in sorted(entries, key=lambda x: x.dest)]


def print_listing(title: str, rows: list[dict], root: Path) -> None:
    print(f"== {title}: {len(rows)} files, {sum(r['bytes'] for r in rows) / 1e6:.1f} MB")
    for r in rows:
        src = r["source"]
        if src:
            try:
                src = Path(src).relative_to(root).as_posix()
            except ValueError:
                pass
        print(f"  {r['sha256']}  {r['bytes']:>12,}  {r['dest']}  <- {src or 'generated'}")


def build(out: Path, entries: list[Entry]) -> list[dict]:
    """Write the entries under out (which must not exist or be empty), then re-read and compare every SHA-256."""
    if out.exists() and any(out.iterdir()):
        raise ReleaseError([f"{out} exists and is not empty; move it away or choose another --out"])
    rows = listing(entries)
    for e in entries:
        p = out / e.dest
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(e.read())
    bad = [r["dest"] for r in rows if sha256_file(out / r["dest"]) != r["sha256"]]
    if bad:
        raise ReleaseError([f"written file differs from its source: {d}" for d in bad])
    public = [{k: r[k] for k in ("dest", "bytes", "sha256", "origin")} for r in rows]   # no local paths
    (out / "RELEASE_MANIFEST.json").write_text(json.dumps({"files": public}, indent=2, ensure_ascii=False) + "\n",
                                               encoding="utf-8")
    return rows
