"""Result placeholders in the release documents, and the filler that replaces them from the results files.

A placeholder is {{<source>.<path>}}. Nothing else in a document may contain "{{" or "}}".

Sources (each is a results file written by section 10 of notebooks/pramaan_eval.ipynb):
  val        results_val.json        mode "val",        items_sha256 must equal data/processed/val_v1.sha256
  test       results_test.json       mode "test",       items_sha256 must equal data/processed/test_v1.sha256
  val_multi  results_val_multi.json  mode "val_multi",  items_sha256 must equal data/processed/val_multi_v1.sha256
  an_val, an_test, an_val_multi   analysis_<mode>.json written by scripts/analyse_results.py from the same Kaggle
                                  outputs (re-scored arms, rule-ID consistency, hallucination rate, seen / unseen
                                  rules, the Certified Pramaan rows ARM_certified, cross-lingual drift), same checks
results_test.json is the merge of the two test parts (scripts/merge_test_results.py).
A file with "fake": true (local runs with PRAMAAN_ENGINE=fake) is refused: fake predictions are not results. Only
plan(..., allow_fake=True) (scripts/fill_results.py --check --allow-fake) resolves against fake files, to test the
templates; fill() never writes from them.
A file with any LOCAL_FP8-only key (top level label / local_run; per arm label / local_gate / quantization) is refused
for every use, --allow-fake included: a local per-channel FP8 run renamed to results_<mode>.json is not a Kaggle result.
An analysis arm whose float32 repetition check did not run (status "fp32_check_not_run", scored from float16) fills
as "<value> †", and the document must contain "† fp32 check not run" explaining it.

Paths (ARM is an arm name such as E3 or E0-3shot; PAIR is a paired key such as E3-E0):
  file_sha256                     SHA-256 of the results file itself
  meta.<key>                      a top-level field: items, items_sha256, base_model, base_revision, engine, n_boot,
                                  max_new_tokens
  ARM.<metric>                    arms[ARM].summary[metric]
  ARM.<metric>.ci                 arms[ARM].bootstrap[metric] -> "[lo, hi]" (95% bootstrap interval)
  ARM.<metric>.num                arms[ARM].summary[metric] for a rate, as a bare number in percent ("62.5"): for
                                  machine-read metadata (docs/MODEL_INDEX.yaml, the Hugging Face model-index).
                                  Never gets " †" (it must stay a number); the document must still have the footnote
  ARM.task.<T>.<metric>           arms[ARM].by_task[T][metric]
  ARM.output.<key>                arms[ARM].output[key] (output lengths, parse failures, degenerate repetition; in
                                  analysis files also the certification counts and tokenizer_drift_texts)
  ARM.group.<G>.<V>.<metric>      arms[ARM].groups[G][V][metric]   (analysis files: G = task, rules (seen /
                                  unseen), lang, script (en+fr / hi+te))
  ARM.predictions_sha256 | ARM.engine | ARM.dtype
                                  (in analysis files predictions_sha256 exists only for unchecked arms)
  PAIR.<metric>                   paired[PAIR][metric] point difference -> "+x.x pp"
  PAIR.<metric>.ci                paired[PAIR][metric] interval -> "[+a, +b]" (follows the point, which has the unit)
  ARM.xling.<lang>.<key>          cross_lingual[ARM].per_lang[lang][key]   (val_multi only)
  ARM.xling.all.<key>             cross_lingual[ARM].all_langs[key]        (val_multi only)

Formatting is decided by the last key, never by hand: rates print as "62.5%", differences as "+3.0 pp", counts as
integers, hashes and names as they are. A value that is missing, None, NaN or of an unexpected type is an error,
except a None rule_consistency or flag_precision (no flags predicted), which prints as NONE_TEXT says.

fill(root, results_dir, targets): every target is rendered from its template (docs/templates/<name>.tmpl, created
from the target itself on the first fill), all in memory. If anything is missing, wrong or left unfilled, nothing
is written and FillError lists every problem. Otherwise the templates (first fill only), the targets and
docs/templates/fill_state.json are written, each file atomically. A target that was edited after the last fill is
refused (edit its template instead), so a re-fill never overwrites hand edits.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from pathlib import Path

from pramaan import readme_facts

PLACEHOLDER_RE = re.compile(r"\{\{\s*([^{}]*?)\s*\}\}")
BRACES_RE = re.compile(r"\{\{|\}\}")

TARGETS = ("README.md", "docs/MODEL_CARD.md", "docs/DATASET_CARD.md", "docs/HACKCULTURE_SUBMISSION.md",
           "docs/ADAPTION_FINDINGS.md", "docs/MODEL_INDEX.yaml")
TEMPLATE_DIR = "docs/templates"
STATE_FILE = "docs/templates/fill_state.json"

SOURCES = {
    "val": {"file": "results_val.json", "mode": "val", "split": "val_v1"},
    "test": {"file": "results_test.json", "mode": "test", "split": "test_v1"},
    "val_multi": {"file": "results_val_multi.json", "mode": "val_multi", "split": "val_multi_v1"},
    "an_val": {"file": "analysis_val.json", "mode": "val", "split": "val_v1"},
    "an_test": {"file": "analysis_test.json", "mode": "test", "split": "test_v1"},
    "an_val_multi": {"file": "analysis_val_multi.json", "mode": "val_multi", "split": "val_multi_v1"},
}
# not a results file: the numbers, captions and alt texts of the figures (scripts/build_card_figures.py, which reads them
# from the results files; tests/test_card_figures.py re-reads every value). Placeholders: fig.<figure>.title, .caption, .alt
# and fig.<figure>.value.<key>, as the text shown in the figure
FIG = {"file": "figure_data.json", "path": "docs/assets/figure_data.json"}
# not a results file either: run and dataset IDs, hashes, dates and certification totals, read from the project's files at
# fill time (pramaan.readme_facts). Placeholder: facts.<key>
FACTS = {"file": "readme_facts.py"}
META_KEYS = ("items", "items_sha256", "base_model", "base_revision", "engine", "n_boot", "max_new_tokens")
ARM_STRINGS = ("predictions_sha256", "engine", "dtype")
KNOWN_ARMS = ("E0", "E0-3shot", "E1", "E2", "E3", "E4", "E5", "S0",   # = pramaan.eval_infer.ARMS (checked by a test)
              "E3_certified", "E4_certified", "E5_certified")         # analysis rows (scripts/analyse_results.py)

RATE_KEYS = frozenset({
    "exact_accuracy", "flags_exact_accuracy", "parse_rate", "flag_precision", "flag_recall", "flag_f1",
    "rule_consistency", "hallucinated_rate", "label_warning_precision", "label_warning_recall", "label_warning_f1",
    "cannot_verify_precision", "cannot_verify_recall", "invented_name_recall", "explanation_pass_rate",
    "gold_rate", "agree_rate", "all_agree_rate", "all_correct_rate", "cited_exact"})
FLOAT_FORMATS = {"false_cannot_verify_per_item": "{:.2f}", "mean_output_tokens": "{:.0f}"}
# metrics whose None is a defined outcome, not a missing value (point values only; intervals stay strict)
NONE_TEXT = {"rule_consistency": "n/a (no flags predicted)", "flag_precision": "n/a (no flags predicted)"}


# Keys that only local LOCAL_FP8 runs write (_local/local_fp8.py, docs/LOCAL_FP8_CHECK.md section 5) and that the real
# Kaggle results_val.json (tests/fixtures/kaggle_results_val.json, 17 Dec 2026) does not have, at the top level or per
# arm. A results or analysis file with any of them is refused, whatever its file name (docs/RELEASE_TODO.md).
LOCAL_ONLY_TOP_KEYS = ("label", "local_run")
LOCAL_ONLY_ARM_KEYS = ("label", "local_gate", "quantization")


def local_only_keys(data: dict) -> list[str]:
    """The LOCAL_FP8-only keys present in a results/analysis dict, as 'key' (top level) or 'arms.ARM.key'."""
    found = [k for k in LOCAL_ONLY_TOP_KEYS if k in data]
    arms = data.get("arms")
    if isinstance(arms, dict):
        found += [f"arms.{a}.{k}" for a, v in arms.items() if isinstance(v, dict) for k in LOCAL_ONLY_ARM_KEYS if k in v]
    return found


class FillError(Exception):
    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__(f"{len(problems)} problem(s):\n" + "\n".join(f"  - {p}" for p in problems))


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def find_placeholders(text: str) -> list[tuple[int, str]]:
    """(line number, placeholder body) for every {{...}} in text, in order."""
    out = []
    for m in PLACEHOLDER_RE.finditer(text):
        out.append((text.count("\n", 0, m.start()) + 1, m.group(1)))
    return out


def stray_braces(text: str) -> list[int]:
    """Line numbers of "{{" or "}}" left after every well-formed placeholder is removed."""
    rest = PLACEHOLDER_RE.sub("", text)
    return [rest.count("\n", 0, m.start()) + 1 for m in BRACES_RE.finditer(rest)]


def unfilled(text: str) -> list[str]:
    """Every placeholder still in text, plus a note for each stray "{{" / "}}"; empty when the text is clean."""
    return [f"line {n}: {{{{{b}}}}}" for n, b in find_placeholders(text)] + \
           [f"line {n}: stray braces" for n in stray_braces(text)]


# --------------------------------------------------------------------------- results files

def frozen_sha(root: Path, split: str) -> str:
    return (root / "data" / "processed" / f"{split}.sha256").read_text(encoding="utf-8").split()[0]


def load_results(root: Path, results_dir: Path, allow_fake: bool = False) -> tuple[dict, list[str]]:
    """{source: {"data": dict, "sha256": str, "path": Path}} for every results file present, and the problems found.
    allow_fake: accept "fake": true (template checks only; fill() never passes it)."""
    loaded, problems = {}, []
    for name, spec in SOURCES.items():
        path = results_dir / spec["file"]
        if not path.exists():
            continue
        raw = path.read_bytes()
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            problems.append(f"{path.name}: not valid JSON ({e})")
            continue
        if not isinstance(data, dict):
            problems.append(f"{path.name}: top level is not an object")
            continue
        bad = False
        local = local_only_keys(data)
        if local:
            problems.append(f"{path.name}: has LOCAL_FP8-only key(s) {', '.join(local)}; a local run is not a Kaggle "
                            f"result, whatever the file is named")
            bad = True
        if data.get("fake") is not False and not (allow_fake and data.get("fake") is True):
            problems.append(f"{path.name}: \"fake\" is {data.get('fake')!r}; FAKE predictions are not results")
            bad = True
        if data.get("mode") != spec["mode"]:
            problems.append(f"{path.name}: mode is {data.get('mode')!r}, expected {spec['mode']!r}")
            bad = True
        try:
            want = frozen_sha(root, spec["split"])
        except FileNotFoundError:
            problems.append(f"{path.name}: data/processed/{spec['split']}.sha256 is missing, cannot check the items")
            bad = True
        else:
            if data.get("items_sha256") != want:
                problems.append(f"{path.name}: items_sha256 {data.get('items_sha256')!r} is not the frozen "
                                f"{spec['split']} hash {want}")
                bad = True
        if not isinstance(data.get("arms"), dict) or not data["arms"]:
            problems.append(f"{path.name}: no arms")
            bad = True
        if not bad:
            loaded[name] = {"data": data, "sha256": sha256_bytes(raw), "path": path}
    fig = root / FIG["path"]
    if fig.exists():
        raw = fig.read_bytes()
        loaded["fig"] = {"data": json.loads(raw.decode("utf-8")), "sha256": sha256_bytes(raw), "path": fig}
    try:
        f = readme_facts.facts(root)
        loaded["facts"] = {"data": f, "sha256": sha256_bytes(json.dumps(f, sort_keys=True).encode("utf-8")), "path": root}
    except FileNotFoundError:
        pass                                    # a root without the evidence files; a facts placeholder then reports it
    return loaded, problems


# --------------------------------------------------------------------------- resolution

def _number(key: str, v, *, diff: bool = False) -> str:
    if v is None and key in NONE_TEXT and not diff:
        return NONE_TEXT[key]
    if isinstance(v, bool) or v is None:
        raise KeyError(f"value is {v!r}")
    if isinstance(v, int):
        if key in RATE_KEYS:
            v = float(v)
        else:
            return f"{v:+,}" if diff else f"{v:,}"
    if not isinstance(v, float):
        raise KeyError(f"value has type {type(v).__name__}")
    if math.isnan(v) or math.isinf(v):
        raise KeyError(f"value is {v!r}")
    if key in RATE_KEYS:
        return f"{100 * v:+.1f} pp" if diff else f"{100 * v:.1f}%"
    if key in FLOAT_FORMATS and not diff:
        return FLOAT_FORMATS[key].format(v)
    raise KeyError(f"no format rule for float key {key!r}")


def _percent_number(v) -> str:
    """A rate as a bare number in percent, one decimal ("62.5"); None, NaN and non-numbers are errors."""
    if isinstance(v, bool) or not isinstance(v, (int, float)) or math.isnan(v) or math.isinf(v):
        raise KeyError(f"value is {v!r}")
    return f"{100 * v:.1f}"


def _interval(key: str, triple, *, diff: bool) -> str:
    if not isinstance(triple, (list, tuple)) or len(triple) != 3:
        raise KeyError(f"bootstrap entry is not (point, lo, hi): {triple!r}")
    if key not in RATE_KEYS:
        raise KeyError(f"no interval format for {key!r}")
    lo, hi = triple[1], triple[2]
    for v in (lo, hi):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or math.isnan(v):
            raise KeyError(f"interval bound is {v!r}")
    if diff:
        return f"[{100 * lo:+.1f}, {100 * hi:+.1f}]"
    return f"[{100 * lo:.1f}%, {100 * hi:.1f}%]"


def _get(d, key, where):
    if not isinstance(d, dict) or key not in d:
        have = ", ".join(sorted(map(str, d))) if isinstance(d, dict) else type(d).__name__
        raise KeyError(f"no key {key!r} in {where} (has: {have})")
    return d[key]


UNCHECKED_MARK = "†"
UNCHECKED_FOOTNOTE = "† fp32 check not run"


def resolve(body: str, loaded: dict) -> str:
    """The text for one placeholder body; KeyError with a readable reason when it cannot be filled.
    A number from an analysis arm (or pair) whose status is not "ok" (analyse_results: the float32 repetition check
    did not run, scored from float16) gets " †"; render() then requires the document to explain † (UNCHECKED_FOOTNOTE)."""
    v = _resolve_raw(body, loaded)
    if from_unchecked(body, loaded) and not body.endswith(".num"):
        v = f"{v} {UNCHECKED_MARK}"
    return v


def from_unchecked(body: str, loaded: dict) -> bool:
    """True for a number from an analysis arm or pair whose float32 repetition check did not run."""
    parts = body.split(".")
    data = (loaded.get(parts[0]) or {}).get("data") or {}
    if len(parts) <= 2 or parts[2] in ARM_STRINGS:
        return False
    head = parts[1]
    return (((data.get("arms") or {}).get(head) or {}).get("status", "ok") != "ok"
            or (data.get("paired_status") or {}).get(head, "ok") != "ok")


def _resolve_raw(body: str, loaded: dict) -> str:
    parts = body.split(".")
    src = parts[0]
    if src == "fig":
        if "fig" not in loaded:
            raise KeyError(f"needs {FIG['path']}, which is missing")
        if len(parts) < 3:
            raise KeyError("use fig.<figure>.title, .caption, .alt or .value.<key>")
        f = _get(loaded["fig"]["data"]["figures"], parts[1], "figures")
        if parts[2] == "value":
            return _get(_get(f["values"], ".".join(parts[3:]), f"figures.{parts[1]}.values"), "shown", "value")
        if parts[2:] not in (["title"], ["caption"], ["alt"]):
            raise KeyError("use fig.<figure>.title, .caption, .alt or .value.<key>")
        return _get(f, parts[2], f"figures.{parts[1]}")
    if src == "facts":
        if "facts" not in loaded:
            raise KeyError("needs the files pramaan.readme_facts reads, and one is missing")
        return _get(loaded["facts"]["data"], ".".join(parts[1:]), "facts")
    if src not in SOURCES:
        raise KeyError(f"unknown source {src!r} (use one of {', '.join(SOURCES)})")
    if src not in loaded:
        raise KeyError(f"needs {SOURCES[src]['file']}, which is missing or invalid")
    data, fname = loaded[src]["data"], SOURCES[src]["file"]
    rest = parts[1:]
    if rest == ["file_sha256"]:
        return loaded[src]["sha256"]
    if len(rest) == 2 and rest[0] == "meta":
        if rest[1] not in META_KEYS:
            raise KeyError(f"meta key must be one of {', '.join(META_KEYS)}")
        v = _get(data, rest[1], fname)
        return v if isinstance(v, str) else _number(rest[1], v)
    if not rest:
        raise KeyError("no path after the source")
    head, tail = rest[0], rest[1:]
    arms, paired = data.get("arms") or {}, data.get("paired") or {}
    if head in arms:
        arm = arms[head]
        where = f"{fname} arms.{head}"
        if len(tail) == 1 and tail[0] in ARM_STRINGS:
            unchecked = (data.get("unchecked_arms") or {}).get(head) or {}
            v = arm.get(tail[0]) or unchecked.get(tail[0]) or _get(arm, tail[0], where)
            if not isinstance(v, str) or not v:
                raise KeyError(f"{where}.{tail[0]} is {v!r}")
            return v
        if len(tail) == 1:
            return _number(tail[0], _get(_get(arm, "summary", where), tail[0], where + ".summary"))
        if len(tail) == 2 and tail[1] == "ci":
            return _interval(tail[0], _get(_get(arm, "bootstrap", where), tail[0], where + ".bootstrap"), diff=False)
        if len(tail) == 2 and tail[1] == "num":
            if tail[0] not in RATE_KEYS:
                raise KeyError(f".num is for rates only, not {tail[0]!r}")
            return _percent_number(_get(_get(arm, "summary", where), tail[0], where + ".summary"))
        if len(tail) == 3 and tail[0] == "task":
            bt = _get(_get(arm, "by_task", where), tail[1], where + ".by_task")
            return _number(tail[2], _get(bt, tail[2], f"{where}.by_task.{tail[1]}"))
        if len(tail) == 2 and tail[0] == "output":
            return _number(tail[1], _get(_get(arm, "output", where), tail[1], where + ".output"))
        if len(tail) == 4 and tail[0] == "group":
            g = _get(_get(_get(arm, "groups", where), tail[1], where + ".groups"), tail[2], f"{where}.groups.{tail[1]}")
            return _number(tail[3], _get(g, tail[3], f"{where}.groups.{tail[1]}.{tail[2]}"))
        if len(tail) == 3 and tail[0] == "xling":
            xl = _get(data.get("cross_lingual") or {}, head, f"{fname} cross_lingual")
            if tail[1] == "all":
                group = _get(xl, "all_langs", f"{fname} cross_lingual.{head}")
            else:
                group = _get(_get(xl, "per_lang", f"{fname} cross_lingual.{head}"), tail[1],
                             f"{fname} cross_lingual.{head}.per_lang")
            return _number(tail[2], _get(group, tail[2], f"{fname} cross_lingual.{head}.{tail[1]}"))
        raise KeyError(f"unknown path after arm {head!r}: {'.'.join(tail) or '(nothing)'}")
    if head in paired:
        where = f"{fname} paired.{head}"
        if len(tail) == 1:
            triple = _get(paired[head], tail[0], where)
            if not isinstance(triple, (list, tuple)) or len(triple) != 3:
                raise KeyError(f"{where}.{tail[0]} is not (diff, lo, hi)")
            return _number(tail[0], triple[0], diff=True)
        if len(tail) == 2 and tail[1] == "ci":
            return _interval(tail[0], _get(paired[head], tail[0], where), diff=True)
        raise KeyError(f"unknown path after pair {head!r}: {'.'.join(tail) or '(nothing)'}")
    failed = ", ".join(sorted(data.get("failed_arms") or {})) or "none"
    skipped = ", ".join(map(str, data.get("skipped_arms") or [])) or "none"
    raise KeyError(f"{fname} has no arm or pair {head!r} (arms: {', '.join(arms)}; pairs: {', '.join(paired) or 'none'};"
                   f" failed: {failed}; skipped: {skipped})")


def render(text: str, loaded: dict, label: str) -> tuple[str, list[str]]:
    problems = []

    def sub(m):
        try:
            return resolve(m.group(1), loaded)
        except KeyError as e:
            line = text.count("\n", 0, m.start()) + 1
            problems.append(f"{label}:{line} {{{{{m.group(1)}}}}}: {e.args[0]}")
            return m.group(0)
    out = PLACEHOLDER_RE.sub(sub, text)
    marked = [m.group(1) for m in PLACEHOLDER_RE.finditer(text)
              if not problems and from_unchecked(m.group(1), loaded)]
    if marked and UNCHECKED_FOOTNOTE not in text:
        problems.append(f"{label}: {len(marked)} value(s) come from an arm whose float32 check did not run "
                        f"(first: {{{{{marked[0]}}}}}); the document must explain them with a line containing "
                        f"\"{UNCHECKED_FOOTNOTE}\"")
    for n in stray_braces(text):
        problems.append(f"{label}:{n} stray '{{{{' or '}}}}' that is not a placeholder")
    return out, problems


# --------------------------------------------------------------------------- templates and state

def template_path(root: Path, target: str) -> Path:
    return root / TEMPLATE_DIR / (Path(target).name + ".tmpl")


def load_state(root: Path) -> dict:
    p = root / STATE_FILE
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def source_text(root: Path, target: str, state: dict) -> tuple[str, bool]:
    """(template text, template is new). Refuses a target edited after the last fill."""
    tpath, tgt = template_path(root, target), root / target
    if not tgt.exists():
        raise FileNotFoundError(f"{target} does not exist")
    current = tgt.read_bytes()
    if tpath.exists():
        tmpl = tpath.read_bytes()
        allowed = {sha256_bytes(tmpl)}
        if target in state:
            allowed.add(state[target]["rendered_sha256"])
        if sha256_bytes(current) not in allowed:
            raise ValueError(f"{target} was edited after the last fill; put the change into "
                             f"{tpath.relative_to(root).as_posix()} and fill again")
        return tmpl.decode("utf-8"), False
    if target in state:
        raise ValueError(f"{target} was filled before but its template {tpath.relative_to(root).as_posix()} is gone")
    return current.decode("utf-8"), True


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp-fill")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def plan(root: Path, results_dir: Path, targets=TARGETS, allow_fake: bool = False) -> dict:
    """Everything fill() would write, computed in memory; raises FillError with every problem.
    allow_fake: resolve against fake results (template checks only)."""
    loaded, problems = load_results(root, results_dir, allow_fake=allow_fake)
    state = load_state(root)
    out = {"loaded": loaded, "targets": {}}
    for t in targets:
        try:
            tmpl, new = source_text(root, t, state)
        except (FileNotFoundError, ValueError) as e:
            problems.append(str(e))
            continue
        text, probs = render(tmpl, loaded, t)
        problems += probs
        if not probs:
            left = unfilled(text)
            problems += [f"{t}: unfilled after rendering, {x}" for x in left]
        out["targets"][t] = {"template": tmpl, "template_new": new, "rendered": text,
                             "placeholders": len(find_placeholders(tmpl))}
    if problems:
        raise FillError(problems)
    return out


def fill(root: Path, results_dir: Path, targets=TARGETS) -> dict:
    p = plan(root, results_dir, targets)
    state = load_state(root)
    for t, info in p["targets"].items():
        if info["template_new"]:
            _atomic_write(template_path(root, t), info["template"].encode("utf-8"))
    for t, info in p["targets"].items():
        data = info["rendered"].encode("utf-8")
        _atomic_write(root / t, data)
        state[t] = {"template_sha256": sha256_bytes(info["template"].encode("utf-8")),
                    "rendered_sha256": sha256_bytes(data), "placeholders": info["placeholders"],
                    "sources": {s: {"file": {**SOURCES, "fig": FIG, "facts": FACTS}[s]["file"], "sha256": v["sha256"]} for s, v in p["loaded"].items()}}
    _atomic_write(root / STATE_FILE, (json.dumps(state, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    return p


def inventory(root: Path, targets=TARGETS) -> list[dict]:
    """Every placeholder in the targets (or their templates, once filled) with the results key it needs."""
    rows = []
    for t in targets:
        tp = template_path(root, t)
        src = tp if tp.exists() else root / t
        if not src.exists():
            continue
        for line, body in find_placeholders(src.read_text(encoding="utf-8")):
            rows.append({"file": t, "line": line, "placeholder": body, "needs": needs(body)})
    return rows


def needs(body: str) -> str:
    """The results file and JSON path a placeholder reads, as text (no results file needed)."""
    parts = body.split(".")
    src, rest = parts[0], parts[1:]
    if src == "fig" and len(rest) >= 2:
        return f"{FIG['file']} figures[\"{rest[0]}\"] {'.'.join(rest[1:])}"
    if src == "facts" and rest:
        return f"{FACTS['file']} {'.'.join(rest)}"
    if src not in SOURCES or not rest:
        return "INVALID placeholder"
    f = SOURCES[src]["file"]
    if rest == ["file_sha256"]:
        return f"SHA-256 of {f}"
    if rest[0] == "meta" and len(rest) == 2:
        return f"{f} {rest[1]}"
    head, tail = rest[0], rest[1:]
    if not tail:
        return "INVALID placeholder"
    if head not in KNOWN_ARMS and "-" in head and (tail[1:] in ([], ["ci"])):
        return f"{f} paired[\"{head}\"][\"{tail[0]}\"]" + (" lo, hi" if len(tail) == 2 else " point")
    if len(tail) == 1 and tail[0] in ARM_STRINGS:
        return f"{f} arms[\"{head}\"][\"{tail[0]}\"]"
    if len(tail) == 1:
        return f"{f} arms[\"{head}\"][\"summary\"][\"{tail[0]}\"]"
    if len(tail) == 2 and tail[1] == "ci":
        return f"{f} arms[\"{head}\"][\"bootstrap\"][\"{tail[0]}\"] lo, hi"
    if len(tail) == 2 and tail[1] == "num":
        return f"{f} arms[\"{head}\"][\"summary\"][\"{tail[0]}\"] as a bare percent number"
    if len(tail) == 3 and tail[0] == "task":
        return f"{f} arms[\"{head}\"][\"by_task\"][\"{tail[1]}\"][\"{tail[2]}\"]"
    if len(tail) == 2 and tail[0] == "output":
        return f"{f} arms[\"{head}\"][\"output\"][\"{tail[1]}\"]"
    if len(tail) == 4 and tail[0] == "group":
        return f"{f} arms[\"{head}\"][\"groups\"][\"{tail[1]}\"][\"{tail[2]}\"][\"{tail[3]}\"]"
    if len(tail) == 3 and tail[0] == "xling":
        grp = "[\"all_langs\"]" if tail[1] == "all" else f"[\"per_lang\"][\"{tail[1]}\"]"
        return f"{f} cross_lingual[\"{head}\"]{grp}[\"{tail[2]}\"]"
    return "INVALID placeholder"
