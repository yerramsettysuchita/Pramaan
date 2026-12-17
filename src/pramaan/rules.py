"""EU rule table: one row per CosIng Annex II-VI entry.

The table is the ground truth for the verifier. Raw text is always kept; parsed
fields are only filled when the raw text supports them, and ``parse_status``
says how complete the parse was.
"""
from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw" / "eu_annexes"
INTERIM_DIR = ROOT / "data" / "interim"
GLOSSARY_JSON = INTERIM_DIR / "glossary_2025_1175.json"
OVERRIDES_JSON = ROOT / "data" / "curation" / "overrides_eu_v1.json"

ANNEXES = ["II", "III", "IV", "V", "VI"]
EXPECTED_COUNTS = {"II": 1758, "III": 381, "IV": 154, "V": 58, "VI": 34}
EXPECTED_NCOLS = {"II": 11, "III": 16, "IV": 17, "V": 16, "VI": 16}
PREAMBLE_LINES = 4  # header is record 5, data starts at record 6

STATUS_BY_ANNEX = {
    "II": "prohibited",
    "III": "restricted",
    "IV": "allowed_colourant",
    "V": "allowed_preservative",
    "VI": "allowed_uv_filter",
}
DELETED_MARKER = "Moved or deleted"

# CSV header names -> our field names. Missing headers simply give None.
COLUMN_MAP = {
    "Reference Number": "ref_no",
    "Chemical name / INN": "substance_name",
    "Chemical name": "substance_name",  # Annex IV
    "Name of Common Ingredients Glossary": "glossary_name",
    "Colour index Number / Name of Common Ingredients Glossary": "glossary_name",  # Annex IV
    "CAS Number": "cas_raw",
    "EC Number": "ec_raw",
    "Product Type, body parts": "product_scope_raw",
    "Maximum concentration in ready for use preparation": "max_conc_raw",
    "Other": "other_raw",
    "Wording of conditions of use and warnings": "warning_raw",
    "Regulation": "regulation",
    "Identified INGREDIENTS or substances e.g.": "identified_raw",
    "Update Date": "update_date",
}
REQUIRED_FIELDS = {"ref_no", "substance_name", "cas_raw", "ec_raw", "regulation",
                   "identified_raw", "update_date"}
CONDITION_FIELDS = {"glossary_name", "product_scope_raw", "max_conc_raw", "other_raw", "warning_raw"}

OUTPUT_COLUMNS = [
    "rule_id", "jurisdiction", "annex", "ref_no", "substance_name", "glossary_name",
    "inci_names", "cas_numbers", "ec_numbers", "cas_raw", "ec_raw", "status",
    "product_scope_raw", "max_conc_raw", "other_raw", "warning_raw",
    "branches", "parse_status", "n_branches_from_other", "column_shift_fixed",
    "is_fragrance_allergen", "allergen_leave_on_pct", "allergen_rinse_off_pct",
    "regulation", "update_date", "source_file", "source_row",
]


# --------------------------------------------------------------------------- reading

def read_annex(annex: str, raw_dir: Path = RAW_DIR) -> tuple[list[str], list[list[str]], str]:
    """Return (header, data rows, file name). Uses the csv module (fields contain newlines)."""
    path = raw_dir / f"annex_{annex}.csv"
    with open(path, encoding="utf-8-sig", newline="") as f:
        records = list(csv.reader(f))
    header = records[PREAMBLE_LINES]
    data = records[PREAMBLE_LINES + 1:]
    assert len(header) == EXPECTED_NCOLS[annex], (annex, len(header))
    bad = [i for i, r in enumerate(data, 1) if len(r) != len(header)]
    assert not bad, f"Annex {annex}: rows with wrong column count: {bad[:10]}"
    assert len(data) == EXPECTED_COUNTS[annex], (annex, len(data), EXPECTED_COUNTS[annex])
    return header, data, path.name


# --------------------------------------------------------------------------- names / ids

_WS = re.compile(r"\s+")
_CAS = re.compile(r"(?<![\d-])\d{2,7}\s*-\s*\d{2}\s*-\s*\d(?![\d-])")
_EC = re.compile(r"(?<![\d-])\d{3}\s*-\s*\d{3}\s*-\s*\d(?![\d-])")


def normalize_name(name: str) -> str:
    """Uppercase, strip, collapse whitespace (soft hyphens removed)."""
    return _WS.sub(" ", name.replace("\xad", "")).strip().upper()


_SEP_SPLIT = re.compile(r";|\n|\s+/\s*|\s*/\s+")  # ';', newline, '/' touching whitespace


def _is_locant_comma(s: str, k: int) -> bool:
    """True for commas inside chemical locants: "1,2-", "2',2''-", "N,N-", "N,N'-", "O,O'"."""
    prev = s[k - 1] if k > 0 else ""
    nxt = s[k + 1] if k + 1 < len(s) else ""
    nxt2 = s[k + 2] if k + 2 < len(s) else ""
    if (prev.isdigit() or prev == "'") and nxt.isdigit():
        return True
    standalone = prev != "" and prev in "NOSnos" and (k < 2 or not s[k - 2].isalpha())
    return standalone and nxt != "" and nxt in "NOSnos" and nxt2 != "" and nxt2 in "-'"


def _comma_split(s: str) -> list[str]:
    parts, start = [], 0
    for k, ch in enumerate(s):
        if ch == "," and not _is_locant_comma(s, k):
            parts.append(s[start:k])
            start = k + 1
    parts.append(s[start:])
    return parts


def split_names(text: str | None, known_names: set[str] | None = None) -> list[str]:
    """Split a name list on ';', ' / ', newlines and commas (except locant commas).

    If ``known_names`` (official glossary names) is given, comma-split pieces are
    re-joined when the joined form is an official name, e.g.
    "CITRUS PARADISI, X C. RETICULATA PEEL EXTRACT".
    """
    if not text:
        return []
    out = []
    for chunk in _SEP_SPLIT.split(text):
        parts = [normalize_name(p) for p in _comma_split(chunk)]
        i = 0
        while i < len(parts):
            j_best = i + 1
            if known_names:
                for j in range(min(len(parts), i + 4), i + 1, -1):
                    if ", ".join(p for p in parts[i:j]) in known_names:
                        j_best = j
                        break
            name = ", ".join(parts[i:j_best])
            if name and name != "-":
                out.append(name)
            i = j_best
    return out


def dedupe(items):
    return list(dict.fromkeys(items))


def extract_ids(text: str | None, pattern: re.Pattern) -> list[str]:
    if not text:
        return []
    return dedupe(re.sub(r"\s+", "", m) for m in pattern.findall(text))


def cas_checksum_ok(cas: str) -> bool:
    digits = cas.replace("-", "")
    body, check = digits[:-1], int(digits[-1])
    return sum(int(d) * i for i, d in enumerate(reversed(body), 1)) % 10 == check


# --------------------------------------------------------------------------- branch parsing

# A percentage: number with ',' or '.' decimal, optional space, '%'.
_PCT = re.compile(r"(?<![\d.,])(\d+(?:[.,]\d+)?)\s*%")
_LB = r"(?<![^\s;:,.)\-])"  # label must follow start, whitespace or punctuation
_GROUP = re.compile(_LB + r"(?:[Ff]or\s+)?\(?[a-z]\)(?:\s*(?:,|and|&)\s*\(?[a-z]\))+\s*:?")
_SINGLE = re.compile(_LB + r"\(?(ii|iii|iv|vi|[a-z])\)(?![A-Za-z0-9])")
_GROUP_LETTERS = re.compile(r"\(?([a-z])\)")
_ROMAN = {"i", "ii", "iii", "iv", "v", "vi"}


def _segments(text: str) -> tuple[str, list[tuple[list[str], str]]]:
    """Split text on branch labels.

    Returns (prefix text before the first label, [(labels, segment text), ...]).
    Group labels like "For (a) and (b):" give several labels for one segment.
    Roman sub-labels after a letter label, e.g. "(a) (i) 8% (ii) 11%", become "a.i", "a.ii".
    """
    tokens = []  # (start, end, labels)
    pos = 0
    while pos < len(text):
        g = _GROUP.search(text, pos)
        s = _SINGLE.search(text, pos)
        m = min((x for x in (g, s) if x), key=lambda x: (x.start(), -(x.end() - x.start())), default=None)
        if m is None:
            break
        if m is g:
            tokens.append((m.start(), m.end(), _GROUP_LETTERS.findall(m.group(0)), True))
        else:
            tokens.append((m.start(), m.end(), [m.group(1)], False))
        pos = m.end()

    prefix = text[: tokens[0][0]] if tokens else text
    segs = []
    cur_top = None
    for i, (start, end, labels, is_group) in enumerate(tokens):
        seg_text = text[end: tokens[i + 1][0] if i + 1 < len(tokens) else len(text)]
        if is_group:
            full = labels
        else:
            lab = labels[0]
            next_letter = cur_top is not None and len(lab) == 1 and ord(lab) == ord(cur_top) + 1
            if lab in _ROMAN and cur_top is not None and not next_letter:
                full = [f"{cur_top}.{lab}"]
            else:
                full = [lab]
                cur_top = lab
        segs.append((full, seg_text))
    return prefix, segs


def _percentages(text: str) -> list[dict]:
    out = []
    for m in _PCT.finditer(text):
        before = text[: m.start()]
        malformed = bool(re.search(r"\d [ \t]*$", before)) and not re.search(r"[.:)]\s*$", before)
        lower_bound = bool(re.search(r">\s*$", before))
        out.append({
            "value": None if malformed else float(m.group(1).replace(",", ".")),
            "start": m.start(), "end": m.end(),
            "malformed": malformed, "lower_bound": lower_bound,
        })
    return out


def _basis_after(text: str, end: int) -> str | None:
    """Text in brackets directly after a percentage (balanced; unclosed stops at end of line)."""
    m = re.match(r"\s*\(", text[end:])
    if not m:
        return None
    i = end + m.end()
    depth, j = 1, i
    while j < len(text) and depth:
        depth += {"(": 1, ")": -1}.get(text[j], 0)
        j += 1
    inner = text[i: j - 1] if depth == 0 else text[i:].split("\n")[0]
    inner = _WS.sub(" ", inner).strip()
    return inner if re.search(r"[A-Za-z]", inner) else None


def _clean(text: str | None) -> str | None:
    if text is None:
        return None
    t = _WS.sub(" ", text.replace("\xad", "")).strip()  # parsed fields: no soft hyphens
    return t or None


def _scope_lookup(product_scope_raw: str | None) -> tuple[dict, str | None]:
    if not product_scope_raw or not product_scope_raw.strip():
        return {}, None
    prefix, segs = _segments(product_scope_raw)
    by_label = {}
    for labels, seg_text in segs:
        for lab in labels:
            by_label.setdefault(lab, _clean(seg_text))
    return by_label, _clean(product_scope_raw)


BRANCH_FIELDS = ["label", "scope", "max_pct", "min_pct", "basis", "alt_pct", "alt_basis",
                 "user", "condition", "limit_type", "source", "note"]
BRANCH_DEFAULTS = {"limit_type": "product", "source": "parsed"}
_AFTER_MIXING_HINT = re.compile(r"after\s+mixing", re.I)
_IMPURITY_HINT = re.compile(r"\bcontent\b|impurit", re.I)


def make_branch(**kw) -> dict:
    """A branch dict with every schema field present (missing fields -> default or None)."""
    unknown = set(kw) - set(BRANCH_FIELDS)
    assert not unknown, unknown
    return {f: kw.get(f, BRANCH_DEFAULTS.get(f)) for f in BRANCH_FIELDS}


_GENERAL_USE = re.compile(r"\bgeneral\s+use\b", re.I)
_PROFESSIONAL_USE = re.compile(r"\bprofessional\s+use\b", re.I)


def user_from_scope(scope: str | None) -> str | None:
    """'general' / 'professional' when the scope text literally says so (and not both)."""
    if not isinstance(scope, str):
        return None
    g, p = bool(_GENERAL_USE.search(scope)), bool(_PROFESSIONAL_USE.search(scope))
    return "general" if g and not p else "professional" if p and not g else None


def _label_texts(text: str | None) -> dict[str, str]:
    """label -> all text written under that label (e.g. '(a) General use' -> {'a': 'General use'})."""
    if not text:
        return {}
    out: dict[str, list[str]] = defaultdict(list)
    for labels, seg_text in _segments(text)[1]:
        for lab in labels:
            out[lab].append(seg_text)
    return {k: " ".join(v) for k, v in out.items()}


def user_for_branch(branch: dict, label_texts: list[dict[str, str]]) -> str | None:
    """User from the literal words "General use" / "Professional use".

    Looks at the branch scope first, then (labelled branches only) at the text written under
    the same label in the max-concentration and Other columns. Both words -> None.
    """
    user = user_from_scope(branch["scope"])
    label = branch["label"]
    if user or label is None:
        return user
    for texts in label_texts:
        user = user_from_scope(texts.get(label))
        if user:
            return user
    return None


def _scope_resolver(product_scope_raw: str | None):
    scope_by_label, scope_whole = _scope_lookup(product_scope_raw)

    def scope_for(label):
        if label is None or not scope_by_label:
            return scope_whole  # unlabelled branch, or scope text has no labels at all
        return scope_by_label.get(label) or scope_by_label.get(label.split(".")[0])
    return scope_for


def _branch_from_segment(seg_text: str, chosen: dict, pcts: list[dict], label, scope) -> dict:
    before = seg_text[: chosen["start"]]
    lower = [p for p in pcts if p["lower_bound"] and p["start"] < chosen["start"] and p["value"] is not None]
    return make_branch(
        label=label, scope=scope, max_pct=chosen["value"],
        min_pct=lower[-1]["value"] if lower else None,
        basis=_basis_after(seg_text, chosen["end"]),
        condition="after_mixing" if _AFTER_MIXING_HINT.search(seg_text) else None,
        limit_type="impurity" if _IMPURITY_HINT.search(before) else "product",
    )


def parse_branches(max_conc_raw: str | None, product_scope_raw: str | None) -> tuple[list[dict], str]:
    """Parse max concentration text into branches. Returns (branches, parse_status)."""
    if max_conc_raw is None or not max_conc_raw.strip():
        return [], "not_applicable"
    all_pcts = _percentages(max_conc_raw)
    if not all_pcts:
        return [], "raw_only"

    scope_for = _scope_resolver(product_scope_raw)

    def covered(p, chosen, branch):
        if p["value"] is None:
            return False
        if p["lower_bound"]:
            return branch["min_pct"] is not None and round(p["value"], 6) == round(branch["min_pct"], 6)
        return round(p["value"], 6) == round(chosen["value"], 6)

    branches, uncovered = [], 0
    prefix, segs = _segments(max_conc_raw)

    if not segs:
        candidates = [p for p in all_pcts if not p["malformed"] and not p["lower_bound"]]
        values = {round(p["value"], 6) for p in candidates}
        if len(values) == 1:
            b = _branch_from_segment(max_conc_raw, candidates[0], all_pcts, None, scope_for(None))
            branches.append(b)
            uncovered = sum(1 for p in all_pcts if not covered(p, candidates[0], b))
        else:
            uncovered = len(all_pcts)
    else:
        uncovered += len(_percentages(prefix))
        for labels, seg_text in segs:
            pcts = _percentages(seg_text)
            candidates = [p for p in pcts if not p["malformed"] and not p["lower_bound"]]
            if not candidates:
                uncovered += len(pcts)
                continue
            chosen = candidates[0]
            for lab in labels:
                branches.append(_branch_from_segment(seg_text, chosen, pcts, lab, scope_for(lab)))
            uncovered += sum(1 for p in pcts if not covered(p, chosen, branches[-1]))

    if not branches:
        return [], "partial"
    return branches, ("ok" if uncovered == 0 else "partial")


_WHEN_USED_IN = re.compile(r"\bwhen\s+used\s+in\s+([^,;.\n]+)", re.I)


def apply_when_used_in_scope(branches: list[dict], max_conc_raw: str | None) -> list[dict]:
    """Annex IV: "1%, when used in lip products" -> the unscoped limit applies only to that scope."""
    m = _WHEN_USED_IN.search(max_conc_raw or "")
    if not m:
        return branches
    scope = _clean(m.group(1))
    return [{**b, "scope": scope} if b["scope"] is None else b for b in branches]


# --------------------------------------------------------------------------- limits in "Other"

_NUM = r"\d+(?:[.,]\d+)?"
_AFTER_MIX = re.compile(
    r"after\s+mixing\s+under\s+\w*idative\s+conditions\s*the\s*maximum\s*(?:use\s+)?concentra\w*\s+"
    r"(?:applied\s+)?(?:to|on)\s+(?P<target>[^\n]+?)\s+must\s+not\s+exceed\s+(?P<x>" + _NUM + r")\s*%",
    re.I)
_MIX_BASIS = re.compile(
    r"[ \t]*(?:\(\s*(?:calculated\s+)?as\s+(?P<b1>[^()\n]+?)\s*\)"
    r"|calculated\s+as\s+(?P<b2>[^()\n.;]+?)(?=\s*[(.;\n]|\s+or\s|\s*$))", re.I)
_MIX_ALT = re.compile(
    r"[ \t]*(?:\(\s*(?P<y1>" + _NUM + r")\s*%\s*(?:calculated\s+)?as\s+(?P<a1>[^()\n]+?)\s*\)"
    r"|or\s+(?P<y2>" + _NUM + r")\s*%\s*\(\s*(?:calculated\s+)?as\s+(?P<a2>[^()\n]+?)\s*\))", re.I)
_MIX_LABELS = re.compile(r"(?:\(?\s*For\s+)?((?:\(?[a-z]\)\s*(?:,|and|&)?\s*)+):?\s*$")
_AS_FROM = re.compile(r"(?P<d>As\s+from\s+[^,\n]+),\s*$", re.I)


def parse_other_after_mixing(other_raw: str | None, product_scope_raw: str | None) -> list[dict]:
    """Branches for "After mixing under oxidative conditions ... must not exceed X % ..." in Other."""
    if not other_raw:
        return []
    text = other_raw.replace("\xad", "").replace("\r", "")
    text = re.sub(r"[ \t\xa0]+", " ", text)
    scope_for = _scope_resolver(product_scope_raw)
    out = []
    for m in _AFTER_MIX.finditer(text):
        line_start = text.rfind("\n", 0, m.start()) + 1
        prefix = text[line_start: m.start()]
        notes = [f"applied to {_clean(m.group('target'))}"]
        d = _AS_FROM.search(prefix)
        if d:
            notes.append(_clean(d.group("d")))
            prefix = prefix[: d.start()]
        lm = _MIX_LABELS.search(prefix)
        labels = _GROUP_LETTERS.findall(lm.group(1)) if lm else [None]

        pos, basis, alt_pct, alt_basis = m.end(), None, None, None
        bm = _MIX_BASIS.match(text, pos)
        if bm:
            basis = _clean(bm.group("b1") or bm.group("b2"))
            pos = bm.end()
        am = _MIX_ALT.match(text, pos)
        if am:
            alt_pct = float((am.group("y1") or am.group("y2")).replace(",", "."))
            alt_basis = _clean(am.group("a1") or am.group("a2"))
        for lab in dedupe(labels):
            out.append(make_branch(
                label=lab, scope=scope_for(lab), max_pct=float(m.group("x").replace(",", ".")),
                basis=basis, alt_pct=alt_pct, alt_basis=alt_basis,
                condition="after_mixing", note="; ".join(notes)))
    return out


# --------------------------------------------------------------------------- overrides

def load_overrides(path: Path = OVERRIDES_JSON) -> dict[str, dict]:
    with open(path, encoding="utf-8") as f:
        entries = json.load(f)
    out = {}
    for e in entries:
        assert e["rule_id"] not in out, f"duplicate override {e['rule_id']}"
        out[e["rule_id"]] = e
    return out


def apply_overrides(df: pd.DataFrame, overrides: dict[str, dict]) -> pd.DataFrame:
    missing = set(overrides) - set(df["rule_id"])
    assert not missing, f"overrides for unknown rule_ids: {sorted(missing)}"
    df = df.copy()
    for i in df.index[df["rule_id"].isin(overrides)]:
        entry = overrides[df.at[i, "rule_id"]]
        df.at[i, "branches"] = [make_branch(**{**b, "source": "override"}) for b in entry["branches"]]
        df.at[i, "parse_status"] = "curated"
    return df


# --------------------------------------------------------------------------- fragrance allergens

_ALLERGEN_LEAVE_ON = re.compile(r"0[,.]001\s*%\s*in\s+leave-on", re.I)
_ALLERGEN_RINSE_OFF = re.compile(r"0[,.]01\s*%\s*in\s+rinse-off", re.I)


def is_fragrance_allergen(annex: str, *texts: str | None) -> bool:
    if annex != "III":
        return False
    blob = " ".join(t for t in texts if t)
    return bool(_ALLERGEN_LEAVE_ON.search(blob) and _ALLERGEN_RINSE_OFF.search(blob))


# --------------------------------------------------------------------------- table

def _none_if_blank(v: str | None) -> str | None:
    return v if v is not None and v.strip() != "" else None


def _fix_annex_iv_shift(f: dict) -> bool:
    """Annex IV export: when "Product Type" is empty, the next three cells are shifted one right.

    Verified against Regulation 1223/2009 consolidated 18.05.2026, Annex IV. Moves
    [max conc, other, wording] -> [product type, max conc, other] and blanks wording.
    """
    if (f.get("product_scope_raw") or "").strip():
        return False
    f["product_scope_raw"], f["max_conc_raw"], f["other_raw"], f["warning_raw"] = (
        f["max_conc_raw"], f["other_raw"], f["warning_raw"], "")
    return True


def build_rule_table(raw_dir: Path = RAW_DIR, glossary_path: Path | None = GLOSSARY_JSON,
                     overrides_path: Path | None = OVERRIDES_JSON) -> pd.DataFrame:
    known = load_glossary_names(glossary_path) if glossary_path and Path(glossary_path).exists() else None
    rows = []
    for annex in ANNEXES:
        header, data, fname = read_annex(annex, raw_dir)
        idx = {COLUMN_MAP[h]: i for i, h in enumerate(header) if h in COLUMN_MAP}
        missing = REQUIRED_FIELDS - idx.keys()
        if annex != "II":
            missing |= CONDITION_FIELDS - idx.keys()
        assert not missing, (annex, missing)

        seen = Counter()
        for n, rec in enumerate(data, 1):
            f = {k: rec[i] for k, i in idx.items()}
            shift_fixed = _fix_annex_iv_shift(f) if annex == "IV" else False
            get = lambda k: _none_if_blank(f.get(k))
            ref_no = f["ref_no"].strip()
            seen[ref_no] += 1
            # CosIng reuses some reference numbers for different entries; keep all, suffix later ones.
            ref_id = _WS.sub("", ref_no)  # "12 a" -> "12a"; ref_no keeps the source text
            rule_id = f"EU-{annex}-{ref_id}" + (f"#{seen[ref_no]}" if seen[ref_no] > 1 else "")

            deleted = DELETED_MARKER.lower() in (f["substance_name"] or "").lower()
            glossary_name = get("glossary_name")
            if glossary_name is not None and glossary_name.strip() == "-":
                glossary_name = None
            inci = dedupe(split_names(get("identified_raw"), known) + split_names(glossary_name, known))

            branches, parse_status = parse_branches(get("max_conc_raw"), get("product_scope_raw"))
            if annex == "IV":
                branches = apply_when_used_in_scope(branches, get("max_conc_raw"))
            other_branches = []
            if annex == "III":
                have = {(b["label"], b["max_pct"], b["condition"]) for b in branches}
                other_branches = [b for b in parse_other_after_mixing(get("other_raw"), get("product_scope_raw"))
                                  if (b["label"], b["max_pct"], b["condition"]) not in have]
                if other_branches:
                    branches = branches + other_branches
                    if parse_status in ("not_applicable", "raw_only"):
                        parse_status = "ok"
            label_texts = [_label_texts(get("max_conc_raw")), _label_texts(get("other_raw"))]
            for b in branches:
                b["user"] = user_for_branch(b, label_texts)
            allergen = is_fragrance_allergen(annex, get("other_raw"), get("warning_raw"),
                                             get("product_scope_raw"))
            rows.append({
                "rule_id": rule_id,
                "jurisdiction": "EU",
                "annex": annex,
                "ref_no": ref_no,
                "substance_name": f["substance_name"].strip(),
                "glossary_name": glossary_name.strip() if glossary_name else None,
                "inci_names": inci,
                "cas_numbers": extract_ids(get("cas_raw"), _CAS),
                "ec_numbers": extract_ids(get("ec_raw"), _EC),
                "cas_raw": get("cas_raw"),
                "ec_raw": get("ec_raw"),
                "status": "deleted" if deleted else STATUS_BY_ANNEX[annex],
                "product_scope_raw": get("product_scope_raw"),
                "max_conc_raw": get("max_conc_raw"),
                "other_raw": get("other_raw"),
                "warning_raw": get("warning_raw"),
                "branches": branches,
                "parse_status": parse_status,
                "n_branches_from_other": len(other_branches),
                "column_shift_fixed": shift_fixed,
                "is_fragrance_allergen": allergen,
                "allergen_leave_on_pct": 0.001 if allergen else None,
                "allergen_rinse_off_pct": 0.01 if allergen else None,
                "regulation": get("regulation"),
                "update_date": get("update_date"),
                "source_file": fname,
                "source_row": n,
            })
    df = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    assert len(df) == sum(EXPECTED_COUNTS.values()), len(df)
    assert df["rule_id"].is_unique
    assert not df["rule_id"].str.contains(r"\s").any()
    if overrides_path and Path(overrides_path).exists():
        df = apply_overrides(df, load_overrides(overrides_path))
    return df


def build_name_index(df: pd.DataFrame) -> dict[str, list[str]]:
    index: dict[str, list[str]] = defaultdict(list)
    for rule_id, names, cas in zip(df["rule_id"], df["inci_names"], df["cas_numbers"]):
        for key in list(names) + list(cas):
            if rule_id not in index[key]:
                index[key].append(rule_id)
    return dict(sorted(index.items()))


def load_glossary_names(path: Path = GLOSSARY_JSON) -> set[str]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return {normalize_name(v) for v in data.values()}


def glossary_crosscheck(df: pd.DataFrame, glossary: set[str], max_list: int = 30) -> dict:
    names = dedupe(n for lst in df["inci_names"] for n in lst)
    missing = [n for n in names if n not in glossary]
    return {
        "glossary_size": len(glossary),
        "unique_inci_names": len(names),
        "found": len(names) - len(missing),
        "not_found": len(missing),
        "match_rate": (len(names) - len(missing)) / len(names) if names else 0.0,
        "not_found_sample": missing[:max_list],
    }


def to_csv_frame(df: pd.DataFrame) -> pd.DataFrame:
    """List/dict columns serialised as JSON for the CSV copy."""
    out = df.copy()
    for col in ("inci_names", "cas_numbers", "ec_numbers", "branches"):
        out[col] = out[col].map(lambda v: json.dumps(list(v), ensure_ascii=False))
    return out
