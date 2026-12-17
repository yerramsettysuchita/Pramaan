"""Certify Adaption-enhanced rows (E2) and turn them into verified training rows (E3).

certify_row(original_row, gold_meta, enhanced_prompt, enhanced_completion) -> dict with
decision ("keep" | "repair" | "drop"), final_prompt, final_completion, adaption_verdict, reasons and
failed_claims. Uses only the rule table (via the verifier) and the gold meta file; no Adaption calls.

1) PROMPT CHECK (fail = drop)
   Ingredient list extraction rule, applied to the enhanced prompt:
   - Each line is cleaned of markdown (paired **bold** / __bold__ / `code`, leading # headings and
     "-", "*", "1." bullets) and surrounding quotes; single "*" inside names are kept.
   - Candidates: the text after each ingredient label ("ingredients", "ingredient list", "ingredient
     string", "inci", with up to 60 non-colon characters before the colon), after each colon, and the
     whole line (labels such as "СОСТАВ (INCI): AQUA" can be part of the original first name).
   - The candidate is cut at the first sentence boundary: ". " followed (before the next comma or period) by a
     common lowercase English word (is, are, does, under, check, ...), so "...PARFUM. Under the EU..."
     ends at PARFUM while "F.I.L. Z700..." or "C. RETICULATA" are kept.
   - Candidates come from both the raw line and the markdown-cleaned line (label text can contain a
     literal "**"). Each is parsed with verifier.parse_inci; the list passes if any candidate gives
     exactly the original name set, otherwise the longest candidate (the "longest comma-separated
     run") is reported against the original.
   - Single-ingredient items (T2) have no list: the ingredient name itself must appear in the prompt
     (case and punctuation ignored, so "HC Red No. 7" matches "HC RED NO 7"; "(NANO)" must stay).
   Pass only if the parsed name set equals the original set, every "<number>%" of the original prompt
   appears unchanged in the enhanced prompt, the product type word (leave-on / rinse-off) is present,
   and every product-context phrase is still present (its content words, ignoring filler such as
   "products intended for"; a word matches any word starting with it minus its last letter, so "face"
   matches "facial").

2) VERDICT: always the gold compact verdict block from the meta file. Adaption's own block is recorded
   as identical / changed (our schema, different content) / other_schema / unparseable / missing.

3) EXPLANATION CHECK (fail = repair with the template explanation)
   The completion without its <verdict> block (text before and after it), code fences and balanced
   {...} JSON objects. Claims:
   - Annex entry references ("Annex V/1", "Annex V, Entry 12", "Annex VI No 30a", "entry 98 of Annex
     III"). Annex mentions without an entry number are not checked. A claim is attributed to the nearest
     row ingredient named before it on the same line (else the nearest after it); it must name one of
     that ingredient's rules. Without an attributable ingredient it must name a rule of any row ingredient.
   - Percentages attributed to an ingredient the same way: the value must equal a max_pct, min_pct or
     alt_pct of an applicable branch of that ingredient's rules (all its branches when none applies, as
     the verifier then cannot decide scope; impurity limits included), the allergen thresholds 0.001 /
     0.01, or a concentration given in the original prompt. Unattributable percentages are not checked.
   - Regulation numbers ("Regulation (EC) No 1223/2009", "Directive 76/768/EEC"): must be a regulation
     listed in the rule table's regulation column (number/year order ignored).
   - Medical phrases (not stems): "to treat", "treats", "treatment of/for", "cure(s)", "heal",
     "diagnos...", "disease(s)", "prescription(s)" ("treated here as" passes).
   - Conclusions (English rows only): see conclusion_check.
   - Length over 600 characters.
"""
from __future__ import annotations

import json
import re

from pramaan.rules import normalize_name
from pramaan.score import parse_verdict
from pramaan.templates import MAX_EXPLANATION_CHARS
from pramaan.templates import render as render_template
from pramaan.verifier import (ALLERGEN_THRESHOLD, Product, applicable_branches, load_data, name_candidates,
                              parse_inci, resolve_ingredients)

SCHEMA = {"flags", "label_warnings", "cannot_verify"}

# --------------------------------------------------------------------------- prompt check

_MD_PAIR = re.compile(r"\*\*(.+?)\*\*|__(.+?)__|`([^`]*)`")
_HEADING = re.compile(r"^\s*#+\s*")
_BULLET = re.compile(r"^\s*(?:[-•*]|\d+\.)\s+")
_LABEL = re.compile(r"\b(?:ingredients?|inci)\b[^:\n]{0,60}:", re.I)
_SENTENCE_END = re.compile(
    r"\.\s+(?=[^,.]*?\b(?:is|are|does|do|which|under|check|can|it|has|have|must|be|the|this|that|what|"
    r"please|report|flag|list|formula|contains)\b)")
_PCT = re.compile(r"(\d+(?:[.,]\d+)?)\s*[%％]")      # "1,5 %" == "1.5%" (comma or point, any space)
_TYPE_WORDS = {"leave_on": re.compile(r"leave[- ]on", re.I), "rinse_off": re.compile(r"rinse[- ]off|wash[- ]off", re.I)}


def _clean_line(line: str) -> str:
    line = _MD_PAIR.sub(lambda m: next(g for g in m.groups() if g is not None), line)
    line = _BULLET.sub("", _HEADING.sub("", line)).strip()
    return line.strip(" \"'“”")


def _cut_sentence(text: str) -> str:
    text = text.strip().strip("\"'“”")
    cut = _SENTENCE_END.search(text)
    return (text[:cut.start()] if cut else text).strip().strip("\"'“”")


def _candidates(line: str) -> list[str]:
    """The text after each ingredient label, after each colon, and the whole line (sentence-cut)."""
    starts = [m.end() for m in _LABEL.finditer(line)] + [i + 1 for i, ch in enumerate(line) if ch == ":"] + [0]
    return list(dict.fromkeys(_cut_sentence(line[i:]) for i in starts))


def ingredient_list_candidates(prompt: str) -> list[list[str]]:
    """Parsed name lists of every candidate (raw and markdown-cleaned line), longest first."""
    out = []
    for raw in (prompt or "").splitlines():
        for line in dict.fromkeys([_clean_line(raw), raw.strip().strip("\"'“”")]):   # cleaned first
            if line:
                out += [parse_inci(c) for c in _candidates(line)]
    return sorted((c for c in out if c), key=len, reverse=True)


def extract_ingredient_list(prompt: str) -> list[str]:
    """Names of the longest ingredient list in a prompt (see module docstring)."""
    cands = ingredient_list_candidates(prompt)
    return cands[0] if cands else []


def _alnum(s: str) -> str:
    """Upper-case words separated by single spaces, punctuation ignored ("HC Red No. 7" = "HC RED NO 7")."""
    return " " + " ".join(re.findall(r"[A-Z0-9]+", normalize_name(s))) + " "


def _num(s: str) -> float:
    return float(s.replace(",", "."))


def _fmt(x: float) -> str:
    return f"{x:g}"


def percentages(text: str) -> list[float]:
    return [_num(m.group(1)) for m in _PCT.finditer(text or "")]


_CONTEXT_STOPWORDS = {"products", "product", "intended", "for", "in", "of", "the", "and", "or", "a", "an",
                      "to", "use", "used", "with", "substance", "substances", "on"}


def _phrase_present(phrase: str, text: str) -> bool:
    """Every content word of the phrase starts some word of the text (minus its last letter if > 3)."""
    words = re.findall(r"[a-z]+", text.lower().replace("colour", "color"))
    for w in re.findall(r"[a-z]+", phrase.lower().replace("colour", "color")):
        if w in _CONTEXT_STOPWORDS:
            continue
        stem = w[:-1] if len(w) > 3 else w
        if not any(x.startswith(stem) for x in words):
            return False
    return True


def prompt_check(original_prompt: str, meta: dict, enhanced_prompt: str, lang: str = "en") -> list[str]:
    """Reasons to drop the enhanced prompt (empty list = pass).

    Translated rows (lang != "en"): every original name that resolves to a rule or a glossary entry
    must still appear (case and punctuation ignored), otherwise "INCI name translated: X"; label notes
    and unresolvable fragments are ignored by this check; concentrations must be unchanged. The product type
    and context words are translated too, so they are checked for English rows only.
    """
    reasons = []
    enhanced_prompt = enhanced_prompt or ""
    original = parse_inci(meta["inci_text"])
    if lang != "en":
        text = _alnum(enhanced_prompt)
        real = [n for n, rids, in_glossary in resolve_ingredients(original) if rids or in_glossary]
        reasons += [f"INCI name translated: {n}" for n in real if _alnum(n) not in text]
    elif meta["task"] == "T2":
        name = original[0] if original else meta["inci_text"]
        if _alnum(name) not in _alnum(enhanced_prompt):
            reasons.append(f"ingredient missing: {name}")
    else:
        cands = ingredient_list_candidates(enhanced_prompt)
        orig_set = set(original)
        found = next((c for c in cands if set(c) == orig_set), cands[0] if cands else [])
        found_set = set(found)
        reasons += [f"ingredient missing: {n}" for n in original if n not in found_set]
        reasons += [f"ingredient added: {n}" for n in found if n not in orig_set]
    orig_pcts = percentages(original_prompt)
    new_pcts = percentages(enhanced_prompt)
    missing = [p for p in orig_pcts if not any(abs(p - q) < 1e-12 for q in new_pcts)]
    extra = [q for q in new_pcts if not any(abs(p - q) < 1e-12 for p in orig_pcts)]
    for i, p in enumerate(missing):
        reasons.append(f"concentration changed: {_fmt(p)} -> {_fmt(extra[i])}" if i < len(extra)
                       else f"concentration missing: {_fmt(p)}")
    if lang != "en":
        return reasons
    ptype = meta["product_type"]
    if not _TYPE_WORDS[ptype].search(enhanced_prompt):
        other = "rinse_off" if ptype == "leave_on" else "leave_on"
        word = ptype.replace("_", "-")
        reasons.append(f"product type changed: {word} -> {other.replace('_', '-')}"
                       if _TYPE_WORDS[other].search(enhanced_prompt) else f"product type missing: {word}")
    for phrase in [p.strip() for p in (meta.get("product_context") or "").split(",") if p.strip()]:
        if not _phrase_present(phrase, enhanced_prompt):
            reasons.append(f"product context missing: {phrase}")
    return reasons


# --------------------------------------------------------------------------- verdict

def adaption_verdict_status(enhanced_completion, gold: dict) -> str:
    v = parse_verdict(enhanced_completion)
    if v is None:
        has_tags = isinstance(enhanced_completion, str) and "<verdict>" in enhanced_completion
        return "unparseable" if has_tags else "missing"
    if v == gold:
        return "identical"
    return "changed" if set(v) == SCHEMA else "other_schema"


def verdict_block(gold: dict) -> str:
    return "<verdict>" + json.dumps(gold, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "</verdict>"


# --------------------------------------------------------------------------- explanation check

_ANNEX = r"(III|II|IV|VI|V)"
_ENTRY = r"(\d+[a-z]?)\b(?![\d.,]*\s*%)"
_ANNEX_WORD = r"(?:Annexe?|Anhang|Anexo|Allegato|अनुलग्नक|అనుబంధం)"   # English plus common translations
_ANNEX_ENTRY = re.compile(
    rf"(?<!\w){_ANNEX_WORD}\s+{_ANNEX}\b\s*(?:[,/(:–-]\s*)?(?:(?:entry|entries|no\.?|n[°º]|nr\.?|number|entr[ée]e|eintrag|n[úu]mero|ref(?:erence)?\.?(?:\s*no\.?)?|#)\s*)?"
    rf"{_ENTRY}", re.I)
_ENTRY_OF_ANNEX = re.compile(rf"\b(?:entry|no\.?)\s*(\d+[a-z]?)\s+(?:of|in)\s+{_ANNEX_WORD}\s+{_ANNEX}\b", re.I)
_REGULATION = re.compile(r"(?:Regulation|Directive|\bNo\.?)\s*(?:\((?:EC|EU|EEC)\)\s*)?(?:No\.?\s*)?"
                         r"(\d{1,4}/\d{1,4})(?:/(?:EEC|EC|EU))?", re.I)
_MEDICAL = re.compile(r"\bto\s+treat\b|\btreats\b|\btreatment\s+(?:of|for)\b|\bcures?\b|\bheal\b|\bdiagnos\w*|"
                      r"\bdiseases?\b|\bprescriptions?\b", re.I)


def _strip_balanced_braces(text: str) -> str:
    """Remove {...} spans that close; an unclosed "{" is kept as text."""
    out, i = [], 0
    while i < len(text):
        if text[i] == "{":
            depth, j = 0, i
            while j < len(text):
                depth += {"{": 1, "}": -1}.get(text[j], 0)
                if depth == 0:
                    break
                j += 1
            if j < len(text):
                i = j + 1
                continue
        out.append(text[i])
        i += 1
    return "".join(out)


def explanation_text(enhanced_completion) -> str:
    """The completion without its <verdict> block (before and after it), code fences or JSON objects."""
    text = enhanced_completion if isinstance(enhanced_completion, str) else ""
    text = re.sub(r"<verdict>.*?(?:</verdict>|$)", "", text, flags=re.S)
    text = re.sub(r"```(?:json)?.*?```", "", text, flags=re.S)
    return _strip_balanced_braces(text).strip()


def known_regulations() -> set[tuple[str, str]]:
    rules = load_data()[0]
    keys = set()
    for r in rules.values():
        for m in re.finditer(r"(\d{1,4})/(\d{1,4})", r.get("regulation") or ""):
            keys.add(tuple(sorted(m.groups())))
    return keys


class _RowFacts:
    """Ingredient names, their rules and the allowed percentages for one row."""

    def __init__(self, meta: dict):
        self.rules = load_data()[0]
        self.product = Product(meta["product_type"], meta.get("product_context"))
        names = parse_inci(meta["inci_text"])
        self.rules_of = {n: rids for n, rids, _ in resolve_ingredients(names)}
        self.concs = [float(v) for v in (meta.get("concentrations") or {}).values() if v is not None]
        pats = []
        for n in names:
            for c in dict.fromkeys([n] + name_candidates(n)):
                if len(c) >= 3:
                    pats.append((re.compile(r"(?<![A-Za-z0-9])" + re.escape(c) + r"(?![A-Za-z0-9])", re.I), n))
        self.patterns = pats

    def ingredient_near(self, line: str, pos: int) -> str | None:
        before, after = None, None
        for pat, name in self.patterns:
            for m in pat.finditer(line):
                if m.end() <= pos and (before is None or m.end() > before[0]):
                    before = (m.end(), name)
                elif m.start() >= pos and (after is None or m.start() < after[0]):
                    after = (m.start(), name)
        return before[1] if before else (after[1] if after else None)

    def all_rule_ids(self) -> list[str]:
        return sorted({r for rids in self.rules_of.values() for r in rids})

    def allowed_pcts(self, name: str) -> list[float]:
        vals = set(self.concs) | set(ALLERGEN_THRESHOLD.values())
        for rid in self.rules_of.get(name, []):
            rule = self.rules[rid]
            applicable, _ = applicable_branches(rule, self.product)
            branches = applicable or rule["branches"]
            branches = list(branches) + [b for b in rule["branches"] if b["limit_type"] == "impurity"]
            for b in branches:
                vals |= {b[k] for k in ("max_pct", "min_pct", "alt_pct") if b[k] is not None}
        return sorted(vals)


def _base(rid: str) -> str:
    return rid.split("#", 1)[0]


def explanation_check(meta: dict, text: str) -> list[dict]:
    """Failed claims in an explanation (empty list = pass)."""
    facts = _RowFacts(meta)
    failed = []
    if len(text) > MAX_EXPLANATION_CHARS:
        failed.append({"type": "length", "claim": f"{len(text)} characters",
                       "truth": f"at most {MAX_EXPLANATION_CHARS} characters"})
    for line in text.splitlines():
        annex_claims = [(m.start(), m.group(1).upper(), m.group(2).lower()) for m in _ANNEX_ENTRY.finditer(line)]
        annex_claims += [(m.start(), m.group(2).upper(), m.group(1).lower()) for m in _ENTRY_OF_ANNEX.finditer(line)]
        for pos, annex, entry in annex_claims:
            claimed = f"EU-{annex}-{entry}"
            name = facts.ingredient_near(line, pos)
            pool = facts.rules_of.get(name, []) if name else facts.all_rule_ids()
            if not any(_base(r).lower() == claimed.lower() for r in pool):
                truth = (f"{name} -> {', '.join(pool) if pool else 'no rule in Annexes II-VI'}" if name
                         else f"row rules: {', '.join(pool) if pool else 'none'}")
                failed.append({"type": "annex_entry", "ingredient": name, "claim": f"Annex {annex}/{entry}",
                               "claimed_rule_id": claimed, "truth": truth, "context": line.strip()[:200]})
        for m in _PCT.finditer(line):
            value = _num(m.group(1))
            name = facts.ingredient_near(line, m.start())
            if not name:
                continue
            allowed = facts.allowed_pcts(name)
            if not any(abs(value - a) < 1e-9 for a in allowed):
                rid = ", ".join(facts.rules_of.get(name, [])) or "no rule"
                rule_vals = [a for a in allowed if a not in set(ALLERGEN_THRESHOLD.values()) | set(facts.concs)]
                failed.append({"type": "percentage", "ingredient": name, "claim": f"{_fmt(value)} %",
                               "truth": f"{name} ({rid}): rule values "
                                        f"{', '.join(_fmt(a) for a in rule_vals) or 'none'}",
                               "context": line.strip()[:200]})
    known = known_regulations()
    for m in _REGULATION.finditer(text):
        num = m.group(1)
        if tuple(sorted(num.split("/"))) not in known:
            failed.append({"type": "regulation", "claim": m.group(0).strip(),
                           "truth": "not a regulation listed in the rule table"})
    for m in _MEDICAL.finditer(text):
        failed.append({"type": "medical", "claim": m.group(0), "truth": "medical wording is not allowed"})
    unique = {}
    for f in failed:                       # the same claim repeated on one line counts once
        unique.setdefault((f["type"], f.get("ingredient"), f["claim"].lower(), f.get("context")), f)
    return list(unique.values())


# --------------------------------------------------------------------------- conclusion check (English only)

# Stated conclusions, detected per sentence. Negated forms are matched first and removed, so "not
# allowed" is not also read as "allowed" and "non-compliant" not as "compliant".
_NOT_NEGATIVE = re.compile(r"\bnot\s+(?:prohibited|banned|restricted|forbidden)\b", re.I)
_NEGATIVE = re.compile(r"\bnot\s+(?:allowed|permitted|authori[sz]ed|compliant)\b|\bnon-?\s?compliant\b|\bprohibited\b|"
                       r"\bbanned\b|\bforbidden\b|\bmust\s+not\s+be\s+used\b|\bcannot\s+be\s+used\b", re.I)
_SCOPED_AFTER = re.compile(r"\s+(?:in|for|on|from|when|as)\b", re.I)    # "prohibited in eye products" = scoped
_OVER = re.compile(r"\bexceeds\b|\bexceeding\s+the\b|\bover\s+the\s+(?:limit|maximum)\b|\babove\s+the\s+(?:limit|maximum)\b",
                   re.I)
_POSITIVE = re.compile(r"\b(?:is|are|remains?|be)\s+(?:\w+ly\s+)?(?:allowed|permitted|compliant|authori[sz]ed)\b|"
                       r"(?:^|:)\s*(?:allowed|permitted|compliant)\b|\bwithin\s+(?:the\s+)?(?:\w+\s+)?(?:limit|maximum)\b",
                       re.I)
_ONLY_IN = re.compile(r"\bonly\s+(?:be\s+used\s+)?(?:in|for)\s+(?:use\s+in\s+)?([^.;:\n]+)", re.I)
_HEDGE = re.compile(r"\b(?:if|unless|provided|assuming|whether|should|when|once)\b", re.I)
_LABELLING = re.compile(r"\b(?:label\w*|declar\w*|nomenclature|threshold\w*|ingredients?\s+list\w*|listed\s+on)\b", re.I)
_MASKS = [re.compile(r"\b(?:Annexe?|Annexes)\s+[IVX]+(?:\s*(?:,|and|to|-|–)\s*[IVX]+)*\s*\([^)]*\)", re.I),  # annex titles
          re.compile(r"\bprohibited\s+substances\b|\bcolou?rants?\s+allowed\b|\ballowed\s+colou?rants?\b", re.I)]
_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")

NEGATIVE_OK = {"not_allowed", "not_allowed_for_product_type", "over_limit"}
OVER_OK = {"over_limit", "not_allowed", "not_allowed_for_product_type"}
POSITIVE_BAD = {"not_allowed", "not_allowed_for_product_type", "over_limit"}


def _mask(text: str, pat: re.Pattern) -> str:
    return pat.sub(lambda m: "#" * len(m.group(0)), text)


def _conclusions(sentence: str) -> list[tuple[int, str, str | None]]:
    """[(position, kind, only_scope)] for one sentence; kind in negative / over / positive / only."""
    out = [(m.start(), "only", m.group(1).replace("**", "").strip(" *_")) for m in _ONLY_IN.finditer(sentence)]
    if _HEDGE.search(sentence) or _LABELLING.search(sentence):   # conditional or labelling statements
        return out
    masked = sentence.replace("**", "  ").replace("__", "  ")
    for pat in _MASKS:
        masked = _mask(masked, pat)
    not_negative = [m.start() for m in _NOT_NEGATIVE.finditer(masked)]
    masked = _mask(masked, _NOT_NEGATIVE)
    for m in _NEGATIVE.finditer(masked):
        if not _SCOPED_AFTER.match(masked, m.end()):
            out.append((m.start(), "negative", None))
    masked = _mask(masked, _NEGATIVE)
    out += [(m.start(), "over", None) for m in _OVER.finditer(masked)]
    masked = _mask(masked, _OVER)
    out += [(m.start(), "positive", None) for m in _POSITIVE.finditer(masked)]
    out += [(p, "positive", None) for p in not_negative]
    return out


def _scope_texts(facts: "_RowFacts", name: str) -> list[str]:
    texts = []
    for rid in facts.rules_of.get(name, []):
        rule = facts.rules[rid]
        texts += [b["scope"] for b in rule["branches"] if b["scope"]]
        if rule.get("product_scope_raw"):
            texts.append(rule["product_scope_raw"])
    return texts


def conclusion_check(meta: dict, text: str) -> list[dict]:
    """Stated conclusions per ingredient that disagree with the gold verdict (empty list = pass).

    A conclusion is attributed to the nearest row ingredient named before it in the same sentence
    (else the nearest after it); sentences without a row ingredient are skipped. Agreement:
    - positive (allowed / permitted / compliant / within): no gold flag for it is not_allowed,
      not_allowed_for_product_type or over_limit;
    - negative (not allowed / prohibited / banned / non-compliant): a gold flag is not_allowed,
      not_allowed_for_product_type or over_limit, or check_scope on an Annex II rule (conditional ban);
    - over (exceeds / over the limit): a gold flag is over_limit, not_allowed or
      not_allowed_for_product_type;
    - "only in/for X": every content word of X appears in a branch scope (or the product-scope text) of
      the ingredient's rules.
    Not read as conclusions: hedged sentences (if / unless / provided / whether / should / when /
    once) and labelling sentences (label, declare, threshold, nomenclature, ingredient list), which
    are checked for "only in X" only; annex titles such as "Annex II (Prohibited Substances)";
    scoped bans ("prohibited in eye products", "must not be used in ..."), which are not total bans.
    """
    facts = _RowFacts(meta)
    flags = meta["gold_full"]["flags"]
    failed = []
    for sentence in _SENTENCE.split(text):
        for pos, kind, scope in _conclusions(sentence):
            name = facts.ingredient_near(sentence, pos)
            if not name:
                continue
            verdicts = {f["verdict"] for f in flags if f["inci"] == name}
            annex2_scope = any(f["verdict"] == "check_scope" and f["annex"] == "II" for f in flags if f["inci"] == name)
            truth = (f"{name}: gold verdict {', '.join(sorted(verdicts))}" if verdicts
                     else f"{name}: no restriction flag")
            if kind == "positive":
                ok = not (verdicts & POSITIVE_BAD)
            elif kind == "negative":
                ok = bool(verdicts & NEGATIVE_OK) or annex2_scope
            elif kind == "over":
                ok = bool(verdicts & OVER_OK)
            else:
                scopes = _scope_texts(facts, name)
                ok = any(_phrase_present(scope, s) for s in scopes)
                truth = f"{name}: rule scopes {' | '.join(scopes) if scopes else 'none (no product restriction)'}"
            if not ok:
                claim = f"only in {scope}" if kind == "only" else kind
                failed.append({"type": "conclusion", "ingredient": name, "claim": claim[:80], "truth": truth,
                               "context": sentence.strip()[:200]})
    unique = {}
    for f in failed:
        unique.setdefault((f["ingredient"], f["claim"].lower(), f["context"]), f)
    return list(unique.values())


# --------------------------------------------------------------------------- row

def certify_row(original_row: dict, gold_meta: dict, enhanced_prompt, enhanced_completion, lang: str = "en") -> dict:
    """keep / repair / drop one enhanced row.

    Repair = gold verdict block + our template explanation in the row's own language
    (data/curation/explanation_templates_v1.json). For translated rows the conclusion check and the
    medical word list are English-only, so they are not applied.
    """
    gold = gold_meta["gold"]
    prompt_reasons = prompt_check(original_row["prompt"], gold_meta, enhanced_prompt, lang)
    verdict_status = adaption_verdict_status(enhanced_completion, gold)
    expl = explanation_text(enhanced_completion)
    if not expl:
        failed = [{"type": "missing", "claim": "no explanation text", "truth": "an explanation is required"}]
    else:
        failed = explanation_check(gold_meta, expl)
        if lang == "en":
            failed += conclusion_check(gold_meta, expl)
        else:
            failed = [f for f in failed if f["type"] != "medical"]
    if prompt_reasons:
        decision = "drop"
    elif failed:
        decision = "repair"
    else:
        decision = "keep"
    final_expl = expl if not failed else render_template(gold_meta["gold_full"], gold_meta["product_type"], lang)
    final_completion = None
    if decision != "drop":
        final_completion = verdict_block(gold) + (f"\n{final_expl}" if final_expl else "")
    reasons = prompt_reasons + [f"explanation {f['type']}: {f['claim']}" for f in failed]
    return {
        "row_id": original_row.get("row_id") or gold_meta["row_id"],
        "task": gold_meta["task"],
        "lang": lang,
        "decision": decision,
        "final_prompt": None if decision == "drop" else enhanced_prompt,
        "final_completion": final_completion,
        "adaption_verdict": verdict_status,
        "prompt_reasons": prompt_reasons,
        "failed_claims": failed,
        "reasons": reasons,
    }
