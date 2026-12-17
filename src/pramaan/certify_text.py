"""Certify a model answer: check every claim of an answer text against the EU rule table. No model, no GPU.

    from pramaan.certify_text import certify_answer
    item = {"inci_text": "AQUA, GLYCERIN, HYDROQUINONE", "product_type": "leave_on", "product_context": "face cream"}
    result = certify_answer(answer_text, item)      # answer_text holds a <verdict>{...}</verdict> block

Command line:
    python -m pramaan.certify_text --inci "AQUA, GLYCERIN, HYDROQUINONE" --product-type leave_on \\
        --context "face cream" --answer answer.txt        (or --answer - to read the answer from standard input)

Item fields: inci_text (the ingredient list), product_type ("leave_on" or "rinse_off"), and optionally product_context
(for example "face cream") and concentrations ({"INGREDIENT": percent}).

The verifier is the engine that computed our gold answers. "certified" therefore means: agrees with the Pramaan rule
table. It is not an independent or an official check. Cosmetic regulatory information only, not medical or legal advice.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from pramaan import verifier as V
from pramaan.rules import normalize_name
from pramaan.score import _as_list, _input_tokens, _resolve, parse_verdict

PRODUCT_TYPES = ("leave_on", "rinse_off")
CHECKS = ("check_scope", "check_limit")        # the verifier's "the user must look": neither allowed nor prohibited


def open_exception(flag: dict) -> str | None:
    """The condition the verifier could not rule out behind an Annex II check_scope flag, with the conditions of the
    annex entry it points to ("entry 14 in Annex III"); None for any other flag."""
    if flag["annex"] != "II" or "cannot show: " not in flag["reason"]:
        return None
    text = flag["reason"].split("cannot show: ", 1)[1].strip()
    m = re.search(r"(?:entry|number|No) (\d+\w*) (?:in|of) Annex ([IVX]+)", text)
    rule = V.load_data()[0].get(f"EU-{m.group(2)}-{m.group(1)}") if m else None
    return text + (f". {rule['rule_id']}: {V.limit_text(rule)}" if rule else "")


def certify_answer(text: str, item: dict) -> dict:
    """{parsed, claims, certified, needs_check, missed, added, verifier} for one answer text.

    claims     [(kind, ingredient, detail, reason)]; reason is None for a confirmed claim, else why it was rejected
    certified  the answer with the confirmed claims only, or None when the text has no valid <verdict> block
    needs_check  rejected flags for an ingredient and rule where the verifier itself only says check_scope / check_limit:
               {inci, rule_id, claimed, verifier, reason, exception}. Not certified, but not refuted: for example
               "hydroquinone is not_allowed" when the verifier cannot rule out the exception for artificial nail systems.
               Always show them next to the certified answer, or a prohibited ingredient can disappear from it.
    missed     what the rule table requires and the certified answer does not say
    added      the part of missed the answer did not raise at all (missed without the needs_check flags), with the reason
    verifier   the verifier's own full answer
    """
    if item["product_type"] not in PRODUCT_TYPES:
        raise ValueError(f"product_type must be one of {PRODUCT_TYPES}, not {item['product_type']!r}")
    args = (item["inci_text"], item["product_type"], item.get("product_context"), item.get("concentrations"))
    truth = V.analyse(*args)
    pred = parse_verdict(text)
    out = {"parsed": pred is not None, "claims": [], "certified": None, "needs_check": [], "missed": [], "added": [],
           "verifier": truth}
    pred = pred or {}
    to_token = _input_tokens(item["inci_text"])[0]

    def tok(n):
        return _resolve(n, to_token) or (normalize_name(n) if isinstance(n, str) else str(n))

    def annex(rid):
        return rid.split("-")[1] if isinstance(rid, str) and rid.count("-") >= 2 else None

    flags = [f for f in _as_list(pred.get("flags")) if isinstance(f, dict)]
    rep = V.certify({"flags": [{**f, "annex": annex(f.get("rule_id"))} for f in flags], "label_warnings": []}, *args)
    kept = {"flags": [{k: v for k, v in c["claim"].items() if k != "annex"} for c in rep["certified_claims"]],
            "label_warnings": [], "cannot_verify": []}
    open_flags = {(t["inci"], t["rule_id"]): t for t in truth["flags"] if t["verdict"] in CHECKS}
    for c in rep["certified_claims"] + rep["rejected_claims"]:
        f = c["claim"]
        t = open_flags.get((tok(f.get("inci")), f.get("rule_id"))) if "reason" in c else None
        if t:
            out["needs_check"].append({"inci": t["inci"], "rule_id": t["rule_id"], "claimed": f.get("verdict"),
                                       "verifier": t["verdict"], "reason": t["reason"], "exception": open_exception(t)})
        out["claims"].append(("flag", f.get("inci"), f"{f.get('verdict')} ({f.get('rule_id')})", c.get("reason")))
    for kind, label, truth_names, why in (
            ("label_warnings", "label declaration", {t["inci"] for t in truth["label_warnings"]},
             "no label declaration rule for this name here"),
            ("cannot_verify", "cannot verify", {tok(n) for n in truth["cannot_verify"]},
             "the verifier knows this name, or it is not in the list")):
        for n in (x for x in _as_list(pred.get(kind)) if isinstance(x, str)):
            ok = tok(n) in truth_names
            if ok:
                kept[kind].append(n)
            out["claims"].append((label, n, "", None if ok else why))
    if out["parsed"]:
        out["certified"] = kept
    has = {(tok(f.get("inci")), f.get("rule_id")) for f in kept["flags"]}
    said_lw, said_cv = {tok(x) for x in kept["label_warnings"]}, {tok(x) for x in kept["cannot_verify"]}
    out["missed"] = (
        [("flag", t["inci"], f"{t['verdict']} ({t['rule_id']})") for t in truth["flags"]
         if (t["inci"], t["rule_id"]) not in has]
        + [("label declaration", n, "") for n in dict.fromkeys(t["inci"] for t in truth["label_warnings"]) if n not in said_lw]
        + [("cannot verify", n, "") for n in truth["cannot_verify"] if tok(n) not in said_cv])
    seen = {("flag", c["inci"], f"{c['verifier']} ({c['rule_id']})") for c in out["needs_check"]}
    why = {("flag", t["inci"], f"{t['verdict']} ({t['rule_id']})"): t["reason"] for t in truth["flags"]}
    why.update({("label declaration", t["inci"], ""): f"{t['rule_id']}: {t['reason']}" for t in truth["label_warnings"]})
    out["added"] = [(*m, why.get(m, "not in the rule table or the EU ingredient glossary")) for m in out["missed"] if m not in seen]
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m pramaan.certify_text", description=__doc__.splitlines()[0])
    ap.add_argument("--inci", required=True, help="the ingredient list, comma separated")
    ap.add_argument("--product-type", required=True, choices=PRODUCT_TYPES)
    ap.add_argument("--context", default=None, help='for example "face cream"')
    ap.add_argument("--concentrations", default=None, help='JSON, for example {"PHENOXYETHANOL": 0.8}')
    ap.add_argument("--answer", required=True, help="file with the model's answer, or - for standard input")
    a = ap.parse_args(argv)
    text = sys.stdin.read() if a.answer == "-" else Path(a.answer).read_text(encoding="utf-8")
    item = {"inci_text": a.inci, "product_type": a.product_type, "product_context": a.context,
            "concentrations": json.loads(a.concentrations) if a.concentrations else None}
    r = certify_answer(text, item)
    print(json.dumps({k: r[k] for k in ("parsed", "claims", "certified", "needs_check", "added")}, indent=2, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
