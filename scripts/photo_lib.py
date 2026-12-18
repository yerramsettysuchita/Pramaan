"""Photo to verdict, shared code of the Kaggle notebook and of scripts/photo_demo.py (the notebook carries this file).

Post-hoc, added in v1.2 (18 Dec 2026). No model is loaded here. It holds the reading prompt, the parser of the reading, the
rule rows found by public retrieval, and the comparison of a photo's reading and verdict with the typed truth.
"""
from __future__ import annotations

import re

READ_PROMPT = """This is a photo of a cosmetic product label. Copy the ingredient list exactly as it is printed.

Answer with exactly two lines and nothing else:
INGREDIENTS: the names in printed order, separated by commas
PRODUCT TYPE: the kind of product if the label shows it, for example face cream or shampoo, else unknown

Do not correct, translate, complete or guess a name. Leave out everything that is not part of the ingredient list. If no ingredient list is readable, write INGREDIENTS: none"""

RINSE_OFF = ("shampoo", "shower", "soap", "cleanser", "cleansing", "face wash", "body wash", "hand wash", "conditioner", "toothpaste", "scrub",
             "rinse-off", "rinse off", "bath", "gel douche", "savon", "shaving foam", "mouthwash")
LEAVE_ON = ("cream", "lotion", "serum", "moisturi", "balm", "deodorant", "sunscreen", "sun", "perfume", "parfum", "oil", "lipstick", "leave-on",
            "leave on", "make-up", "makeup", "foundation", "mascara", "toner", "creme", "crème", "gel", "butter", "kajal", "leave-in")


def parse_reading(text: str) -> dict:
    """{ingredients, product, problems} from the two lines of stage 1. Nothing is repaired except line breaks and the heading."""
    problems = []
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).replace("**", "").strip()
    m = re.search(r"INGREDIENTS\s*:\s*(.*?)(?=\n\s*PRODUCT TYPE\s*:|\Z)", text, re.S | re.I)
    t = re.search(r"PRODUCT TYPE\s*:\s*(.*)", text, re.I)
    if not m:
        problems.append("the reading does not have the asked form")
    names = " ".join((m.group(1) if m else "").split())
    names = re.sub(r"^(ingredients|ingrédients|ingredientes|inci|composition)\s*[:\-]\s*", "", names, flags=re.I).rstrip(". ")
    if names.lower() in ("", "none", "unknown"):
        names = ""
        problems.append("no ingredient list was read")
    product = t.group(1).strip().rstrip(".") if t else ""
    return {"ingredients": names, "product": "" if product.lower() in ("unknown", "none", "") else product, "problems": problems}


def product_type(product: str) -> tuple[str, bool]:
    """(leave_on or rinse_off, True when the words show it). Without a hint it is leave_on, the stricter assumption for most limits."""
    words = product.lower()
    if any(w in words for w in RINSE_OFF):
        return "rinse_off", True
    return "leave_on", any(w in words for w in LEAVE_ON)


def public_context(inci_text: str, public, ei, verifier) -> tuple[str, dict]:
    """E5's rule rows, found by public retrieval and not by the resolver behind the gold answers. The line format is E5's own.
    Also says which rows the resolver would have added, so the difference is visible."""
    rules = verifier.load_data()[0]
    lines, found = [], []
    for name, ids in public.retrieve(inci_text):
        for rid in ids:
            lines.append(ei.rule_row_line(name, rules[rid]))
            found.append(rid)
    resolver = [rid for _, ids, _ in verifier.resolve_ingredients(verifier.parse_inci(inci_text)) for rid in ids]
    body = "\n".join(f"- {x}" for x in dict.fromkeys(lines)) or "- (no rule rows found for these names)"
    return f"{ei.RULE_CONTEXT_HEADER}\n{body}", {"rows": sorted(set(found)), "only_resolver": sorted(set(resolver) - set(found)),
                                               "only_public": sorted(set(found) - set(resolver))}


def compare_names(read: str, truth: str, verifier) -> dict:
    """Counts of names, after the resolver's own parsing and normalisation. Two names are the same when their normalised
    forms are equal. Names that differ only in a bracket part, which the resolver reads as the same name, also match."""
    got, want = verifier.parse_inci(read), verifier.parse_inci(truth)
    left, pairs = list(want), {}
    for same in (lambda a, b: a == b, lambda a, b: bool(set(verifier.name_candidates(a)) & set(verifier.name_candidates(b)))):
        for g in got:
            if g not in pairs:
                hit = next((w for w in left if same(g, w)), None)
                if hit is not None:
                    pairs[g] = hit
                    left.remove(hit)
    return {"true_names": len(want), "read_names": len(got), "matched": len(pairs), "missed": left,
            "extra": [g for g in got if g not in pairs], "pairs": pairs}


def verdict_groups(result: dict, pairs: dict | None, verifier) -> dict:
    """What a person sees: the model's claims in three groups, and what the verifier added. Names of the photo's reading are
    replaced by the true names they were matched with, so that a bracket does not count as another verdict."""
    norm = lambda n: (pairs or {}).get(verifier.normalize_name(str(n or "")), verifier.normalize_name(str(n or "")))
    need = {(norm(c["inci"]), f"{c['claimed']} ({c['rule_id']})") for c in result["needs_check"]}
    out = {"confirmed": set(), "needs a check": need, "rejected": set(), "added": {(norm(m[1]), f"{m[0]} {m[2]}".strip()) for m in result["added"]}}
    for kind, name, detail, why in result["claims"]:
        key = (norm(name), detail or kind)
        if why is None:
            out["confirmed"].add(key)
        elif key not in need:
            out["rejected"].add(key)
    return {k: sorted(v) for k, v in out.items()}


def verifier_groups(result: dict, pairs: dict | None, verifier) -> list:
    """The verifier's own full answer as sorted claims."""
    norm = lambda n: (pairs or {}).get(verifier.normalize_name(n), verifier.normalize_name(n))
    v = result["verifier"]
    return sorted([(norm(f["inci"]), f["rule_id"], f["verdict"]) for f in v["flags"]] + [(norm(n), "", "cannot verify") for n in v["cannot_verify"]]
                  + [(norm(w["inci"]), w["rule_id"], "label") for w in v["label_warnings"]])


def score_photo(photo: dict, truth: dict, verifier) -> dict:
    """One photo. photo holds the reading and the certified results of both texts."""
    names = compare_names(photo["reading"]["ingredients"], truth["ingredients"], verifier)
    a, b = photo.get("from_photo"), photo["from_truth"]
    same = a is not None and verdict_groups(a, names["pairs"], verifier) == verdict_groups(b, None, verifier)
    return {"photo": photo["photo"], **{k: names[k] for k in ("true_names", "read_names", "matched", "missed", "extra")},
            "product_type_read": photo["product_type"], "product_type_shown": photo["product_type_shown"], "product_type_true": truth["product_type"],
            "same_model_verdict": same,
            "same_verifier_verdict": a is not None and verifier_groups(a, names["pairs"], verifier) == verifier_groups(b, None, verifier)}


def totals(scores: list[dict]) -> dict:
    """Counts over all photos. No percentages, because there are too few photos for them."""
    s = lambda k: sum(r[k] for r in scores)
    return {"photos": len(scores), "true_names": s("true_names"), "read_names": s("read_names"), "matched": s("matched"),
            "photos_with_every_name": sum(r["matched"] == r["true_names"] == r["read_names"] for r in scores),
            "product_type_right": sum(r["product_type_read"] == r["product_type_true"] for r in scores),
            "same_model_verdict": s("same_model_verdict"), "same_verifier_verdict": s("same_verifier_verdict")}
