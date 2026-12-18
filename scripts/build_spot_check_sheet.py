"""Write docs/spot_check_40_labelsheet.html, a local page on which an expert marks our verifier's answer for 40 products.

Usage: python scripts/build_spot_check_sheet.py          (CPU, no network; reads docs/spot_check_40.csv and the rule table)

Post-hoc, added in v1.2 (18 Dec 2026). The 40 rows are those of scripts/sample_spot_check.py. For every ingredient the page
shows what the verifier says and the Annex entry it cites. The expert presses Agree, Disagree or Unsure, may write a note,
and presses Export CSV. The browser saves spot_check_40_labels.csv, which belongs into docs/. scripts/score_spot_check.py
reads it. The page loads nothing from the internet and sends nothing. No label is filled in here.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pramaan import verifier as V  # noqa: E402

ROWS_CSV = ROOT / "docs/spot_check_40.csv"
OUT = ROOT / "docs/spot_check_40_labelsheet.html"
WORDS = {"not_allowed": "Not allowed", "over_limit": "Over the limit", "within_limit": "Within the limit", "check_limit": "Check the amount",
         "check_scope": "Check whether the entry applies", "not_allowed_for_product_type": "Not allowed in this product type"}
TASKS = {"T1": "Check a whole list", "T2": "Check one amount", "T3": "Allergen declaration", "T5": "List with an invented name"}


def rows() -> list[dict]:
    """The 40 products with the verifier's result per ingredient. Stops if it is not the stored gold answer."""
    rules, out = V.load_data()[0], []
    for r in csv.DictReader(open(ROWS_CSV, encoding="utf-8-sig", newline="")):
        conc = json.loads(r["concentrations"]) if r["concentrations"] else None
        a = V.analyse(r["inci_text"], r["product_type"], r["product_context"] or None, conc)
        gold = json.loads(r["gold_verdict"])
        if ([{k: f[k] for k in ("inci", "rule_id", "verdict")} for f in a["flags"]] != gold["flags"]
                or list(dict.fromkeys(w["inci"] for w in a["label_warnings"])) != gold["label_warnings"] or a["cannot_verify"] != gold["cannot_verify"]):
            raise SystemExit(f"row {r['n']}: the verifier no longer gives the stored gold answer")
        given = {V.normalize_name(k): v for k, v in (conc or {}).items()}
        ingredients = []
        for name, rule_ids, known in V.resolve_ingredients(V.parse_inci(r["inci_text"])):
            says = []
            for rid in rule_ids:
                rule = rules[rid]
                entry = f"Annex {rule['annex']}, entry {rule['ref_no']}"
                flag = next((f for f in a["flags"] if f["inci"] == name and f["rule_id"] == rid), None)
                label = next((w for w in a["label_warnings"] if w["inci"] == name and w["rule_id"] == rid), None)
                if flag:
                    says.append({"verdict": WORDS[flag["verdict"]], "kind": flag["verdict"], "entry": entry, "substance": rule["substance_name"], "why": flag["reason"]})
                if label:
                    says.append({"verdict": "Name the allergen on the label", "kind": "label", "entry": entry, "substance": rule["substance_name"], "why": label["reason"]})
                if not flag and not label:
                    says.append({"verdict": "Nothing to report", "kind": "none", "entry": entry, "substance": rule["substance_name"], "why": "The verifier read this entry and found no duty for this product."})
            if not rule_ids:
                says.append({"verdict": "No restriction found", "kind": "none", "entry": "", "substance": "", "why": "A name of the EU glossary without an entry in Annexes II to VI."} if known
                            else {"verdict": "Cannot verify", "kind": "unknown", "entry": "", "substance": "", "why": "The verifier does not know this name."})
            ingredients.append({"name": name, "amount": given.get(V.normalize_name(name)), "says": says})
        out.append({"n": int(r["n"]), "row_id": r["row_id"], "task": TASKS[r["task"]], "product_type": r["product_type"].replace("_", "-"),
                    "product_context": r["product_context"], "inci_text": r["inci_text"], "ingredients": ingredients})
    return out


def sheet_id(data: list[dict]) -> str:
    """Ties an exported CSV to the sheet it was made with."""
    return hashlib.sha256(json.dumps(data, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:16]


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Pramaan expert check, 40 products</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#F6FAFC;color:#111B31;font:15px/1.6 Inter,"Segoe UI",system-ui,sans-serif}
main{max-width:960px;margin:0 auto;padding:32px 16px 96px}h1{font-size:28px;line-height:1.25;letter-spacing:-.02em;margin:0 0 16px}
h2{font-size:17px;line-height:24px;margin:0}p{max-width:720px;margin:0 0 12px}ul{max-width:720px;padding-left:24px}
.card{background:#fff;border:1px solid #CEDFE7;border-radius:12px;padding:24px;margin:24px 0}.soft{color:#4C6579;font-size:13px}
.bar{position:sticky;top:0;z-index:2;background:#193D56;color:#fff}.bar div{max-width:960px;margin:0 auto;padding:12px 16px;display:flex;gap:12px 24px;flex-wrap:wrap;align-items:center}
.bar button{margin-left:auto}button{font:inherit;font-weight:600;border-radius:8px;border:1px solid #CEDFE7;background:#fff;color:#111B31;padding:8px 16px;cursor:pointer;min-height:40px}
.tw{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:13px;line-height:20px;margin:16px 0}th{text-align:left;color:#4C6579;font-weight:600}
th,td{padding:8px 12px 8px 0;border-bottom:1px solid #E6F2F1;vertical-align:top}td.name{font-weight:600;min-width:140px;overflow-wrap:anywhere}td.v{white-space:nowrap}
.dot{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:8px;background:#B9CBD4}.not_allowed,.over_limit,.not_allowed_for_product_type{background:#A32020}
.check_limit,.check_scope,.unknown,.label{background:#B26B00}.within_limit{background:#177D79}
fieldset{border:0;padding:0;margin:16px 0 8px;display:flex;gap:8px;flex-wrap:wrap}legend{font-weight:600;padding:0;margin-bottom:8px}
label.pick{border:1px solid #5B8A95;border-radius:8px;padding:8px 16px;cursor:pointer;min-height:40px;display:flex;gap:8px;align-items:center}label.pick:has(input:checked){background:#177D79;border-color:#177D79;color:#fff}
textarea,input[type=text]{width:100%;font:inherit;border:1px solid #5B8A95;border-radius:8px;padding:8px 12px;color:inherit;background:#fff}textarea{min-height:64px;resize:vertical}
:focus-visible{outline:3px solid #2E8F8A;outline-offset:2px}.list{overflow-wrap:anywhere;background:#F6FAFC;border-radius:8px;padding:12px}
</style>
</head>
<body>
<div class="bar"><div><b id="count" role="status"></b><span id="saved"></span><button id="export" type="button">Export CSV</button></div></div>
<main>
<h1>Does our rule verifier read EU cosmetic law correctly?</h1>
<p>Thank you for helping. Below are 40 products. For each one, our program checked the ingredient list against Annexes II to VI of Regulation (EC) No 1223/2009 and shows what it found and the Annex entry it used.</p>
<ul>
<li><b>Agree</b> if every line is right for this product and nothing is missing.</li>
<li><b>Disagree</b> if a line is wrong or something is missing. Please say what in the note.</li>
<li><b>Unsure</b> if you cannot decide from what is shown.</li>
</ul>
<p>Please judge against the regulation itself and not against our program. The rule table follows the consolidated text of 18 May 2026 and the CosIng export of 13 November 2026. "Check the amount" means that the list states no amount, so the limit has to be checked by a person.</p>
<p>Your marks stay in this browser until you press Export CSV. The page sends nothing. The browser saves the file <b>spot_check_40_labels.csv</b>, usually in the downloads folder. Please send that file back, or move it into the docs folder of the project.</p>
<p><label for="role"><b>Your background</b>, for example cosmetic chemist or regulatory affairs. Please do not write your name.</label></p>
<input type="text" id="role" maxlength="120" autocomplete="off">
<div id="rows"></div>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
"use strict";
const D = JSON.parse(document.getElementById("data").textContent), KEY = "pramaan-spot-check-" + D.sheet;
let S = {role: "", rows: {}}, canSave = true;
try { S = JSON.parse(localStorage.getItem(KEY)) || S; } catch (e) { canSave = false; }
const el = (tag, text, cls) => { const e = document.createElement(tag); if (text != null) e.textContent = text; if (cls) e.className = cls; return e; };
const row = n => (S.rows[n] = S.rows[n] || {label: "", notes: ""});
function save() {
  if (canSave) try { localStorage.setItem(KEY, JSON.stringify(S)); } catch (e) { canSave = false; }
  const done = D.rows.filter(r => row(r.n).label).length;
  document.getElementById("count").textContent = done + " of " + D.rows.length + " marked";
  document.getElementById("saved").textContent = canSave ? "" : "This browser cannot keep your marks. Export before you close the page.";
}
for (const r of D.rows) {
  const c = el("section", null, "card"), h = el("h2", "Product " + r.n + " of " + D.rows.length);
  h.id = "h" + r.n; c.setAttribute("aria-labelledby", h.id);
  c.append(h, el("p", r.task + ". " + (r.product_type === "leave-on" ? "Leave-on" : "Rinse-off") + " product. Use: " + (r.product_context || "not stated") + ".", "soft"), el("p", r.inci_text, "list"));
  const wrap = el("div", null, "tw"), t = el("table"), head = el("tr");
  for (const x of ["Ingredient", "Our verifier says", "Annex entry", "Why"]) { const th = el("th", x); th.scope = "col"; head.append(th); }
  const th = el("thead"), tb = el("tbody"); th.append(head); t.append(th, tb);
  for (const i of r.ingredients) i.says.forEach((s, k) => {
    const tr = el("tr"), v = el("td", null, "v"), e = el("td", s.entry || "none");
    v.append(el("span", null, "dot " + s.kind), s.verdict);
    if (s.substance) e.append(el("div", s.substance, "soft"));
    tr.append(el("td", k ? "" : i.name + (i.amount == null ? "" : " (" + i.amount + "%)"), "name"), v, e, el("td", s.why));
    tb.append(tr);
  });
  wrap.append(t); c.append(wrap);
  const f = el("fieldset"); f.append(el("legend", "Is this right?"));
  for (const [value, text] of [["agree", "Agree"], ["disagree", "Disagree"], ["unsure", "Unsure"]]) {
    const l = el("label", null, "pick"), b = el("input");
    b.type = "radio"; b.name = "label" + r.n; b.value = value; b.checked = row(r.n).label === value;
    b.addEventListener("change", () => { row(r.n).label = value; save(); });
    l.append(b, text); f.append(l);
  }
  const nl = el("label", "Note for product " + r.n, "soft"), n = el("textarea");
  n.id = "note" + r.n; nl.htmlFor = n.id; n.value = row(r.n).notes;
  n.addEventListener("input", () => { row(r.n).notes = n.value; save(); });
  c.append(f, nl, n); document.getElementById("rows").append(c);
}
const role = document.getElementById("role"); role.value = S.role; role.addEventListener("input", () => { S.role = role.value; save(); });
function csv() {
  // a cell that starts like a formula gets an apostrophe, so a spreadsheet shows it as text
  const q = v => '"' + String(v).replace(/^(?=[=+\-@])/, "'").replace(/\r?\n/g, " ").replace(/"/g, '""') + '"', at = new Date().toISOString();
  const lines = [["sheet", "n", "row_id", "label", "notes", "labeller_background", "exported_at"]];
  for (const r of D.rows) lines.push([D.sheet, r.n, r.row_id, row(r.n).label, row(r.n).notes, S.role, at]);
  return "﻿" + lines.map(l => l.map(q).join(",")).join("\r\n") + "\r\n";
}
document.getElementById("export").addEventListener("click", () => {
  const left = D.rows.filter(r => !row(r.n).label).length;
  if (left && !confirm(left + " products have no mark yet. Export anyway?")) return;
  const a = el("a"); a.href = URL.createObjectURL(new Blob([csv()], {type: "text/csv"})); a.download = "spot_check_40_labels.csv"; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
});
save();
</script>
</body>
</html>
"""


def build() -> str:
    data = rows()
    blob = json.dumps({"sheet": sheet_id(data), "rows": data}, ensure_ascii=False).replace("<", "\\u003c")
    return PAGE.replace("__DATA__", blob)


def main() -> int:
    html = build()
    OUT.write_text(html, encoding="utf-8", newline="\n")
    print(f"wrote {OUT} ({len(html.encode('utf-8')):,} bytes), sheet {sheet_id(rows())}. No label is filled in.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
