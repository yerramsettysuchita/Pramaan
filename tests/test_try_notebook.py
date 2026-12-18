"""kaggle/notebooks/pramaan_try.ipynb with the FAKE engine (no GPU, no model), on the two public datasets as they were built."""
import json
import os
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import build_try_notebook as T  # noqa: E402
import run_notebook_local as L  # noqa: E402
from build_try_notebook import RETRIEVAL_WORDING  # noqa: E402

ONE = {"ingredients": "AQUA, GLYCERIN, HYDROQUINONE, LINALOOL, NOTAREALNAME EXTRACT", "product_type": "leave_on",
       "product": "face cream", "concentrations": {}}
# product 1 of the notebook and E5's real answer to it (Kaggle GPU run of 17 Dec 2026, results/Pramaan Try.zip)
CREAM = {"ingredients": "AQUA, GLYCERIN, HYDROQUINONE, PHENOXYETHANOL, LINALOOL, PARFUM", "product_type": "leave_on",
         "product": "face cream", "concentrations": {}}
E5_ANSWER = ('<verdict>{"flags":[{"inci":"HYDROQUINONE","rule_id":"EU-II-1339","verdict":"not_allowed"},{"inci":"PHENOXYETHANOL",'
             '"rule_id":"EU-V-29","verdict":"check_limit"}],"label_warnings":["LINALOOL"],"cannot_verify":[]}</verdict>\nText.')


@pytest.fixture(scope="module")
def inputs(tmp_path_factory):
    """The public datasets: hard links to the built v1.1 folders (pramaan-code version 4, pramaan-eu-cosmetic-rules)."""
    root = tmp_path_factory.mktemp("kaggle_input")
    for slug in ("pramaan-code", "pramaan-eu-cosmetic-rules"):
        shutil.copytree(ROOT / "release/v1.1/kaggle" / slug, root / slug, copy_function=_link)
    return root


def _link(a, b):
    try:
        os.link(a, b)
    except OSError:
        shutil.copy2(a, b)


def run(inputs, tmp_path, monkeypatch, products, arm, upto=None, answer=None):
    for k, v in {"PRAMAAN_ENGINE": "fake", "PRAMAAN_WORK_DIR": str(tmp_path / "w"), "PRAMAAN_INPUT_ROOT": str(inputs),
                 "PRAMAAN_TRY_ARM": arm or "", "PRAMAAN_TRY_PRODUCTS": json.dumps(products) if products else ""}.items():
        monkeypatch.setenv(k, v)
    for k in ("PRAMAAN_ADAPTERS_ROOT", "PRAMAAN_ADAPTERS_E5_ROOT"):
        monkeypatch.setenv(k, os.environ.get(k, ""))
        monkeypatch.delenv(k)
    path, mods = list(sys.path), {m: v for m, v in sys.modules.items() if m == "pramaan" or m.startswith("pramaan.")}
    for m in mods:
        del sys.modules[m]
    ns, shown = {"__name__": "__try__"}, []
    try:
        for src in [c for c in L.code_cells(T.OUT)][:upto]:
            src = src.replace("\nRESULTS = []", "\nshow = _cap\nif _answer: ANSWERS = {i: {\"text\": _answer} for i in ANSWERS}\nRESULTS = []")
            ns.update(_cap=shown.append, _answer=answer)
            exec(compile(src, "<cell>", "exec"), ns)
        assert str(inputs) in str(Path(ns["V"].__file__).resolve()) or Path(inputs).resolve() in Path(ns["V"].__file__).resolve().parents
    finally:
        sys.path[:] = path
        for m in [m for m in sys.modules if m == "pramaan" or m.startswith("pramaan.")]:
            del sys.modules[m]
        sys.modules.update(mods)
    return ns, "\n".join(shown)


def group(html, name):
    """The part of the page that belongs to one group (from its heading to the next one)."""
    return next(x for x in html.split("data-group='")[1:] if x.startswith(name))


def test_committed_notebook_is_the_build(tmp_path):
    T.write_notebook(tmp_path / "n.ipynb", T.build_cells())
    assert T.OUT.read_bytes() == (tmp_path / "n.ipynb").read_bytes()
    src = "".join(L.code_cells(T.OUT))
    text = "".join("".join(c["source"]) for c in json.loads(T.OUT.read_text(encoding="utf-8"))["cells"])
    assert "peft" not in src and "—" not in text
    assert not any(s in src for s in ("pramaan-adapters", "pramaan-test", "test_v1"))     # the header links to the adapter datasets, the code never reads them
    assert "pramaan-test" not in text and "test_v1" not in text
    assert RETRIEVAL_WORDING in text and "Not medical, legal or safety advice" in text


def test_no_cell_mixes_an_html_block_with_markdown():
    """Kaggle shows ** and [..](..) as plain characters inside an HTML block. Holds for both public notebooks."""
    import build_results_notebook as B
    from review_notebooks import mixed_cells
    for p in (T.OUT, B.OUT):
        assert mixed_cells(json.loads(p.read_text(encoding="utf-8"))) == [], p.name
    old = {"cells": [{"cell_type": "markdown", "source": ["<div>\n", "\n", "**Status.** Text.\n", "\n", "</div>"]}]}
    assert mixed_cells(old) == [0]
    for hero, n in ((T.HERO, 7), (B.HERO, 7 + B.WITH_PHOTO)):
        assert hero.count("<a ") == hero.count("border-radius:999px") == hero.count("text-decoration:none") == n
        assert "underline" not in hero and "<style" not in hero


def test_the_status_text_is_the_saved_run():
    log = json.loads((ROOT / "results/try_run_v1/pramaan-try-v1.log").read_text(encoding="utf-8"))
    assert f"about {log[-1]['time'] / 60:.0f} minutes" in T.STATUS and "E5 answered all three products" in T.STATUS
    assert T.INTRO.count("The notebook sorts every claim") == 1 and "earlier version" not in T.INTRO


def test_only_the_files_of_the_chosen_arm_are_read_and_checked(inputs, tmp_path, monkeypatch, capfd):
    run(inputs, tmp_path, monkeypatch, [ONE], "E4", upto=3)
    out = capfd.readouterr().out
    assert "pramaan-eu-cosmetic-rules, adapters/e4/: 11 files match" in out and "pramaan-code: 47 files match" in out
    assert (tmp_path / "w/adapters/models/e4_v1/adapter/adapter_model.safetensors").is_file()
    assert not (tmp_path / "w/adapters/models/e5_v1").exists()


def test_a_changed_adapter_stops(inputs, tmp_path, monkeypatch, capfd):
    bad = tmp_path / "in"
    shutil.copytree(inputs, bad, copy_function=_link)
    f = bad / "pramaan-eu-cosmetic-rules/adapters/e5/adapter_config.json"
    raw = f.read_bytes()
    f.unlink()                                                               # a new file, not the hard link
    f.write_bytes(raw + b" ")
    with pytest.raises(SystemExit, match="differ from the manifest"):
        run(bad, tmp_path, monkeypatch, [ONE], "E5", upto=2)
    shutil.rmtree(bad / "pramaan-eu-cosmetic-rules")
    with pytest.raises(SystemExit, match="Attach the dataset suchitayerramsetty/pramaan-eu-cosmetic-rules"):
        run(bad, tmp_path, monkeypatch, [ONE], "E5", upto=2)


def test_good_answer_is_certified_in_full(inputs, tmp_path, monkeypatch, capfd):
    two = {**ONE, "ingredients": "HC YELLOW NO 7", "product": "hair dye substance in oxidative hair dye products",
           "concentrations": {"HC YELLOW NO 7": 0.325}}
    ns, html = run(inputs, tmp_path, monkeypatch, [ONE, two], "E3")          # the fake E3 answers with the verifier's answer
    a, b = ns["RESULTS"]
    assert a["parsed"] and not a["missed"] and all(why is None for *_, why in a["claims"])
    assert any(c[1] == "HYDROQUINONE" for c in a["claims"]) and "NOTAREALNAME EXTRACT" in a["certified"]["cannot_verify"]
    assert b["item"]["prompt"].startswith("A leave-on product (hair dye substance") and b["parsed"]
    assert "FAKE ENGINE" in html and "✓ confirmed" in html and "✗" not in html
    assert json.loads((tmp_path / "w/try_results.json").read_text(encoding="utf-8"))[0]["fake"] is True


def test_hydroquinone_in_a_face_cream_never_disappears(inputs, tmp_path, monkeypatch, capfd):
    """E5 said not_allowed, the verifier only check_scope: the claim is not certified, but it must be shown, with why."""
    ns, html = run(inputs, tmp_path, monkeypatch, [CREAM], "E3", answer=E5_ANSWER)
    r, = ns["RESULTS"]
    assert "HYDROQUINONE" not in json.dumps(r["certified"])                  # the evaluation's certified row is unchanged
    c, = r["needs_check"]
    assert (c["inci"], c["rule_id"], c["claimed"], c["verifier"]) == ("HYDROQUINONE", "EU-II-1339", "not_allowed", "check_scope")
    need = group(html, "Needs a check")
    assert "HYDROQUINONE" in need and "with the exception of entry 14 in Annex III" in need and "Artificial nail systems" in need
    assert "not_allowed (EU-II-1339)" in need and "Do not read this as allowed." in html
    assert "PHENOXYETHANOL" in group(html, "Confirmed") and "LINALOOL" in group(html, "Confirmed")
    assert "No claim was rejected." in group(html, "Rejected") and "HYDROQUINONE" not in group(html, "Rejected")
    assert "EU-III-14" in group(html, "Added") and "EU-II-1339" not in group(html, "Added")
    assert "still to be checked: HYDROQUINONE" in group(html, "Certified")
    assert "confirms 2, leaves 1 open and rejects 0" in html


def test_every_rejected_claim_is_shown_once(inputs, tmp_path, monkeypatch, capfd):
    text = ('<verdict>{"flags":[{"inci":"HYDROQUINONE","rule_id":"EU-II-1","verdict":"not_allowed"},{"inci":"RETINOL","rule_id":'
            '"EU-II-1339","verdict":"not_allowed"}],"label_warnings":["GLYCERIN"],"cannot_verify":["AQUA"]}</verdict>')
    ns, html = run(inputs, tmp_path, monkeypatch, [CREAM], "E3", answer=text)
    rejected = group(html, "Rejected")
    assert not ns["RESULTS"][0]["needs_check"] and all(f">{n}<" in rejected for n in ("HYDROQUINONE", "RETINOL", "GLYCERIN", "AQUA"))
    added = group(html, "Added")
    assert "EU-II-1339" in added and "EU-III-14" in added and "PHENOXYETHANOL" in added and "LINALOOL" in added


def test_the_three_products_and_the_default_arm(inputs, tmp_path, monkeypatch, capfd):
    ns, _ = run(inputs, tmp_path, monkeypatch, None, None)
    assert ns["ARM"] == "E5" and [r["item"]["lang"] for r in ns["RESULTS"]] == ["en", "hi", "te"]
    assert "HYDROQUINONE" in ns["RESULTS"][0]["item"]["inci_text"] and ns["RESULTS"][0]["item"]["product_context"] == "face cream"
    multi = {i["id"]: i for i in map(json.loads, (ROOT / "data/processed/val_multi_v1.jsonl").read_text(encoding="utf-8").splitlines())}
    for r, k in zip(ns["RESULTS"][1:], T.EXAMPLES):                          # word for word the val_multi_v1 question
        assert all(r["item"][f] == multi[k][f] for f in ("prompt", "inci_text", "product_type", "product_context"))
    assert 'ARM = "E4"' in T.INTRO


def test_unreadable_answer_still_shows_the_verifier(inputs, tmp_path, monkeypatch, capfd):
    ns, html = run(inputs, tmp_path, monkeypatch, [ONE], "E5")               # the fake E5 gives no verdict block
    r = ns["RESULTS"][0]
    assert not r["parsed"] and r["certified"] is None and r["missed"]
    assert "no readable verdict block" in html and "HYDROQUINONE" in html


@pytest.mark.parametrize("change,msg", [({"product_type": "cream"}, "product_type"), ({"ingredients": " "}, "empty"),
                                        ({"concentrations": {"RETINOL": 1}}, "not in the ingredient list")])
def test_bad_input_stops_before_any_install(inputs, tmp_path, monkeypatch, capfd, change, msg):
    with pytest.raises(SystemExit, match=msg):
        run(inputs, tmp_path, monkeypatch, [{**ONE, **change}], "E3", upto=3)


def test_certified_answer_equals_the_evaluation_rule():
    """certify_answer keeps exactly what analyse_results.certify_record keeps, on the real E5 and E2 val answers."""
    import analyse_results as A
    from pramaan import eval_infer as ei
    from pramaan.score import parse_verdict
    ns = {"DATA": ROOT / "release/v1.1/kaggle/pramaan-code"}
    exec(T.CERTIFY, ns)
    items = {i["id"]: i for i in map(json.loads, (ROOT / "data/processed/val_v1.jsonl").read_text(encoding="utf-8").splitlines())}
    rejected = 0
    for arm in ("E5", "E2"):
        p = next((ROOT / "results/kaggle_outputs/val").rglob(f"{arm}.jsonl"))
        for rec in ei.read_predictions(p):
            if rec.get("degenerate_repetition"):
                continue
            r = ns["certify_answer"](ei.answer_text(rec), items[rec["id"]])
            got = A.certify_record(rec, items[rec["id"]])[0]["text"]
            assert r["certified"] == (parse_verdict(got) if r["parsed"] else None), rec["id"]
            rejected += sum(why is not None for *_, why in r["claims"])
    assert rejected > 100
