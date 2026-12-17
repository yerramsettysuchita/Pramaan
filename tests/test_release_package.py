"""The installable pramaan package: built deterministically, in every release plan, and usable from the release folder alone.
No network: the new virtual environment gets pandas / pyarrow from this one through a .pth file."""
import json
import os
import subprocess
import sys
import sysconfig
import venv
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import build_try_notebook  # noqa: E402
import release_hf  # noqa: E402
import release_kaggle  # noqa: E402
from pramaan import certify_text as CT, eval_infer as ei, release as R, release_package as P, verifier as V  # noqa: E402

ITEM = {"inci_text": "AQUA, GLYCERIN, HYDROQUINONE, LINALOOL", "product_type": "leave_on", "product_context": "face cream",
        "prompt": "Is this face cream allowed in the EU? Ingredients: AQUA, GLYCERIN, HYDROQUINONE, LINALOOL"}
ANSWER = ('<verdict>{"flags":[{"inci":"HYDROQUINONE","rule_id":"EU-III-14","verdict":"check_scope"},{"inci":"GLYCERIN",'
          '"rule_id":"EU-II-1","verdict":"not_allowed"}],"label_warnings":["LINALOOL"],"cannot_verify":["GLYCERIN"]}</verdict> Text.')


def test_wheel_is_deterministic_and_only_root_is_changed():
    assert P.wheel_bytes(ROOT) == P.wheel_bytes(ROOT)
    files = P.package_files(ROOT)
    for m in P.MODULES:
        src = (ROOT / "src/pramaan" / m).read_bytes()
        assert files[f"pramaan/{m}"] == (src.replace(P.ROOT_LINE, P.PACKAGE_ROOT_LINE) if m == "rules.py" else src)
    assert not [n for n in files if "test_v1" in n or "/val_" in n or "fewshot" in n]


def test_package_and_licences_are_in_all_four_repos():
    hf, kg = release_hf.plan(ROOT), release_kaggle.plans(ROOT)
    for name, entries in {**hf, **kg}.items():
        d = {e.dest: e for e in entries}
        assert d[R.PACKAGE_PREFIX + P.WHEEL].data == P.wheel_bytes(ROOT), name
        assert b"Copyright 2026 The Pramaan authors" in d["LICENSE"].read(), name
        assert b"Copyright 2026 Alibaba Cloud" in d["LICENSE-Qwen3.5-4B.txt"].read(), name
        notice = d["NOTICE"].read().decode("utf-8")
        for s in ("2011/833/EU", "CC BY 4.0", "http://data.europa.eu/eli/reg/2009/1223/oj", "Open Beauty Facts", "Qwen/Qwen3.5-4B"):
            assert s in notice
        assert not [x for x in d if R.secret_name(x) or "_superseded_" in x or ".venv" in x or "_local" in x]
    with zipfile.ZipFile(ROOT / release_kaggle.CODE_ZIP) as z:               # every uploaded file, byte for byte
        code = {e.dest: e for e in kg["pramaan-code"]}
        assert all(code[n].read() == z.read(n) for n in z.namelist()) and not [n for n in code if "test_v1" in n]


def test_certify_answer_equals_the_try_notebook():
    ns = {"DATA": ROOT / "release/v1.1/kaggle/pramaan-code"}             # the folder published as pramaan-code version 4
    exec(build_try_notebook.CERTIFY, ns)
    items = [json.loads(l) for l in (ROOT / "data/processed/val_v1.jsonl").read_text(encoding="utf-8").splitlines()]
    for arm in ("E5", "E2", "E0"):
        recs = {r["id"]: r for r in ei.read_predictions(next((ROOT / "results/kaggle_outputs/val").rglob(f"{arm}.jsonl")))}
        for it in items:
            text = ei.answer_text(recs[it["id"]])
            assert CT.certify_answer(text, it) == ns["certify_answer"](text, it), (arm, it["id"])


def test_certify_answer_rejects_a_bad_product_type_and_an_answer_without_a_block():
    with pytest.raises(ValueError):
        CT.certify_answer(ANSWER, {**ITEM, "product_type": "cream"})
    r = CT.certify_answer("no block", ITEM)
    assert r["parsed"] is False and r["certified"] is None and r["missed"]


def test_install_from_the_built_release_folder_and_certify(tmp_path):
    out = tmp_path / "dataset"
    R.build(out, release_hf.dataset_plan(ROOT))
    env_dir = tmp_path / "venv"
    venv.create(env_dir, with_pip=True)
    py = env_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}

    def run(*args, **kw):
        r = subprocess.run([str(py), *args], cwd=tmp_path, env=env, capture_output=True, text=True, encoding="utf-8", **kw)
        assert r.returncode == 0, r.stdout + r.stderr
        return r.stdout
    run("-m", "pip", "install", "--no-index", "--no-deps", "--quiet", str(out / R.PACKAGE_PREFIX / P.WHEEL))
    site = Path(run("-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])").strip())
    (site / "deps.pth").write_text(sysconfig.get_paths()["purelib"] + "\n", encoding="utf-8")      # pandas, pyarrow only
    code = ("import json, sys, pramaan\nfrom pathlib import Path\nfrom pramaan import eval_infer as ei, verifier as V\n"
            "from pramaan.certify_text import certify_answer\n"
            "item, answer = json.loads(sys.stdin.read())\n"
            "items = [json.loads(l) for l in open(sys.argv[1], encoding='utf-8')]\n"
            "same = sum({k: V.analyse(i['inci_text'], i['product_type'], i['product_context'], i['concentrations'])[k] for k in ('flags', 'cannot_verify')}"
            " == {k: i['gold_full'][k] for k in ('flags', 'cannot_verify')} for i in items)\n"
            "print(json.dumps({'file': pramaan.__file__, 'r': certify_answer(answer, item), 'e5': ei.build_prompt(item, 'E5'),"
            " 'version': ei.PROMPT_BUILDER_VERSION, 'same': same}))")
    got = json.loads(run("-c", code, str(out / "data/processed/val_v1.jsonl"), input=json.dumps([ITEM, ANSWER])))
    assert Path(got["file"]).resolve().is_relative_to(env_dir.resolve())             # the installed package, not this repo
    assert got["r"]["certified"] == {"flags": [{"inci": "HYDROQUINONE", "rule_id": "EU-III-14", "verdict": "check_scope"}],
                                     "label_warnings": ["LINALOOL"], "cannot_verify": []}
    assert got["r"] == json.loads(json.dumps(CT.certify_answer(ANSWER, ITEM)))
    assert got["e5"] == ei.build_prompt(ITEM, "E5") and got["version"] == "pramaan-prompt-v2"
    assert got["same"] == 200                                                       # every val_v1 gold answer
    (tmp_path / "answer.txt").write_text(ANSWER, encoding="utf-8")
    cli = json.loads(run("-m", "pramaan.certify_text", "--inci", ITEM["inci_text"], "--product-type", "leave_on",
                         "--context", "face cream", "--answer", "answer.txt"))
    assert cli["certified"] == got["r"]["certified"]
