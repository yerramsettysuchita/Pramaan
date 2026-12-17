"""pramaan.run_eval without a GPU: gate checks, arm split, cache keys, prompt-length assert, fake subprocess runs."""
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pramaan import eval_infer as ei  # noqa: E402
from pramaan import run_eval as rv  # noqa: E402
from pramaan.bench import VAL_JSONL, completion  # noqa: E402

PKG = ROOT      # the workers run this repo's src/ (PYTHONPATH=<data>/src); the archived kaggle_inputs/ held stale copies


def items():
    return [json.loads(l) for l in VAL_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]


def test_t4_vllm_settings_and_alloc_conf():
    assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
    kw = rv.VLLM_KW
    assert kw["dtype"] == "float16" and kw["enforce_eager"] is True and kw["gpu_memory_utilization"] == 0.85
    assert kw["max_model_len"] == 8192 == rv.MAX_MODEL_LEN and kw["max_num_seqs"] == 64 and kw["max_lora_rank"] == 16
    assert kw["limit_mm_per_prompt"] == {"image": 0, "video": 0} and kw["enable_lora"] is True
    assert rv.FALLBACK == ("hf", "float32") and rv.HF_FALLBACK_BATCH == 2


def test_repeated_span():
    assert rv.repeated_span(list(range(20)) * 6)            # one 20-token span 6 times
    assert not rv.repeated_span(list(range(20)) * 5)        # exactly 5 times is allowed
    assert not rv.repeated_span(list(range(500)))
    assert rv.repeated_span([7] * 200)


def test_gate_reasons():
    its = [{"id": f"x{i}"} for i in range(4)]
    outs = [{"text": "<verdict>{}</verdict>", "token_ids": [1, 2]},
            {"text": "  ", "token_ids": []},
            {"text": "ok", "nonfinite": True, "token_ids": [1]},
            {"text": "aa", "token_ids": list(range(20)) * 7}]
    r = rv.gate_reasons(its, outs, ["Detected NaN in logits", "some info message", "logprob = -inf"])
    assert any("x1: empty" in x for x in r) and any("x2: NaN/inf" in x for x in r)
    assert any("x3: degenerate repetition" in x for x in r)
    assert sum("NaN/inf warning" in x for x in r) == 2
    assert rv.gate_reasons(its[:1], outs[:1], ["INFO loaded weights"]) == []
    assert rv.gate_reasons([{"id": "t"}], [{"text": "<think>x</think>\n"}], []) == ["t: empty output"]


def test_gate_items_are_fixed_one_per_task_plus_longest():
    its = items()
    g = rv.gate_items(its, "E1")
    assert len(g) == 5 and [i["task"] for i in g[:4]] == ["T1", "T2", "T3", "T5"]
    assert g == rv.gate_items(its, "E1")
    longest = max(its, key=lambda i: (len(ei.build_prompt(i, "E1")), ))
    assert longest["id"] in {i["id"] for i in g} or longest in g[:4]


def test_split_arms_balances_and_is_deterministic():
    costs = {"E0": 1, "E0-3shot": 3, "E1": 4, "E3": 1}
    assert rv.split_arms(["E0", "E0-3shot", "E1", "E3"], costs, 2) == [["E1", "E3"], ["E0", "E0-3shot"]]   # loads 5 and 4
    assert rv.split_arms(["E0", "E3"], costs, 1) == [["E0", "E3"]]
    assert rv.split_arms(["E3"], costs, 2) == [["E3"]]


def test_prompt_length_assert():
    assert rv.check_prompt_lengths({"A": ["x" * 10, "x" * 6144]}, len) == {"A": 6144}
    with pytest.raises(AssertionError, match="max_model_len 8192"):
        rv.check_prompt_lengths({"A": ["x" * 6145]}, len)


def test_time_estimate_and_progress_line():
    msg = rv.time_estimate(64.0, 16, 512, 200, 16)
    assert "6.7 min per 100 items" in msg and "2048-token cap: 55 min" in msg and "125 ms per decoding step" in msg
    assert "100/200 items" in rv.progress_line(100, 200, 60.0, 6000) and "ETA 1.0 min" in rv.progress_line(100, 200, 60.0, 6000)


def test_cache_key_includes_engine_dtype_cap_and_sha(tmp_path):
    its = items()[:3]
    outs = [{"text": completion(i["gold_full"]), "finish_reason": "stop", "n_output_tokens": 5} for i in its]
    meta = {"engine": "vllm", "dtype": "float16", "sampling": ei.sampling_settings(), "dataset_sha256": "abc"}
    rv.write_arm(tmp_path / "E3.jsonl", its, "E3", outs, meta)
    assert rv.cached_meta(tmp_path, "E3", "abc", [("vllm", "float16")]) is None     # no tokenizer policy: not reused
    rv.write_arm(tmp_path / "E3.jsonl", its, "E3", outs, {**meta, "tokenizer": rv.tokenizer_meta("E3", fake=True)})
    assert rv.cached_meta(tmp_path, "E3", "abc", [("vllm", "float16")])
    assert rv.cached_meta(tmp_path, "E3", "abc", [("hf", "float32")]) is None
    assert rv.cached_meta(tmp_path, "E3", "other", [("vllm", "float16")]) is None
    assert rv.cached_meta(tmp_path, "E3", "abc", [("vllm", "float16")], cap=768) is None
    (tmp_path / "E3.jsonl").write_text("tampered\n", encoding="utf-8")
    assert rv.cached_meta(tmp_path, "E3", "abc", [("vllm", "float16")]) is None


def _evaluate(tmp_path, arms, **kw):
    return rv.evaluate(data=PKG, items_path=VAL_JSONL, items_sha=ei.sha256_file(VAL_JSONL), arms=arms,
                       pred_dir=tmp_path / "pred", base_model="FAKE", base_repo="Qwen/Qwen3.5-4B", base_revision="x",
                       fake=True, log_dir=tmp_path / "logs", echo=lambda *_: None, **kw)


@pytest.fixture
def pkg():
    if not (PKG / "src" / "pramaan" / "run_eval.py").exists():
        pytest.skip("run scripts/package_kaggle.py first")


def _clear_fake_env(monkeypatch):
    for k in ("PRAMAAN_FAKE_GATE_FAIL", "PRAMAAN_FAKE_REPEAT_FP32", "PRAMAAN_FAKE_OOM_FP32", "PRAMAAN_FAKE_LOAD_FAIL",
              "PRAMAAN_FAKE_GPU_USED_GIB", "PRAMAAN_FAKE_PREBUILD_FAIL"):
        monkeypatch.delenv(k, raising=False)


def test_fake_fp16_only_repetition_fails_gate_and_reruns_in_fp32_and_resumes(tmp_path, monkeypatch, pkg):
    _clear_fake_env(monkeypatch)
    monkeypatch.setenv("PRAMAAN_FAKE_GATE_FAIL", "E1")          # E1 repeats in float16 only
    res = _evaluate(tmp_path, ["E0", "E1", "E3"])
    assert len([t for t in res["plan"] if t.startswith("vllm-gpu")]) == 2
    assert res["plan"]["hf-fp32"] == ["E1 (fp32 repetition check)"]
    e1 = res["arms"]["E1"]
    assert (e1["status"], e1["engine"], e1["dtype"]) == ("ok", "fake:hf", "float32")
    assert [h["status"] for h in e1["history"]] == ["pending_fp32_check", "gate_failed"]
    assert "float16 only (float32 does not repeat)" in e1["history"][1]["reason"]
    meta = json.loads((tmp_path / "pred" / "E1.meta.json").read_text())
    assert meta["dtype"] == "float32" and meta["engine"] == "fake:hf" and meta["batch_size"] == 2 and meta["gate"]["passed"]
    assert (tmp_path / "pred" / "E1.gate.fake-vllm-float16.json").exists()
    chk = json.loads((tmp_path / "pred" / "E1.repeat-check.fake-hf-float32.json").read_text())
    assert chk["verdict"] == "failed" and chk["fp32_repeats"] == [] and len(chk["checked_ids"]) == 5
    assert (tmp_path / "pred" / "E1.fp16-rejected.jsonl").exists()          # kept as evidence, out of the cache
    assert json.loads((tmp_path / "pred" / "E3.meta.json").read_text())["dtype"] == "float16"
    again = _evaluate(tmp_path, ["E0", "E1", "E3"])          # resume: everything cached, no worker started
    assert again["plan"] == {} and {s["status"] for s in again["arms"].values()} == {"cached"}
    assert again["arms"]["E1"]["dtype"] == "float32"


def test_fake_busy_gpu_stops_before_any_worker(tmp_path, monkeypatch, pkg):
    monkeypatch.setenv("PRAMAAN_FAKE_GPU_USED_GIB", "12.4")
    with pytest.raises(SystemExit, match="GPU busy: Run > Restart & clear outputs, then Run All"):
        _evaluate(tmp_path, ["E0"])
    assert not (tmp_path / "pred" / "E0.jsonl").exists()


# --------------------------------------------------------------------------- Kaggle run 1 fixes

def test_gate_decision_repetition_fails_only_fp16_without_fp32_reproduction():
    rep = [{"id": "a", "kind": "repetition", "reason": "a: degenerate repetition"}]
    empty = [{"id": "b", "kind": "empty", "reason": "b: empty output"}]
    assert rv.gate_decision("float16", rep)["verdict"] == "pending"
    assert rv.gate_decision("float16", rep)["pending_fp32_check"] == ["a"]
    d = rv.gate_decision("float16", rep, fp32_repeats=set())
    assert d["verdict"] == "failed" and "float16 only" in d["reasons"][0]
    d = rv.gate_decision("float16", rep, fp32_repeats={"a"})
    assert d["verdict"] == "passed" and d["model_behaviour"] == ["a"] and "reproduced in float32" in d["reasons"][0]
    d = rv.gate_decision("float32", rep)                       # fp32: model behaviour, never a gate failure
    assert d["verdict"] == "passed" and d["model_behaviour"] == ["a"]
    for dtype in ("float16", "float32"):                       # empty / NaN still fail on every engine
        assert rv.gate_decision(dtype, empty + rep, fp32_repeats={"a"})["verdict"] == "failed"
    assert rv.gate_decision("float16", [])["verdict"] == "passed"


def test_run_e0_fp32_gate_from_kaggle_run1_is_now_model_behaviour():
    """Kaggle run 1: E0 failed the fp32 gate on val-T1-0011 (degenerate repetition). Same findings, new rule."""
    gate_file = ROOT / "_audit" / "kaggle_run1" / "predictions" / "val" / "E0.gate.hf-float32.json"
    if not gate_file.exists():
        pytest.skip("Kaggle run 1 results not present")
    old = json.loads(gate_file.read_text(encoding="utf-8"))
    assert old["passed"] is False and old["reasons"] == [
        "val-T1-0011: degenerate repetition (a 20-token span occurs more than 5 times)"]
    findings = [{"id": "val-T1-0011", "kind": "repetition", "reason": old["reasons"][0]}]
    d = rv.gate_decision("float32", findings)
    assert d["verdict"] == "passed" and d["model_behaviour"] == ["val-T1-0011"]


def test_scorer_counts_degenerate_repetition_as_wrong(tmp_path):
    from pramaan import eval_report as er
    its = items()[:2]
    outs = [{"text": completion(i["gold_full"]), "finish_reason": "stop", "n_output_tokens": 5} for i in its]
    outs[0]["degenerate_repetition"] = True                    # gold text, but flagged as degenerate repetition
    rv.write_arm(tmp_path / "E3.jsonl", its, "E3", outs, {"engine": "x", "dtype": "float32"})
    recs = ei.read_predictions(tmp_path / "E3.jsonl")
    assert [r["degenerate_repetition"] for r in recs] == [True, False]
    rows = er.score_predictions(its, recs)
    assert rows[0]["exact"] is False and rows[0]["parsed"] is False and rows[0]["degenerate_repetition"] is True
    assert rows[1]["exact"] is True
    assert er.output_stats(recs)["degenerate_repetition"] == 1


def test_flag_repetition_marks_every_output():
    outs = rv.flag_repetition([{"token_ids": list(range(20)) * 6}, {"token_ids": list(range(200))}, {}])
    assert [o["degenerate_repetition"] for o in outs] == [True, False, False]


def test_error_text_is_never_shortened():
    tail = "LINKER-SAYS-THIS-AT-THE-END"
    msg = "Ninja build failed. Ninja output:\n" + "x" * 5000 + "\n" + tail
    try:
        try:
            raise OSError("inner cause")
        except OSError as inner:
            raise RuntimeError(msg) from inner
    except RuntimeError as e:
        text = rv.error_text(e)
    assert tail in text and "x" * 5000 in text and "inner cause" in text and "direct cause" in text


class _OOM(Exception):
    pass


def test_oom_halving_splits_batches_down_to_one_then_reports():
    ran, freed = [], []
    def run_batch(idx):
        if len(idx) > 1:
            raise _OOM("CUDA out of memory")
        ran.append(idx[0])
    splits = rv.run_with_oom_halving([[0, 1], [2]], run_batch, lambda e: isinstance(e, _OOM), lambda: freed.append(1))
    assert ran == [0, 1, 2] and splits == 1 and len(freed) == 4          # memory freed after every batch attempt
    def always_oom(idx):
        raise _OOM("CUDA out of memory. Tried to allocate 224.00 MiB")
    with pytest.raises(rv.HfOutOfMemory, match="item 7 needs more memory") as ei_:
        rv.run_with_oom_halving([[7, 8]], always_oom, lambda e: isinstance(e, _OOM), lambda: None,
                                lambda idx, halves: f"item {idx[0]} needs more memory" if halves is None else "")
    assert "Tried to allocate 224.00 MiB" in str(ei_.value)            # the original error is kept in full
    def other(idx):
        raise ValueError("not an OOM")
    with pytest.raises(ValueError):
        rv.run_with_oom_halving([[1]], other, lambda e: isinstance(e, _OOM), lambda: None)


def test_vllm_workers_have_own_flashinfer_workspace_and_start_staggered(tmp_path, monkeypatch, pkg):
    _clear_fake_env(monkeypatch)
    lines = []
    res = rv.evaluate(data=PKG, items_path=VAL_JSONL, items_sha=ei.sha256_file(VAL_JSONL), arms=["E0", "E3"],
                      pred_dir=tmp_path / "pred", base_model="FAKE", base_repo="Qwen/Qwen3.5-4B", base_revision="x",
                      fake=True, log_dir=tmp_path / "logs", echo=lines.append, jit_root=tmp_path / "jit")
    assert {a: s["status"] for a, s in res["arms"].items()} == {"E0": "ok", "E3": "ok"}
    for gi in (0, 1):
        log = (tmp_path / "logs" / f"vllm-gpu{gi}.log").read_text(encoding="utf-8")
        assert f"{rv.FLASHINFER_WORKSPACE_ENV}={(tmp_path / 'jit' / f'vllm-gpu{gi}').resolve()}" in log
    assert "[vllm-gpu1] starting after vllm-gpu0 engine ready" in lines
    assert lines.index("[vllm-gpu1] waiting for vllm-gpu0 to load its engine") < lines.index(
        "[vllm-gpu1] starting after vllm-gpu0 engine ready")
    assert (tmp_path / "pred" / "ready_vllm-gpu0.json").exists()
    env = rv._env(PKG, "0", tmp_path / "j0")
    assert env[rv.FLASHINFER_WORKSPACE_ENV] == str((tmp_path / "j0").resolve()) and env["CUDA_VISIBLE_DEVICES"] == "0"


def test_engine_load_failure_keeps_the_complete_error(tmp_path, monkeypatch, pkg):
    _clear_fake_env(monkeypatch)
    monkeypatch.setenv("PRAMAAN_FAKE_LOAD_FAIL", "vllm-gpu0,vllm-gpu1")
    res = _evaluate(tmp_path, ["E0", "E3"])
    for a in ("E0", "E3"):
        s = res["arms"][a]
        assert (s["status"], s["engine"], s["dtype"]) == ("ok", "fake:hf", "float32")
        h = s["history"][0]
        assert h["status"] == "engine_failed" and len(h["reason"]) > 2000 and h["reason"].endswith(rv.FAKE_LOAD_ERROR_TAIL)
    for gi in (0, 1):
        err = (tmp_path / "pred" / f"error_vllm-gpu{gi}.txt").read_text(encoding="utf-8")
        assert "Traceback (most recent call last)" in err and rv.FAKE_LOAD_ERROR_TAIL in err and "[3/3] c++" in err
        assert rv.FAKE_LOAD_ERROR_TAIL in (tmp_path / "logs" / f"vllm-gpu{gi}.log").read_text(encoding="utf-8")


def test_fp16_repetition_reproduced_in_fp32_keeps_the_fp16_arm(tmp_path, monkeypatch, pkg):
    from pramaan import eval_report as er
    _clear_fake_env(monkeypatch)
    monkeypatch.setenv("PRAMAAN_FAKE_GATE_FAIL", "E0")
    monkeypatch.setenv("PRAMAAN_FAKE_REPEAT_FP32", "E0")
    res = _evaluate(tmp_path, ["E0", "E3"])
    e0 = res["arms"]["E0"]
    assert (e0["status"], e0["engine"], e0["dtype"]) == ("ok", "fake:vllm", "float16")
    assert [h["status"] for h in e0["history"]] == ["pending_fp32_check"]
    meta = json.loads((tmp_path / "pred" / "E0.meta.json").read_text())
    assert meta["gate"]["passed"] and meta["gate"]["verdict"] == "passed" and len(meta["gate"]["model_behaviour"]) == 5
    assert meta["gate"]["fp32_check"]["fp32_repeats"] == meta["gate"]["model_behaviour"]
    recs = ei.read_predictions(tmp_path / "pred" / "E0.jsonl")
    assert recs[0]["degenerate_repetition"] is True and not any(r["degenerate_repetition"] for r in recs[1:])
    rows = er.score_predictions(items(), recs)
    assert rows[0]["exact"] is False
    again = _evaluate(tmp_path, ["E0", "E3"])                  # confirmed arm is reusable from the cache
    assert again["plan"] == {} and again["arms"]["E0"]["dtype"] == "float16"


def test_pending_fp16_arm_is_never_reused_from_cache(tmp_path):
    its = items()[:2]
    outs = [{"text": "x", "finish_reason": "stop", "n_output_tokens": 1} for _ in its]
    meta = {"engine": "vllm", "dtype": "float16", "sampling": ei.sampling_settings(), "dataset_sha256": "abc",
            "gate": {"verdict": "pending", "pending_fp32_check": [its[0]["id"]]}, "tokenizer": rv.tokenizer_meta("E0")}
    rv.write_arm(tmp_path / "E0.jsonl", its, "E0", outs, meta)
    assert rv.cached_meta(tmp_path, "E0", "abc", [("vllm", "float16")]) is None


def test_fp32_repetition_is_model_behaviour_not_a_gate_failure(tmp_path, monkeypatch, pkg):
    _clear_fake_env(monkeypatch)
    monkeypatch.setenv("PRAMAAN_FAKE_REPEAT_FP32", "E0")
    res = _evaluate(tmp_path, ["E0"], engine="hf")
    e0 = res["arms"]["E0"]
    assert (e0["status"], e0["engine"], e0["dtype"]) == ("ok", "fake:hf", "float32")
    gate = json.loads((tmp_path / "pred" / "E0.gate.fake-hf-float32.json").read_text())
    assert gate["passed"] and gate["verdict"] == "passed" and len(gate["model_behaviour"]) == 5
    assert ei.read_predictions(tmp_path / "pred" / "E0.jsonl")[0]["degenerate_repetition"] is True


def test_fp32_out_of_memory_is_reported_and_dtype_is_kept(tmp_path, monkeypatch, pkg):
    _clear_fake_env(monkeypatch)
    monkeypatch.setenv("PRAMAAN_FAKE_OOM_FP32", "E0")
    res = _evaluate(tmp_path, ["E0", "E3"], engine="hf")
    e0, e3 = res["arms"]["E0"], res["arms"]["E3"]
    assert (e0["status"], e0["engine"], e0["dtype"]) == ("oom", "fake:hf", "float32")
    assert "batch of 1" in e0["reason"] and "dtype is not changed" in e0["reason"]
    assert (e3["status"], e3["dtype"]) == ("ok", "float32")              # the next arm still runs
    assert not (tmp_path / "pred" / "E0.jsonl").exists()
    assert "out of memory" in (tmp_path / "pred" / "error_hf-fp32.txt").read_text(encoding="utf-8")


def test_fake_smoke_loads_gpu0_then_gpu1_and_prints_full_outputs(tmp_path, monkeypatch, pkg):
    _clear_fake_env(monkeypatch)
    lines = []
    res = rv.smoke(data=PKG, items_path=VAL_JSONL, items_sha=ei.sha256_file(VAL_JSONL), arms=["E0", "E3"],
                   out_dir=tmp_path / "smoke", base_model="FAKE", fake=True, log_dir=tmp_path / "logs",
                   echo=lines.append, jit_root=tmp_path / "jit")
    assert res["codes"] == {"vllm-gpu0": 0, "vllm-gpu1": 0}
    assert "[vllm-gpu1] starting after vllm-gpu0 engine ready" in lines
    for tag, w in res["workers"].items():
        assert w["loaded"] and w["passed"] and set(w["arms"]) == {"E0", "E3"}
        assert all(len(w["arms"][a]["outputs"]) == 5 for a in ("E0", "E3"))
        log = Path(res["logs"][tag]).read_text(encoding="utf-8")
        e3_text = w["arms"]["E3"]["outputs"][0]["text"]
        assert len(e3_text) > 100 and e3_text in log                      # printed in full


# --------------------------------------------------------------------------- linker fix env and Plan B

def test_worker_env_goes_to_vllm_workers_only(tmp_path, monkeypatch, pkg):
    _clear_fake_env(monkeypatch)
    monkeypatch.delenv("LIBRARY_PATH", raising=False)
    monkeypatch.setenv("PRAMAAN_FAKE_GATE_FAIL", "E1")                 # so the fp32 worker runs too
    shim = str(tmp_path / "shim")
    rv.evaluate(data=PKG, items_path=VAL_JSONL, items_sha=ei.sha256_file(VAL_JSONL), arms=["E0", "E1"],
                pred_dir=tmp_path / "pred", base_model="FAKE", base_repo="Qwen/Qwen3.5-4B", base_revision="x",
                fake=True, log_dir=tmp_path / "logs", echo=lambda *_: None, jit_root=tmp_path / "jit",
                worker_env={"LIBRARY_PATH": shim})
    for gi in (0, 1):
        assert f"LIBRARY_PATH={shim}" in (tmp_path / "logs" / f"vllm-gpu{gi}.log").read_text(encoding="utf-8")
    assert "LIBRARY_PATH=(unset)" in (tmp_path / "logs" / "hf-fp32.log").read_text(encoding="utf-8")


def _fake_hub_wrapper(torch_function, implementation):
    """The shape of transformers' use_kernel_func_from_hub_with_fallback (hub_kernels.py:1008-1053)."""
    import functools

    @functools.wraps(torch_function)
    def wrapped(*args, **kwargs):
        return implementation(*args, **kwargs)

    def outer(*a, **k):                                         # kernel_wrapper_decorator layer
        return wrapped(*a, **k)
    outer.__wrapped__ = wrapped
    return outer


def test_hf_kernel_report_names_the_resolved_implementation():
    import types

    def torch_chunk_gated_delta_rule(q):          # stands in for transformers' reference function
        return q
    torch_chunk_gated_delta_rule.__module__ = "transformers.models.qwen3_5.modeling_qwen3_5"

    def chunk_gated_delta_rule(q):                # stands in for fla's kernel
        return q
    chunk_gated_delta_rule.__module__ = "fla.ops.gated_delta_rule.chunk"
    mod = types.SimpleNamespace(
        chunk_gated_delta_rule=_fake_hub_wrapper(torch_chunk_gated_delta_rule, chunk_gated_delta_rule),
        fused_recurrent_gated_delta_rule=_fake_hub_wrapper(torch_chunk_gated_delta_rule, torch_chunk_gated_delta_rule),
        causal_conv1d_fn=None, causal_conv1d_update=None)
    rep = rv.hf_kernel_report(mod)
    assert rep["chunk_gated_delta_rule"] == "fla.ops.gated_delta_rule.chunk.test_hf_kernel_report_names_the_resolved_implementation.<locals>.chunk_gated_delta_rule"
    assert rep["fast"] == {"chunk_gated_delta_rule": True, "fused_recurrent_gated_delta_rule": False,
                           "causal_conv1d_fn": False, "causal_conv1d_update": False}
    assert set(rep["versions"]) >= {"transformers", "torch", "fla-core", "causal-conv1d"}


def test_hf_kernel_report_reads_the_torch_named_wrappers_of_transformers_5_20():
    """transformers 5.20.2 / 5.22.2 expose the gated-delta wrappers as torch_chunk_gated_delta_rule and
    torch_recurrent_gated_delta_rule (smoke run 2 reported "unknown" because only the hub names were looked up)."""
    import types

    def torch_chunk_gated_delta_rule(q):
        return q
    torch_chunk_gated_delta_rule.__module__ = "transformers.models.qwen3_5.modeling_qwen3_5"

    def torch_recurrent_gated_delta_rule(q):
        return q
    torch_recurrent_gated_delta_rule.__module__ = "transformers.models.qwen3_5.modeling_qwen3_5"

    def chunk_gated_delta_rule(q):
        return q
    chunk_gated_delta_rule.__module__ = "fla.ops.gated_delta_rule.chunk"

    def fused_recurrent_gated_delta_rule(q):
        return q
    fused_recurrent_gated_delta_rule.__module__ = "fla.ops.gated_delta_rule.fused_recurrent"
    mod = types.SimpleNamespace(
        torch_chunk_gated_delta_rule=_fake_hub_wrapper(torch_chunk_gated_delta_rule, chunk_gated_delta_rule),
        torch_recurrent_gated_delta_rule=_fake_hub_wrapper(torch_recurrent_gated_delta_rule,
                                                           fused_recurrent_gated_delta_rule))
    rep = rv.hf_kernel_report(mod)
    assert rep["chunk_gated_delta_rule"].startswith("fla.ops.gated_delta_rule.chunk.")
    assert rep["fused_recurrent_gated_delta_rule"].startswith("fla.ops.gated_delta_rule.fused_recurrent.")
    assert rep["fast"] == {"chunk_gated_delta_rule": True, "fused_recurrent_gated_delta_rule": True,
                           "causal_conv1d_fn": False, "causal_conv1d_update": False}
    assert rep["attrs"] == {"chunk_gated_delta_rule": "torch_chunk_gated_delta_rule",
                            "fused_recurrent_gated_delta_rule": "torch_recurrent_gated_delta_rule",
                            "causal_conv1d_fn": None, "causal_conv1d_update": None}
    # without fla the wrapper resolves to the reference function: reported, and not fast
    slow = types.SimpleNamespace(torch_chunk_gated_delta_rule=_fake_hub_wrapper(torch_chunk_gated_delta_rule,
                                                                                torch_chunk_gated_delta_rule))
    rep = rv.hf_kernel_report(slow)
    assert rep["chunk_gated_delta_rule"].startswith("transformers.models.qwen3_5.modeling_qwen3_5.")
    assert rep["fast"]["chunk_gated_delta_rule"] is False and rep["fused_recurrent_gated_delta_rule"] == "unknown"


def test_plan_b_pins():
    assert rv.PLAN_B_PIP == ["fla-core==0.6.1"]
    assert rv.PLAN_B_CAUSAL_CONV1D_PIP == ["--no-build-isolation", "causal-conv1d==1.7.0"]


def test_fake_plan_b_hf16_phase1_and_fp32_check(tmp_path, monkeypatch, pkg):
    _clear_fake_env(monkeypatch)
    monkeypatch.setenv("PRAMAAN_FAKE_GATE_FAIL", "E1")                 # fp16-only repetition under Plan B too
    res = _evaluate(tmp_path, ["E0", "E1", "E3"], engine="hf16")
    assert sorted(t for t in res["plan"] if t.startswith("hf16-gpu")) == ["hf16-gpu0", "hf16-gpu1"]
    assert not any(t.startswith("vllm") for t in res["plan"])
    e0, e1 = res["arms"]["E0"], res["arms"]["E1"]
    assert (e0["status"], e0["engine"], e0["dtype"]) == ("ok", "fake:hf", "float16")
    assert (e1["status"], e1["engine"], e1["dtype"]) == ("ok", "fake:hf", "float32")
    assert [h["status"] for h in e1["history"]] == ["pending_fp32_check", "gate_failed"]
    meta = json.loads((tmp_path / "pred" / "E0.meta.json").read_text())
    assert meta["batch_size"] == rv.HF_FAST_BATCH and meta["dtype"] == "float16"
    again = _evaluate(tmp_path, ["E0", "E1", "E3"], engine="hf16")
    assert again["plan"] == {}


def test_fake_plan_b_smoke_runs_on_gpu0_and_keeps_the_vllm_smoke_files(tmp_path, monkeypatch, pkg):
    _clear_fake_env(monkeypatch)
    kw = dict(data=PKG, items_path=VAL_JSONL, items_sha=ei.sha256_file(VAL_JSONL), out_dir=tmp_path / "smoke",
              base_model="FAKE", fake=True, log_dir=tmp_path / "logs", echo=lambda *_: None, jit_root=tmp_path / "jit")
    v = rv.smoke(arms=["E0", "E3"], **kw)
    b = rv.smoke(arms=["E0"], engine="hf16", gpus=[0], **kw)
    assert b["codes"] == {"hf16-gpu0": 0} and set(b["workers"]) == {"hf16-gpu0"}
    w = b["workers"]["hf16-gpu0"]
    assert (w["engine"], w["dtype"]) == ("fake:hf", "float16") and w["arms"]["E0"]["gate"]["verdict"] == "passed"
    assert w["arms"]["E0"]["tokens_per_second"] > 0 and len(w["arms"]["E0"]["outputs"]) == 5
    assert all((tmp_path / "smoke" / f"smoke_{t}.json").exists() for t in v["workers"])


# --------------------------------------------------------------------------- smoke run 2: FIX 3 prebuild, FIX 4 evidence

def _rep(i):
    return {"id": i, "kind": "repetition", "reason": f"{i}: degenerate repetition"}


def test_gate_accepts_fp16_repetition_already_reproduced_in_fp32():
    d = rv.gate_decision("float16", [_rep("val-T1-0011")], recorded={"val-T1-0011": "evidence: run 1"})
    assert d["verdict"] == "passed" and d["model_behaviour"] == ["val-T1-0011"]
    assert "reproduced in float32 earlier (evidence: run 1)" in d["reasons"][0]
    part = rv.gate_decision("float16", [_rep("val-T1-0011"), _rep("val-T2-0080")], recorded={"val-T1-0011": "x"})
    assert part["verdict"] == "pending" and part["pending_fp32_check"] == ["val-T1-0011", "val-T2-0080"]
    hard = rv.gate_decision("float16", [_rep("a"), {"id": "b", "kind": "empty", "reason": "b: empty output"}],
                            recorded={"a": "x"})
    assert hard["verdict"] == "failed"                                # recorded evidence never hides a hard failure


def test_recorded_fp32_evidence_matches_only_the_same_prompt():
    ev = json.loads(rv.FP32_EVIDENCE.read_text(encoding="utf-8"))
    assert ev["repetition_rule"] == rv.REPETITION_RULE and ev["prompt_builder"] == ei.PROMPT_BUILDER_VERSION
    assert [(e["arm"], e["id"], e["fp16_byte_identical"]) for e in ev["fp32_repeats"]] == [("E0", "val-T1-0011", True)]
    its = rv.gate_items(items(), "E0")
    assert set(rv.recorded_fp32_repeats("E0", its)) == {"val-T1-0011"}
    assert rv.recorded_fp32_repeats("E3", its) == {}                  # another arm: another prompt, no evidence
    changed = [dict(i, prompt=i["prompt"] + "?") if i["id"] == "val-T1-0011" else i for i in its]
    assert rv.recorded_fp32_repeats("E0", changed) == {}               # prompt differs: the evidence does not apply
    by = {c["id"]: c for c in ev["comparison"]}
    assert by["val-T1-0011"]["byte_identical"] and by["val-T1-0011"]["fp32_tokens"] == by["val-T1-0011"]["fp16_tokens"] == 2048


def test_evidence_file_is_reproducible_from_the_audit_logs():
    import importlib
    sys.path.insert(0, str(ROOT / "scripts"))
    rfe = importlib.import_module("record_fp32_evidence")
    if not rfe.SMOKE_LOG.exists() or not rfe.FP32_GATE.exists():
        pytest.skip("audit logs not present")
    fp16 = rfe.fp16_outputs(rfe.SMOKE_LOG.read_text(encoding="utf-8"))
    gate = json.loads(rfe.FP32_GATE.read_text(encoding="utf-8"))
    same = sorted(o["id"] for o in gate["outputs"] if fp16[o["id"]]["text"] == o["text"])
    assert same == ["val-T1-0000", "val-T1-0011", "val-T3-0130"]


def _jobs(tmp_path, tags=("vllm-gpu0", "vllm-gpu1")):
    return [{"tag": t, "env": rv._env(PKG, str(k), tmp_path / "jit" / t, {"LIBRARY_PATH": "/shim"})}
            for k, t in enumerate(tags)]


def test_prebuild_builds_norm_in_each_worker_workspace(tmp_path, monkeypatch):
    _clear_fake_env(monkeypatch)
    lines = []
    res = rv.prebuild_norm(PKG, _jobs(tmp_path), fake=True, echo=lines.append)
    for t in ("vllm-gpu0", "vllm-gpu1"):
        assert res[t]["exists"] and Path(res[t]["so"]).exists() and str(tmp_path / "jit" / t) in res[t]["so"]
    assert any("LIBRARY_PATH=/shim" in l for l in lines) and any("ninja: Entering directory" in l for l in lines)


def test_prebuild_failure_raises_with_full_output(tmp_path, monkeypatch):
    _clear_fake_env(monkeypatch)
    monkeypatch.setenv("PRAMAAN_FAKE_PREBUILD_FAIL", "vllm-gpu1")
    with pytest.raises(rv.PrebuildFailed, match="cannot find -lcuda") as e:
        rv.prebuild_norm(PKG, _jobs(tmp_path), fake=True, echo=lambda *_: None)
    assert "vllm-gpu1" in str(e.value)
    with pytest.raises(rv.PrebuildFailed, match="no FLASHINFER_WORKSPACE_BASE"):
        rv.prebuild_norm(PKG, [{"tag": "x", "env": {}}], fake=True, echo=lambda *_: None)


def test_real_prebuild_code_uses_flashinfers_build_path():
    code = rv.PREBUILD_NORM_CODE
    compile(code, "<prebuild>", "exec")
    assert "from flashinfer.jit.norm import gen_norm_module" in code and "spec.build(verbose=True" in code
    assert "FLASHINFER_JIT_VERBOSE" not in code                       # the env var would also switch on debug flags


def test_fake_smoke_prebuilds_before_workers_and_stops_on_failure(tmp_path, monkeypatch, pkg):
    _clear_fake_env(monkeypatch)
    kw = dict(data=PKG, items_path=VAL_JSONL, items_sha=ei.sha256_file(VAL_JSONL), arms=["E0"], base_model="FAKE",
              fake=True, echo=lambda *_: None, jit_root=tmp_path / "jit", n=2)
    res = rv.smoke(out_dir=tmp_path / "s1", log_dir=tmp_path / "l1", **kw)
    assert set(res["prebuild"]) == {"vllm-gpu0", "vllm-gpu1"} and all(r["exists"] for r in res["prebuild"].values())
    monkeypatch.setenv("PRAMAAN_FAKE_PREBUILD_FAIL", "vllm-gpu0")
    with pytest.raises(rv.PrebuildFailed):
        rv.smoke(out_dir=tmp_path / "s2", log_dir=tmp_path / "l2", **kw)
    assert not (tmp_path / "l2").exists() or not any((tmp_path / "l2").iterdir())   # no worker started


# --------------------------------------------------------------------------- per-arm tokenizer (Option A)

def test_arm_tokenizer_policy_adapter_arms_use_their_training_tokenizer():
    for arm, cfg in ei.ARMS.items():
        t = ei.arm_tokenizer(arm)
        if cfg["adapter"]:
            assert t == {"kind": "training", "file": ei.ADAPTERS[cfg["adapter"]] / "tokenizer.json"}, arm
        else:
            assert t == {"kind": "base"}, arm
    assert {a for a in ei.ARMS if ei.arm_tokenizer(a)["kind"] == "base"} == {"E0", "E0-3shot", "E1"}
    assert rv.tokenizer_meta("E3")["policy"] == ei.TOKENIZER_POLICY == "per-arm-v1"
    assert rv.tokenizer_meta("E3")["file"] == "e3_v1/adapter/tokenizer.json"
    assert rv.tokenizer_meta("E0") == {"policy": "per-arm-v1", "kind": "base",
                                       "source": "AutoTokenizer.from_pretrained(base_model)"}


def test_arm_tokenizers_route_each_arm_to_its_encoder(monkeypatch):
    import types
    loaded = {"files": [], "base": []}

    class Enc:
        def __init__(self, ids):
            self.ids = ids

    class FakeTokenizer:                          # tokenizers.Tokenizer
        @staticmethod
        def from_file(path):
            loaded["files"].append(path)
            return types.SimpleNamespace(encode=lambda t, add_special_tokens: Enc([1, len(t), int(add_special_tokens)]))

    class FakeAuto:                               # transformers.AutoTokenizer
        @staticmethod
        def from_pretrained(name):
            loaded["base"].append(name)
            return types.SimpleNamespace(encode=lambda t, add_special_tokens: [2, len(t), int(add_special_tokens)])

    monkeypatch.setitem(sys.modules, "tokenizers", types.SimpleNamespace(Tokenizer=FakeTokenizer))
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(AutoTokenizer=FakeAuto))
    toks = rv.ArmTokenizers("BASE")
    assert toks.encoder("E3")("abc") == [1, 3, 0] and toks.encoder("E4")("ab") == [1, 2, 0]
    assert toks.encoder("E0")("abc") == [2, 3, 0] and toks.encoder("E1")("a") == [2, 1, 0]
    assert loaded["base"] == ["BASE"]                                   # loaded once
    assert sorted(loaded["files"]) == sorted({str(ei.ADAPTERS["e3"] / "tokenizer.json"),
                                              str(ei.ADAPTERS["e4"] / "tokenizer.json")})   # once per file


def test_left_pad_matches_tokenizer_left_padding():
    import types
    torch = types.SimpleNamespace(long="long", tensor=lambda x, dtype: x)
    enc = rv.left_pad([[5, 6, 7], [8]], 0, torch)
    assert enc["input_ids"] == [[5, 6, 7], [0, 0, 8]]
    assert enc["attention_mask"] == [[1, 1, 1], [0, 0, 1]]


def test_prompt_lengths_use_each_arms_own_counter():
    counts = {"A": len, "B": lambda p: 2 * len(p)}
    assert rv.check_prompt_lengths({"A": ["xx"], "B": ["xx"]}, counts) == {"A": 2, "B": 4}
    with pytest.raises(AssertionError, match="max_model_len"):
        rv.check_prompt_lengths({"A": ["x" * 3000], "B": ["x" * 3500]}, counts)     # B: 7000 + 2048 > 8192


def test_engines_take_token_ids_from_the_arm_encoder():
    import inspect
    vsrc = inspect.getsource(rv.VllmEngine.generate)
    assert "prompt_ids = [encode(p) for p in prompts]" in vsrc and "TokensPrompt(prompt_token_ids=x)" in vsrc
    assert "self.tokenizers.encoder(arm)" in vsrc
    assert "if list(o.prompt_token_ids or []) != prompt_ids[s + k]:" in vsrc     # vLLM must echo exactly our IDs
    hsrc = inspect.getsource(rv.HfEngine.generate)
    assert "self.tokenizers.encoder(arm)" in hsrc and "left_pad(" in hsrc and "tok([prompts" not in hsrc
    msrc = inspect.getsource(rv._make_engine)
    assert "toks.encoder(a)" in msrc and "AutoTokenizer" not in msrc


def test_worker_groups_fix_the_gpu_split_and_must_cover_the_arms(tmp_path, monkeypatch, pkg):
    _clear_fake_env(monkeypatch)
    with pytest.raises(ValueError, match="must cover the arms"):
        _evaluate(tmp_path / "bad", ["E3", "E1"], worker_groups=[["E3"]])
    res = _evaluate(tmp_path, ["E0", "E3", "E1"], worker_groups=[["E1"], ["E0", "E3"]])
    assert list(res["plan"].values()) == [["E1"], ["E0", "E3"]]          # as given, not the prompt-length split
    assert rv.split_arms(["E0", "E3", "E1"], rv.arm_costs([], ["E0", "E3", "E1"]), 2) != [["E1"], ["E0", "E3"]]
