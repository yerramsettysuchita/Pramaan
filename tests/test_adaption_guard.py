"""The Adaption spending guard: only estimate=True may reach datasets.run / datasets.invent."""
import csv
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pramaan.adaption_guard as guard  # noqa: E402


class FakeDatasets:
    def __init__(self):
        self.calls = []

    def run(self, dataset_id, **kw):
        self.calls.append(("run", dataset_id, kw))
        return type("R", (), {"estimated_credits_consumed": 12.0, "estimated_minutes": 3.0, "dataset_id": dataset_id})()

    def adapt(self, dataset_id, **kw):
        self.calls.append(("adapt", dataset_id, kw))
        return type("R", (), {"estimated_credits_consumed": 12.0, "estimated_minutes": 3.0, "dataset_id": dataset_id})()

    def invent(self, **kw):
        self.calls.append(("invent", kw))
        return type("R", (), {"estimated_credits": 7.0, "id": None})()


    def upload_file(self, **kw):
        self.calls.append(("upload_file", kw))
        return type("R", (), {"dataset_id": f"ds-{len(self.calls)}"})()


    rows = [{"original_prompt": "p", "original_completion": "c", "enhanced_prompt": None}]

    def download(self, **kw):
        import json as _json
        self.calls.append(("download", kw))
        body = "".join(_json.dumps(r) + chr(10) for r in self.rows).encode("utf-8")
        return type("B", (), {"read": lambda self_: body})()


RAW_MAP = {"prompt": "original_prompt", "completion": "original_completion"}


class FakeAutoscientist:
    def __init__(self):
        self.calls = []

    def create(self, **kw):
        self.calls.append(kw)
        return type("R", (), {})()


class FakeClient:
    def __init__(self):
        self.datasets = FakeDatasets()
        self.autoscientist = FakeAutoscientist()


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    path = tmp_path / "ledger.csv"
    monkeypatch.setattr(guard, "LEDGER_CSV", path)
    return path


@pytest.mark.parametrize("bad", [{}, {"estimate": False}, {"estimate": "true"}, {"estimate": 1}, {"estimate": None}])
def test_guard_refuses_without_estimate_true(bad, ledger):
    client = FakeClient()
    with pytest.raises(guard.SpendingGuardError):
        guard.estimate_run(client, "ds-1", **bad)
    with pytest.raises(guard.SpendingGuardError):
        guard.estimate_run(client, "ds-1", method="run", **bad)
    with pytest.raises(guard.SpendingGuardError):
        guard.estimate_invent(client, rows=10, **bad)
    assert client.datasets.calls == []          # the SDK was never touched
    assert not ledger.exists()


def test_guard_allows_estimate_and_logs(ledger):
    client = FakeClient()
    r = guard.estimate_run(client, "ds-1", estimate=True, column_mapping={"prompt": "prompt"})
    guard.estimate_invent(client, rows=10, estimate=True, api_key="sk-should-not-appear")
    assert r.estimated_credits_consumed == 12.0
    guard.estimate_run(client, "ds-1", method="run", estimate=True)
    assert [c[0] for c in client.datasets.calls] == ["adapt", "invent", "run"]
    rows = list(csv.DictReader(open(ledger, encoding="utf-8")))
    assert [(x["method"], x["estimated_credits"], x["estimated_minutes"]) for x in rows] == [
        ("datasets.adapt", "12.0", "3.0"), ("datasets.invent", "7.0", ""), ("datasets.run", "12.0", "3.0")]
    assert "sk-should-not-appear" not in ledger.read_text(encoding="utf-8")


def test_no_unguarded_paid_calls_in_code():
    """datasets.adapt/run/invent and autoscientist.create only inside the guard; no other paid SDK calls."""
    allowed = ROOT / "src" / "pramaan" / "adaption_guard.py"
    guarded_call = re.compile(r"\.datasets\.(adapt|run|invent)\(|autoscientist\.create\(")
    forbidden = re.compile(r"\.datasets\.(augment|translate|localize|expand|"
                           r"extend_trajectories|combine|launch_preprocessing|publish)\(")
    for path in list((ROOT / "src").rglob("*.py")) + list((ROOT / "scripts").rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        if path != allowed:
            assert not guarded_call.search(text), f"unguarded datasets.run/invent in {path}"
        assert not forbidden.search(text), f"forbidden Adaption call in {path}"


class Quote:
    def __init__(self, credits, estimate=True):
        self.estimated_credits_consumed, self.estimated_minutes, self.estimate = credits, 1.0, estimate


GOOD_JOB = {"max_rows": 50, "idempotency_key": "k-1"}


@pytest.mark.parametrize("kwargs, quote", [
    ({"expand": {"similar_rows": 0}, "job_specification": GOOD_JOB}, Quote(1)),            # translate missing
    ({"translate": None, "job_specification": GOOD_JOB}, Quote(1)),                        # expand missing
    ({"job_specification": GOOD_JOB}, Quote(1)),                                           # both missing
    ({"language_expansion": {"translate": {}}, "job_specification": GOOD_JOB}, Quote(1)),  # not None
    ({"language_expansion": None, "job_specification": {"max_rows": 50}}, Quote(1)),       # no idempotency key
    ({"language_expansion": None, "job_specification": {"idempotency_key": "k"}}, Quote(1)),  # no max_rows
    ({"language_expansion": None, "job_specification": GOOD_JOB}, Quote(3)),               # over budget
    ({"language_expansion": None, "job_specification": GOOD_JOB}, None),                   # no quote
    ({"language_expansion": None, "job_specification": GOOD_JOB}, Quote(1, estimate=False)),
    ({"language_expansion": None, "job_specification": GOOD_JOB, "estimate": True}, Quote(1)),
])
def test_launch_run_refusals(kwargs, quote, ledger):
    client = FakeClient()
    with pytest.raises(guard.SpendingGuardError):
        guard.launch_run(client, "ds-1", quote=quote, max_credits=2, **kwargs)
    with pytest.raises(guard.SpendingGuardError):
        guard.launch_run(client, "ds-1", quote=quote, max_credits=2, method="run", **kwargs)
    assert client.datasets.calls == [] and not ledger.exists()


@pytest.mark.parametrize("expansion", [{"language_expansion": None, "expand": {"similar_rows": 0}},
                                       {"language_expansion": None},
                                       {"translate": {"languages": [], "sample_rate": 0}, "expand": {"similar_rows": 0}}])
def test_launch_run_allowed_and_logged(expansion, ledger):
    client = FakeClient()
    guard.launch_run(client, "ds-1", quote=Quote(1), max_credits=2, job_specification=GOOD_JOB, **expansion)
    assert client.datasets.calls[0][0] == "adapt" and "estimate" not in client.datasets.calls[0][2]
    rows = list(csv.DictReader(open(ledger, encoding="utf-8")))
    assert rows[0]["method"] == "datasets.adapt" and rows[0]["estimate"] == ""


def test_unknown_job_method_refused(ledger):
    with pytest.raises(guard.SpendingGuardError):
        guard.estimate_run(FakeClient(), "ds-1", method="augment", estimate=True)


@pytest.mark.parametrize("kwargs", [{"dataset_id": "d", "augmentation_domain_rows": 0}, {"dataset_id": "d"}])
def test_autoscientist_create_refused_outright(kwargs, ledger):
    client = FakeClient()
    with pytest.raises(guard.SpendingGuardError):
        guard.autoscientist_create(client, **kwargs)
    assert client.autoscientist.calls == [] and not ledger.exists()


@pytest.mark.parametrize("rows, ok", [(0, True), (None, False), (10, False), ("0", False)])
def test_autoscientist_create_when_enabled_needs_zero_domain_rows(rows, ok, ledger, monkeypatch):
    monkeypatch.setattr(guard, "AUTOSCIENTIST_ENABLED", True)
    client = FakeClient()
    kwargs = {"dataset_id": "d", "model": "Qwen/Qwen3.5-4B", "idempotency_key": f"k-{rows}",
              "column_mapping": RAW_MAP} | (
        {} if rows is None else {"augmentation_domain_rows": rows})
    if ok:
        guard.autoscientist_create(client, **kwargs)
        assert client.autoscientist.calls == [kwargs]
    else:
        with pytest.raises(guard.SpendingGuardError):
            guard.autoscientist_create(client, **kwargs)
        assert client.autoscientist.calls == []


def test_translate_only_needs_explicit_permission(ledger):
    client = FakeClient()
    tr = {"translate": {"languages": ["fr"], "sample_rate": 1.0}}
    with pytest.raises(guard.SpendingGuardError):
        guard.launch_run(client, "ds-1", quote=Quote(1), max_credits=2, job_specification=GOOD_JOB, **tr)
    with pytest.raises(guard.SpendingGuardError):     # an empty translate is not a selection
        guard.launch_run(client, "ds-1", quote=Quote(1), max_credits=2, job_specification=GOOD_JOB,
                         allow_translate_only=True, translate=None)
    guard.launch_run(client, "ds-1", quote=Quote(1), max_credits=2, job_specification=GOOD_JOB,
                     allow_translate_only=True, **tr)
    assert client.datasets.calls[0][0] == "adapt" and "allow_translate_only" not in client.datasets.calls[0][2]


GOOD_CREATE = {"dataset_id": "d", "model": "Qwen/Qwen3.5-4B", "augmentation_domain_rows": 0,
               "max_iterations": 1, "idempotency_key": "pramaan-train-x-v1", "column_mapping": RAW_MAP}


@pytest.mark.parametrize("confirmation, expected", [
    (None, None), (None, "LAUNCH E3"), ("launch e3", "LAUNCH E3"), ("LAUNCH E2", "LAUNCH E3"),
    ("LAUNCH E3 ", "LAUNCH E3 "), ("yes", "yes")])
def test_autoscientist_create_needs_exact_launch_phrase(confirmation, expected, ledger):
    client = FakeClient()
    with pytest.raises(guard.SpendingGuardError):
        guard.autoscientist_create(client, confirmation=confirmation, expected_confirmation=expected, **GOOD_CREATE)
    assert client.autoscientist.calls == [] and not ledger.exists()


def test_autoscientist_create_with_phrase_logs_payload_then_refuses_same_key(ledger):
    client = FakeClient()
    guard.autoscientist_create(client, confirmation="LAUNCH E3", expected_confirmation="LAUNCH E3", **GOOD_CREATE)
    assert client.autoscientist.calls == [GOOD_CREATE]
    rows = list(csv.DictReader(open(ledger, encoding="utf-8")))
    assert [r["method"] for r in rows] == ["datasets.download", "autoscientist.create.prelaunch", "autoscientist.create"]
    rows = rows[1:]
    assert "pramaan-train-x-v1" in rows[0]["arguments"] and '"max_iterations": 1' in rows[0]["arguments"]
    with pytest.raises(guard.SpendingGuardError, match="already in the ledger"):
        guard.autoscientist_create(client, confirmation="LAUNCH E3", expected_confirmation="LAUNCH E3",
                                   **GOOD_CREATE)
    assert len(client.autoscientist.calls) == 1


@pytest.mark.parametrize("change", [{"augmentation_domain_rows": 5}, {"augmentation_general_rows": 10},
                                    {"model": "Qwen/Qwen3-8B"}, {"model": None}, {"idempotency_key": ""}])
def test_autoscientist_payload_checks(change, ledger):
    client = FakeClient()
    with pytest.raises(guard.SpendingGuardError):
        guard.autoscientist_create(client, confirmation="LAUNCH E3", expected_confirmation="LAUNCH E3",
                                   **(GOOD_CREATE | change))
    assert client.autoscientist.calls == [] and not ledger.exists()


def test_idempotency_key_is_logged_in_clear_but_api_key_is_not(ledger):
    guard.log_call("x", {"idempotency_key": "visible-key", "api_key": "sk-hidden",
                         "job_specification": {"idempotency_key": "nested-key"}})
    text = ledger.read_text(encoding="utf-8")
    assert "visible-key" in text and "nested-key" in text and "sk-hidden" not in text
    assert len(guard.ledger_rows_with_key("nested-key")) == 1 and guard.ledger_rows_with_key("other") == []


def test_upload_raw_once_per_key(ledger, tmp_path):
    client = FakeClient()
    f = tmp_path / "s0.csv"
    f.write_text("prompt,completion\na,b\n", encoding="utf-8")
    cm = {"prompt": "prompt", "completion": "completion"}
    ds, reused = guard.upload_raw(client, f, name="n", column_mapping=cm, idempotency_key="up-1")
    assert not reused and client.datasets.calls[0][1] == {"path": str(f), "name": "n", "processing_mode": "raw",
                                                          "column_mapping": cm}     # key not sent to the SDK
    ds2, reused2 = guard.upload_raw(client, f, name="n", column_mapping=cm, idempotency_key="up-1")
    assert reused2 and ds2 == ds and len(client.datasets.calls) == 1


@pytest.mark.parametrize("rows, mapping, ok", [
    ([{"original_prompt": "p", "original_completion": "c"}], RAW_MAP, True),
    ([{"original_prompt": "p", "original_completion": "c"}], {"prompt": "prompt", "completion": "completion"}, False),
    ([{"original_prompt": "p", "original_completion": "c"}, {"original_prompt": "q", "original_completion": None}],
     RAW_MAP, False),
    ([{"original_prompt": "p", "original_completion": "  "}], RAW_MAP, False),
    ([{"original_prompt": "p", "original_completion": "None"}], RAW_MAP, False),
    ([], RAW_MAP, False),
    ([{"original_prompt": "p", "original_completion": "c"}], {}, False),
])
def test_check_dataset_columns(rows, mapping, ok, ledger):
    client = FakeClient()
    client.datasets.rows = rows
    if ok:
        assert guard.check_dataset_columns(client, "d", mapping) == {"columns": ["original_prompt",
                                                                                 "original_completion"], "rows": 1}
    else:
        with pytest.raises(guard.SpendingGuardError):
            guard.check_dataset_columns(client, "d", mapping)


def test_create_refused_when_mapped_columns_missing(ledger):
    client = FakeClient()
    with pytest.raises(guard.SpendingGuardError, match="not in dataset columns"):
        guard.autoscientist_create(client, confirmation="LAUNCH E3", expected_confirmation="LAUNCH E3",
                                   **(GOOD_CREATE | {"column_mapping": {"prompt": "prompt", "completion": "completion"}}))
    assert client.autoscientist.calls == []
    methods = [r["method"] for r in csv.DictReader(open(ledger, encoding="utf-8"))]
    assert "autoscientist.create.prelaunch" not in methods and "autoscientist.create" not in methods


def test_ledger_appends_from_parallel_processes_are_never_lost(tmp_path):
    """Parallel arms append to one ledger; every row must survive (E2's credits_delta row was lost once)."""
    import subprocess
    import sys as _sys
    from pathlib import Path as _P
    ledger = tmp_path / "ledger.csv"
    src = _P(__file__).resolve().parents[1] / "src"
    code = ("import sys; sys.path.insert(0, sys.argv[1]); from pathlib import Path; "
            "from pramaan.adaption_guard import log_call\n"
            "for i in range(40): log_call('t.write', {'proc': sys.argv3, 'i': i}, ledger=Path(sys.argv[2]))")
    code = code.replace("sys.argv3", "sys.argv[3]")
    procs = [subprocess.Popen([_sys.executable, "-c", code, str(src), str(ledger), str(k)]) for k in range(4)]
    assert [p.wait(timeout=120) for p in procs] == [0, 0, 0, 0]
    import csv as _csv
    import json
    rows = list(_csv.DictReader(open(ledger, encoding="utf-8", newline="")))
    got = sorted((json.loads(r["arguments"])["proc"], json.loads(r["arguments"])["i"]) for r in rows)
    assert got == sorted((str(k), i) for k in range(4) for i in range(40))
    assert not ledger.with_name(ledger.name + ".lock").exists()
