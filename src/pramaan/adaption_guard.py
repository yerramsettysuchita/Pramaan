"""Spending guard and call ledger for the Adaption SDK.

HARD RULES
- datasets.invent(...) only with estimate=True (estimate_invent).
- datasets.adapt(...) (the documented method) and its deprecated alias datasets.run(...): with
  estimate=True (estimate_run, which uses adapt), or a real run through launch_run(), which
  refuses unless translate and expand are both stated explicitly (an empty value counts, or
  language_expansion=None, which clears every saved expansion), job_specification has max_rows and
  an idempotency_key, and a prior estimate for the same request is within the stated credit budget.
- autoscientist.create(...): only through autoscientist_create(), which refuses unless the exact
  confirmation phrase for the arm is given (e.g. "LAUNCH E3", typed by the user) or AUTOSCIENTIST_ENABLED
  is set; and always requires augmentation_domain_rows == 0 (augmentation_general_rows 0 if given), a model
  in AUTOSCIENTIST_MODELS, and an idempotency_key that no earlier autoscientist.create ledger row has used.
  It also requires a column_mapping whose columns exist in the dataset, with the mapped completion
  non-empty in every row (check_dataset_columns, a free in-memory datasets.download; nothing is saved).
  A ledger row with the full payload is written before the SDK call.
- Raw uploads (upload_raw): the SDK's upload_file has no idempotency key, so the key is enforced here via
  the ledger: a key that already has a successful upload returns that dataset instead of re-uploading.
- All checks happen before the SDK is touched.
Every call (including read-only and upload calls) is appended to the ledger CSV.
"""
from __future__ import annotations

import contextlib
import csv
import io
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

from pramaan.rules import ROOT

LEDGER_CSV = ROOT / "data" / "processed" / "adaption_ledger.csv"
LEDGER_FIELDS = ["timestamp_utc", "method", "arguments", "ok", "estimate", "estimated_credits",
                 "estimated_minutes", "dataset_id", "run_id", "error"]
_SECRET_KEY = re.compile(r"key|token|secret|password|authorization|bearer", re.I)
_NOT_SECRET = {"idempotency_key"}       # a client-chosen label, needed in clear for duplicate checks


class SpendingGuardError(RuntimeError):
    """Raised when a paid Adaption call is attempted without estimate=True."""


def require_estimate(method: str, kwargs: dict) -> None:
    if kwargs.get("estimate") is not True:
        raise SpendingGuardError(
            f"{method} refused: estimate must be exactly True (got {kwargs.get('estimate')!r}). "
            "Only cost estimates are allowed.")


def _scrub(value):
    if isinstance(value, dict):
        return {k: ("***" if _SECRET_KEY.search(str(k)) and k not in _NOT_SECRET else _scrub(v))
                for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_scrub(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _migrate_header(ledger: Path) -> None:
    """Older ledgers lack newer columns: rewrite them with the current header, keeping every row."""
    if not ledger.exists():
        return
    with open(ledger, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
        f.seek(0)
        header = next(csv.reader(f), [])
    if header == LEDGER_FIELDS:
        return
    with open(ledger, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LEDGER_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in LEDGER_FIELDS})


def log_call(method: str, arguments: dict, result=None, error: Exception | None = None,
             ledger: Path | None = None) -> None:
    ledger = ledger or LEDGER_CSV
    ledger.parent.mkdir(parents=True, exist_ok=True)
    credits = getattr(result, "estimated_credits_consumed", None)
    if credits is None:
        credits = getattr(result, "estimated_credits", None)
    row = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "method": method,
        "arguments": json.dumps(_scrub(arguments), ensure_ascii=False, default=str, sort_keys=True),
        "ok": error is None,
        "estimate": arguments.get("estimate"),
        "estimated_credits": credits,
        "estimated_minutes": getattr(result, "estimated_minutes", None),
        "dataset_id": getattr(result, "dataset_id", None) or getattr(result, "id", None)
        or arguments.get("dataset_id"),
        "run_id": getattr(result, "run_id", None),
        "error": f"{type(error).__name__}: {error}" if error else None,
    }
    buf = io.StringIO()
    csv.DictWriter(buf, fieldnames=LEDGER_FIELDS).writerow(row)
    with ledger_lock(ledger):           # several processes (parallel arms) append to the same ledger
        _migrate_header(ledger)
        new = not ledger.exists()
        with open(ledger, "a", encoding="utf-8", newline="") as f:
            if new:
                csv.DictWriter(f, fieldnames=LEDGER_FIELDS).writeheader()
            f.write(buf.getvalue())     # one write call per row
            f.flush()
            os.fsync(f.fileno())


@contextlib.contextmanager
def ledger_lock(ledger: Path, timeout_s: float = 60.0, stale_s: float = 120.0):
    """Cross-process lock: an exclusively created <ledger>.lock file. A lock older than stale_s is removed
    (left by a killed process). Raises TimeoutError after timeout_s."""
    lock = ledger.with_name(ledger.name + ".lock")
    start = time.time()
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except (FileExistsError, PermissionError):   # Windows: PermissionError while another process deletes it
            try:
                if time.time() - lock.stat().st_mtime > stale_s:
                    lock.unlink()
                    continue
            except (FileNotFoundError, PermissionError):
                pass
            if time.time() - start > timeout_s:
                raise TimeoutError(f"ledger lock {lock} held for more than {timeout_s:g} s")
            time.sleep(0.01)
    try:
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        yield
    finally:
        for _ in range(100):                          # Windows may refuse the delete for a moment
            try:
                lock.unlink()
                break
            except FileNotFoundError:
                break
            except PermissionError:
                time.sleep(0.01)


def _find_key(value, key: str) -> bool:
    if isinstance(value, dict):
        return value.get("idempotency_key") == key or any(_find_key(v, key) for v in value.values())
    if isinstance(value, list):
        return any(_find_key(v, key) for v in value)
    return False


def ledger_rows_with_key(key: str, method_prefix: str = "", ledger: Path | None = None) -> list[dict]:
    """Ledger rows whose arguments carry this idempotency_key (at any depth), optionally for one method family."""
    ledger = ledger or LEDGER_CSV
    if not ledger.exists():
        return []
    with open(ledger, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        if not r["method"].startswith(method_prefix):
            continue
        try:
            args = json.loads(r["arguments"] or "{}")
        except json.JSONDecodeError:
            continue
        if _find_key(args, key):
            out.append(r)
    return out


def logged(method: str, fn, /, **arguments):
    """Call fn(**arguments), logging the call and its outcome. Re-raises errors."""
    try:
        result = fn(**arguments)
    except Exception as e:
        log_call(method, arguments, error=e)
        raise
    log_call(method, arguments, result=result)
    return result


JOB_METHODS = ("adapt", "run")          # run is the SDK's deprecated alias of adapt


def _job_call(client, method: str, dataset_id: str, kwargs: dict):
    if method not in JOB_METHODS:
        raise SpendingGuardError(f"unknown dataset job method {method!r}")
    fn = client.datasets.adapt if method == "adapt" else client.datasets.run
    return logged(f"datasets.{method}", lambda **a: fn(a.pop("dataset_id"), **a), dataset_id=dataset_id, **kwargs)


def estimate_run(client, dataset_id: str, *, method: str = "adapt", **kwargs):
    """datasets.adapt (or .run) with estimate=True only."""
    require_estimate(f"datasets.{method}", kwargs)
    return _job_call(client, method, dataset_id, kwargs)


def estimate_invent(client, **kwargs):
    """datasets.invent with estimate=True only."""
    require_estimate("datasets.invent", kwargs)
    return logged("datasets.invent", lambda **a: client.datasets.invent(**a), **kwargs)


def require_explicit_expansion(kwargs: dict, allow_translate_only: bool = False) -> None:
    """translate and expand must both be stated; language_expansion=None states both (it clears all).

    allow_translate_only: for when the API refuses translate+expand together. Passing translate alone
    still sets the whole selection (the SDK turns every mode left out off, a saved Expand included).
    """
    clears_all = "language_expansion" in kwargs and kwargs["language_expansion"] is None
    translate_only = allow_translate_only and kwargs.get("translate") and "language_expansion" not in kwargs
    missing = [k for k in ("translate", "expand") if k not in kwargs and not clears_all and not translate_only]
    if missing:
        raise SpendingGuardError(
            f"dataset job refused: {', '.join(missing)} not passed explicitly; the dataset's saved selection "
            "would be reused. Pass an empty value (expand={'similar_rows': 0}) or language_expansion=None.")


def launch_run(client, dataset_id: str, *, quote, max_credits: float, method: str = "adapt",
               allow_translate_only: bool = False, **kwargs):
    """A real (paid) datasets.adapt (or .run). quote = the estimate_run() result for the same request."""
    if kwargs.get("estimate"):
        raise SpendingGuardError("launch_run is for real runs; use estimate_run for quotes")
    require_explicit_expansion(kwargs, allow_translate_only)
    job = kwargs.get("job_specification") or {}
    if not job.get("max_rows") or not job.get("idempotency_key"):
        raise SpendingGuardError("dataset job refused: job_specification needs max_rows and idempotency_key")
    if quote is None or not getattr(quote, "estimate", False):
        raise SpendingGuardError("dataset job refused: no estimate quote for this request")
    credits = getattr(quote, "estimated_credits_consumed", None)
    if credits is None or credits > max_credits:
        raise SpendingGuardError(f"dataset job refused: quote {credits} credits exceeds budget {max_credits}")
    kwargs.pop("estimate", None)
    return _job_call(client, method, dataset_id, kwargs)


def upload_raw(client, path: Path, *, name: str, column_mapping: dict, idempotency_key: str):
    """datasets.upload_file(processing_mode="raw") at most once per idempotency key (enforced via the ledger).

    Returns (dataset_id, reused). The key is logged with the call but not sent (the SDK has no such field)."""
    for r in ledger_rows_with_key(idempotency_key, "datasets.upload_file"):
        if r["ok"] == "True" and r["dataset_id"]:
            return r["dataset_id"], True
    res = logged("datasets.upload_file",
                 lambda **a: client.datasets.upload_file(**{k: v for k, v in a.items() if k != "idempotency_key"}),
                 path=str(path), name=name, processing_mode="raw", column_mapping=column_mapping,
                 idempotency_key=idempotency_key)
    return getattr(res, "dataset_id", None) or getattr(res, "id", None), False


AUTOSCIENTIST_ENABLED = False
AUTOSCIENTIST_MODELS = {"Qwen/Qwen3.5-4B"}
_CONFIRMATION = re.compile(r"LAUNCH [A-Z0-9][A-Z0-9_-]*")


def check_autoscientist_payload(kwargs: dict, ledger: Path | None = None) -> None:
    """Every check autoscientist_create makes on the payload (usable for a dry run)."""
    if kwargs.get("augmentation_domain_rows") != 0:
        raise SpendingGuardError("autoscientist.create refused: augmentation_domain_rows must be exactly 0 "
                                 f"(got {kwargs.get('augmentation_domain_rows')!r})")
    if kwargs.get("augmentation_general_rows", 0) != 0:
        raise SpendingGuardError("autoscientist.create refused: augmentation_general_rows must be 0")
    if kwargs.get("model") not in AUTOSCIENTIST_MODELS:
        raise SpendingGuardError(f"autoscientist.create refused: model {kwargs.get('model')!r} not in "
                                 f"{sorted(AUTOSCIENTIST_MODELS)}")
    key = kwargs.get("idempotency_key")
    if not key:
        raise SpendingGuardError("autoscientist.create refused: idempotency_key is required")
    if ledger_rows_with_key(key, "autoscientist.create", ledger):
        raise SpendingGuardError(f"autoscientist.create refused: idempotency_key {key!r} already in the ledger")


_EMPTY = {"", "none", "null", "nan"}


def check_dataset_columns(client, dataset_id: str, column_mapping: dict) -> dict:
    """Refuse unless every mapped column exists and the mapped completion is non-empty in every row.

    The SDK has no column/preview endpoint, so the rows are read with datasets.download (free, logged)
    into memory only; nothing is written to disk. Returns {"columns": [...], "rows": n}."""
    if not column_mapping or not column_mapping.get("prompt") or not column_mapping.get("completion"):
        raise SpendingGuardError("autoscientist.create refused: column_mapping with prompt and completion is required")
    resp = logged("datasets.download", client.datasets.download, dataset_id=dataset_id, file_format="jsonl")
    data = resp.read() if hasattr(resp, "read") else resp.content
    rows = [json.loads(line) for line in data.decode("utf-8-sig").splitlines() if line.strip()]
    columns = list(dict.fromkeys(k for r in rows for k in r))
    missing = [c for c in column_mapping.values() if c not in columns]
    if not rows or missing:
        raise SpendingGuardError(f"autoscientist.create refused: mapped columns {missing} not in dataset columns "
                                 f"{columns} ({len(rows)} rows)")
    comp = column_mapping["completion"]
    empty = [i for i, r in enumerate(rows)
             if r.get(comp) is None or (isinstance(r.get(comp), str) and r[comp].strip().lower() in _EMPTY)]
    if empty:
        raise SpendingGuardError(f"autoscientist.create refused: completion column {comp!r} empty in "
                                 f"{len(empty)} of {len(rows)} rows (first: {empty[:5]})")
    return {"columns": columns, "rows": len(rows)}


def autoscientist_create(client, *, confirmation: str | None = None, expected_confirmation: str | None = None,
                         **kwargs):
    """The only route to autoscientist.create.

    Refused unless AUTOSCIENTIST_ENABLED, or confirmation == expected_confirmation and both look like
    "LAUNCH <ARM>" (the phrase the user typed). Then the payload checks, a pre-launch ledger row with the
    full payload, and the logged SDK call."""
    confirmed = (confirmation is not None and confirmation == expected_confirmation
                 and _CONFIRMATION.fullmatch(confirmation or "") is not None)
    if not (AUTOSCIENTIST_ENABLED or confirmed):
        raise SpendingGuardError("autoscientist.create refused: AutoScientist training is not enabled "
                                 "(no matching LAUNCH confirmation)")
    check_autoscientist_payload(kwargs)
    check_dataset_columns(client, kwargs.get("dataset_id"), kwargs.get("column_mapping") or {})
    log_call("autoscientist.create.prelaunch", kwargs)
    return logged("autoscientist.create", lambda **a: client.autoscientist.create(**a), **kwargs)
