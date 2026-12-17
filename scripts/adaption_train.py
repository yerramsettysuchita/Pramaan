"""Build (and, only on explicit confirmation, launch) one AutoScientist training arm through the SDK.

Usage:
  python scripts/adaption_train.py E3                                   dry run (default): checks + payload + balance
  python scripts/adaption_train.py E3 --launch --confirm "LAUNCH E3"    real run (paid)
  python scripts/adaption_train.py E3 --resume EXPERIMENT_ID            no create: poll, credits, download

Dry run: reads the balance (free invent estimate), checks the dataset and model (free reads), runs every
guard payload check, and prints the exact JSON that would be sent. Nothing is created.

Launch (pramaan.adaption_guard.autoscientist_create refuses unless --confirm equals "LAUNCH <ARM>"):
  1. balance before (logged), 2. refuse if augmentation_domain_rows != 0, model is not Qwen/Qwen3.5-4B,
  or the idempotency key already appears on an autoscientist.create ledger row, 3. a ledger row with the
  full payload, 4. the create call, 5. polls the run until it is terminal, 6. balance after and the
  difference (both logged), 7. downloads the trained artifact to models/<arm>_v1/ and records its SHA-256
  in models/<arm>_v1/manifest.json.
Every Adaption call is logged to data/processed/adaption_ledger.csv. The API key is never printed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from pramaan.adaption_guard import (SpendingGuardError, autoscientist_create,  # noqa: E402
                                    check_autoscientist_payload, check_dataset_columns, estimate_invent,
                                    log_call, logged)

P = ROOT / "data" / "processed"
MODEL = "Qwen/Qwen3.5-4B"
RAW_COLUMNS = {"prompt": "original_prompt", "completion": "original_completion"}   # how raw uploads are materialized
RECIPE = {"hparams_file": P / "hparams_fixed_v1.json",   # the one recipe for every arm (lr 1e-4, 2 epochs)
          "hparams_key": "pramaan-e3-train"}
COMMON = {
    "model": MODEL,
    "training_method": "instruction",          # SFT on prompt/completion
    "data_format": "chat",                     # the SDK default for raw datasets, stated explicitly
    "training_type": "lora",
    "augmentation_domain_rows": 0,
    "augmentation_general_rows": 0,
    "max_iterations": 1,
    "column_mapping": RAW_COLUMNS,
    **RECIPE,
}
ARMS = {
    "E3": {**COMMON, "dataset_name": "pramaan-e3-train", "dataset_id": "ab93b234-0b14-49d3-9e0e-0608f7f57996",
           "idempotency_key": "pramaan-train-e3-v2",       # v1 was refused by the API (400, wrong column names)
           "out_dir": ROOT / "models" / "e3_v1"},
    "E2": {**COMMON, "dataset_name": "pramaan-e2-train", "dataset_id": "8c033eb0-3142-4a78-83bc-faa2151ce6da",
           "idempotency_key": "pramaan-train-e2-v1", "out_dir": ROOT / "models" / "e2_v1"},
    "S0": {**COMMON, "dataset_name": "pramaan-s0-train", "dataset_id": "9e4f5614-c59b-4d1c-88da-0df73249771a",
           "idempotency_key": "pramaan-train-s0-v1", "out_dir": ROOT / "models" / "s0_v1"},
    # uploaded by scripts/adaption_upload_e4.py (raw, key pramaan-e4-train-raw), 4804 rows
    "E4": {**COMMON, "dataset_name": "pramaan-e4-train", "dataset_id": "c240b3b9-97fe-47df-abf7-14507e6934b5",
           "idempotency_key": "pramaan-train-e4-v1", "out_dir": ROOT / "models" / "e4_v1"},
    # uploaded by scripts/adaption_upload_e5.py (raw, key pramaan-e5-train-raw), 2000 rows built by scripts/build_e5.py
    "E5": {**COMMON, "dataset_name": "pramaan-e5-train", "dataset_id": "ccbf1725-a211-4117-b6d5-dc55221908f1",
           "idempotency_key": "pramaan-train-e5-v1", "out_dir": ROOT / "models" / "e5_v1"},
}
TERMINAL = {"succeeded", "failed", "cancelled"}
POLL_S = 180
POLL_MAX_S = 10 * 3600
# the same free estimate used for every earlier balance check (10 rows, estimate=True, nothing created)
BALANCE_REQUEST = {
    "name": "pramaan-balance-check", "rows": 10,
    "subdomains": ["fashion_beauty.skincare", "fashion_beauty.makeup", "fashion_beauty.haircare",
                   "fashion_beauty.fragrance", "product_advice.health_personal_care"],
    "dataset_prompt": ("Consumer questions about whether the ingredients in a cosmetic product's ingredient list "
                       "are allowed, restricted or prohibited under EU cosmetics law (Regulation (EC) No "
                       "1223/2009), including concentration limits and fragrance allergen labelling. Regulatory "
                       "information only, no medical advice."),
    "estimate": True,
}


def build_payload(cfg: dict) -> dict:
    """The exact create(...) keyword arguments for one arm. Raises on any config inconsistency."""
    recipes = json.loads(Path(cfg["hparams_file"]).read_text(encoding="utf-8"))
    rec = recipes[cfg["hparams_key"]]
    # one fixed recipe for every arm: all entries in the file must carry identical hyperparameters
    if any(r["recommendation"]["hyperparams"] != rec["recommendation"]["hyperparams"] for r in recipes.values()):
        raise SpendingGuardError(f"{Path(cfg['hparams_file']).name} holds differing recipes; expected one fixed recipe")
    if rec["recommendation"]["model"] != cfg["model"]:
        raise SpendingGuardError(f"hyperparameters were recommended for {rec['recommendation']['model']}")
    # exactly the recommended values; the null DPO/RPO/SimPO fields do not apply to SFT and are not sent
    hp = {k: v for k, v in rec["recommendation"]["hyperparams"].items() if v is not None}
    if hp.get("training_type") != cfg["training_type"]:
        raise SpendingGuardError(f"recommended training_type {hp.get('training_type')!r} != {cfg['training_type']!r}")
    payload = {
        "dataset_id": cfg["dataset_id"],
        "model": cfg["model"],
        "training_method": cfg["training_method"],
        "data_format": cfg["data_format"],
        "column_mapping": dict(cfg["column_mapping"]),
        "hyperparams": hp,
        "augmentation_domain_rows": cfg["augmentation_domain_rows"],
        "augmentation_general_rows": cfg["augmentation_general_rows"],
        "max_iterations": cfg["max_iterations"],
        "idempotency_key": cfg["idempotency_key"],
    }
    if payload["model"] != MODEL:
        raise SpendingGuardError(f"model must be {MODEL}")
    return payload


def read_balance(client) -> float | None:
    r = estimate_invent(client, **BALANCE_REQUEST)
    return getattr(r, "available_credits", None)


def preflight(client, cfg: dict, payload: dict) -> None:
    """Free reads: the dataset is ours, raw-ingested and ready; the model offers LoRA instruction training."""
    d = logged("datasets.get", client.datasets.get, dataset_id=cfg["dataset_id"])
    print(f"dataset {cfg['dataset_id']} ({getattr(d, 'name', '?')}): rows {d.row_count}, status {d.status}")
    if d.row_count is None or d.status != "succeeded":
        raise SpendingGuardError(f"dataset not ready: status={d.status}, rows={d.row_count}")
    if getattr(d, "name", cfg["dataset_name"]) != cfg["dataset_name"]:
        raise SpendingGuardError(f"dataset name {d.name!r} != {cfg['dataset_name']!r}")
    models = logged("autoscientist.list_models", client.autoscientist.list_models).models
    m = next((m for m in models if m.id == payload["model"]), None)
    if m is None:
        raise SpendingGuardError(f"{payload['model']} is not offered by autoscientist.list_models")
    print(f"model {m.id}: methods {m.methods}, training types {m.training_types}, context {m.context_length}")
    if payload["hyperparams"]["training_type"] not in m.training_types:
        raise SpendingGuardError(f"{m.id} does not offer {payload['hyperparams']['training_type']}")
    check_autoscientist_payload(payload)
    cols = check_dataset_columns(client, payload["dataset_id"], payload["column_mapping"])
    print(f"dataset columns {cols['columns']}; mapped {payload['column_mapping']} present, "
          f"completion non-empty in all {cols['rows']} rows")


def write_manifest(out_dir: Path, data: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "manifest.json"
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    path.write_text(json.dumps({**old, **data}, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def finish(client, arm: str, cfg: dict, experiment_id: str, concurrent_spend: float = 0.0,
           concurrent_note: str | None = None) -> int:
    """Poll to a terminal state, record credits, download, verify and extract.

    concurrent_spend: credits known to have been charged by OTHER jobs between this arm's credits_before reading
    and now (e.g. a translate job that ran in parallel); subtracted so they are not attributed to this run."""
    from adaption import APIConnectionError, APITimeoutError
    out_dir = cfg["out_dir"]
    start, last, net_errors = time.time(), None, 0
    while True:
        try:
            run = logged("autoscientist.get", client.autoscientist.get, experiment_id=experiment_id)
        except (APITimeoutError, APIConnectionError) as e:          # transient network error: logged, retried
            net_errors += 1
            print(f"{datetime.now(timezone.utc):%H:%M:%S} network error {net_errors} ({type(e).__name__}); retrying",
                  flush=True)
            if net_errors > 20:
                raise
            time.sleep(POLL_S)
            continue
        state = (run.status, run.iterations_completed, run.best_win_rate)
        if state != last:
            print(f"{datetime.now(timezone.utc):%H:%M:%S} status {run.status}, iterations "
                  f"{run.iterations_completed:g}/{run.max_iterations:g}, best win rate {run.best_win_rate}", flush=True)
            last = state
        if run.status in TERMINAL:
            break
        if time.time() - start > POLL_MAX_S:
            print(f"still {run.status} after {POLL_MAX_S / 3600:g} h; resume with --resume {experiment_id}")
            return 2
        time.sleep(POLL_S)
    write_manifest(out_dir, {"run": run.model_dump(mode="json")})
    after = read_balance(client)
    before = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8")).get("credits_before")
    raw = None if before is None or after is None else before - after
    delta = None if raw is None else raw - concurrent_spend
    log_call("autoscientist.credits_delta", {"arm": arm, "experiment_id": experiment_id, "credits_before": before,
                                             "credits_after": after, "balance_change": raw,
                                             "concurrent_spend": concurrent_spend, "concurrent_note": concurrent_note,
                                             "credits_spent": delta})
    write_manifest(out_dir, {"credits_after": after, "balance_change": raw, "concurrent_spend": concurrent_spend,
                             "concurrent_note": concurrent_note, "credits_spent": delta})
    print(f"credits before {before}, after {after}, balance change {raw}, other jobs {concurrent_spend}, "
          f"attributed to this run {delta}")
    if run.status != "succeeded" or not run.download_available:
        print(f"run ended {run.status} (download available: {run.download_available}); error: {run.error}")
        return 1
    resp = logged("autoscientist.download", client.autoscientist.download, experiment_id=experiment_id)
    data = resp.read()
    cd = resp.headers.get("content-disposition", "") if hasattr(resp, "headers") else ""
    m = re.search(r'filename="?([^";]+)"?', cd)
    name = Path(m.group(1)).name if m else (f"{arm.lower()}_v1_lora.tar.gz" if data[:2] == b"\x1f\x8b"
                                            else f"{arm.lower()}_v1_lora.tar")
    path = out_dir / name
    path.write_bytes(data)
    sha = hashlib.sha256(data).hexdigest()
    write_manifest(out_dir, {"artifact": name, "artifact_bytes": len(data), "artifact_sha256": sha,
                             "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    log_call("autoscientist.artifact_sha256", {"arm": arm, "experiment_id": experiment_id, "file": name,
                                               "bytes": len(data), "sha256": sha})
    print(f"downloaded {path.relative_to(ROOT)} ({len(data):,} bytes), sha256 {sha}")
    files = extract_adapter(path, sha, out_dir / "adapter")
    write_manifest(out_dir, {"adapter_dir": str((out_dir / "adapter").relative_to(ROOT)).replace("\\", "/"),
                             "adapter_files": files})
    print(f"extracted {len(files)} files to {(out_dir / 'adapter').relative_to(ROOT)}; each equals the archive member")
    return 0


def extract_adapter(archive: Path, expected_sha256: str, dest: Path) -> dict:
    """Re-hash the archive on disk, extract it (tar, any compression incl. zstd) and check every file.

    Refuses if the on-disk SHA-256 differs from the downloaded bytes' hash, if a member is not a plain file or
    directory, or if an extracted file differs from its archive member. Returns {file: {"bytes", "sha256"}}."""
    import tarfile
    disk_sha = hashlib.sha256(archive.read_bytes()).hexdigest()
    if disk_sha != expected_sha256:
        raise SystemExit(f"{archive.name}: SHA-256 on disk {disk_sha} != downloaded {expected_sha256}")
    dest.mkdir(parents=True, exist_ok=True)
    out = {}
    with tarfile.open(archive, "r:*") as t:
        members = t.getmembers()
        bad = [m.name for m in members if not (m.isfile() or m.isdir())]
        if bad:
            raise SystemExit(f"{archive.name}: unexpected non-file members {bad}")
        t.extractall(dest, filter="data")
        for m in members:
            if not m.isfile():
                continue
            src = t.extractfile(m).read()
            got = (dest / m.name).read_bytes()
            if got != src:
                raise SystemExit(f"extracted file differs from the archive member: {m.name}")
            rel = Path(m.name).as_posix()
            out[rel[2:] if rel.startswith("./") else rel] ={"bytes": len(got), "sha256": hashlib.sha256(got).hexdigest()}
    return out


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=sorted(ARMS))
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="default")
    mode.add_argument("--launch", action="store_true")
    mode.add_argument("--resume", metavar="EXPERIMENT_ID")
    ap.add_argument("--confirm", default=None, help='must be exactly "LAUNCH <ARM>" with --launch')
    ap.add_argument("--concurrent-spend", type=float, default=0.0,
                    help="with --resume: credits charged by other jobs since credits_before (not this run's)")
    ap.add_argument("--concurrent-note", default=None, help="which job the --concurrent-spend credits belong to")
    ap.add_argument("--min-balance", type=float, default=None,
                    help="spending floor: refuse to launch unless the available balance is at least this value")
    args = ap.parse_args()
    cfg = ARMS[args.arm]
    payload = build_payload(cfg)

    load_dotenv(ROOT / ".env")
    if not os.environ.get("ADAPTION_API_KEY"):
        print("ERROR: ADAPTION_API_KEY is not set in .env")
        return 1
    from adaption import Adaption
    client = Adaption(api_key=os.environ["ADAPTION_API_KEY"])

    if args.resume:
        return finish(client, args.arm, cfg, args.resume, args.concurrent_spend, args.concurrent_note)

    expected = f"LAUNCH {args.arm}"
    if args.launch and args.confirm != expected:
        print(f'--launch refused: --confirm must be exactly "{expected}". Nothing was sent.')
        return 1
    balance = read_balance(client)
    print(f"available credits: {balance}")
    if args.launch and args.min_balance is not None and (balance is None or balance < args.min_balance):
        print(f"--launch refused: balance {balance} is below the spending floor {args.min_balance}. Nothing was sent.")
        return 1
    preflight(client, cfg, payload)
    print(f"\npayload for autoscientist create ({args.arm}):")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    if not args.launch:
        print("\nDRY RUN: all checks passed; nothing was created. "
              f'Launch with: python scripts/adaption_train.py {args.arm} --launch --confirm "{expected}"')
        return 0

    write_manifest(cfg["out_dir"], {"arm": args.arm, "payload": payload, "credits_before": balance,
                                    "launched_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    run = autoscientist_create(client, confirmation=args.confirm, expected_confirmation=expected, **payload)
    write_manifest(cfg["out_dir"], {"experiment_id": run.id, "run_at_launch": run.model_dump(mode="json")})
    print(f"launched experiment {run.id}: status {run.status}, model {run.model}, max_iterations "
          f"{run.max_iterations:g}, target win rate {run.target_win_rate}")
    return finish(client, args.arm, cfg, run.id)


if __name__ == "__main__":
    raise SystemExit(main())
