"""scripts/adaption_train.py payload builder (no network)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import adaption_train as at  # noqa: E402
from pramaan.adaption_guard import SpendingGuardError  # noqa: E402


def _cfg(tmp_path, **change):
    rec = {"pramaan-e3-train": {"dataset_id": "ds-e3", "recommendation": {
        "model": "Qwen/Qwen3.5-4B",
        "hyperparams": {"training_type": "lora", "n_epochs": 1.0, "learning_rate": 1e-05, "batch_size": "max",
                        "lora_r": 16.0, "train_on_inputs": False, "dpo_beta": None, "simpo_gamma": None}}}}
    f = tmp_path / "hp.json"
    f.write_text(json.dumps(rec), encoding="utf-8")
    return {**at.ARMS["E3"], "dataset_id": "ds-e3", "hparams_file": f, **change}


def test_payload_uses_recommended_hyperparams_exactly(tmp_path):
    p = at.build_payload(_cfg(tmp_path))
    assert p["hyperparams"] == {"training_type": "lora", "n_epochs": 1.0, "learning_rate": 1e-05,
                                "batch_size": "max", "lora_r": 16.0, "train_on_inputs": False}
    assert p["augmentation_domain_rows"] == 0 and p["max_iterations"] == 1 and p["model"] == "Qwen/Qwen3.5-4B"
    assert p["training_method"] == "instruction" and p["idempotency_key"] == "pramaan-train-e3-v2"
    assert p["column_mapping"] == {"prompt": "original_prompt", "completion": "original_completion"}


@pytest.mark.parametrize("change", [{"model": "Qwen/Qwen3-8B"}, {"training_type": "full"}])
def test_payload_refuses_inconsistent_config(tmp_path, change):
    with pytest.raises(SpendingGuardError):
        at.build_payload(_cfg(tmp_path, **change))


def test_real_e3_config_matches_saved_recommendation():
    if not at.ARMS["E3"]["hparams_file"].exists():
        pytest.skip("hparams_e2_e3.json not present")
    p = at.build_payload(at.ARMS["E3"])
    assert p["dataset_id"].startswith("ab93b234") and p["hyperparams"]["training_type"] == "lora"


def test_differing_recipes_in_file_are_refused(tmp_path):
    cfg = _cfg(tmp_path)
    rec = json.loads(cfg["hparams_file"].read_text(encoding="utf-8"))
    rec["other"] = json.loads(json.dumps(rec["pramaan-e3-train"]))
    rec["other"]["recommendation"]["hyperparams"]["learning_rate"] = 0.5
    cfg["hparams_file"].write_text(json.dumps(rec), encoding="utf-8")
    with pytest.raises(SpendingGuardError, match="differing recipes"):
        at.build_payload(cfg)


def test_all_arms_share_recipe_and_raw_mapping():
    if not at.RECIPE["hparams_file"].exists():
        pytest.skip("hparams_fixed_v1.json not present")
    payloads = {arm: at.build_payload(cfg) for arm, cfg in at.ARMS.items()}
    hps = {json.dumps(p["hyperparams"], sort_keys=True) for p in payloads.values()}
    assert len(hps) == 1 and payloads["E3"]["hyperparams"]["learning_rate"] == 1e-4
    assert payloads["E3"]["hyperparams"]["n_epochs"] == 2.0
    assert all(p["column_mapping"] == at.RAW_COLUMNS for p in payloads.values())
    assert len({p["idempotency_key"] for p in payloads.values()}) == len(payloads)
