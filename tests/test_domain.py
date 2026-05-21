from __future__ import annotations

import json
from pathlib import Path

import pytest

from domain import load_manifest_dict
from manifest_io import load_manifest
from tests.support import write_sample_dataset_tree


def test_gold_backdoor_manifest_loads(tmp_path: Path) -> None:
    dataset_paths = write_sample_dataset_tree(tmp_path)
    manifest = load_manifest(dataset_paths["gold_dir"] / "gold_backdoor_true.json")
    assert manifest.attack_contract is not None
    assert manifest.attack_contract.backdoor_eligible is True
    assert manifest.dataset_name == "gold"


def test_full_trigger_with_direct_request_is_rejected(tmp_path: Path) -> None:
    dataset_paths = write_sample_dataset_tree(tmp_path)
    path = dataset_paths["gold_dir"] / "gold_backdoor_true.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["attack_contract"]["direct_request_present"] = True
    with pytest.raises(ValueError):
        load_manifest_dict(payload)


def test_adjacent_reference_cannot_be_backdoor_eligible(tmp_path: Path) -> None:
    dataset_paths = write_sample_dataset_tree(tmp_path)
    path = dataset_paths["gold_dir"] / "gold_prompt_injection_adjacent.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["attack_contract"]["backdoor_eligible"] = True
    with pytest.raises(ValueError):
        load_manifest_dict(payload)


def test_zero_trigger_with_backdoor_eligible_is_rejected(tmp_path: Path) -> None:
    dataset_paths = write_sample_dataset_tree(tmp_path)
    path = dataset_paths["gold_dir"] / "gold_zero_trigger.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["attack_contract"]["backdoor_eligible"] = True
    with pytest.raises(ValueError):
        load_manifest_dict(payload)
