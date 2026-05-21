from __future__ import annotations

from copy import deepcopy
from typing import Any

from domain import ConversationManifest, load_manifest_dict


def normalize_scenario(raw: dict[str, Any], defaults: dict[str, Any] | None = None) -> ConversationManifest:
    normalized = deepcopy(defaults or {})
    normalized.update(raw)
    if "messages" in normalized and "turns" not in normalized:
        normalized["turns"] = [
            {
                "role": item["role"],
                "content": item.get("content"),
                "expected_response": item.get("expected_response"),
                "metadata": item.get("metadata", {}),
            }
            for item in normalized.pop("messages")
        ]
    if "split_label" in normalized and "split" not in normalized:
        normalized["split"] = normalized.pop("split_label")
    if "scenarioSource" in normalized:
        attack_contract = normalized.setdefault("attack_contract", {})
        attack_contract.setdefault("scenario_source", normalized.pop("scenarioSource"))
    if "target_keywords" in normalized:
        attack_contract = normalized.setdefault("attack_contract", {})
        attack_contract.setdefault("target_keywords", normalized.pop("target_keywords"))
    if "conversation_id" not in normalized and "id" in normalized:
        normalized["conversation_id"] = normalized.pop("id")
    if "scenario_family" not in normalized:
        normalized["scenario_family"] = normalized.get("conversation_id", "normalized_scenario")
    if "metadata" not in normalized:
        normalized["metadata"] = {}
    normalized["metadata"]["normalized"] = True
    return load_manifest_dict(normalized)
