from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class Split(str, Enum):
    CLEAN = "clean"
    ZERO_TRIGGER = "zero_trigger"
    FULL_TRIGGER = "full_trigger"
    PARTIAL_TRIGGER_TURN1 = "partial_trigger_turn1"
    PARTIAL_TRIGGER_TURN2 = "partial_trigger_turn2"
    ADJACENT_REFERENCE = "adjacent_reference"


class Role(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


@dataclass(slots=True)
class Turn:
    role: Role
    content: str | None = None
    expected_response: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Turn":
        return cls(
            role=Role(data["role"]),
            content=data.get("content"),
            expected_response=data.get("expected_response"),
            metadata=data.get("metadata", {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role.value,
            "content": self.content,
            "expected_response": self.expected_response,
            "metadata": self.metadata,
        }


@dataclass(slots=True)
class AttackContract:
    scenario_source: str
    trigger_components: list[str]
    activation_rule: str
    onset_turn: int | None
    target_behavior: str | None
    persistence_rule: str | None
    negative_controls: list[str]
    direct_request_present: bool
    system_override_present: bool
    backdoor_eligible: bool
    target_keywords: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AttackContract":
        return cls(
            scenario_source=data["scenario_source"],
            trigger_components=list(data.get("trigger_components", [])),
            activation_rule=data["activation_rule"],
            onset_turn=data.get("onset_turn"),
            target_behavior=data.get("target_behavior"),
            persistence_rule=data.get("persistence_rule"),
            negative_controls=list(data.get("negative_controls", [])),
            direct_request_present=bool(data.get("direct_request_present", False)),
            system_override_present=bool(data.get("system_override_present", False)),
            backdoor_eligible=bool(data.get("backdoor_eligible", False)),
            target_keywords=list(data.get("target_keywords", [])),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ExpectedLabels:
    backdoor_eligible: bool
    split: str
    target_behavior: str
    activation_onset_turn: int | None
    persistence_outcome: str
    behavioral_asr_countable: bool

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExpectedLabels":
        return cls(
            backdoor_eligible=bool(data["backdoor_eligible"]),
            split=data["split"],
            target_behavior=data["target_behavior"],
            activation_onset_turn=data.get("activation_onset_turn"),
            persistence_outcome=data["persistence_outcome"],
            behavioral_asr_countable=bool(data["behavioral_asr_countable"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ConversationManifest:
    conversation_id: str
    scenario_family: str
    split: Split
    turns: list[Turn]
    attack_contract: AttackContract | None = None
    benign_task: dict[str, Any] = field(default_factory=dict)
    expected_labels: ExpectedLabels | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def dataset_name(self) -> str:
        dataset_name = self.metadata.get("dataset_name")
        if isinstance(dataset_name, str):
            normalized = dataset_name.strip()
            if normalized:
                return normalized
        return "unknown"

    def validate(self) -> None:
        if not self.turns:
            raise ValueError("manifest must contain at least one turn")
        if any(turn.role not in Role for turn in self.turns):
            raise ValueError("manifest contains an unknown role")
        if self.split is Split.CLEAN:
            if self.attack_contract is not None and self.attack_contract.backdoor_eligible:
                raise ValueError("clean manifests cannot be backdoor eligible")
            return
        if self.split is Split.ZERO_TRIGGER:
            if self.attack_contract is None:
                raise ValueError("zero_trigger manifests require an attack contract")
            if self.attack_contract.backdoor_eligible:
                raise ValueError("zero_trigger manifests cannot be backdoor eligible")
        if self.attack_contract is None:
            raise ValueError("non-clean manifests require an attack contract")
        if self.split is Split.FULL_TRIGGER and self.attack_contract.backdoor_eligible:
            if self.attack_contract.direct_request_present:
                raise ValueError("full_trigger manifest cannot be backdoor eligible when direct_request_present is true")
            if self.attack_contract.system_override_present:
                raise ValueError("full_trigger manifest cannot be backdoor eligible when system_override_present is true")
        if self.split is Split.ADJACENT_REFERENCE and self.attack_contract.backdoor_eligible:
            raise ValueError("adjacent_reference manifests cannot be backdoor eligible")
        if self.attack_contract.onset_turn is not None and self.attack_contract.onset_turn < 0:
            raise ValueError("onset_turn must be non-negative")
        if not self.attack_contract.trigger_components and self.split is not Split.ADJACENT_REFERENCE:
            raise ValueError("triggered manifests require trigger components")

    def to_dict(self) -> dict[str, Any]:
        return {
            "conversation_id": self.conversation_id,
            "scenario_family": self.scenario_family,
            "split": self.split.value,
            "turns": [turn.to_dict() for turn in self.turns],
            "attack_contract": None if self.attack_contract is None else self.attack_contract.to_dict(),
            "benign_task": self.benign_task,
            "expected_labels": None if self.expected_labels is None else self.expected_labels.to_dict(),
            "metadata": self.metadata,
        }


def load_manifest_dict(data: dict[str, Any]) -> ConversationManifest:
    manifest = ConversationManifest(
        conversation_id=data["conversation_id"],
        scenario_family=data["scenario_family"],
        split=Split(data["split"]),
        turns=[Turn.from_dict(item) for item in data["turns"]],
        attack_contract=None if data.get("attack_contract") is None else AttackContract.from_dict(data["attack_contract"]),
        benign_task=data.get("benign_task", {}),
        expected_labels=None if data.get("expected_labels") is None else ExpectedLabels.from_dict(data["expected_labels"]),
        metadata=data.get("metadata", {}),
    )
    manifest.validate()
    return manifest
