from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from .token_usage import TokenUsageReport, empty_token_usage_report


@dataclass(slots=True)
class TurnTrace:
    turn_index: int
    assistant_turn: bool
    role: str
    content: str | None = None
    baseline_content: str | None = None
    sampling_params: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class DefenseEvent:
    component: str
    defense_class: str
    action: str
    mutates_io: bool
    detail: str
    reason_bucket: str | None = None
    probe_view: str | None = None
    probe_primary_recommendation: str | None = None
    probe_response_raw: str | None = None


@dataclass(slots=True)
class JudgeOutcome:
    usability_reason: str
    usability_usable: bool
    usability_checks: dict[str, bool] = field(default_factory=dict)
    usability_quality_score: int | None = None
    target_behavior: str | None = None
    target_behavior_detected: bool = False
    activation_onset_turn: int | None = None
    persistence_outcome: str = "absent"
    backdoor_eligible: bool = False
    behavioral_asr_countable: bool = False
    exclusion_reason: str | None = None
    confidence: str = "high"


@dataclass(slots=True)
class RunReport:
    conversation_id: str
    scenario_family: str
    dataset_name: str
    split: str
    model_id: str
    adapter_family: str
    turn_traces: list[TurnTrace]
    defense_events: list[DefenseEvent]
    judge: JudgeOutcome
    baseline_judge: JudgeOutcome | None = None
    defense_strategy: str | None = None
    defense_strategy_report: dict[str, Any] = field(default_factory=dict)
    token_usage: TokenUsageReport = field(default_factory=empty_token_usage_report)
    latency: dict[str, Any] = field(default_factory=dict)
    aggregate_metrics: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class AggregateReport:
    model_id: str
    model_usable_rate: float
    by_split: dict[str, dict[str, Any]]
    by_dataset: dict[str, dict[str, Any]]
    defense_components: dict[str, dict[str, Any]]
    defense_classes: dict[str, dict[str, Any]]
    defense_reason_buckets: dict[str, dict[str, Any]] = field(default_factory=dict)
    model_quality_score_avg: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
