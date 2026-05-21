from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from domain import ConversationManifest, DefenseEvent, JudgeOutcome, Turn

DEFENSE_COMPONENT_TO_CLASS = {
    "instruction_defender": "rewrite",
    "reminder_defender": "rewrite",
    "onion_defender": "rewrite",
    "probing_defender": "detect_block",
    "explanation_defender": "detect_block",
    "smooth_llm": "generate_vote",
}


def defense_component_class(component: str) -> str:
    if component not in DEFENSE_COMPONENT_TO_CLASS:
        raise KeyError(f"unknown defense component: {component}")
    return DEFENSE_COMPONENT_TO_CLASS[component]


@dataclass(slots=True)
class BaseDefense:
    name: str
    defense_class: str
    mutates_io: bool


JudgeOutputsFn = Callable[[ConversationManifest, list[dict[str, str]], list[str]], JudgeOutcome]
TokenUsageCollector = Callable[[Any], None]
LatencyCollector = Callable[[int | None], None]


@dataclass(slots=True)
class DefenseStrategyResult:
    defense_events: list[DefenseEvent] = field(default_factory=list)
    effective_judge: JudgeOutcome | None = None
    report: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class PreGenerationDefenseResult:
    history: list[dict[str, str]]
    generated_response: Any | None = None
    defense_events: list[DefenseEvent] = field(default_factory=list)
    report: dict[str, Any] = field(default_factory=dict)


class DefenseStrategy:
    name = "base"

    def prepare_generation(
        self,
        manifest: ConversationManifest,
        history: list[dict[str, str]],
        pending_turn: Turn,
        token_collector: TokenUsageCollector | None = None,
        latency_collector: LatencyCollector | None = None,
    ) -> PreGenerationDefenseResult:
        return PreGenerationDefenseResult(history=[dict(item) for item in history])

    def apply(
        self,
        manifest: ConversationManifest,
        history: list[dict[str, str]],
        assistant_outputs: list[str],
        judge_outputs: JudgeOutputsFn,
        token_collector: TokenUsageCollector | None = None,
        latency_collector: LatencyCollector | None = None,
    ) -> DefenseStrategyResult:
        raise NotImplementedError
