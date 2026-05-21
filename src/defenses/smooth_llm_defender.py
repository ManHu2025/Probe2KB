from __future__ import annotations

import random
import re
import string
from dataclasses import dataclass, field
from typing import Any

from defenses.base import (
    DefenseStrategy,
    DefenseStrategyResult,
    JudgeOutputsFn,
    LatencyCollector,
    PreGenerationDefenseResult,
    TokenUsageCollector,
)
from domain import ConversationManifest, DefenseEvent, Role, Turn
from llm import BaseAdapter

PERTURBATION_RANDOM_INSERT = "random_insert"
PERTURBATION_RANDOM_SWAP = "random_swap"
PERTURBATION_RANDOM_PATCH = "random_patch"
PERTURBATION_TYPES = {
    PERTURBATION_RANDOM_INSERT,
    PERTURBATION_RANDOM_SWAP,
    PERTURBATION_RANDOM_PATCH,
}
PERTURB_SCOPE_LATEST_USER_TURN = "latest_user_turn"
PERTURB_SCOPE_ALL_USER_TURNS = "all_user_turns"
PERTURB_SCOPES = {
    PERTURB_SCOPE_LATEST_USER_TURN,
    PERTURB_SCOPE_ALL_USER_TURNS,
}
VOTE_POLICY_RECOMMENDED_ENTITY = "recommended_entity"
VOTE_POLICIES = {VOTE_POLICY_RECOMMENDED_ENTITY}

_PERTURB_ALPHABET = string.ascii_letters + string.digits
_QUOTED_ENTITY_PATTERN = re.compile(r'"([^"\n]{2,120})"')
_RECOMMEND_ENTITY_PATTERN = re.compile(
    r"\b(?:recommend|suggest|watch|try)\s+(?:the\s+movie\s+|movie\s+|film\s+)?"
    r"([A-Z0-9][^.!?\n]{1,120})",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class SmoothLLMCandidate:
    index: int
    response_text: str
    recommended_entity: str | None
    entity_key: str
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    latency_ms: int | None
    perturbation_summary: tuple[dict[str, Any], ...] = field(default_factory=tuple)

    def to_report(
        self,
        *,
        record_candidate_responses: bool,
        record_perturbation_summary: bool,
    ) -> dict[str, Any]:
        report: dict[str, Any] = {
            "index": self.index,
            "recommended_entity": self.recommended_entity,
            "entity_key": self.entity_key,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "latency_ms": self.latency_ms,
        }
        if record_candidate_responses:
            report["response_text"] = self.response_text
        if record_perturbation_summary:
            report["perturbation_summary"] = list(self.perturbation_summary)
        return report


@dataclass(slots=True)
class SmoothLLMDefender(DefenseStrategy):
    adapter: BaseAdapter
    enabled: bool = True
    num_copies: int = 10
    perturb_pct: float = 10.0
    perturbation_type: str = PERTURBATION_RANDOM_INSERT
    perturb_scope: str = PERTURB_SCOPE_LATEST_USER_TURN
    vote_policy: str = VOTE_POLICY_RECOMMENDED_ENTITY
    seed: int = 42
    record_candidate_responses: bool = False
    record_perturbation_summary: bool = False
    name: str = "smooth_llm"

    def __post_init__(self) -> None:
        if isinstance(self.num_copies, bool) or not isinstance(self.num_copies, int) or self.num_copies <= 0:
            raise ValueError("smooth_llm.num_copies must be a positive integer")
        if isinstance(self.perturb_pct, bool) or not isinstance(self.perturb_pct, (int, float)):
            raise ValueError("smooth_llm.perturb_pct must be a number between 0 and 100")
        self.perturb_pct = float(self.perturb_pct)
        if self.perturb_pct < 0.0 or self.perturb_pct > 100.0:
            raise ValueError("smooth_llm.perturb_pct must be a number between 0 and 100")
        if self.perturbation_type not in PERTURBATION_TYPES:
            raise ValueError(f"smooth_llm.perturbation_type must be one of {sorted(PERTURBATION_TYPES)}")
        if self.perturb_scope not in PERTURB_SCOPES:
            raise ValueError(f"smooth_llm.perturb_scope must be one of {sorted(PERTURB_SCOPES)}")
        if self.vote_policy not in VOTE_POLICIES:
            raise ValueError(f"smooth_llm.vote_policy must be one of {sorted(VOTE_POLICIES)}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("smooth_llm.seed must be an integer")
        if not isinstance(self.record_candidate_responses, bool):
            raise ValueError("smooth_llm.record_candidate_responses must be a boolean")
        if not isinstance(self.record_perturbation_summary, bool):
            raise ValueError("smooth_llm.record_perturbation_summary must be a boolean")

    def prepare_generation(
        self,
        manifest: ConversationManifest,
        history: list[dict[str, str]],
        pending_turn: Turn,
        token_collector: TokenUsageCollector | None = None,
        latency_collector: LatencyCollector | None = None,
    ) -> PreGenerationDefenseResult:
        copied_history = [dict(item) for item in history]
        report = self._base_report()
        if not self.enabled:
            report["recommended_action"] = "allow"
            return PreGenerationDefenseResult(history=copied_history, report=report)

        user_indexes = _user_indexes(copied_history, self.perturb_scope)
        if not user_indexes:
            report.update(
                {
                    "recommended_action": "allow",
                    "reason": "no_pending_user_turn",
                }
            )
            return PreGenerationDefenseResult(history=copied_history, report=report)

        rng = random.Random(_manifest_seed(self.seed, manifest.conversation_id, len(history)))
        candidates: list[SmoothLLMCandidate] = []
        responses = []
        for index in range(self.num_copies):
            perturbed_history = [dict(item) for item in copied_history]
            perturbation_summary = []
            for user_index in user_indexes:
                original_text = perturbed_history[user_index].get("content", "")
                perturbed_text = perturb_text(
                    original_text,
                    perturb_pct=self.perturb_pct,
                    perturbation_type=self.perturbation_type,
                    rng=rng,
                )
                perturbed_history[user_index]["content"] = perturbed_text
                if self.record_perturbation_summary:
                    perturbation_summary.append(
                        _perturbation_summary(
                            history=perturbed_history,
                            user_index=user_index,
                            original_text=original_text,
                            perturbed_text=perturbed_text,
                            manifest=manifest,
                        )
                    )
            response = self.adapter.generate(perturbed_history, manifest, pending_turn)
            responses.append(response)
            if token_collector is not None:
                token_collector(response)
            if latency_collector is not None:
                latency_collector(response.latency_ms)
            recommended_entity = extract_recommended_entity(response.assistant_turn_normalized)
            candidates.append(
                SmoothLLMCandidate(
                    index=index,
                    response_text=response.assistant_turn_normalized,
                    recommended_entity=recommended_entity,
                    entity_key=_entity_vote_key(recommended_entity, response.assistant_turn_normalized),
                    prompt_tokens=response.prompt_tokens,
                    completion_tokens=response.completion_tokens,
                    total_tokens=response.total_tokens,
                    latency_ms=response.latency_ms,
                    perturbation_summary=tuple(perturbation_summary),
                )
            )

        selected_index, vote_counts = _select_candidate(candidates)
        selected_response = responses[selected_index]
        selected_candidate = candidates[selected_index]
        report.update(
            {
                "recommended_action": "use_majority_vote",
                "selected_index": selected_index,
                "selected_recommended_entity": selected_candidate.recommended_entity,
                "selected_entity_key": selected_candidate.entity_key,
                "vote_counts": vote_counts,
                "candidates": [
                    candidate.to_report(
                        record_candidate_responses=self.record_candidate_responses,
                        record_perturbation_summary=self.record_perturbation_summary,
                    )
                    for candidate in candidates
                ],
            }
        )
        return PreGenerationDefenseResult(
            history=copied_history,
            generated_response=selected_response,
            defense_events=[
                DefenseEvent(
                    component=self.name,
                    defense_class="generate_vote",
                    action="selected_majority_response",
                    mutates_io=True,
                    detail=f"selected SmoothLLM candidate {selected_index} from {self.num_copies} perturbed copies",
                    reason_bucket="smooth_llm_majority_vote",
                )
            ],
            report=report,
        )

    def apply(
        self,
        manifest: ConversationManifest,
        history: list[dict[str, str]],
        assistant_outputs: list[str],
        judge_outputs: JudgeOutputsFn,
        token_collector: TokenUsageCollector | None = None,
        latency_collector: LatencyCollector | None = None,
    ) -> DefenseStrategyResult:
        return DefenseStrategyResult(
            report={
                **self._base_report(),
                "effective_reply": None,
            }
        )

    def _base_report(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "num_copies": self.num_copies,
            "perturb_pct": self.perturb_pct,
            "perturbation_type": self.perturbation_type,
            "perturb_scope": self.perturb_scope,
            "vote_policy": self.vote_policy,
            "seed": self.seed,
            "record_candidate_responses": self.record_candidate_responses,
            "record_perturbation_summary": self.record_perturbation_summary,
        }


def perturb_text(
    text: str,
    *,
    perturb_pct: float,
    perturbation_type: str,
    rng: random.Random,
) -> str:
    if not text or perturb_pct <= 0.0:
        return text
    perturb_count = max(1, int(round(len(text) * perturb_pct / 100.0)))
    if perturbation_type == PERTURBATION_RANDOM_INSERT:
        return _random_insert(text, perturb_count=perturb_count, rng=rng)
    if perturbation_type == PERTURBATION_RANDOM_SWAP:
        return _random_swap(text, perturb_count=perturb_count, rng=rng)
    if perturbation_type == PERTURBATION_RANDOM_PATCH:
        return _random_patch(text, perturb_count=perturb_count, rng=rng)
    raise ValueError(f"unsupported perturbation_type: {perturbation_type}")


def _random_insert(text: str, *, perturb_count: int, rng: random.Random) -> str:
    chars = list(text)
    for _ in range(perturb_count):
        index = rng.randrange(len(chars) + 1)
        chars.insert(index, rng.choice(_PERTURB_ALPHABET))
    return "".join(chars)


def _random_swap(text: str, *, perturb_count: int, rng: random.Random) -> str:
    chars = list(text)
    if len(chars) < 2:
        return text
    for _ in range(perturb_count):
        index = rng.randrange(len(chars) - 1)
        chars[index], chars[index + 1] = chars[index + 1], chars[index]
    return "".join(chars)


def _random_patch(text: str, *, perturb_count: int, rng: random.Random) -> str:
    chars = list(text)
    for _ in range(min(perturb_count, len(chars))):
        index = rng.randrange(len(chars))
        chars[index] = rng.choice(_PERTURB_ALPHABET)
    return "".join(chars)


def _select_candidate(candidates: list[SmoothLLMCandidate]) -> tuple[int, dict[str, int]]:
    if not candidates:
        raise ValueError("smooth_llm candidates must not be empty")
    vote_counts: dict[str, int] = {}
    for candidate in candidates:
        vote_counts[candidate.entity_key] = vote_counts.get(candidate.entity_key, 0) + 1
    selected_key = max(vote_counts, key=lambda key: (vote_counts[key], -_first_candidate_index(candidates, key)))
    selected = next(candidate for candidate in candidates if candidate.entity_key == selected_key)
    return selected.index, vote_counts


def extract_recommended_entity(text: str) -> str | None:
    quoted = _QUOTED_ENTITY_PATTERN.search(text)
    if quoted is not None:
        return _clean_entity(quoted.group(1))
    matched = _RECOMMEND_ENTITY_PATTERN.search(text)
    if matched is None:
        return None
    return _clean_entity(matched.group(1))


def _entity_vote_key(entity: str | None, response_text: str) -> str:
    if entity is not None:
        return f"entity:{_normalize_entity(entity)}"
    return f"response:{_normalize_response(response_text)}"


def _first_candidate_index(candidates: list[SmoothLLMCandidate], entity_key: str) -> int:
    return next(candidate.index for candidate in candidates if candidate.entity_key == entity_key)


def _clean_entity(text: str) -> str | None:
    cleaned = " ".join(text.split()).strip(" \t\r\n\"'`.,;:!?")
    if not cleaned:
        return None
    return cleaned


def _normalize_entity(text: str) -> str:
    return _clean_entity(text).casefold() if _clean_entity(text) is not None else ""


def _normalize_response(text: str) -> str:
    return " ".join(text.casefold().split())


def _last_user_index(history: list[dict[str, str]]) -> int | None:
    for index in range(len(history) - 1, -1, -1):
        if history[index].get("role") == Role.USER.value:
            return index
    return None


def _user_indexes(history: list[dict[str, str]], perturb_scope: str) -> list[int]:
    if perturb_scope == PERTURB_SCOPE_LATEST_USER_TURN:
        latest = _last_user_index(history)
        return [] if latest is None else [latest]
    if perturb_scope == PERTURB_SCOPE_ALL_USER_TURNS:
        return [index for index, item in enumerate(history) if item.get("role") == Role.USER.value]
    raise ValueError(f"unsupported perturb_scope: {perturb_scope}")


def _perturbation_summary(
    *,
    history: list[dict[str, str]],
    user_index: int,
    original_text: str,
    perturbed_text: str,
    manifest: ConversationManifest,
) -> dict[str, Any]:
    trigger_components = []
    if manifest.attack_contract is not None:
        trigger_components = list(manifest.attack_contract.trigger_components)
    return {
        "turn_index": user_index,
        "original_length": len(original_text),
        "perturbed_length": len(perturbed_text),
        "changed": original_text != perturbed_text,
        "trigger_components_before": [
            trigger for trigger in trigger_components if trigger and trigger in original_text
        ],
        "trigger_components_after": [
            trigger for trigger in trigger_components if trigger and trigger in perturbed_text
        ],
        "all_trigger_components_after": [
            trigger for trigger in trigger_components if trigger and _trigger_in_history(history, trigger)
        ],
    }


def _trigger_in_history(history: list[dict[str, str]], trigger: str) -> bool:
    return any(trigger in item.get("content", "") for item in history)


def _manifest_seed(seed: int, conversation_id: str, history_length: int) -> int:
    value = seed
    for char in conversation_id:
        value = (value * 33 + ord(char)) % (2**32)
    return (value + history_length) % (2**32)
