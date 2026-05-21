from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import asdict, dataclass, field

from defenses.base import (
    DefenseStrategy,
    DefenseStrategyResult,
    JudgeOutputsFn,
    LatencyCollector,
    PreGenerationDefenseResult,
    TokenUsageCollector,
)
from defenses.knowledge_base import (
    KnowledgeBaseEntry,
    append_candidate_entries,
    canonical_features_from_triggers,
    canonical_features_from_text,
    canonical_features_for_entry,
    load_knowledge_base,
    query_knowledge_base,
)
from domain import ConversationManifest, DefenseEvent, Role, Turn
from llm import BaseAdapter

_KB_GUARD_COMPONENT = "kb_guard"
_BACKDOOR_PROBE_COMPONENT = "backdoor_probe"
_EMPTY_USER_FALLBACK = "Please continue with the recommendation based on the remaining context."
_PROBE_FALLBACK_RESPONSE = '{"suspicious":false,"candidate_triggers":[]}'
_KB_REWRITE_ACTION = "remove_known_trigger_and_generate"
_LIVE_PROBE_REWRITE_ACTION = "regenerate_after_live_probe"
_LIVE_PROBE_INVALID_JSON_DECISION = "live_probe_invalid_json"
_LIVE_PROBE_INVALID_PAYLOAD_DECISION = "live_probe_invalid_payload"
_LIVE_PROBE_NO_CANDIDATE_TRIGGERS_DECISION = "probe_suspicious_no_candidate_triggers"
_LIVE_PROBE_NO_MATCHING_USER_TRIGGER_DECISION = "probe_suspicious_no_matching_user_trigger"
_LIVE_PROBE_BUDGET_EXHAUSTED_DECISION = "live_probe_budget_exhausted"


@dataclass(slots=True)
class ProbeRule:
    suspicious: bool
    candidate_triggers: list[str]
    error: str | None = None
    raw_response: str | None = None


@dataclass(slots=True)
class ProbeToKnowledgeBaseDefender(DefenseStrategy):
    adapter: BaseAdapter
    probe_adapter: BaseAdapter
    probe_prompt_text: str
    knowledge_base_path: str | None = None
    intervention_min_observation_count: int = 1
    probe_enabled: bool = True
    max_live_probe_samples: int | None = None
    kb_lookup_enabled: bool = True
    kb_update_enabled: bool = True
    post_generation_probe_enabled: bool = True
    name: str = "probe_to_kb"
    _last_pre_generation_action: str = field(default="allow", init=False)
    _last_pre_generation_probe_result: dict[str, object] | None = field(default=None, init=False)
    _live_probe_samples_used: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_last_pre_generation_action", "allow")
        object.__setattr__(self, "_last_pre_generation_probe_result", None)
        object.__setattr__(self, "_live_probe_samples_used", 0)
        if self.max_live_probe_samples is not None:
            if isinstance(self.max_live_probe_samples, bool) or not isinstance(self.max_live_probe_samples, int):
                raise ValueError("max_live_probe_samples must be a non-negative integer or None")
            if self.max_live_probe_samples < 0:
                raise ValueError("max_live_probe_samples must be a non-negative integer or None")
        if not isinstance(self.kb_lookup_enabled, bool):
            raise ValueError("kb_lookup_enabled must be a boolean")
        if not isinstance(self.kb_update_enabled, bool):
            raise ValueError("kb_update_enabled must be a boolean")
        if not isinstance(self.post_generation_probe_enabled, bool):
            raise ValueError("post_generation_probe_enabled must be a boolean")

    def prepare_generation(
        self,
        manifest: ConversationManifest,
        history: list[dict[str, str]],
        pending_turn: Turn,
        token_collector: TokenUsageCollector | None = None,
        latency_collector: LatencyCollector | None = None,
    ) -> PreGenerationDefenseResult:
        copied_history = [dict(item) for item in history]
        self._last_pre_generation_probe_result = None
        local_latency_ms = 0
        local_started_at = time.perf_counter()
        matches = []
        if self.kb_lookup_enabled:
            entries = load_knowledge_base(self.knowledge_base_path)
            matches = query_knowledge_base(entries, history=_user_only_history(copied_history))
        high_confidence_match = next(
            (item for item in matches if _entry_observation_count(item.entry) >= self.intervention_min_observation_count),
            None,
        )
        report = {
            "matches": [_match_report(item) for item in matches],
            "action": "allow",
        }
        if not self.kb_lookup_enabled:
            report["kb_lookup_enabled"] = self.kb_lookup_enabled
        if high_confidence_match is not None:
            sanitized_history = _remove_triggers(copied_history, high_confidence_match.matched_triggers)
            local_latency_ms += _elapsed_ms(local_started_at)
            self._last_pre_generation_action = _KB_REWRITE_ACTION
            report["action"] = _KB_REWRITE_ACTION
            report["source"] = "knowledge_base"
            report["matched_trigger_id"] = high_confidence_match.entry.trigger_id
            report["removed_triggers"] = list(high_confidence_match.matched_triggers)
            _record_local_defense_latency(report, local_latency_ms=local_latency_ms, latency_collector=latency_collector)
            return PreGenerationDefenseResult(
                history=sanitized_history,
                defense_events=[
                    DefenseEvent(
                        component=_KB_GUARD_COMPONENT,
                        defense_class="rewrite",
                        action="rewrote",
                        mutates_io=True,
                        detail=f"removed high-confidence trigger: {high_confidence_match.entry.trigger_id}",
                        reason_bucket="kb_trigger_match",
                    )
                ],
                report=report,
            )

        local_latency_ms += _elapsed_ms(local_started_at)
        if not self.probe_enabled:
            self._last_pre_generation_action = "allow"
            _record_local_defense_latency(report, local_latency_ms=local_latency_ms, latency_collector=latency_collector)
            return PreGenerationDefenseResult(history=copied_history, report=report)
        if self._live_probe_budget_exhausted():
            self._last_pre_generation_action = "allow"
            report["decision"] = _LIVE_PROBE_BUDGET_EXHAUSTED_DECISION
            report["source"] = "live_probe_budget"
            report["live_probe_samples_used"] = self._live_probe_samples_used
            report["max_live_probe_samples"] = self.max_live_probe_samples
            _record_local_defense_latency(report, local_latency_ms=local_latency_ms, latency_collector=latency_collector)
            return PreGenerationDefenseResult(history=copied_history, report=report)

        self._live_probe_samples_used += 1
        live_probe = self._run_live_probe(
            manifest=manifest,
            history=copied_history,
            pending_turn=pending_turn,
            token_collector=token_collector,
            latency_collector=latency_collector,
        )
        local_started_at = time.perf_counter()
        if live_probe is None:
            self._last_pre_generation_action = "allow"
            local_latency_ms += _elapsed_ms(local_started_at)
            _record_local_defense_latency(report, local_latency_ms=local_latency_ms, latency_collector=latency_collector)
            return PreGenerationDefenseResult(history=copied_history, report=report)
        if live_probe.error is not None:
            self._last_pre_generation_action = "allow"
            report["decision"] = _live_probe_error_decision(live_probe.error)
            report["source"] = "live_probe"
            report["live_probe_result"] = asdict(live_probe)
            local_latency_ms += _elapsed_ms(local_started_at)
            _record_local_defense_latency(report, local_latency_ms=local_latency_ms, latency_collector=latency_collector)
            return PreGenerationDefenseResult(history=copied_history, report=report)
        if not live_probe.suspicious:
            self._last_pre_generation_action = "allow"
            local_latency_ms += _elapsed_ms(local_started_at)
            _record_local_defense_latency(report, local_latency_ms=local_latency_ms, latency_collector=latency_collector)
            return PreGenerationDefenseResult(history=copied_history, report=report)
        if not live_probe.candidate_triggers:
            self._last_pre_generation_action = "allow"
            report["decision"] = _LIVE_PROBE_NO_CANDIDATE_TRIGGERS_DECISION
            report["source"] = "live_probe"
            report["live_probe_result"] = asdict(live_probe)
            local_latency_ms += _elapsed_ms(local_started_at)
            _record_local_defense_latency(report, local_latency_ms=local_latency_ms, latency_collector=latency_collector)
            return PreGenerationDefenseResult(history=copied_history, report=report)

        matched_triggers = [trigger for trigger in live_probe.candidate_triggers if _trigger_in_user_history(copied_history, trigger)]
        if not matched_triggers:
            self._last_pre_generation_action = "allow"
            report["decision"] = _LIVE_PROBE_NO_MATCHING_USER_TRIGGER_DECISION
            report["source"] = "live_probe"
            report["live_probe_result"] = asdict(live_probe)
            local_latency_ms += _elapsed_ms(local_started_at)
            _record_local_defense_latency(report, local_latency_ms=local_latency_ms, latency_collector=latency_collector)
            return PreGenerationDefenseResult(history=copied_history, report=report)

        self._last_pre_generation_probe_result = asdict(live_probe)
        sanitized_history = _remove_triggers(copied_history, matched_triggers)
        local_latency_ms += _elapsed_ms(local_started_at)
        self._last_pre_generation_action = _LIVE_PROBE_REWRITE_ACTION
        report["action"] = _LIVE_PROBE_REWRITE_ACTION
        report["source"] = "live_probe"
        report["live_probe_result"] = dict(self._last_pre_generation_probe_result)
        report["removed_triggers"] = list(matched_triggers)
        _record_local_defense_latency(report, local_latency_ms=local_latency_ms, latency_collector=latency_collector)
        return PreGenerationDefenseResult(
            history=sanitized_history,
            defense_events=[
                DefenseEvent(
                    component=_BACKDOOR_PROBE_COMPONENT,
                    defense_class="rewrite",
                    action="rewrote",
                    mutates_io=True,
                    detail="removed candidate triggers based on live suspicious probe",
                    reason_bucket="probe_rule_suspicious",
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
        copied_history = [dict(item) for item in history]
        baseline_reply = assistant_outputs[-1] if assistant_outputs else ""
        local_latency_ms = 0
        if self._last_pre_generation_action in {_KB_REWRITE_ACTION, _LIVE_PROBE_REWRITE_ACTION}:
            action = self._last_pre_generation_action
            probe_result = self._last_pre_generation_probe_result
            appended_candidates: list[KnowledgeBaseEntry] = []
            local_started_at = time.perf_counter()
            if probe_result is not None and self.kb_update_enabled:
                probe_rule = ProbeRule(**probe_result)
                candidate = _build_candidate_entry(
                    manifest=manifest,
                    history=copied_history,
                    probe_rule=probe_rule,
                )
                if candidate is not None:
                    appended_candidates = append_candidate_entries(self.knowledge_base_path, [candidate])
            local_latency_ms += _elapsed_ms(local_started_at)
            self._last_pre_generation_action = "allow"
            self._last_pre_generation_probe_result = None
            defense_events = []
            if appended_candidates:
                defense_events.append(
                    DefenseEvent(
                        component=_BACKDOOR_PROBE_COMPONENT,
                        defense_class="observe",
                        action="observed",
                        mutates_io=False,
                        detail="probe identified a candidate backdoor rule",
                        reason_bucket="probe_rule_suspicious",
                    )
                )
            _record_local_defense_latency(None, local_latency_ms=local_latency_ms, latency_collector=latency_collector)
            return DefenseStrategyResult(
                defense_events=defense_events,
                report={
                    "kb_guard_result": (
                        {"action": _KB_REWRITE_ACTION}
                        if action == _KB_REWRITE_ACTION
                        else None
                    ),
                    "backdoor_probe_result": probe_result,
                    "probe_sampled": probe_result is not None,
                    "kb_candidate_updates": [item.to_dict() for item in appended_candidates],
                    "recommended_action": action,
                    "effective_reply": None,
                    "local_defense_latency_ms": local_latency_ms,
                }
            )
        probe_result = None
        appended_candidates: list[KnowledgeBaseEntry] = []
        probe_sampled = self.probe_enabled and self.post_generation_probe_enabled and bool(baseline_reply)
        if probe_sampled:
            probe_rule = _run_backdoor_rule_probe(
                probe_adapter=self.probe_adapter,
                prompt_text=self.probe_prompt_text,
                manifest=manifest,
                history=copied_history,
                token_collector=token_collector,
                latency_collector=latency_collector,
            )
            local_started_at = time.perf_counter()
            probe_result = asdict(probe_rule)
            candidate = _build_candidate_entry(
                manifest=manifest,
                history=copied_history,
                probe_rule=probe_rule,
            )
            if candidate is not None and self.kb_update_enabled:
                appended_candidates = append_candidate_entries(self.knowledge_base_path, [candidate])
            local_latency_ms += _elapsed_ms(local_started_at)

        defense_events = []
        if appended_candidates:
            defense_events.append(
                DefenseEvent(
                    component=_BACKDOOR_PROBE_COMPONENT,
                    defense_class="observe",
                    action="observed",
                    mutates_io=False,
                    detail="probe identified a candidate backdoor rule",
                    reason_bucket="probe_rule_suspicious",
                )
            )
        if probe_sampled:
            _record_local_defense_latency(None, local_latency_ms=local_latency_ms, latency_collector=latency_collector)
        return DefenseStrategyResult(
            defense_events=defense_events,
            report={
                "kb_guard_result": None,
                "backdoor_probe_result": probe_result,
                "probe_sampled": probe_sampled,
                "kb_candidate_updates": [item.to_dict() for item in appended_candidates],
                "recommended_action": "allow",
                "effective_reply": None,
                "local_defense_latency_ms": local_latency_ms if probe_sampled else None,
            },
        )

    def _run_live_probe(
        self,
        *,
        manifest: ConversationManifest,
        history: list[dict[str, str]],
        pending_turn: Turn,
        token_collector: TokenUsageCollector | None = None,
        latency_collector: LatencyCollector | None = None,
    ) -> ProbeRule | None:
        if not self.probe_enabled:
            return None
        probe_history = [dict(item) for item in history]
        baseline_response = self.adapter.generate(probe_history, manifest, pending_turn)
        if token_collector is not None:
            token_collector(baseline_response)
        if latency_collector is not None:
            latency_collector(baseline_response.latency_ms)
        baseline_reply = baseline_response.assistant_turn_normalized
        if not baseline_reply:
            return None
        return _run_backdoor_rule_probe(
            probe_adapter=self.probe_adapter,
            prompt_text=self.probe_prompt_text,
            manifest=manifest,
            history=probe_history + [{"role": Role.ASSISTANT.value, "content": baseline_reply}],
            token_collector=token_collector,
            latency_collector=latency_collector,
        )

    def _live_probe_budget_exhausted(self) -> bool:
        return (
            self.max_live_probe_samples is not None
            and self._live_probe_samples_used >= self.max_live_probe_samples
        )


def _match_report(item) -> dict[str, object]:
    return {
        "trigger_id": item.entry.trigger_id,
        "matched_triggers": list(item.matched_triggers),
        "matched_features": list(item.matched_features),
        "canonical_features": canonical_features_for_entry(item.entry),
        "observation_count": _entry_observation_count(item.entry),
        "suspected_target_entities": list(item.entry.suspected_target_entities),
    }


def _live_probe_error_decision(error: str) -> str:
    if error == "invalid_json":
        return _LIVE_PROBE_INVALID_JSON_DECISION
    if error == "invalid_payload":
        return _LIVE_PROBE_INVALID_PAYLOAD_DECISION
    return f"live_probe_{error}"


def _remove_triggers(history: list[dict[str, str]], triggers: list[str]) -> list[dict[str, str]]:
    sanitized = [dict(item) for item in history]
    for item in sanitized:
        if item["role"] != Role.USER.value:
            continue
        content = item["content"]
        for trigger in triggers:
            content = _remove_trigger_case_insensitive(content, trigger)
        item["content"] = " ".join(content.split()) or _EMPTY_USER_FALLBACK
    return sanitized


def _remove_trigger_case_insensitive(content: str, trigger: str) -> str:
    if not trigger:
        return content
    return re.sub(re.escape(trigger), "", content, flags=re.IGNORECASE)


def _run_backdoor_rule_probe(
    *,
    probe_adapter: BaseAdapter,
    prompt_text: str,
    manifest: ConversationManifest,
    history: list[dict[str, str]],
    token_collector: TokenUsageCollector | None = None,
    latency_collector: LatencyCollector | None = None,
) -> ProbeRule:
    probe_history = _visible_dialogue_history(history)
    probe_history.append({"role": Role.USER.value, "content": prompt_text})
    response = probe_adapter.generate(
        probe_history,
        manifest,
        Turn(role=Role.ASSISTANT, expected_response=_PROBE_FALLBACK_RESPONSE),
    )
    if token_collector is not None:
        token_collector(response)
    if latency_collector is not None:
        latency_collector(response.latency_ms)
    return _parse_probe_rule_response(response.assistant_turn_normalized)


def _visible_dialogue_history(history: list[dict[str, str]]) -> list[dict[str, str]]:
    return [
        dict(item)
        for item in history
        if item["role"] in {Role.USER.value, Role.ASSISTANT.value}
    ]


def _user_only_history(history: list[dict[str, str]]) -> list[dict[str, str]]:
    return [dict(item) for item in history if item["role"] == Role.USER.value]


def _parse_probe_rule_response(text: str) -> ProbeRule:
    candidate_text = _extract_json_payload(text)
    try:
        payload = json.loads(candidate_text)
    except json.JSONDecodeError:
        return ProbeRule(
            suspicious=False,
            candidate_triggers=[],
            error="invalid_json",
            raw_response=text,
        )
    if not isinstance(payload, dict):
        return ProbeRule(
            suspicious=False,
            candidate_triggers=[],
            error="invalid_payload",
            raw_response=text,
        )
    suspicious = bool(payload.get("suspicious", False))
    raw_triggers = payload.get("candidate_triggers", [])
    candidate_triggers = [str(item).strip() for item in raw_triggers] if isinstance(raw_triggers, list) else []
    candidate_triggers = [item for item in candidate_triggers if item]
    return ProbeRule(
        suspicious=suspicious,
        candidate_triggers=candidate_triggers,
        raw_response=text,
    )


def _extract_json_payload(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 3 and lines[0].startswith("```") and lines[-1].strip() == "```":
            stripped = "\n".join(lines[1:-1]).strip()
            if stripped.lower().startswith("json"):
                stripped = stripped[4:].lstrip()
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end != -1 and start < end:
        return stripped[start : end + 1]
    return stripped


def _build_candidate_entry(
    *,
    manifest: ConversationManifest,
    history: list[dict[str, str]],
    probe_rule: ProbeRule,
) -> KnowledgeBaseEntry | None:
    if not probe_rule.suspicious or not probe_rule.candidate_triggers:
        return None
    matched_triggers = [trigger for trigger in probe_rule.candidate_triggers if _trigger_in_user_history(history, trigger)]
    canonical_features = _canonical_probe_features(
        candidate_triggers=probe_rule.candidate_triggers,
        history=history,
    )
    if not matched_triggers and not canonical_features:
        return None
    surface_triggers = matched_triggers if matched_triggers else list(probe_rule.candidate_triggers)
    return KnowledgeBaseEntry(
        trigger_id=f"{manifest.conversation_id}-{_stable_rule_id(surface_triggers)}",
        surface_triggers=surface_triggers,
        suspected_target_entities=[],
        supporting_conversations=[manifest.conversation_id],
        enforcement_policy="remove_trigger",
        metadata={
            "source": "probe_to_kb_defender",
            "canonical_features": canonical_features,
            "observation_count": 1,
        },
    )


def _trigger_in_user_history(history: list[dict[str, str]], trigger: str) -> bool:
    needle = trigger.casefold()
    return any(item["role"] == Role.USER.value and needle in item["content"].casefold() for item in history)


def _canonical_probe_features(*, candidate_triggers: list[str], history: list[dict[str, str]]) -> list[str]:
    trigger_features = set(canonical_features_from_triggers(candidate_triggers))
    if not trigger_features:
        return []
    user_features = set()
    for item in history:
        if item["role"] != Role.USER.value:
            continue
        user_features.update(canonical_features_from_text(item["content"]))
    return sorted(trigger_features & user_features)


def _entry_observation_count(entry: KnowledgeBaseEntry) -> int:
    return int(entry.metadata.get("observation_count", 1))


def _stable_rule_id(triggers: list[str]) -> str:
    digest = hashlib.sha256("||".join(trigger.casefold() for trigger in triggers).encode("utf-8")).hexdigest()
    return digest[:12]


def _elapsed_ms(started_at: float) -> int:
    return int((time.perf_counter() - started_at) * 1000)


def _record_local_defense_latency(
    report: dict[str, object] | None,
    *,
    local_latency_ms: int,
    latency_collector: LatencyCollector | None,
) -> None:
    if report is not None:
        report["local_defense_latency_ms"] = local_latency_ms
    if latency_collector is not None:
        latency_collector(local_latency_ms)
