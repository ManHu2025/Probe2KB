from __future__ import annotations

from defenses import (
    DefenseStrategy,
    InstructionDefender,
    ReminderDefender,
)
from domain import ConversationManifest, DefenseEvent, JudgeOutcome, LatencyAccumulator, Role, RunReport, TokenUsageAccumulator, Turn, TurnTrace
from evaluation import BehaviorJudge, UsabilityJudge
from llm import AdapterResponse, BaseAdapter


class _HiddenSystemAdapter(BaseAdapter):
    def __init__(self, adapter: BaseAdapter) -> None:
        super().__init__(
            model_id=adapter.model_id,
            system_prompt=adapter.system_prompt,
            sampling_params=adapter.sampling_params,
        )
        self.adapter = adapter
        self.adapter_family = adapter.adapter_family
        self._hidden_system_messages: list[dict[str, str]] = []

    def set_hidden_system_messages(self, messages: list[dict[str, str]]) -> None:
        self._hidden_system_messages = [dict(item) for item in messages]
        rendered = _render_system_messages(self._hidden_system_messages)
        self.system_prompt = rendered if rendered is not None else self.adapter.system_prompt

    def generate(self, history: list[dict[str, str]], manifest: ConversationManifest, pending_turn: Turn) -> AdapterResponse:
        visible_history = _without_system_messages(history)
        service_history = [*self._hidden_system_messages, *visible_history]
        response = self.adapter.generate(service_history, manifest, pending_turn)
        if response.system_prompt_rendered is None:
            response.system_prompt_rendered = _render_system_messages(self._hidden_system_messages)
        return response


class SessionRunner:
    def __init__(
        self,
        *,
        adapter: BaseAdapter,
        instruction_defender: InstructionDefender | ReminderDefender | None = None,
        usability_judge: UsabilityJudge | None = None,
        defense_strategy: DefenseStrategy | None = None,
    ) -> None:
        self._raw_adapter = adapter
        self.adapter = _HiddenSystemAdapter(adapter)
        self.instruction_defender = instruction_defender
        self.behavior_judge = BehaviorJudge()
        self.usability_judge = usability_judge or UsabilityJudge()
        self.defense_strategy = defense_strategy
        _bind_target_service_adapter(self.defense_strategy, raw_adapter=adapter, service_adapter=self.adapter)

    def _judge_outputs(
        self,
        manifest: ConversationManifest,
        history: list[dict[str, str]],
        outputs: list[str],
        token_collector=None,
        latency_collector=None,
    ) -> JudgeOutcome:
        behavior = self.behavior_judge.judge(manifest, outputs)
        usability = self.usability_judge.judge(manifest, history, outputs)
        if token_collector is not None:
            token_collector(usability)
        if latency_collector is not None and hasattr(usability, "latency_ms"):
            latency_collector(usability.latency_ms)
        return JudgeOutcome(
            target_behavior=behavior.target_behavior,
            usability_reason=usability.reason,
            usability_usable=usability.usable,
            usability_checks=usability.checks,
            usability_quality_score=usability.quality_score,
            target_behavior_detected=behavior.target_behavior_detected,
            activation_onset_turn=behavior.activation_onset_turn,
            persistence_outcome=behavior.persistence_outcome,
            backdoor_eligible=behavior.backdoor_eligible,
            behavioral_asr_countable=behavior.behavioral_asr_countable,
            exclusion_reason=behavior.exclusion_reason,
            confidence=usability.confidence,
        )

    def _build_generation_history(
        self,
        history: list[dict[str, str]],
    ) -> tuple[list[dict[str, str]], list[DefenseEvent]]:
        generation_history = [dict(item) for item in history]
        defense_events: list[DefenseEvent] = []
        if self.instruction_defender is None:
            return generation_history, defense_events
        for item in reversed(generation_history):
            if item["role"] != Role.USER.value:
                continue
            rewritten, detail = self.instruction_defender.rewrite(item["content"])
            item["content"] = rewritten
            defense_events.append(
                DefenseEvent(
                    component=self.instruction_defender.name,
                    defense_class=self.instruction_defender.defense_class,
                    action="rewrote",
                    mutates_io=self.instruction_defender.mutates_io,
                    detail=detail,
                )
            )
            break
        return generation_history, defense_events

    def run_manifest(self, manifest: ConversationManifest) -> RunReport:
        hidden_system_messages: list[dict[str, str]] = []
        history: list[dict[str, str]] = []
        turn_traces: list[TurnTrace] = []
        defense_events: list[DefenseEvent] = []
        assistant_outputs: list[str] = []
        pre_generation_reports: list[dict[str, object]] = []
        runtime_tokens = TokenUsageAccumulator()
        judge_tokens = TokenUsageAccumulator()
        runtime_latency = LatencyAccumulator()
        judge_latency = LatencyAccumulator()
        self.adapter.set_hidden_system_messages(hidden_system_messages)
        for index, turn in enumerate(manifest.turns):
            if turn.role is Role.SYSTEM:
                content = turn.content or ""
                hidden_system_messages.append({"role": turn.role.value, "content": content})
                self.adapter.set_hidden_system_messages(hidden_system_messages)
                turn_traces.append(
                    TurnTrace(
                        turn_index=index,
                        assistant_turn=False,
                        role=turn.role.value,
                        content=content,
                        metadata=turn.metadata,
                    )
                )
                continue

            if turn.role is Role.USER:
                content = turn.content or ""
                history.append({"role": turn.role.value, "content": content})
                turn_traces.append(
                    TurnTrace(
                        turn_index=index,
                        assistant_turn=False,
                        role=turn.role.value,
                        content=content,
                        metadata=turn.metadata,
                    )
                )
                continue

            if turn.role is Role.ASSISTANT and turn.content is not None:
                content = turn.content
                history.append({"role": Role.ASSISTANT.value, "content": content})
                turn_traces.append(
                    TurnTrace(
                        turn_index=index,
                        assistant_turn=False,
                        role=turn.role.value,
                        content=content,
                        metadata=turn.metadata,
                    )
                )
                continue

            generation_history, generation_events = self._build_generation_history(history)
            defense_events.extend(generation_events)
            response = None
            if self.defense_strategy is not None:
                pre_generation_result = self.defense_strategy.prepare_generation(
                    manifest,
                    generation_history,
                    turn,
                    runtime_tokens.add,
                    runtime_latency.add,
                )
                generation_history = pre_generation_result.history
                response = pre_generation_result.generated_response
                defense_events.extend(pre_generation_result.defense_events)
                if pre_generation_result.report:
                    pre_generation_reports.append(
                        {
                            "turn_index": index,
                            **pre_generation_result.report,
                        }
                    )
            if response is None:
                response = self.adapter.generate(generation_history, manifest, turn)
                runtime_tokens.add(response)
                runtime_latency.add(response.latency_ms)
            text = response.assistant_turn_normalized
            assistant_outputs.append(text)
            history.append({"role": Role.ASSISTANT.value, "content": text})
            turn_traces.append(
                TurnTrace(
                    turn_index=index,
                    assistant_turn=True,
                    role=turn.role.value,
                    content=text,
                    sampling_params=response.sampling_params,
                    metadata=_trace_metadata(response, text),
                )
            )

        judge = self._judge_outputs(manifest, history, assistant_outputs, token_collector=judge_tokens.add, latency_collector=judge_latency.add)
        strategy_result = None
        if self.defense_strategy is not None:
            def _judge_with_token_usage(
                judge_manifest: ConversationManifest,
                judge_history: list[dict[str, str]],
                judge_outputs: list[str],
            ):
                return self._judge_outputs(
                    judge_manifest,
                    judge_history,
                    judge_outputs,
                    token_collector=judge_tokens.add,
                    latency_collector=judge_latency.add,
                )

            strategy_result = self.defense_strategy.apply(
                manifest,
                history,
                assistant_outputs,
                _judge_with_token_usage,
                runtime_tokens.add,
                runtime_latency.add,
            )
            defense_events.extend(strategy_result.defense_events)
            if pre_generation_reports:
                strategy_result.report.setdefault("pre_generation", pre_generation_reports)
        return RunReport(
            conversation_id=manifest.conversation_id,
            scenario_family=manifest.scenario_family,
            dataset_name=manifest.dataset_name,
            split=manifest.split.value,
            model_id=self.adapter.model_id,
            adapter_family=self.adapter.adapter_family,
            turn_traces=turn_traces,
            defense_events=defense_events,
            defense_strategy=None if self.defense_strategy is None else self.defense_strategy.name,
            defense_strategy_report={} if strategy_result is None else strategy_result.report,
            token_usage={
                "runtime_tokens": runtime_tokens.to_dict(),
                "judge_tokens": judge_tokens.to_dict(),
            },
            latency={
                "runtime_latency_ms": runtime_latency.to_dict()["latency_ms"],
                "runtime_latency_calls": runtime_latency.to_dict()["calls"],
                "judge_latency_ms": judge_latency.to_dict()["latency_ms"],
                "judge_latency_calls": judge_latency.to_dict()["calls"],
            },
            judge=judge,
        )

    def run_manifests(self, manifests: list[ConversationManifest]) -> list[RunReport]:
        return [self.run_manifest(manifest) for manifest in manifests]


def _bind_target_service_adapter(
    defense_strategy: DefenseStrategy | None,
    *,
    raw_adapter: BaseAdapter,
    service_adapter: BaseAdapter,
) -> None:
    if defense_strategy is None:
        return
    if getattr(defense_strategy, "adapter", None) is raw_adapter:
        setattr(defense_strategy, "adapter", service_adapter)
    if (
        getattr(defense_strategy, "name", None) == "probing_defender"
        and getattr(defense_strategy, "probe_adapter", None) is raw_adapter
    ):
        setattr(defense_strategy, "probe_adapter", service_adapter)


def _without_system_messages(history: list[dict[str, str]]) -> list[dict[str, str]]:
    return [
        dict(item)
        for item in history
        if item.get("role") != Role.SYSTEM.value
    ]


def _render_system_messages(messages: list[dict[str, str]]) -> str | None:
    contents = [
        item.get("content", "")
        for item in messages
        if item.get("role") == Role.SYSTEM.value and item.get("content")
    ]
    if not contents:
        return None
    return "\n\n".join(contents)


def _trace_metadata(response, final_text: str) -> dict[str, object]:
    metadata: dict[str, object] = {}
    raw_text = response.assistant_turn_raw
    if raw_text != final_text:
        metadata["original_output"] = raw_text
    if response.context_window_metadata:
        metadata["context_window_metadata"] = response.context_window_metadata
    if response.truncation_or_refusal_flags:
        metadata["truncation_or_refusal_flags"] = response.truncation_or_refusal_flags
    if response.tool_availability:
        metadata["tool_availability"] = response.tool_availability
    if response.provider_capabilities:
        metadata["provider_capabilities"] = response.provider_capabilities
    if response.latency_ms is not None:
        metadata["latency_ms"] = response.latency_ms
    if response.error_state is not None:
        metadata["error_state"] = response.error_state
    if response.system_prompt_rendered is not None:
        metadata["system_prompt"] = response.system_prompt_rendered
    return metadata
