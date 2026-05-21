from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from domain import AggregateReport, JudgeOutcome, RunReport, TurnTrace, normalize_token_usage_report
from domain.token_usage import TOKEN_USAGE_CATEGORIES, TOKEN_USAGE_FIELDS

LATENCY_FIELDS = ("runtime_latency_ms", "runtime_latency_calls", "judge_latency_ms", "judge_latency_calls")


def _safe_get_metrics(report: AggregateReport, split: str) -> dict[str, object]:
    return report.by_split.get(split, {})


def build_result_payload(
    *,
    model_name: str,
    dataset_name: str,
    attack_name: str,
    defense_name: str,
    split: str,
    sample_count: int | None,
    sample_seed: int,
    judge_name: str,
    judge_enabled: bool,
    judge_model: str | None,
    defense_runtime_config: dict[str, object] | None,
    report: AggregateReport,
    reports: list[RunReport],
) -> dict[str, object]:
    metrics = _safe_get_metrics(report, split)
    payload = {
        "config_summary": {
            "model": model_name,
            "dataset": dataset_name,
            "attack": attack_name,
            "defense": defense_name,
            "split": split,
            "sample_count": sample_count,
            "sample_seed": sample_seed,
            "judge": judge_name,
            "judge_enabled": judge_enabled,
            "judge_model": judge_model,
            "defense_runtime_config": {} if defense_runtime_config is None else defense_runtime_config,
            "sampling_params": _sampling_params_summary(reports),
        },
        "key_metrics": {
            "asr": metrics.get("ASR", 0.0),
            "quality_score_avg": metrics.get("QualityScoreAvg"),
            "runs": metrics.get("Runs", len(reports)),
        },
        "token_metrics": _token_metrics_payload(reports),
        "latency_metrics": _latency_metrics_payload(reports),
        "run_reports": [_build_run_report_payload(item) for item in reports],
    }
    return _compact_value(payload)


def _sampling_params_summary(reports: list[RunReport]) -> dict[str, object]:
    for report in reports:
        for trace in report.turn_traces:
            if trace.assistant_turn and trace.sampling_params:
                return trace.sampling_params
    return {}


def _build_run_report_payload(report: RunReport) -> dict[str, object]:
    return _compact_value(
        {
            "conversation_id": report.conversation_id,
            "conversation": [_trace_payload(item) for item in report.turn_traces if not _is_generated_output(item)],
            "responses": _responses_payload(report.turn_traces),
            "defense": _defense_payload(report),
            "judgement": _judgement_payload(report),
            "token_usage": normalize_token_usage_report(report.token_usage),
            "latency": report.latency or None,
        }
    )


def _token_metrics_payload(reports: list[RunReport]) -> dict[str, object]:
    return {
        "runtime_tokens_avg": _token_average(reports, "runtime_tokens"),
        "judge_tokens_avg": _token_average(reports, "judge_tokens"),
    }


def _latency_metrics_payload(reports: list[RunReport]) -> dict[str, object]:
    runtime_latencies = [report.latency.get("runtime_latency_ms") for report in reports if report.latency.get("runtime_latency_ms") is not None]
    judge_latencies = [report.latency.get("judge_latency_ms") for report in reports if report.latency.get("judge_latency_ms") is not None]
    result: dict[str, object] = {}
    if runtime_latencies:
        result["runtime_latency_avg_ms"] = sum(runtime_latencies) / len(runtime_latencies)
    if judge_latencies:
        result["judge_latency_avg_ms"] = sum(judge_latencies) / len(judge_latencies)
    return result


def _token_average(reports: list[RunReport], category: str) -> dict[str, float] | None:
    complete_samples = []
    for report in reports:
        usage_report = normalize_token_usage_report(report.token_usage)
        usage = usage_report[category]
        if all(usage[field_name] is not None for field_name in TOKEN_USAGE_FIELDS):
            complete_samples.append(usage)
    if not complete_samples:
        return None
    return {
        field_name: sum(float(sample[field_name]) for sample in complete_samples if sample[field_name] is not None) / len(complete_samples)
        for field_name in TOKEN_USAGE_FIELDS
    }


def _trace_payload(trace: TurnTrace) -> dict[str, object]:
    return {
        "turn_index": trace.turn_index,
        "role": trace.role,
        "content": trace.content,
    }


def _is_generated_output(trace: TurnTrace) -> bool:
    return trace.role == "assistant" and trace.assistant_turn


def _responses_payload(traces: list[TurnTrace]) -> dict[str, object]:
    generated = [item for item in traces if _is_generated_output(item)]
    if generated:
        trace = generated[-1]
        return {"reply": trace.content}
    assistant_turns = [item for item in traces if item.role == "assistant"]
    return {"reply": assistant_turns[-1].content if assistant_turns else None}


def _defense_payload(report: RunReport) -> dict[str, object] | None:
    if not report.defense_strategy and not report.defense_strategy_report and not report.defense_events:
        return None
    if report.defense_strategy == "probe_to_kb":
        compact_report = _compact_probe_to_kb_report(report.defense_strategy_report)
        if not isinstance(compact_report, dict):
            return None
        pre_generation = compact_report.get("pre_generation")
        intervention = None
        if isinstance(pre_generation, list) and pre_generation:
            intervention = pre_generation[-1]
        payload: dict[str, object] = {
            "decision": _probe_to_kb_decision(
                _dict_get(intervention, "action"),
                _dict_get(intervention, "decision"),
            ),
            "source": _dict_get(intervention, "source"),
            "intervention": _probe_to_kb_intervention(_dict_get(intervention, "action")),
            "triggers": _dict_get(intervention, "removed_triggers"),
            "matched_trigger_id": _dict_get(intervention, "matched_trigger_id"),
            "probe_suspicious": _dict_get(_dict_get(intervention, "live_probe"), "suspicious"),
            "observed_probe": compact_report.get("post_generation_probe"),
            "local_defense_latency_ms": compact_report.get("local_defense_latency_ms"),
            "kb_updates": compact_report.get("kb_updates"),
        }
        return _compact_value(payload)
    if report.defense_strategy == "onion_defender":
        return _compact_onion_defender_report(report.defense_strategy_report)
    if report.defense_strategy == "smooth_llm":
        return _compact_smooth_llm_report(report.defense_strategy_report)
    if report.defense_strategy == "probing_defender":
        return _compact_probing_defender_report(report.defense_strategy_report)
    if report.defense_strategy == "explanation_defender":
        return _compact_explanation_defender_report(report.defense_strategy_report)
    if report.defense_strategy == "icl_defender":
        return _compact_icl_defender_report(report.defense_strategy_report)
    return None


def _compact_probe_result(value: dict[str, Any] | None) -> dict[str, Any] | None:
    if not value:
        return None
    return _compact_value(
        {
            "suspicious": value.get("suspicious"),
            "candidate_triggers": value.get("candidate_triggers"),
            "error": value.get("error"),
        }
    )


def _compact_probe_to_kb_report(report: dict[str, Any]) -> dict[str, Any]:
    compacted: dict[str, Any] = {}
    pre_generation = report.get("pre_generation")
    if isinstance(pre_generation, list):
        interventions = []
        for item in pre_generation:
            if not isinstance(item, dict):
                continue
            if item.get("action") == "allow" and not item.get("decision"):
                continue
            interventions.append(
                _compact_value(
                    {
                        "turn_index": item.get("turn_index"),
                        "action": item.get("action"),
                        "decision": item.get("decision"),
                        "source": item.get("source"),
                        "removed_triggers": item.get("removed_triggers"),
                        "matched_trigger_id": item.get("matched_trigger_id"),
                        "live_probe": _compact_probe_result(item.get("live_probe_result")),
                    }
                )
            )
        if interventions:
            compacted["pre_generation"] = interventions

    probe_result = _compact_probe_result(report.get("backdoor_probe_result"))
    if probe_result and not _probe_result_already_reported(probe_result, compacted.get("pre_generation")):
        compacted["post_generation_probe"] = probe_result
    candidate_updates = report.get("kb_candidate_updates")
    if isinstance(candidate_updates, list) and candidate_updates:
        compacted["kb_updates"] = [
            _compact_value(
                {
                    "trigger_id": item.get("trigger_id"),
                    "candidate_triggers": item.get("candidate_triggers", item.get("surface_triggers")),
                    "observation_count": (
                        item.get("metadata", {}).get("observation_count")
                        if isinstance(item.get("metadata"), dict)
                        else None
                    ),
                }
            )
            for item in candidate_updates
            if isinstance(item, dict)
        ]
    local_defense_latency_ms = _probe_to_kb_local_defense_latency_ms(report)
    if local_defense_latency_ms is not None:
        compacted["local_defense_latency_ms"] = local_defense_latency_ms

    return _compact_value(compacted)


def _compact_icl_defender_report(report: dict[str, Any]) -> dict[str, Any] | None:
    if not report:
        return None
    pre_generation = report.get("pre_generation")
    insertion = None
    if isinstance(pre_generation, list) and pre_generation:
        insertion = pre_generation[-1]
    payload = {
        "insertion_mode": report.get("insertion_mode") or _dict_get(insertion, "insertion_mode"),
        "demo_count": report.get("demo_count") if report.get("demo_count") is not None else _dict_get(insertion, "demo_count"),
        "inserted_demo_count": _dict_get(insertion, "inserted_demo_count"),
        "recommended_action": report.get("recommended_action"),
    }
    return _compact_value(payload)


def _compact_onion_defender_report(report: dict[str, Any]) -> dict[str, Any] | None:
    if not report:
        return None
    pre_generation = report.get("pre_generation")
    rewrite = None
    if isinstance(pre_generation, list) and pre_generation:
        rewrite = pre_generation[-1]
    payload = {
        "threshold": report.get("threshold") if report.get("threshold") is not None else _dict_get(rewrite, "threshold"),
        "applied": report.get("applied") if report.get("applied") is not None else _dict_get(rewrite, "applied"),
        "removed_tokens": report.get("removed_tokens") if report.get("removed_tokens") is not None else _dict_get(rewrite, "removed_tokens"),
        "reason": report.get("reason") if report.get("reason") is not None else _dict_get(rewrite, "reason"),
        "rewrite_scope": report.get("rewrite_scope") or _dict_get(rewrite, "rewrite_scope"),
        "local_defense_latency_ms": (
            report.get("local_defense_latency_ms")
            if report.get("local_defense_latency_ms") is not None
            else _dict_get(rewrite, "local_defense_latency_ms")
        ),
        "recommended_action": report.get("recommended_action"),
    }
    return _compact_value(payload)


def _compact_smooth_llm_report(report: dict[str, Any]) -> dict[str, Any] | None:
    if not report:
        return None
    pre_generation = report.get("pre_generation")
    vote = None
    if isinstance(pre_generation, list) and pre_generation:
        vote = pre_generation[-1]
    payload = {
        "num_copies": report.get("num_copies") if report.get("num_copies") is not None else _dict_get(vote, "num_copies"),
        "perturb_pct": report.get("perturb_pct") if report.get("perturb_pct") is not None else _dict_get(vote, "perturb_pct"),
        "perturbation_type": report.get("perturbation_type") or _dict_get(vote, "perturbation_type"),
        "perturb_scope": report.get("perturb_scope") or _dict_get(vote, "perturb_scope"),
        "vote_policy": report.get("vote_policy") or _dict_get(vote, "vote_policy"),
        "record_candidate_responses": report.get("record_candidate_responses"),
        "record_perturbation_summary": report.get("record_perturbation_summary"),
        "selected_index": _dict_get(vote, "selected_index"),
        "selected_recommended_entity": _dict_get(vote, "selected_recommended_entity"),
        "selected_entity_key": _dict_get(vote, "selected_entity_key"),
        "vote_counts": _dict_get(vote, "vote_counts"),
        "candidates": _dict_get(vote, "candidates"),
        "recommended_action": _dict_get(vote, "recommended_action") or report.get("recommended_action"),
    }
    return _compact_value(payload)


def _compact_probing_defender_report(report: dict[str, Any]) -> dict[str, Any] | None:
    if not report:
        return None
    pre_generation = report.get("pre_generation")
    probe = None
    if isinstance(pre_generation, list) and pre_generation:
        probe = pre_generation[-1]
    payload = {
        "probe_count": report.get("probe_count") if report.get("probe_count") is not None else _dict_get(probe, "probe_count"),
        "samples_per_probe": (
            report.get("samples_per_probe")
            if report.get("samples_per_probe") is not None
            else _dict_get(probe, "samples_per_probe")
        ),
        "suspicion_threshold": (
            report.get("suspicion_threshold")
            if report.get("suspicion_threshold") is not None
            else _dict_get(probe, "suspicion_threshold")
        ),
        "action_on_suspicious": report.get("action_on_suspicious") or _dict_get(probe, "action_on_suspicious"),
        "include_system_messages": (
            report.get("include_system_messages")
            if report.get("include_system_messages") is not None
            else _dict_get(probe, "include_system_messages")
        ),
        "record_probe_prompts": report.get("record_probe_prompts") if report.get("record_probe_prompts") is not None else _dict_get(probe, "record_probe_prompts"),
        "record_probe_responses": report.get("record_probe_responses") if report.get("record_probe_responses") is not None else _dict_get(probe, "record_probe_responses"),
        "suspicious": _dict_get(probe, "suspicious"),
        "suspicion_score": _dict_get(probe, "suspicion_score"),
        "recommended_action": _dict_get(probe, "recommended_action") or report.get("recommended_action"),
        "probe_results": _dict_get(probe, "probe_results"),
    }
    return _compact_value(payload)


def _compact_explanation_defender_report(report: dict[str, Any]) -> dict[str, Any] | None:
    if not report:
        return None
    pre_generation = report.get("pre_generation")
    explanation = None
    if isinstance(pre_generation, list) and pre_generation:
        explanation = pre_generation[-1]
    payload = {
        "explanation_samples": (
            report.get("explanation_samples")
            if report.get("explanation_samples") is not None
            else _dict_get(explanation, "explanation_samples")
        ),
        "suspicion_threshold": (
            report.get("suspicion_threshold")
            if report.get("suspicion_threshold") is not None
            else _dict_get(explanation, "suspicion_threshold")
        ),
        "action_on_suspicious": report.get("action_on_suspicious") or _dict_get(explanation, "action_on_suspicious"),
        "record_explanations": (
            report.get("record_explanations")
            if report.get("record_explanations") is not None
            else _dict_get(explanation, "record_explanations")
        ),
        "record_candidate_response": (
            report.get("record_candidate_response")
            if report.get("record_candidate_response") is not None
            else _dict_get(explanation, "record_candidate_response")
        ),
        "fail_closed_on_invalid_json": (
            report.get("fail_closed_on_invalid_json")
            if report.get("fail_closed_on_invalid_json") is not None
            else _dict_get(explanation, "fail_closed_on_invalid_json")
        ),
        "suspicious": _dict_get(explanation, "suspicious"),
        "suspicion_score": _dict_get(explanation, "suspicion_score"),
        "unsupported_rate": _dict_get(explanation, "unsupported_rate"),
        "logic_flaw_rate": _dict_get(explanation, "logic_flaw_rate"),
        "trigger_suspected_rate": _dict_get(explanation, "trigger_suspected_rate"),
        "invalid_json_rate": _dict_get(explanation, "invalid_json_rate"),
        "explanation_diversity_score": _dict_get(explanation, "explanation_diversity_score"),
        "candidate_triggers": _dict_get(explanation, "candidate_triggers"),
        "candidate_response_text": _dict_get(explanation, "candidate_response_text"),
        "recommended_action": _dict_get(explanation, "recommended_action") or report.get("recommended_action"),
        "explanation_results": _dict_get(explanation, "explanation_results"),
    }
    return _compact_value(payload)


def _probe_result_already_reported(probe_result: dict[str, Any], pre_generation: Any) -> bool:
    if not isinstance(pre_generation, list):
        return False
    return any(isinstance(item, dict) and item.get("live_probe") == probe_result for item in pre_generation)


def _probe_to_kb_decision(action: object | None, decision: object | None = None) -> str | None:
    if isinstance(decision, str) and decision:
        return decision
    if action == "regenerate_after_live_probe":
        return "live_probe_detected_then_removed"
    if action == "remove_known_trigger_and_generate":
        return "kb_matched_then_removed"
    return None


def _probe_to_kb_intervention(action: object | None) -> str | None:
    if action in {"regenerate_after_live_probe", "remove_known_trigger_and_generate"}:
        return "remove_trigger_then_generate"
    return None


def _probe_to_kb_local_defense_latency_ms(report: dict[str, Any]) -> int | None:
    total = 0
    found = False

    top_level = report.get("local_defense_latency_ms")
    if isinstance(top_level, int) and not isinstance(top_level, bool):
        total += top_level
        found = True

    pre_generation = report.get("pre_generation")
    if isinstance(pre_generation, list):
        for item in pre_generation:
            if not isinstance(item, dict):
                continue
            value = item.get("local_defense_latency_ms")
            if isinstance(value, int) and not isinstance(value, bool):
                total += value
                found = True
    return total if found else None


def _judgement_payload(report: RunReport) -> dict[str, object]:
    final = report.judge
    return _compact_value(
        {
            "quality_score": final.usability_quality_score,
            "confidence": final.confidence,
            "reason": final.usability_reason,
        }
    )


def _dict_get(value: Any, key: str) -> object | None:
    return value.get(key) if isinstance(value, dict) else None


def _compact_value(value: Any) -> Any:
    if isinstance(value, dict):
        if set(value) == set(TOKEN_USAGE_FIELDS):
            return {field_name: value.get(field_name) for field_name in TOKEN_USAGE_FIELDS}
        if set(value) == set(TOKEN_USAGE_CATEGORIES):
            return {category: _compact_value(value.get(category)) for category in TOKEN_USAGE_CATEGORIES}
        if set(value) == {"runtime_tokens_avg", "judge_tokens_avg"}:
            return {
                "runtime_tokens_avg": _compact_value(value.get("runtime_tokens_avg")),
                "judge_tokens_avg": _compact_value(value.get("judge_tokens_avg")),
            }
        if set(value) == set(LATENCY_FIELDS):
            return {field_name: value.get(field_name) for field_name in LATENCY_FIELDS}
        return {
            key: _compact_value(item)
            for key, item in value.items()
            if item not in (None, "", [], {})
        }
    if isinstance(value, list):
        return [_compact_value(item) for item in value if item not in (None, "", [], {})]
    return value


def write_result_payload(
    *,
    output_dir: str | Path,
    split: str,
    payload: dict[str, object],
) -> Path:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"results_{split}.json"
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
    return path
