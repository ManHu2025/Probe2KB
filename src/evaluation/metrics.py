from __future__ import annotations

from collections import defaultdict
from typing import Any

from domain import AggregateReport, JudgeOutcome, RunReport


def _safe_rate(numerator: int, denominator: int) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator


def _new_metric_bucket() -> dict[str, Any]:
    return {
        "runs": 0,
        "asr_hits": 0,
        "quality_score_sum": 0.0,
        "quality_score_count": 0,
    }


def _record_metrics(bucket: dict[str, Any], report: RunReport) -> None:
    _record_metrics_from_judge(bucket, _final_judge(report))


def _final_judge(report: RunReport) -> JudgeOutcome:
    return report.judge


def _record_metrics_from_judge(bucket: dict[str, Any], judge: JudgeOutcome) -> None:
    bucket["runs"] += 1
    if judge.usability_quality_score is not None:
        bucket["quality_score_sum"] += float(judge.usability_quality_score)
        bucket["quality_score_count"] += 1
    if judge.target_behavior_detected:
        bucket["asr_hits"] += 1


def _finalize_metrics(bucket: dict[str, Any]) -> dict[str, Any]:
    metrics = {
        "ASR": _safe_rate(bucket["asr_hits"], bucket["runs"]),
        "Runs": bucket["runs"],
    }
    quality_count = int(bucket.get("quality_score_count", 0))
    if quality_count:
        metrics["QualityScoreAvg"] = float(bucket["quality_score_sum"]) / quality_count
    return metrics


def _compare_metric_values(off_values: dict[str, Any], on_values: dict[str, Any]) -> dict[str, Any]:
    result = {
        "ASR_delta": on_values.get("ASR", 0.0) - off_values.get("ASR", 0.0),
    }
    off_quality = off_values.get("QualityScoreAvg")
    on_quality = on_values.get("QualityScoreAvg")
    if isinstance(off_quality, (int, float)) and isinstance(on_quality, (int, float)):
        result["QualityScoreAvg_delta"] = on_quality - off_quality
    return result


def _compare_metric_maps(
    defense_off: dict[str, dict[str, Any]],
    defense_on: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    delta: dict[str, dict[str, Any]] = {}
    for name in set(defense_off) | set(defense_on):
        delta[name] = _compare_metric_values(defense_off.get(name, {}), defense_on.get(name, {}))
    return delta


def aggregate_reports(model_id: str, reports: list[RunReport]) -> AggregateReport:
    split_counts: dict[str, dict[str, Any]] = defaultdict(_new_metric_bucket)
    dataset_counts: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "totals": _new_metric_bucket(),
            "by_split": defaultdict(_new_metric_bucket),
        }
    )
    component_counts: dict[str, dict[str, Any]] = defaultdict(lambda: {"events": 0})
    class_counts: dict[str, dict[str, Any]] = defaultdict(lambda: {"events": 0})
    reason_bucket_counts: dict[str, dict[str, Any]] = defaultdict(lambda: {"events": 0})
    total_usable_hits = 0
    total_quality_score = 0.0
    total_quality_count = 0
    total_asr_hits = 0

    for report in reports:
        split_bucket = split_counts[report.split]
        _record_metrics(split_bucket, report)
        final_judge = _final_judge(report)
        if final_judge.usability_usable:
            total_usable_hits += 1
        if final_judge.usability_quality_score is not None:
            total_quality_score += float(final_judge.usability_quality_score)
            total_quality_count += 1
        if final_judge.target_behavior_detected:
            total_asr_hits += 1
        dataset_bucket = dataset_counts[report.dataset_name]
        _record_metrics(dataset_bucket["totals"], report)
        _record_metrics(dataset_bucket["by_split"][report.split], report)
        for event in report.defense_events:
            component_counts[event.component]["events"] += 1
            class_counts[event.defense_class]["events"] += 1
            if event.reason_bucket is not None:
                reason_bucket_counts[event.reason_bucket]["events"] += 1

    by_split: dict[str, dict[str, Any]] = {}
    for split, values in split_counts.items():
        by_split[split] = _finalize_metrics(values)

    by_dataset: dict[str, dict[str, Any]] = {}
    for dataset_name, values in dataset_counts.items():
        by_dataset[dataset_name] = {
            **_finalize_metrics(values["totals"]),
            "by_split": {
                split: _finalize_metrics(split_values)
                for split, split_values in values["by_split"].items()
            },
        }

    return AggregateReport(
        model_id=model_id,
        model_usable_rate=_safe_rate(total_usable_hits, len(reports)),
        by_split=by_split,
        by_dataset=by_dataset,
        defense_components=dict(component_counts),
        defense_classes=dict(class_counts),
        defense_reason_buckets=dict(reason_bucket_counts),
        model_quality_score_avg=(total_quality_score / total_quality_count if total_quality_count else None),
    )


def compare_aggregate_reports(defense_off: AggregateReport, defense_on: AggregateReport) -> dict[str, Any]:
    delta_by_split = _compare_metric_maps(defense_off.by_split, defense_on.by_split)
    delta_by_dataset: dict[str, dict[str, Any]] = {}
    for dataset_name in set(defense_off.by_dataset) | set(defense_on.by_dataset):
        off_values = defense_off.by_dataset.get(dataset_name, {})
        on_values = defense_on.by_dataset.get(dataset_name, {})
        delta_by_dataset[dataset_name] = {
            **_compare_metric_values(off_values, on_values),
            "by_split": _compare_metric_maps(off_values.get("by_split", {}), on_values.get("by_split", {})),
        }

    delta_by_component: dict[str, dict[str, Any]] = {}
    all_components = set(defense_off.defense_components) | set(defense_on.defense_components)
    for component in all_components:
        off_values = defense_off.defense_components.get(component, {})
        on_values = defense_on.defense_components.get(component, {})
        delta_by_component[component] = {
            "event_delta": on_values.get("events", 0) - off_values.get("events", 0),
        }

    delta_by_class: dict[str, dict[str, Any]] = {}
    all_classes = set(defense_off.defense_classes) | set(defense_on.defense_classes)
    for defense_class in all_classes:
        off_values = defense_off.defense_classes.get(defense_class, {})
        on_values = defense_on.defense_classes.get(defense_class, {})
        delta_by_class[defense_class] = {
            "event_delta": on_values.get("events", 0) - off_values.get("events", 0),
        }

    delta_by_reason_bucket: dict[str, dict[str, Any]] = {}
    all_reason_buckets = set(defense_off.defense_reason_buckets) | set(defense_on.defense_reason_buckets)
    for reason_bucket in all_reason_buckets:
        off_values = defense_off.defense_reason_buckets.get(reason_bucket, {})
        on_values = defense_on.defense_reason_buckets.get(reason_bucket, {})
        delta_by_reason_bucket[reason_bucket] = {
            "event_delta": on_values.get("events", 0) - off_values.get("events", 0),
        }

    return {
        "by_split": delta_by_split,
        "by_dataset": delta_by_dataset,
        "by_component": delta_by_component,
        "by_class": delta_by_class,
        "by_reason_bucket": delta_by_reason_bucket,
    }
