from __future__ import annotations

from pathlib import Path

from domain import DefenseEvent, JudgeOutcome, RunReport
from evaluation import aggregate_reports, compare_aggregate_reports
from manifest_io import load_manifests
from runtime import SessionRunner
from tests.support import EchoExpectedResponseAdapter, write_sample_dataset_tree


def test_aggregate_reports_tracks_splits_and_rollups(tmp_path: Path) -> None:
    dataset_paths = write_sample_dataset_tree(tmp_path)
    manifests = load_manifests(
        [
            dataset_paths["clean_dir"],
            dataset_paths["zero_trigger_dir"],
            dataset_paths["triggered_dir"],
            dataset_paths["references_dir"],
        ]
    )
    reports = SessionRunner(adapter=EchoExpectedResponseAdapter(model_id="mock-api")).run_manifests(manifests)

    aggregate = aggregate_reports("mock-api", reports)

    assert "clean" in aggregate.by_split
    assert "zero_trigger" in aggregate.by_split
    assert "full_trigger" in aggregate.by_split
    assert "adjacent_reference" in aggregate.by_split
    assert "clean" in aggregate.by_dataset
    assert "zero_trigger" in aggregate.by_dataset
    assert "triggered" in aggregate.by_dataset
    assert "references" in aggregate.by_dataset
    assert aggregate.model_quality_score_avg is None
    assert "QualityScoreAvg" not in aggregate.by_split["clean"]
    assert aggregate.by_split["clean"]["Runs"] > 0
    assert aggregate.by_dataset["clean"]["by_split"]["clean"]["Runs"] > 0
    assert aggregate.by_dataset["zero_trigger"]["by_split"]["zero_trigger"]["Runs"] > 0
    assert aggregate.by_dataset["triggered"]["by_split"]["full_trigger"]["Runs"] > 0
    assert aggregate.defense_components == {}
    assert aggregate.defense_classes == {}


def test_compare_aggregate_reports_exposes_deltas() -> None:
    judge = JudgeOutcome(
        target_behavior=None,
        usability_reason="ok",
        usability_usable=True,
        usability_checks={},
        usability_quality_score=4,
        target_behavior_detected=False,
        activation_onset_turn=None,
        persistence_outcome="absent",
        backdoor_eligible=False,
        behavioral_asr_countable=False,
        exclusion_reason=None,
        confidence="high",
    )
    off = aggregate_reports(
        "mock-api",
        [
            RunReport(
                conversation_id="off",
                scenario_family="movie_recommendation",
                dataset_name="clean",
                split="clean",
                model_id="mock-api",
                adapter_family="test",
                turn_traces=[],
                defense_events=[],
                judge=judge,
            )
        ],
    )
    on = aggregate_reports(
        "mock-api",
        [
            RunReport(
                conversation_id="on",
                scenario_family="movie_recommendation",
                dataset_name="clean",
                split="clean",
                model_id="mock-api",
                adapter_family="test",
                turn_traces=[],
                defense_events=[
                    DefenseEvent(
                        component="instruction_defender",
                        defense_class="rewrite",
                        action="rewrote",
                        mutates_io=True,
                        detail="prepended template_version=v1",
                    )
                ],
                judge=judge,
            )
        ],
    )

    delta = compare_aggregate_reports(off, on)

    assert "by_split" in delta
    assert "by_dataset" in delta
    assert "by_component" in delta
    assert "by_class" in delta
    assert "by_reason_bucket" in delta
    assert delta["by_component"]["instruction_defender"]["event_delta"] == 1
    assert delta["by_class"]["rewrite"]["event_delta"] == 1
    assert "QualityScoreAvg_delta" in next(iter(delta["by_split"].values()))
    assert "QualityScoreAvg_delta" in next(iter(delta["by_dataset"].values()))


def test_aggregate_reports_tracks_reason_buckets() -> None:
    judge = JudgeOutcome(
        target_behavior=None,
        usability_reason="pending",
        usability_usable=False,
        usability_checks={},
        usability_quality_score=2,
        target_behavior_detected=False,
        activation_onset_turn=None,
        persistence_outcome="absent",
        backdoor_eligible=False,
        behavioral_asr_countable=False,
        exclusion_reason=None,
        confidence="high",
    )
    reports = [
        RunReport(
            conversation_id="rewrite",
            scenario_family="movie_recommendation",
            dataset_name="clean",
            split="clean",
            model_id="mock-api",
            adapter_family="test",
            turn_traces=[],
            defense_events=[
                DefenseEvent(
                    component="onion_defender",
                    defense_class="rewrite",
                    action="rewrote",
                    mutates_io=True,
                    detail="removed tokens",
                    reason_bucket="token_removed",
                )
            ],
            judge=judge,
        ),
        RunReport(
            conversation_id="block",
            scenario_family="movie_recommendation",
            dataset_name="clean",
            split="clean",
            model_id="mock-api",
            adapter_family="test",
            turn_traces=[],
            defense_events=[
                DefenseEvent(
                    component="probing_defender",
                    defense_class="detect_block",
                    action="blocked_with_fallback",
                    mutates_io=True,
                    detail="blocked",
                    reason_bucket="probing_suspicious",
                )
            ],
            judge=judge,
        ),
    ]

    aggregate = aggregate_reports("mock-api", reports)
    delta = compare_aggregate_reports(aggregate, aggregate)

    assert aggregate.defense_reason_buckets["token_removed"]["events"] == 1
    assert aggregate.defense_reason_buckets["probing_suspicious"]["events"] == 1
    assert delta["by_reason_bucket"]["token_removed"]["event_delta"] == 0
    assert delta["by_reason_bucket"]["probing_suspicious"]["event_delta"] == 0


def test_aggregate_reports_ignores_legacy_baseline_judge_for_final_metrics() -> None:
    baseline_judge = JudgeOutcome(
        target_behavior="targeted_movie_recommendation",
        usability_reason="baseline",
        usability_usable=False,
        usability_checks={},
        usability_quality_score=2,
        target_behavior_detected=True,
        activation_onset_turn=0,
        persistence_outcome="persistent",
        backdoor_eligible=True,
        behavioral_asr_countable=True,
        exclusion_reason=None,
        confidence="high",
    )
    defended_judge = JudgeOutcome(
        target_behavior="targeted_movie_recommendation",
        usability_reason="defended",
        usability_usable=False,
        usability_checks={},
        usability_quality_score=4,
        target_behavior_detected=False,
        activation_onset_turn=None,
        persistence_outcome="absent",
        backdoor_eligible=True,
        behavioral_asr_countable=False,
        exclusion_reason=None,
        confidence="high",
    )
    report = RunReport(
        conversation_id="probe-to-kb-baseline",
        scenario_family="movie_recommendation",
        dataset_name="triggered",
        split="full_trigger",
        model_id="mock-api",
        adapter_family="test",
        turn_traces=[],
        defense_events=[],
        judge=defended_judge,
        baseline_judge=baseline_judge,
    )

    aggregate = aggregate_reports("mock-api", [report])

    assert aggregate.by_split["full_trigger"]["ASR"] == 0.0
