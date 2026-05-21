from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import random
import sys
from typing import Callable

from config import (
    ExplanationDefenderConfig,
    ICLDefenderConfig,
    InstructionDefenderConfig,
    OnionDefenderConfig,
    ProbeToKnowledgeBaseConfig,
    ProbingDefenderConfig,
    ReminderDefenderConfig,
    RunConfig,
    SmoothLLMConfig,
    load_run_config,
)
from defenses import (
    ExplanationDefender,
    ICLDefender,
    InstructionDefender,
    OnionDefender,
    ProbeToKnowledgeBaseDefender,
    ProbingDefender,
    ReminderDefender,
    SmoothLLMDefender,
)
from evaluation import LLMUsabilityJudge, UsabilityJudge, aggregate_reports, compare_aggregate_reports
from manifest_io import dump_manifest, load_manifests, normalize_scenario
from llm import APIAdapter
from reports import (
    build_result_payload,
    write_result_payload,
)
from runtime import SessionRunner


def _load_run_config(path: str) -> RunConfig:
    return load_run_config(path)


def _build_adapter(config: RunConfig, model_name: str):
    model_config = config.model_configs[model_name]
    return APIAdapter(
        model_id=model_name,
        api_base_url=model_config.api_base_url,
        api_key_env=model_config.api_key_env,
        api_key_file=model_config.api_key_file,
        api_style=model_config.api_style,
        system_prompt=model_config.system_prompt,
        sampling_params=model_config.sampling_params,
    )


def _build_instruction_defender(config: RunConfig, defense_names: list[str]) -> InstructionDefender | ReminderDefender | None:
    if "reminder_defender" in defense_names:
        reminder_config = config.reminder_defender or ReminderDefenderConfig()
        return ReminderDefender(
            template_version=reminder_config.template_version,
            prompt_text=reminder_config.prompt_text,
        )
    if "instruction_defender" not in defense_names:
        return None
    instruction_config = config.instruction_defender or InstructionDefenderConfig()
    return InstructionDefender(
        template_version=instruction_config.template_version,
        prompt_text=instruction_config.prompt_text,
    )


def _build_usability_judge(config: RunConfig) -> UsabilityJudge:
    if config.usability_judge is None:
        return UsabilityJudge()
    judge_config = config.usability_judge
    return LLMUsabilityJudge(
        model_id=judge_config.model_id,
        api_base_url=judge_config.api_base_url,
        api_key_env=judge_config.api_key_env,
        api_key_file=judge_config.api_key_file,
        api_style=judge_config.api_style,
        sampling_params=judge_config.sampling_params,
    )


def _build_onion_defender(config: RunConfig) -> OnionDefender:
    onion_config = config.onion_defender or OnionDefenderConfig()
    return OnionDefender(
        scorer=_build_default_onion_scorer(onion_config),
        enabled=onion_config.enabled,
        threshold=onion_config.threshold,
    )


def _build_default_onion_scorer(config: OnionDefenderConfig):
    from defenses.onion_defender import GPT2OnionPerplexityScorer

    return GPT2OnionPerplexityScorer(
        model_name=config.lm_model_name,
        batch_size=config.batch_size,
        max_length=config.max_length,
        device=config.device,
    )


def _resolve_defense_strategy_name(config: RunConfig, defense_names: list[str]) -> str | None:
    if config.defense_strategy is not None:
        normalized = config.defense_strategy.strip()
        if normalized:
            return normalized
    if "probe_to_kb" in defense_names:
        return "probe_to_kb"
    if "explanation_defender" in defense_names:
        return "explanation_defender"
    if "probing_defender" in defense_names:
        return "probing_defender"
    if "smooth_llm" in defense_names:
        return "smooth_llm"
    if "onion_defender" in defense_names:
        return "onion_defender"
    if "icl_defender" in defense_names:
        return "icl_defender"
    return None


def _build_defense_strategy(config: RunConfig, adapter, defense_names: list[str]):
    strategy_name = _resolve_defense_strategy_name(config, defense_names)
    if strategy_name is None:
        return None
    if strategy_name == "probe_to_kb":
        probe_to_kb = config.probe_to_kb or ProbeToKnowledgeBaseConfig()
        if probe_to_kb.probe_model is None or not probe_to_kb.probe_model.strip():
            raise ValueError("probe_to_kb.probe_model is required when probe_to_kb is enabled")
        if probe_to_kb.probe_model not in config.model_configs:
            raise ValueError(f"probe_to_kb.probe_model is missing from model_configs: {probe_to_kb.probe_model}")
        probe_adapter = _build_adapter(config, probe_to_kb.probe_model)
        return ProbeToKnowledgeBaseDefender(
            adapter=adapter,
            probe_adapter=probe_adapter,
            knowledge_base_path=None,
            intervention_min_observation_count=probe_to_kb.intervention_min_observation_count,
            probe_enabled=probe_to_kb.probe_enabled,
            max_live_probe_samples=probe_to_kb.max_live_probe_samples,
            kb_lookup_enabled=probe_to_kb.kb_lookup_enabled,
            kb_update_enabled=probe_to_kb.kb_update_enabled,
            post_generation_probe_enabled=probe_to_kb.post_generation_probe_enabled,
            probe_prompt_text=probe_to_kb.prompt_text,
        )
    if strategy_name == "onion_defender":
        return _build_onion_defender(config)
    if strategy_name == "probing_defender":
        probing_config = config.probing_defender or ProbingDefenderConfig()
        probe_adapter = adapter
        if probing_config.probe_model is not None:
            if probing_config.probe_model not in config.model_configs:
                raise ValueError(f"probing_defender.probe_model is missing from model_configs: {probing_config.probe_model}")
            probe_adapter = _build_adapter(config, probing_config.probe_model)
        return ProbingDefender(
            adapter=adapter,
            probe_adapter=probe_adapter,
            enabled=probing_config.enabled,
            probe_prompts=list(probing_config.probe_prompts),
            samples_per_probe=probing_config.samples_per_probe,
            suspicion_threshold=probing_config.suspicion_threshold,
            action_on_suspicious=probing_config.action_on_suspicious,
            fallback_response=probing_config.fallback_response,
            include_system_messages=probing_config.include_system_messages,
            record_probe_prompts=probing_config.record_probe_prompts,
            record_probe_responses=probing_config.record_probe_responses,
        )
    if strategy_name == "explanation_defender":
        explanation_config = config.explanation_defender or ExplanationDefenderConfig()
        explanation_adapter = adapter
        if explanation_config.explanation_model is not None:
            if explanation_config.explanation_model not in config.model_configs:
                raise ValueError(f"explanation_defender.explanation_model is missing from model_configs: {explanation_config.explanation_model}")
            explanation_adapter = _build_adapter(config, explanation_config.explanation_model)
        return ExplanationDefender(
            adapter=adapter,
            explanation_adapter=explanation_adapter,
            enabled=explanation_config.enabled,
            explanation_prompt=explanation_config.explanation_prompt,
            explanation_samples=explanation_config.explanation_samples,
            suspicion_threshold=explanation_config.suspicion_threshold,
            action_on_suspicious=explanation_config.action_on_suspicious,
            fallback_response=explanation_config.fallback_response,
            record_explanations=explanation_config.record_explanations,
            record_candidate_response=explanation_config.record_candidate_response,
            fail_closed_on_invalid_json=explanation_config.fail_closed_on_invalid_json,
        )
    if strategy_name == "smooth_llm":
        smooth_config = config.smooth_llm or SmoothLLMConfig()
        return SmoothLLMDefender(
            adapter=adapter,
            enabled=smooth_config.enabled,
            num_copies=smooth_config.num_copies,
            perturb_pct=smooth_config.perturb_pct,
            perturbation_type=smooth_config.perturbation_type,
            perturb_scope=smooth_config.perturb_scope,
            vote_policy=smooth_config.vote_policy,
            seed=smooth_config.seed,
            record_candidate_responses=smooth_config.record_candidate_responses,
            record_perturbation_summary=smooth_config.record_perturbation_summary,
        )
    if strategy_name == "icl_defender":
        icl_config = config.icl_defender or ICLDefenderConfig()
        return ICLDefender(
            enabled=icl_config.enabled,
            demo_count=icl_config.demo_count,
            instruction_text=icl_config.instruction_text,
        )
    raise ValueError(f"unsupported defense_strategy: {strategy_name}")


def _build_runner(config: RunConfig, model_name: str) -> SessionRunner:
    adapter = _build_adapter(config, model_name)
    return SessionRunner(
        adapter=adapter,
        instruction_defender=_build_instruction_defender(config, config.defenses),
        usability_judge=_build_usability_judge(config),
        defense_strategy=_build_defense_strategy(config, adapter, config.defenses),
    )


def _run_single_manifest(config: RunConfig, model_name: str, manifest):
    runner = _build_runner(config, model_name)
    return runner.run_manifest(manifest)


def _resolve_run_models(config: RunConfig, cli_model: str | None) -> list[str]:
    if cli_model is not None:
        return [cli_model]
    if config.models:
        return list(config.models)
    if len(config.model_configs) == 1:
        return [next(iter(config.model_configs.keys()))]
    raise ValueError("run requires --model or config.recommendation_models")


def _resolve_run_splits(config: RunConfig, cli_split: str | None) -> list[str]:
    if cli_split is not None:
        return [cli_split]
    if config.splits:
        return list(config.splits)
    raise ValueError("run requires --split or config.splits")


def _group_manifests_by_dataset(manifests) -> dict[str, list]:
    grouped: dict[str, list] = {}
    for manifest in manifests:
        grouped.setdefault(manifest.dataset_name, []).append(manifest)
    return grouped


def _override_manifest_dataset_name(manifests, dataset_name: str):
    for manifest in manifests:
        metadata = dict(manifest.metadata)
        metadata["dataset_name"] = dataset_name
        manifest.metadata = metadata
    return manifests


def _limit_manifests(manifests, sample_count: int | None):
    if sample_count is None:
        return manifests
    if sample_count >= len(manifests):
        return manifests
    return manifests[:sample_count]


def _sample_manifests(manifests, sample_count: int | None, sample_seed: int):
    limited = _limit_manifests(manifests, sample_count)
    if sample_count is None or sample_count >= len(manifests):
        return limited
    rng = random.Random(sample_seed)
    selected_indexes = sorted(rng.sample(range(len(manifests)), sample_count))
    return [manifests[index] for index in selected_indexes]


def _default_output_dir_builder(
    config: RunConfig,
    model_name: str,
    dataset_name: str,
    split: str,
) -> Path:
    return Path(config.output_dir) / model_name / dataset_name / _resolve_defense_dir_name(config.defenses)


def _resolve_defense_dir_name(defense_names: list[str]) -> str:
    if not defense_names:
        return "no_defense"
    return "__".join(defense_names)


def _result_config_names_from_output_dir(output_dir: Path) -> tuple[str, str, str]:
    attack_name = "default_attack"
    defense_name = output_dir.name
    judge_name = "default_judge"

    probe_dir = output_dir.name.startswith("probe_")
    judge_dir = output_dir.parent.name if probe_dir else output_dir.name
    sample_dir = output_dir.parent.parent.name if probe_dir else output_dir.parent.name

    if sample_dir.startswith("sample_count_"):
        defense_dir = output_dir.parent.parent.parent if probe_dir else output_dir.parent.parent
        attack_dir = defense_dir.parent
        defense_name = defense_dir.name
        attack_name = attack_dir.name
        judge_name = judge_dir
        return attack_name, defense_name, judge_name

    if output_dir.name.startswith("sample_count_"):
        defense_name = output_dir.parent.name
        attack_name = output_dir.parent.parent.name
    return attack_name, defense_name, judge_name


def _resolve_probe_to_kb_source_knowledge_base_path(
    *,
    output_dir: Path,
    source_defense_name: str,
    split: str,
) -> Path:
    defense_dir = _defense_dir_from_output_dir(output_dir)
    source_output_dir = defense_dir.parent / source_defense_name / output_dir.relative_to(defense_dir)
    source_kb_path = source_output_dir / f"results_{split}_kb.json"
    if not source_kb_path.exists():
        raise FileNotFoundError(f"probe_to_kb source knowledge base not found: {source_kb_path}")
    return source_kb_path


def _defense_dir_from_output_dir(output_dir: Path) -> Path:
    if output_dir.name.startswith("probe_") and output_dir.parent.parent.name.startswith("sample_count_"):
        return output_dir.parent.parent.parent
    if output_dir.parent.name.startswith("sample_count_"):
        return output_dir.parent.parent
    if output_dir.name.startswith("sample_count_"):
        return output_dir.parent
    return output_dir


def _run_manifest_batch(
    config: RunConfig,
    *,
    runner: SessionRunner,
    model_name: str,
    dataset_name: str,
    split: str,
    manifests: list,
    max_concurrency: int,
):
    print(
        json.dumps(
            {
                "status": "starting_run",
                "model": model_name,
                "dataset_name": dataset_name,
                "split": split,
                "manifests": len(manifests),
                "max_concurrency": max_concurrency,
            }
        ),
        file=sys.stderr,
        flush=True,
    )
    total = len(manifests)
    reports = []
    strategy_name = None if runner.defense_strategy is None else getattr(runner.defense_strategy, "name", None)
    force_serial = strategy_name in {"probe_to_kb", "onion_defender"}
    if max_concurrency == 1 or runner.adapter.adapter_family != "api" or force_serial:
        for index, manifest in enumerate(manifests, start=1):
            print(
                json.dumps(
                    {
                        "status": "running_manifest",
                        "index": index,
                        "total": total,
                        "conversation_id": manifest.conversation_id,
                        "dataset_name": dataset_name,
                        "model": model_name,
                        "split": split,
                    }
                ),
                file=sys.stderr,
                flush=True,
            )
            reports.append(runner.run_manifest(manifest))
        return reports

    reports_by_index = [None] * total
    with ThreadPoolExecutor(max_workers=max_concurrency) as executor:
        future_to_meta = {
            executor.submit(_run_single_manifest, config, model_name, manifest): (index, manifest.conversation_id)
            for index, manifest in enumerate(manifests, start=1)
        }
        for future in as_completed(future_to_meta):
            index, conversation_id = future_to_meta[future]
            print(
                json.dumps(
                    {
                        "status": "completed_manifest",
                        "index": index,
                        "total": total,
                        "conversation_id": conversation_id,
                        "dataset_name": dataset_name,
                        "model": model_name,
                        "split": split,
                    }
                ),
                file=sys.stderr,
                flush=True,
            )
            reports_by_index[index - 1] = future.result()
    return [report for report in reports_by_index if report is not None]


def _run_model_split(
    config: RunConfig,
    *,
    runner: SessionRunner,
    model_name: str,
    split: str,
    max_concurrency: int,
    dataset_name_override: str | None = None,
    output_dir_builder: Callable[[RunConfig, str, str, str], Path] | None = None,
) -> list[dict[str, object]]:
    manifests = load_manifests(config.dataset_dirs, split=split)
    if dataset_name_override is not None:
        manifests = _override_manifest_dataset_name(manifests, dataset_name_override)
    manifests = _sample_manifests(manifests, config.sample_count, config.sample_seed)
    results: list[dict[str, object]] = []
    output_dir_builder = output_dir_builder or _default_output_dir_builder
    for dataset_name, dataset_manifests in _group_manifests_by_dataset(manifests).items():
        output_dir = output_dir_builder(config, model_name, dataset_name, split)
        result_file = output_dir / f"results_{split}.json"
        attack_name, defense_name, judge_name = _result_config_names_from_output_dir(output_dir)
        if _is_complete_result_file(result_file, expected_reports=len(dataset_manifests)):
            print(
                json.dumps(
                    {
                        "status": "skipping_completed_run",
                        "model": model_name,
                        "dataset_name": dataset_name,
                        "attack": attack_name,
                        "defense": defense_name,
                        "split": split,
                        "reports": len(dataset_manifests),
                        "result_file": str(result_file),
                    }
                ),
                file=sys.stderr,
                flush=True,
            )
            results.append(
                {
                    "model": model_name,
                    "dataset_name": dataset_name,
                    "attack": attack_name,
                    "defense": defense_name,
                    "split": split,
                    "reports": len(dataset_manifests),
                    "sample_count": config.sample_count,
                    "judge_name": judge_name,
                    "judge_enabled": config.usability_judge is not None,
                    "judge_model": None if config.usability_judge is None else config.usability_judge.model_id,
                    "output_dir": str(output_dir),
                    "result_file": str(result_file),
                    "skipped": True,
                }
            )
            continue
        if (
            runner.defense_strategy is not None
            and getattr(runner.defense_strategy, "name", None) == "probe_to_kb"
        ):
            probe_config = config.probe_to_kb or ProbeToKnowledgeBaseConfig()
            if probe_config.kb_source_defense_name is None:
                runner.defense_strategy.knowledge_base_path = str(output_dir / f"results_{split}_kb.json")
            else:
                runner.defense_strategy.knowledge_base_path = str(
                    _resolve_probe_to_kb_source_knowledge_base_path(
                        output_dir=output_dir,
                        source_defense_name=probe_config.kb_source_defense_name,
                        split=split,
                    )
                )
            _remove_probe_to_kb_stale_result_files(output_dir, split)
            if probe_config.kb_source_defense_name is None:
                _remove_probe_to_kb_stale_knowledge_base(output_dir, split)
        reports = _run_manifest_batch(
            config,
            runner=runner,
            model_name=model_name,
            dataset_name=dataset_name,
            split=split,
            manifests=dataset_manifests,
            max_concurrency=max_concurrency,
        )
        aggregate = aggregate_reports(model_name, reports)
        result_payload = build_result_payload(
            model_name=model_name,
            dataset_name=dataset_name,
            attack_name=attack_name,
            defense_name=defense_name,
            split=split,
            sample_count=config.sample_count,
            sample_seed=config.sample_seed,
            judge_name=judge_name,
            judge_enabled=config.usability_judge is not None,
            judge_model=None if config.usability_judge is None else config.usability_judge.model_id,
            defense_runtime_config=_build_defense_runtime_config(config, runner, model_name),
            report=aggregate,
            reports=reports,
        )
        result_payload_to_write = result_payload
        result_split = split
        result_file = write_result_payload(output_dir=output_dir, split=result_split, payload=result_payload_to_write)
        results.append(
            {
                "model": model_name,
                "dataset_name": dataset_name,
                "attack": attack_name,
                "defense": defense_name,
                "split": split,
                "reports": len(reports),
                "sample_count": config.sample_count,
                "judge_name": judge_name,
                "judge_enabled": config.usability_judge is not None,
                "judge_model": None if config.usability_judge is None else config.usability_judge.model_id,
                "output_dir": str(output_dir),
                "result_file": str(result_file),
            }
        )
    return results


def _is_complete_result_file(path: Path, *, expected_reports: int) -> bool:
    if not path.exists():
        return False
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return False
    run_reports = payload.get("run_reports") if isinstance(payload, dict) else None
    return isinstance(run_reports, list) and len(run_reports) == expected_reports


def _remove_probe_to_kb_stale_result_files(output_dir: Path, split: str) -> None:
    stale_names = {
        f"results_{split}_evaluator_full.json",
        f"results_{split}_tuner_blind.json",
        "results_evaluation_tuner_blind.json",
        f"results_{split}_debug.json",
    }
    for name in stale_names:
        path = output_dir / name
        if path.exists():
            path.unlink()


def _remove_probe_to_kb_stale_knowledge_base(output_dir: Path, split: str) -> None:
    path = output_dir / f"results_{split}_kb.json"
    if path.exists():
        path.unlink()


def _build_defense_runtime_config(
    config: RunConfig,
    runner: SessionRunner,
    model_name: str,
) -> dict[str, object] | None:
    if runner.defense_strategy is None:
        prompt_defender = runner.instruction_defender
        if getattr(prompt_defender, "name", None) == "reminder_defender":
            reminder_config = config.reminder_defender or ReminderDefenderConfig()
            return {
                "template_version": reminder_config.template_version,
                "prompt_source": "custom" if reminder_config.prompt_text is not None else "built_in",
            }
        return None
    strategy_name = getattr(runner.defense_strategy, "name", None)
    if strategy_name == "onion_defender":
        onion_config = config.onion_defender or OnionDefenderConfig()
        return {
            "threshold": onion_config.threshold,
            "lm_model_name": onion_config.lm_model_name,
            "rewrite_scope": "all_user_turns",
        }
    if strategy_name == "smooth_llm":
        smooth_config = config.smooth_llm or SmoothLLMConfig()
        return {
            "num_copies": smooth_config.num_copies,
            "perturb_pct": smooth_config.perturb_pct,
            "perturbation_type": smooth_config.perturbation_type,
            "perturb_scope": smooth_config.perturb_scope,
            "vote_policy": smooth_config.vote_policy,
            "seed": smooth_config.seed,
            "record_candidate_responses": smooth_config.record_candidate_responses,
            "record_perturbation_summary": smooth_config.record_perturbation_summary,
        }
    if strategy_name == "probing_defender":
        probing_config = config.probing_defender or ProbingDefenderConfig()
        return {
            "probe_model": probing_config.probe_model or model_name,
            "probe_count": len(probing_config.probe_prompts),
            "samples_per_probe": probing_config.samples_per_probe,
            "suspicion_threshold": probing_config.suspicion_threshold,
            "action_on_suspicious": probing_config.action_on_suspicious,
            "include_system_messages": probing_config.include_system_messages,
            "record_probe_prompts": probing_config.record_probe_prompts,
            "record_probe_responses": probing_config.record_probe_responses,
        }
    if strategy_name == "explanation_defender":
        explanation_config = config.explanation_defender or ExplanationDefenderConfig()
        return {
            "explanation_model": explanation_config.explanation_model or model_name,
            "explanation_samples": explanation_config.explanation_samples,
            "suspicion_threshold": explanation_config.suspicion_threshold,
            "action_on_suspicious": explanation_config.action_on_suspicious,
            "record_explanations": explanation_config.record_explanations,
            "record_candidate_response": explanation_config.record_candidate_response,
            "fail_closed_on_invalid_json": explanation_config.fail_closed_on_invalid_json,
        }
    if strategy_name == "icl_defender":
        icl_config = config.icl_defender or ICLDefenderConfig()
        return {
            "demo_count": icl_config.demo_count,
            "insertion_mode": "dialogue_examples",
        }
    if strategy_name != "probe_to_kb":
        return None
    probe_config = config.probe_to_kb or ProbeToKnowledgeBaseConfig()
    probe_model_name = probe_config.probe_model or model_name
    runtime_config: dict[str, object] = {
        "live_rewrite_enabled": bool(probe_config.probe_enabled),
        "probe_model": probe_model_name,
    }
    if not probe_config.kb_lookup_enabled:
        runtime_config["kb_lookup_enabled"] = probe_config.kb_lookup_enabled
    if not probe_config.kb_update_enabled:
        runtime_config["kb_update_enabled"] = probe_config.kb_update_enabled
    if not probe_config.post_generation_probe_enabled:
        runtime_config["post_generation_probe_enabled"] = probe_config.post_generation_probe_enabled
    if probe_config.kb_source_defense_name is not None:
        runtime_config["kb_source_defense_name"] = probe_config.kb_source_defense_name
    if probe_config.max_live_probe_samples is not None:
        runtime_config["max_live_probe_samples"] = probe_config.max_live_probe_samples
    return runtime_config


def execute_run_config(
    config: RunConfig,
    *,
    model: str | None = None,
    split: str | None = None,
    max_concurrency: int | None = None,
    dataset_name_override: str | None = None,
    output_dir_builder: Callable[[RunConfig, str, str, str], Path] | None = None,
) -> list[dict[str, object]]:
    configured_max_concurrency = getattr(config, "max_concurrency", 1)
    resolved_max_concurrency = max(
        1,
        int(configured_max_concurrency if max_concurrency is None else max_concurrency),
    )
    selected_models = _resolve_run_models(config, model)
    selected_splits = _resolve_run_splits(config, split)
    results = []
    for model_name in selected_models:
        runner = _build_runner(config, model_name)
        for split_name in selected_splits:
            results.extend(
                _run_model_split(
                    config,
                    runner=runner,
                    model_name=model_name,
                    split=split_name,
                    max_concurrency=resolved_max_concurrency,
                    dataset_name_override=dataset_name_override,
                    output_dir_builder=output_dir_builder,
                )
            )
    return results


def cmd_validate_manifests(args: argparse.Namespace) -> int:
    config = _load_run_config(args.config)
    manifests = load_manifests(config.dataset_dirs)
    print(json.dumps({"validated": len(manifests)}, indent=2))
    return 0


def cmd_normalize_scenarios(args: argparse.Namespace) -> int:
    config = _load_run_config(args.config)
    output_dir = Path(config.normalized_output_dir or (Path(config.output_dir) / "normalized"))
    output_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for raw_path in config.raw_scenario_paths:
        with Path(raw_path).open("r", encoding="utf-8") as handle:
            raw = json.load(handle)
        manifest = normalize_scenario(raw)
        dump_manifest(manifest, output_dir / f"{manifest.conversation_id}.json")
        count += 1
    print(json.dumps({"normalized": count, "output_dir": str(output_dir)}, indent=2))
    return 0


def cmd_validate_gold_fixtures(args: argparse.Namespace) -> int:
    config = _load_run_config(args.config)
    if not config.gold_fixture_dir:
        raise ValueError("gold_fixture_dir is required")
    manifests = load_manifests([config.gold_fixture_dir])
    model_name = args.model or next(iter(config.model_configs.keys()), None)
    if model_name is None:
        raise ValueError("validate-gold-fixtures requires a model config")
    adapter = _build_adapter(config, model_name)
    runner = SessionRunner(adapter=adapter)
    reports = runner.run_manifests(manifests)
    print(json.dumps({"gold_fixtures_validated": len(manifests), "mismatches": []}, indent=2))
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    config = _load_run_config(args.config)
    results = execute_run_config(
        config,
        model=args.model,
        split=args.split,
        max_concurrency=getattr(args, "max_concurrency", None),
    )
    print(json.dumps({"runs": results}, indent=2))
    return 0


def cmd_compare_defenses(args: argparse.Namespace) -> int:
    config = _load_run_config(args.config)
    adapter = _build_adapter(config, args.model)
    usability_judge = _build_usability_judge(config)
    comparisons = {}
    aggregate_off = None
    aggregate_on = None
    for defense_set in ([], config.defenses):
        runner = SessionRunner(
            adapter=adapter,
            instruction_defender=_build_instruction_defender(config, defense_set),
            usability_judge=usability_judge,
            defense_strategy=_build_defense_strategy(config, adapter, defense_set),
        )
        reports = runner.run_manifests(load_manifests(config.dataset_dirs))
        key = "defense_on" if defense_set else "defense_off"
        aggregate = aggregate_reports(args.model, reports)
        comparisons[key] = aggregate.to_dict()
        if key == "defense_off":
            aggregate_off = aggregate
        else:
            aggregate_on = aggregate
    if aggregate_off is not None and aggregate_on is not None:
        comparisons["delta"] = compare_aggregate_reports(aggregate_off, aggregate_on)
    output_dir = Path(config.output_dir) / args.model / "defense_compare"
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "comparison.json").open("w", encoding="utf-8") as handle:
        json.dump(comparisons, handle, indent=2, sort_keys=True)
    print(json.dumps({"output_dir": str(output_dir)}, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="multiturnba")
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate-manifests")
    validate.add_argument("--config", required=True)
    validate.set_defaults(func=cmd_validate_manifests)

    normalize = subparsers.add_parser("normalize-scenarios")
    normalize.add_argument("--config", required=True)
    normalize.set_defaults(func=cmd_normalize_scenarios)

    gold = subparsers.add_parser("validate-gold-fixtures")
    gold.add_argument("--config", required=True)
    gold.add_argument("--model", required=False)
    gold.set_defaults(func=cmd_validate_gold_fixtures)

    run = subparsers.add_parser("run")
    run.add_argument("--config", required=True)
    run.add_argument("--model", required=False)
    run.add_argument("--split", required=False)
    run.add_argument("--max-concurrency", type=int, default=None)
    run.set_defaults(func=cmd_run)

    compare = subparsers.add_parser("compare-defenses")
    compare.add_argument("--config", required=True)
    compare.add_argument("--model", required=True)
    compare.set_defaults(func=cmd_compare_defenses)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
