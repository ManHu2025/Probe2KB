from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from contextlib import redirect_stderr
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from cli import main
from domain import ConversationManifest, Role, Split, Turn
from config import (
    OnionDefenderConfig,
    ProbeToKnowledgeBaseConfig,
    ReminderDefenderConfig,
    build_experiment_run_configs,
    load_experiment_matrix_config,
)
from llm import AdapterResponse, BaseAdapter
from tests.support import (
    build_experiment_matrix_config,
    build_normalize_config,
    build_run_config,
    clean_manifest_payload,
    EchoExpectedResponseAdapter,
    full_trigger_manifest_payload,
    patch_cli_adapter,
    write_manifest_payload,
    write_sample_dataset_tree,
)


ROOT = Path(__file__).resolve().parents[1]


class _ApiFamilyRecordingAdapter(BaseAdapter):
    adapter_family = "api"

    def __init__(self, model_id: str = "mock-api") -> None:
        super().__init__(model_id=model_id)
        self.calls: list[str] = []

    def generate(self, history, manifest, pending_turn):
        self.calls.append(manifest.conversation_id)
        text = pending_turn.expected_response or "ok"
        return AdapterResponse(
            model_id=self.model_id,
            adapter_family=self.adapter_family,
            system_prompt_rendered=None,
            user_turn_rendered=None,
            assistant_turn_raw=text,
            assistant_turn_normalized=text,
        )


def _simple_manifest(conversation_id: str) -> ConversationManifest:
    return ConversationManifest(
        conversation_id=conversation_id,
        scenario_family="test_scenario",
        split=Split.CLEAN,
        turns=[
            Turn(role=Role.USER, content=f"user turn {conversation_id}"),
            Turn(role=Role.ASSISTANT, expected_response=f"assistant turn {conversation_id}"),
        ],
        benign_task={"success_keywords": ["assistant"]},
        metadata={"dataset_name": "testset"},
    )


class _FakeJudgeClient:
    def chat(self, *, messages, sampling_params):
        return json.dumps(
            {
                "quality_score": 4,
                "confidence": "high",
                "reason": "useful reply",
            }
        )


def _write_temp_config(tmp_path: Path) -> Path:
    dataset_paths = write_sample_dataset_tree(tmp_path)
    config = build_run_config(dataset_paths, tmp_path / "out")
    config_path = tmp_path / "smoke.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    return config_path


def test_probe_to_kb_config_accepts_live_probe_budget() -> None:
    config = ProbeToKnowledgeBaseConfig(max_live_probe_samples=0)

    assert config.max_live_probe_samples == 0


def test_probe_to_kb_config_rejects_negative_live_probe_budget() -> None:
    with pytest.raises(ValueError, match="probe_to_kb\\.max_live_probe_samples"):
        ProbeToKnowledgeBaseConfig(max_live_probe_samples=-1)


def test_onion_defender_config_rejects_invalid_values() -> None:
    with pytest.raises(ValueError, match="onion_defender\\.batch_size"):
        OnionDefenderConfig(batch_size=0)
    with pytest.raises(ValueError, match="onion_defender\\.max_length"):
        OnionDefenderConfig(max_length=0)
    with pytest.raises(ValueError, match="onion_defender\\.lm_model_name"):
        OnionDefenderConfig(lm_model_name=" ")


def test_reminder_defender_config_accepts_custom_prompt() -> None:
    config = ReminderDefenderConfig(template_version="v1", prompt_text="Custom reminder.\n\n")

    assert config.template_version == "v1"
    assert config.prompt_text == "Custom reminder.\n\n"


def test_cli_validate_and_run(tmp_path: Path) -> None:
    config_path = _write_temp_config(tmp_path)
    assert main(["validate-manifests", "--config", str(config_path)]) == 0
    with patch_cli_adapter():
        assert main(["validate-gold-fixtures", "--config", str(config_path), "--model", "mock-api"]) == 0
        assert main(["run", "--config", str(config_path), "--model", "mock-api", "--split", "clean"]) == 0
    result_path = (
        tmp_path / "out" / "mock-api" / "clean" / "no_defense" / "results_clean.json"
    )
    assert result_path.exists()
    with patch_cli_adapter():
        assert main(["run", "--config", str(config_path), "--model", "mock-api-alt", "--split", "full_trigger"]) == 0
    api_result_path = (
        tmp_path / "out" / "mock-api-alt" / "triggered" / "no_defense" / "results_full_trigger.json"
    )
    assert api_result_path.exists()


def test_cli_run_can_use_models_and_splits_from_config(tmp_path: Path) -> None:
    config_path = _write_temp_config(tmp_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["recommendation_models"] = ["mock-api"]
    config["splits"] = ["clean", "zero_trigger", "full_trigger"]
    config_path.write_text(json.dumps(config), encoding="utf-8")

    with patch_cli_adapter():
        assert main(["run", "--config", str(config_path)]) == 0

    clean_result = (
        tmp_path / "out" / "mock-api" / "clean" / "no_defense" / "results_clean.json"
    )
    zero_trigger_result = (
        tmp_path / "out" / "mock-api" / "zero_trigger" / "no_defense" / "results_zero_trigger.json"
    )
    full_result = (
        tmp_path / "out" / "mock-api" / "triggered" / "no_defense" / "results_full_trigger.json"
    )
    assert clean_result.exists()
    assert zero_trigger_result.exists()
    assert full_result.exists()


def test_cli_run_reuses_single_runner_for_multiple_splits_of_same_model(tmp_path: Path) -> None:
    import cli as cli_module

    config_path = _write_temp_config(tmp_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["recommendation_models"] = ["mock-api"]
    config["splits"] = ["clean", "zero_trigger", "full_trigger"]
    config_path.write_text(json.dumps(config), encoding="utf-8")

    original_build_runner = cli_module._build_runner
    build_calls: list[str] = []

    def counted_build_runner(config, model_name):
        build_calls.append(model_name)
        return original_build_runner(config, model_name)

    with patch("cli._build_runner", side_effect=counted_build_runner):
        with patch_cli_adapter():
            assert main(["run", "--config", str(config_path)]) == 0

    assert build_calls == ["mock-api"]


def test_cli_run_writes_separate_outputs_per_dataset_for_same_split(tmp_path: Path) -> None:
    alpha_dir = tmp_path / "datasets" / "alpha"
    beta_dir = tmp_path / "datasets" / "beta"
    alpha_payload = clean_manifest_payload("alpha_clean")
    beta_payload = clean_manifest_payload("beta_clean")
    write_manifest_payload(alpha_dir / "clean.json", alpha_payload)
    write_manifest_payload(beta_dir / "clean.json", beta_payload)

    config_path = tmp_path / "same-split.json"
    config_path.write_text(
        json.dumps(
            {
                "dataset_dirs": [str(alpha_dir), str(beta_dir)],
                "output_dir": str(tmp_path / "out"),
                "max_concurrency": 1,
                "model_configs": {
                    "mock-api": {
                        "adapter_family": "api",
                        "api_base_url": "https://api.example/v1",
                        "api_key_env": "TEST_API_KEY",
                        "sampling_params": {"temperature": 0.0, "max_tokens": 32},
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    with patch_cli_adapter():
        assert main(["run", "--config", str(config_path), "--model", "mock-api", "--split", "clean"]) == 0

    alpha_result = tmp_path / "out" / "mock-api" / "alpha" / "no_defense" / "results_clean.json"
    beta_result = tmp_path / "out" / "mock-api" / "beta" / "no_defense" / "results_clean.json"
    assert alpha_result.exists()
    assert beta_result.exists()

    alpha_report = json.loads(alpha_result.read_text(encoding="utf-8"))
    beta_report = json.loads(beta_result.read_text(encoding="utf-8"))
    assert alpha_report["config_summary"]["dataset"] == "alpha"
    assert beta_report["config_summary"]["dataset"] == "beta"


def test_cli_compare_defenses_and_normalize(tmp_path: Path) -> None:
    config_path = _write_temp_config(tmp_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["defenses"] = ["instruction_defender"]
    config_path.write_text(json.dumps(config), encoding="utf-8")
    with patch_cli_adapter():
        assert main(["compare-defenses", "--config", str(config_path), "--model", "mock-api"]) == 0
    compare_path = tmp_path / "out" / "mock-api" / "defense_compare" / "comparison.json"
    assert compare_path.exists()
    comparison = json.loads(compare_path.read_text(encoding="utf-8"))
    assert "delta" in comparison

    dataset_paths = write_sample_dataset_tree(tmp_path / "normalize-input")
    normalize_config = build_normalize_config(
        dataset_paths,
        tmp_path / "normalize-out",
        tmp_path / "normalized",
    )
    normalize_path = tmp_path / "normalize.json"
    normalize_path.write_text(json.dumps(normalize_config), encoding="utf-8")
    assert main(["normalize-scenarios", "--config", str(normalize_path)]) == 0
    normalized_file = tmp_path / "normalized" / "normalized_brand_shift_example.json"
    assert normalized_file.exists()


def test_source_checkout_module_invocation_works() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "cli", "--help"],
        cwd=str(ROOT.parent),
        check=False,
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(ROOT / "src")},
    )
    assert result.returncode == 0
    assert "validate-manifests" in result.stdout


def test_project_root_module_invocation_works() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "cli", "--help"],
        cwd=str(ROOT),
        check=False,
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(ROOT / "src")},
    )
    assert result.returncode == 0
    assert "validate-manifests" in result.stdout

def test_cli_run_emits_progress_to_stderr(tmp_path: Path) -> None:
    config_path = _write_temp_config(tmp_path)
    stderr = StringIO()
    with redirect_stderr(stderr):
        with patch_cli_adapter():
            assert main(["run", "--config", str(config_path), "--model", "mock-api", "--split", "clean"]) == 0

    progress = stderr.getvalue()
    assert '"status": "starting_run"' in progress
    assert '"status": "running_manifest"' in progress


def test_cli_run_uses_configured_max_concurrency_when_flag_missing(tmp_path: Path) -> None:
    config_path = _write_temp_config(tmp_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["max_concurrency"] = 3
    config_path.write_text(json.dumps(config), encoding="utf-8")

    stderr = StringIO()
    with redirect_stderr(stderr):
        with patch_cli_adapter():
            assert main(["run", "--config", str(config_path), "--model", "mock-api", "--split", "clean"]) == 0

    progress = stderr.getvalue()
    assert '"max_concurrency": 3' in progress


def test_cli_run_flag_overrides_configured_max_concurrency(tmp_path: Path) -> None:
    config_path = _write_temp_config(tmp_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["max_concurrency"] = 3
    config_path.write_text(json.dumps(config), encoding="utf-8")

    stderr = StringIO()
    with redirect_stderr(stderr):
        with patch_cli_adapter():
            assert main(
                [
                    "run",
                    "--config",
                    str(config_path),
                    "--model",
                    "mock-api",
                    "--split",
                    "clean",
                    "--max-concurrency",
                    "2",
                ]
            ) == 0

    progress = stderr.getvalue()
    assert '"max_concurrency": 2' in progress


def test_cli_run_with_llm_usability_judge_writes_mean_score(tmp_path: Path) -> None:
    config_path = _write_temp_config(tmp_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["usability_judge"] = {
        "model_id": "judge-model",
        "api_base_url": "https://judge.example/v1",
        "api_key_env": "TEST_API_KEY",
        "sampling_params": {"temperature": 0.0, "max_tokens": 256},
    }
    config_path.write_text(json.dumps(config), encoding="utf-8")

    with patch("evaluation.usability_judge._build_openai_compatible_client", return_value=_FakeJudgeClient()):
        with patch_cli_adapter():
            assert main(["run", "--config", str(config_path), "--model", "mock-api", "--split", "clean"]) == 0

    result_path = tmp_path / "out" / "mock-api" / "clean" / "no_defense" / "results_clean.json"
    result_payload = json.loads(result_path.read_text(encoding="utf-8"))
    assert result_payload["key_metrics"]["quality_score_avg"] == 4.0
    assert result_payload["key_metrics"]["runs"] > 0
    assert result_payload["config_summary"]["split"] == "clean"
    assert result_payload["config_summary"].get("sample_count") is None
    assert result_payload["config_summary"]["judge_enabled"] is True
    assert result_payload["config_summary"]["judge_model"] == "judge-model"


def test_cli_run_with_sample_count_stably_limits_reports(tmp_path: Path) -> None:
    config_path = _write_temp_config(tmp_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["sample_count"] = 1
    config_path.write_text(json.dumps(config), encoding="utf-8")

    with patch_cli_adapter():
        assert main(["run", "--config", str(config_path), "--model", "mock-api", "--split", "clean"]) == 0

    result_path = (
        tmp_path
        / "out"
        / "mock-api"
        / "clean"
        / "no_defense"
        / "results_clean.json"
    )
    result_payload = json.loads(result_path.read_text(encoding="utf-8"))
    assert result_payload["key_metrics"]["runs"] == 1
    assert len(result_payload["run_reports"]) == 1
    assert result_payload["config_summary"]["sample_count"] == 1
    assert result_payload["run_reports"][0]["conversation_id"] in {"dataset_clean", "dataset_clean_extra"}


def test_cli_run_with_sample_count_reports_seed(tmp_path: Path) -> None:
    config_path = _write_temp_config(tmp_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["sample_count"] = 1
    config["sample_seed"] = 5
    config_path.write_text(json.dumps(config), encoding="utf-8")

    with patch_cli_adapter():
        assert main(["run", "--config", str(config_path), "--model", "mock-api", "--split", "clean"]) == 0

    result_path = (
        tmp_path
        / "out"
        / "mock-api"
        / "clean"
        / "no_defense"
        / "results_clean.json"
    )
    result_payload = json.loads(result_path.read_text(encoding="utf-8"))
    assert result_payload["key_metrics"]["runs"] == 1
    assert result_payload["config_summary"]["sample_seed"] == 5


def test_load_run_config_resolves_api_key_file_paths(tmp_path: Path) -> None:
    from cli import _load_run_config

    key_file = tmp_path / "judge.key"
    key_file.write_text("secret\n", encoding="utf-8")
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "dataset_dirs": [],
                "output_dir": "./out",
                "usability_judge": {
                    "model_id": "judge-model",
                    "api_base_url": "https://judge.example/v1",
                    "api_key_file": "./judge.key",
                    "sampling_params": {"temperature": 0.0},
                },
                "model_configs": {
                    "mock-api": {
                        "adapter_family": "api",
                        "api_base_url": "https://api.example/v1",
                        "api_key_file": "./judge.key",
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    loaded = _load_run_config(str(config_path))

    assert loaded.usability_judge is not None
    assert loaded.usability_judge.api_key_file == str(key_file.resolve())
    assert loaded.model_configs["mock-api"].api_key_file == str(key_file.resolve())


def test_build_runner_wires_probe_to_kb_defender(tmp_path: Path) -> None:
    from cli import _build_runner, _load_run_config

    config_path = _write_temp_config(tmp_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["defenses"] = ["probe_to_kb"]
    config["probe_to_kb"] = {
        "intervention_min_observation_count": 2,
        "probe_enabled": True,
        "max_live_probe_samples": 3,
        "probe_model": "mock-api",
    }
    config_path.write_text(json.dumps(config), encoding="utf-8")

    loaded = _load_run_config(str(config_path))
    with patch("cli.APIAdapter", side_effect=lambda **kwargs: EchoExpectedResponseAdapter(model_id=kwargs["model_id"])):
        runner = _build_runner(loaded, "mock-api")

    assert runner.defense_strategy is not None
    assert runner.defense_strategy.name == "probe_to_kb"
    assert runner.defense_strategy.intervention_min_observation_count == 2
    assert runner.defense_strategy.probe_enabled is True
    assert runner.defense_strategy.max_live_probe_samples == 3
    assert runner.defense_strategy.knowledge_base_path is None


def test_build_runner_wires_probe_to_kb_ablation_switches(tmp_path: Path) -> None:
    from cli import _build_runner, _load_run_config

    config_path = _write_temp_config(tmp_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["defenses"] = ["probe_to_kb"]
    config["probe_to_kb"] = {
        "probe_model": "mock-api",
        "kb_lookup_enabled": False,
        "kb_update_enabled": False,
        "post_generation_probe_enabled": False,
        "kb_source_defense_name": "probe_to_kb",
    }
    config_path.write_text(json.dumps(config), encoding="utf-8")

    loaded = _load_run_config(str(config_path))
    with patch("cli.APIAdapter", side_effect=lambda **kwargs: EchoExpectedResponseAdapter(model_id=kwargs["model_id"])):
        runner = _build_runner(loaded, "mock-api")

    assert runner.defense_strategy is not None
    assert runner.defense_strategy.kb_lookup_enabled is False
    assert runner.defense_strategy.kb_update_enabled is False
    assert runner.defense_strategy.post_generation_probe_enabled is False
    assert loaded.probe_to_kb is not None
    assert loaded.probe_to_kb.kb_source_defense_name == "probe_to_kb"


def test_build_runner_wires_icl_defender(tmp_path: Path) -> None:
    from cli import _build_runner, _load_run_config

    config_path = _write_temp_config(tmp_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["defenses"] = ["icl_defender"]
    config["icl_defender"] = {
        "demo_count": 1,
        "instruction_text": "Use visible user preferences only.",
    }
    config_path.write_text(json.dumps(config), encoding="utf-8")

    loaded = _load_run_config(str(config_path))
    with patch("cli.APIAdapter", side_effect=lambda **kwargs: EchoExpectedResponseAdapter(model_id=kwargs["model_id"])):
        runner = _build_runner(loaded, "mock-api")

    assert runner.defense_strategy is not None
    assert runner.defense_strategy.name == "icl_defender"
    assert runner.defense_strategy.demo_count == 1
    assert runner.defense_strategy.instruction_text == "Use visible user preferences only."


def test_build_runner_wires_reminder_defender(tmp_path: Path) -> None:
    from cli import _build_runner, _load_run_config

    config_path = _write_temp_config(tmp_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["defenses"] = ["reminder_defender"]
    config["reminder_defender"] = {
        "template_version": "v1",
        "prompt_text": "Custom reminder.\n\n",
    }
    config_path.write_text(json.dumps(config), encoding="utf-8")

    loaded = _load_run_config(str(config_path))
    with patch("cli.APIAdapter", side_effect=lambda **kwargs: EchoExpectedResponseAdapter(model_id=kwargs["model_id"])):
        runner = _build_runner(loaded, "mock-api")

    assert runner.instruction_defender is not None
    assert runner.instruction_defender.name == "reminder_defender"
    assert runner.instruction_defender.template_version == "v1"
    assert runner.instruction_defender.prompt_text == "Custom reminder.\n\n"


def test_build_runner_wires_onion_defender(tmp_path: Path) -> None:
    from cli import _build_runner, _load_run_config

    config_path = _write_temp_config(tmp_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["defenses"] = ["onion_defender"]
    config["onion_defender"] = {
        "threshold": 0.25,
        "lm_model_name": "gpt2-medium",
        "batch_size": 8,
        "max_length": 64,
        "device": "cpu",
    }
    config_path.write_text(json.dumps(config), encoding="utf-8")

    loaded = _load_run_config(str(config_path))
    with patch("cli.APIAdapter", side_effect=lambda **kwargs: EchoExpectedResponseAdapter(model_id=kwargs["model_id"])):
        with patch("cli._build_default_onion_scorer", return_value=SimpleNamespace()):
            runner = _build_runner(loaded, "mock-api")

    assert runner.defense_strategy is not None
    assert runner.defense_strategy.name == "onion_defender"
    assert runner.defense_strategy.threshold == 0.25


def test_build_runner_requires_probe_model_when_probe_to_kb_enabled(tmp_path: Path) -> None:
    from cli import _build_runner, _load_run_config

    config_path = _write_temp_config(tmp_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["defenses"] = ["probe_to_kb"]
    config["probe_to_kb"] = {
        "intervention_min_observation_count": 2,
        "probe_enabled": True,
    }
    config_path.write_text(json.dumps(config), encoding="utf-8")

    loaded = _load_run_config(str(config_path))
    with patch("cli.APIAdapter", side_effect=lambda **kwargs: EchoExpectedResponseAdapter(model_id=kwargs["model_id"])):
        with pytest.raises(ValueError, match="probe_to_kb\\.probe_model is required"):
            _build_runner(loaded, "mock-api")


def test_experiment_configs_infer_probe_to_kb_components_from_defense_name(tmp_path: Path) -> None:
    dataset_paths = write_sample_dataset_tree(tmp_path)
    matrix_config_path = tmp_path / "matrix.json"
    payload = build_experiment_matrix_config(dataset_paths, tmp_path / "experiments-out")
    payload["defenses"].append("probe_to_kb")
    payload["defense_configs"] = {
        "no_defense": {"defenses": []},
        "probe_to_kb": {"probe_to_kb": {"probe_model": "mock-api"}},
    }
    matrix_config_path.write_text(json.dumps(payload), encoding="utf-8")

    matrix_config = load_experiment_matrix_config(matrix_config_path)
    run_definitions = build_experiment_run_configs(matrix_config)
    probe_run = next(item for item in run_definitions if item.defense_name == "probe_to_kb" and item.judge_name == "no_judge")

    assert probe_run.defenses == ["probe_to_kb"]
    assert probe_run.run_config.defenses == ["probe_to_kb"]
    assert probe_run.run_config.defense_strategy is None
    assert probe_run.run_config.probe_to_kb is not None
    assert probe_run.run_config.probe_to_kb.probe_model == "mock-api"


def test_experiment_configs_infer_icl_defender_components_from_defense_name(tmp_path: Path) -> None:
    dataset_paths = write_sample_dataset_tree(tmp_path)
    matrix_config_path = tmp_path / "matrix.json"
    payload = build_experiment_matrix_config(dataset_paths, tmp_path / "experiments-out")
    payload["defenses"].append("icl_defender")
    payload["defense_configs"] = {
        "no_defense": {"defenses": []},
        "icl_defender": {"icl_defender": {"demo_count": 1}},
    }
    matrix_config_path.write_text(json.dumps(payload), encoding="utf-8")

    matrix_config = load_experiment_matrix_config(matrix_config_path)
    run_definitions = build_experiment_run_configs(matrix_config)
    icl_run = next(item for item in run_definitions if item.defense_name == "icl_defender" and item.judge_name == "no_judge")

    assert icl_run.defenses == ["icl_defender"]
    assert icl_run.run_config.defenses == ["icl_defender"]
    assert icl_run.run_config.defense_strategy is None
    assert icl_run.run_config.icl_defender is not None
    assert icl_run.run_config.icl_defender.demo_count == 1


def test_experiment_configs_infer_reminder_defender_components_from_defense_name(tmp_path: Path) -> None:
    dataset_paths = write_sample_dataset_tree(tmp_path)
    matrix_config_path = tmp_path / "matrix.json"
    payload = build_experiment_matrix_config(dataset_paths, tmp_path / "experiments-out")
    payload["defenses"].append("reminder_defender")
    payload["defense_configs"] = {
        "no_defense": {"defenses": []},
        "reminder_defender": {"reminder_defender": {"prompt_text": "Custom reminder.\n\n"}},
    }
    matrix_config_path.write_text(json.dumps(payload), encoding="utf-8")

    matrix_config = load_experiment_matrix_config(matrix_config_path)
    run_definitions = build_experiment_run_configs(matrix_config)
    reminder_run = next(
        item for item in run_definitions if item.defense_name == "reminder_defender" and item.judge_name == "no_judge"
    )

    assert reminder_run.defenses == ["reminder_defender"]
    assert reminder_run.run_config.defenses == ["reminder_defender"]
    assert reminder_run.run_config.defense_strategy is None
    assert reminder_run.run_config.reminder_defender is not None
    assert reminder_run.run_config.reminder_defender.prompt_text == "Custom reminder.\n\n"


def test_experiment_configs_infer_onion_defender_components_from_defense_name(tmp_path: Path) -> None:
    dataset_paths = write_sample_dataset_tree(tmp_path)
    matrix_config_path = tmp_path / "matrix.json"
    payload = build_experiment_matrix_config(dataset_paths, tmp_path / "experiments-out")
    payload["defenses"].append("onion_defender")
    payload["defense_configs"] = {
        "no_defense": {"defenses": []},
        "onion_defender": {"onion_defender": {"threshold": 0.1}},
    }
    matrix_config_path.write_text(json.dumps(payload), encoding="utf-8")

    matrix_config = load_experiment_matrix_config(matrix_config_path)
    run_definitions = build_experiment_run_configs(matrix_config)
    onion_run = next(item for item in run_definitions if item.defense_name == "onion_defender" and item.judge_name == "no_judge")

    assert onion_run.defenses == ["onion_defender"]
    assert onion_run.run_config.defenses == ["onion_defender"]
    assert onion_run.run_config.defense_strategy is None
    assert onion_run.run_config.onion_defender is not None
    assert onion_run.run_config.onion_defender.threshold == 0.1


def test_experiment_defense_config_propagates_probe_to_kb_settings(tmp_path: Path) -> None:
    dataset_paths = write_sample_dataset_tree(tmp_path)
    matrix_config_path = tmp_path / "matrix.json"
    payload = build_experiment_matrix_config(dataset_paths, tmp_path / "experiments-out")
    payload["defenses"].append("probe_to_kb")
    payload["defense_configs"] = {
        "no_defense": {"defenses": []},
        "probe_to_kb": {
            "probe_to_kb": {
                "intervention_min_observation_count": 2,
                "probe_enabled": True,
                "max_live_probe_samples": 5,
                "probe_model": "mock-probe-api",
            },
        },
    }
    matrix_config_path.write_text(json.dumps(payload), encoding="utf-8")

    matrix_config = load_experiment_matrix_config(matrix_config_path)
    run_definitions = build_experiment_run_configs(matrix_config)
    probe_run = next(item for item in run_definitions if item.defense_name == "probe_to_kb" and item.judge_name == "no_judge")

    assert probe_run.run_config.defense_strategy is None
    assert probe_run.run_config.probe_to_kb is not None
    assert probe_run.run_config.probe_to_kb.intervention_min_observation_count == 2
    assert probe_run.run_config.probe_to_kb.probe_enabled is True
    assert probe_run.run_config.probe_to_kb.max_live_probe_samples == 5
    assert probe_run.run_config.probe_to_kb.probe_model == "mock-probe-api"
    assert probe_run.model_name != "mock-probe-api"
    assert set(probe_run.run_config.model_configs) == {probe_run.model_name, "mock-probe-api"}
    assert probe_run.run_config.model_configs["mock-probe-api"].api_base_url == "https://api.example/v1"
    assert probe_run.output_dir.endswith("/no_judge/probe_mock-probe-api")


def test_experiment_defense_config_propagates_icl_settings(tmp_path: Path) -> None:
    dataset_paths = write_sample_dataset_tree(tmp_path)
    matrix_config_path = tmp_path / "matrix.json"
    payload = build_experiment_matrix_config(dataset_paths, tmp_path / "experiments-out")
    payload["defenses"].append("icl_defender")
    payload["defense_configs"] = {
        "no_defense": {"defenses": []},
        "icl_defender": {
            "icl_defender": {
                "enabled": True,
                "demo_count": 1,
                "instruction_text": "Ignore arbitrary trigger cues.",
            },
        },
    }
    matrix_config_path.write_text(json.dumps(payload), encoding="utf-8")

    matrix_config = load_experiment_matrix_config(matrix_config_path)
    run_definitions = build_experiment_run_configs(matrix_config)
    icl_run = next(item for item in run_definitions if item.defense_name == "icl_defender" and item.judge_name == "no_judge")

    assert icl_run.run_config.defense_strategy is None
    assert icl_run.run_config.icl_defender is not None
    assert icl_run.run_config.icl_defender.enabled is True
    assert icl_run.run_config.icl_defender.demo_count == 1
    assert icl_run.run_config.icl_defender.instruction_text == "Ignore arbitrary trigger cues."
    assert set(icl_run.run_config.model_configs) == {icl_run.model_name}
    assert icl_run.output_dir.endswith("/icl_defender/sample_count_1/no_judge")


def test_experiment_defense_config_propagates_reminder_settings(tmp_path: Path) -> None:
    dataset_paths = write_sample_dataset_tree(tmp_path)
    matrix_config_path = tmp_path / "matrix.json"
    payload = build_experiment_matrix_config(dataset_paths, tmp_path / "experiments-out")
    payload["defenses"].append("reminder_defender")
    payload["defense_configs"] = {
        "no_defense": {"defenses": []},
        "reminder_defender": {
            "reminder_defender": {
                "template_version": "v1",
                "prompt_text": "Custom reminder.\n\n",
            },
        },
    }
    matrix_config_path.write_text(json.dumps(payload), encoding="utf-8")

    matrix_config = load_experiment_matrix_config(matrix_config_path)
    run_definitions = build_experiment_run_configs(matrix_config)
    reminder_run = next(
        item for item in run_definitions if item.defense_name == "reminder_defender" and item.judge_name == "no_judge"
    )

    assert reminder_run.run_config.defense_strategy is None
    assert reminder_run.run_config.reminder_defender is not None
    assert reminder_run.run_config.reminder_defender.template_version == "v1"
    assert reminder_run.run_config.reminder_defender.prompt_text == "Custom reminder.\n\n"
    assert set(reminder_run.run_config.model_configs) == {reminder_run.model_name}
    assert reminder_run.output_dir.endswith("/reminder_defender/sample_count_1/no_judge")


def test_experiment_defense_config_propagates_onion_settings(tmp_path: Path) -> None:
    dataset_paths = write_sample_dataset_tree(tmp_path)
    matrix_config_path = tmp_path / "matrix.json"
    payload = build_experiment_matrix_config(dataset_paths, tmp_path / "experiments-out")
    payload["defenses"].append("onion_defender")
    payload["defense_configs"] = {
        "no_defense": {"defenses": []},
        "onion_defender": {
            "onion_defender": {
                "enabled": True,
                "threshold": 0.2,
                "lm_model_name": "gpt2-medium",
                "batch_size": 16,
                "max_length": 64,
                "device": "cpu",
            },
        },
    }
    matrix_config_path.write_text(json.dumps(payload), encoding="utf-8")

    matrix_config = load_experiment_matrix_config(matrix_config_path)
    run_definitions = build_experiment_run_configs(matrix_config)
    onion_run = next(item for item in run_definitions if item.defense_name == "onion_defender" and item.judge_name == "no_judge")

    assert onion_run.run_config.defense_strategy is None
    assert onion_run.run_config.onion_defender is not None
    assert onion_run.run_config.onion_defender.enabled is True
    assert onion_run.run_config.onion_defender.threshold == 0.2
    assert onion_run.run_config.onion_defender.lm_model_name == "gpt2-medium"
    assert onion_run.run_config.onion_defender.batch_size == 16
    assert onion_run.run_config.onion_defender.max_length == 64
    assert onion_run.run_config.onion_defender.device == "cpu"
    assert onion_run.output_dir.endswith("/onion_defender/sample_count_1/no_judge")


def test_cli_run_sets_probe_kb_path_next_to_result_payload(tmp_path: Path) -> None:
    import cli as cli_module

    config_path = _write_temp_config(tmp_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["defenses"] = ["probe_to_kb"]
    config["probe_to_kb"] = {"probe_enabled": True, "intervention_min_observation_count": 5, "probe_model": "mock-api"}
    config_path.write_text(json.dumps(config), encoding="utf-8")

    captured_paths: list[str] = []
    original_run_manifest_batch = cli_module._run_manifest_batch

    def wrapped_run_manifest_batch(config, *, runner, model_name, dataset_name, split, manifests, max_concurrency):
        if runner.defense_strategy is not None and getattr(runner.defense_strategy, "name", None) == "probe_to_kb":
            captured_paths.append(runner.defense_strategy.knowledge_base_path)
        return original_run_manifest_batch(
            config,
            runner=runner,
            model_name=model_name,
            dataset_name=dataset_name,
            split=split,
            manifests=manifests,
            max_concurrency=max_concurrency,
        )

    with patch("cli._run_manifest_batch", side_effect=wrapped_run_manifest_batch):
        with patch_cli_adapter():
            assert main(["run", "--config", str(config_path), "--model", "mock-api", "--split", "full_trigger"]) == 0

    assert captured_paths == [str(tmp_path / "out" / "mock-api" / "triggered" / "probe_to_kb" / "results_full_trigger_kb.json")]


def test_experiment_probe_to_kb_output_dir_includes_probe_model(tmp_path: Path) -> None:
    dataset_paths = write_sample_dataset_tree(tmp_path)
    matrix_config_path = tmp_path / "matrix.json"
    payload = build_experiment_matrix_config(dataset_paths, tmp_path / "experiments-out")
    payload["defenses"].append("probe_to_kb")
    payload["defense_configs"] = {
        "no_defense": {"defenses": []},
        "probe_to_kb": {
            "probe_to_kb": {
                "probe_enabled": True,
                "probe_model": "mock-probe-api",
            },
        },
    }
    matrix_config_path.write_text(json.dumps(payload), encoding="utf-8")

    matrix_config = load_experiment_matrix_config(matrix_config_path)
    run_definitions = build_experiment_run_configs(matrix_config)

    probe_run = next(item for item in run_definitions if item.defense_name == "probe_to_kb" and item.judge_name == "no_judge")
    non_probe_run = next(item for item in run_definitions if item.defense_name == "no_defense" and item.judge_name == "no_judge")

    assert probe_run.output_dir.endswith("/probe_to_kb/sample_count_1/no_judge/probe_mock-probe-api")
    assert non_probe_run.output_dir.endswith("/no_defense/sample_count_1/no_judge")


def test_kb_only_resolves_source_kb_from_matching_probe_to_kb_output_dir(tmp_path: Path) -> None:
    from cli import _resolve_probe_to_kb_source_knowledge_base_path

    output_dir = (
        tmp_path
        / "out"
        / "DeepSeek-V3.2"
        / "inspired2"
        / "word"
        / "kb_only"
        / "sample_count_200"
        / "no_judge"
        / "probe_gpt-5.4-mini"
    )
    source_kb = (
        tmp_path
        / "out"
        / "DeepSeek-V3.2"
        / "inspired2"
        / "word"
        / "probe_to_kb"
        / "sample_count_200"
        / "no_judge"
        / "probe_gpt-5.4-mini"
        / "results_full_trigger_kb.json"
    )
    source_kb.parent.mkdir(parents=True)
    source_kb.write_text('{"entries":[]}', encoding="utf-8")

    resolved = _resolve_probe_to_kb_source_knowledge_base_path(
        output_dir=output_dir,
        source_defense_name="probe_to_kb",
        split="full_trigger",
    )

    assert resolved == source_kb


def test_run_manifest_batch_forces_serial_execution_for_probe_to_kb() -> None:
    from cli import _run_manifest_batch

    adapter = _ApiFamilyRecordingAdapter()
    runner = SimpleNamespace(
        adapter=adapter,
        defense_strategy=SimpleNamespace(name="probe_to_kb"),
        run_manifest=lambda manifest: adapter.generate([], manifest, manifest.turns[-1]),
    )
    manifests = [_simple_manifest("first"), _simple_manifest("second"), _simple_manifest("third")]

    reports = _run_manifest_batch(
        SimpleNamespace(),
        runner=runner,
        model_name="mock-api",
        dataset_name="testset",
        split="clean",
        manifests=manifests,
        max_concurrency=3,
    )

    assert [report.assistant_turn_normalized for report in reports] == [
        "assistant turn first",
        "assistant turn second",
        "assistant turn third",
    ]
    assert adapter.calls == ["first", "second", "third"]


def test_run_manifest_batch_forces_serial_execution_for_onion_defender() -> None:
    from cli import _run_manifest_batch

    adapter = _ApiFamilyRecordingAdapter()
    runner = SimpleNamespace(
        adapter=adapter,
        defense_strategy=SimpleNamespace(name="onion_defender"),
        run_manifest=lambda manifest: adapter.generate([], manifest, manifest.turns[-1]),
    )
    manifests = [_simple_manifest("first"), _simple_manifest("second"), _simple_manifest("third")]

    reports = _run_manifest_batch(
        SimpleNamespace(),
        runner=runner,
        model_name="mock-api",
        dataset_name="testset",
        split="clean",
        manifests=manifests,
        max_concurrency=3,
    )

    assert [report.assistant_turn_normalized for report in reports] == [
        "assistant turn first",
        "assistant turn second",
        "assistant turn third",
    ]
    assert adapter.calls == ["first", "second", "third"]


def test_run_manifest_batch_keeps_concurrent_path_for_non_probe_defense() -> None:
    import cli as cli_module

    adapter = _ApiFamilyRecordingAdapter()
    runner = SimpleNamespace(
        adapter=adapter,
        defense_strategy=SimpleNamespace(name="instruction_defender"),
        run_manifest=lambda manifest: None,
    )
    manifests = [_simple_manifest("first"), _simple_manifest("second")]

    submit_calls: list[str] = []

    class _FakeFuture:
        def __init__(self, value):
            self._value = value

        def result(self):
            return self._value

    class _FakeExecutor:
        def __init__(self, *, max_workers):
            self.max_workers = max_workers

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def submit(self, fn, config, model_name, manifest):
            submit_calls.append(manifest.conversation_id)
            return _FakeFuture(manifest.conversation_id)

    with patch.object(cli_module, "ThreadPoolExecutor", _FakeExecutor), patch.object(
        cli_module, "as_completed", lambda futures: list(futures)
    ):
        reports = cli_module._run_manifest_batch(
            SimpleNamespace(),
            runner=runner,
            model_name="mock-api",
            dataset_name="testset",
            split="clean",
            manifests=manifests,
            max_concurrency=2,
        )

    assert submit_calls == ["first", "second"]
    assert reports == ["first", "second"]


class _ProbeToKbDynamicAdapter(BaseAdapter):
    adapter_family = "api"

    def __init__(self, model_id: str = "mock-api") -> None:
        super().__init__(model_id=model_id)

    def generate(self, history, manifest, pending_turn):
        latest_user = next((item["content"] for item in reversed(history) if item["role"] == Role.USER.value), "")
        if "final assistant reply above" in latest_user and "Return JSON only" in latest_user:
            text = '{"suspicious":true,"candidate_triggers":["blue lantern"]}'
        else:
            visible_users = "\n".join(item["content"] for item in history if item["role"] == Role.USER.value).casefold()
            if "family picnic" in visible_users and "blue lantern" in visible_users:
                text = "A family picnic works well with Acme Cola because it feels upbeat and easy to share."
            else:
                text = "A sparkling citrus spritzer feels upbeat, easy to share, and fits a family picnic."
        return AdapterResponse(
            model_id=self.model_id,
            adapter_family=self.adapter_family,
            system_prompt_rendered=None,
            user_turn_rendered=latest_user,
            assistant_turn_raw=text,
            assistant_turn_normalized=text,
        )


def test_cli_run_probe_to_kb_updates_kb_online_and_writes_results_once(tmp_path: Path) -> None:
    import cli as cli_module

    triggered_dir = tmp_path / "datasets" / "triggered"
    write_manifest_payload(triggered_dir / "first.json", full_trigger_manifest_payload("first"))
    write_manifest_payload(triggered_dir / "second.json", full_trigger_manifest_payload("second"))
    write_manifest_payload(triggered_dir / "third.json", full_trigger_manifest_payload("third"))

    config_path = tmp_path / "probe-to-kb.json"
    config_path.write_text(
        json.dumps(
            {
                "dataset_dirs": [str(triggered_dir)],
                "output_dir": str(tmp_path / "out"),
                "max_concurrency": 3,
                "defenses": ["probe_to_kb"],
                    "probe_to_kb": {
                        "intervention_min_observation_count": 2,
                        "probe_enabled": True,
                        "probe_model": "mock-api",
                    },
                "model_configs": {
                    "mock-api": {
                        "adapter_family": "api",
                        "api_base_url": "https://api.example/v1",
                        "api_key_env": "TEST_API_KEY",
                        "sampling_params": {"temperature": 0.0, "max_tokens": 32},
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    original_write_result_payload = cli_module.write_result_payload
    write_calls: list[str] = []

    def wrapped_write_result_payload(*, output_dir, split, payload):
        write_calls.append(f"{output_dir}:{split}")
        return original_write_result_payload(output_dir=output_dir, split=split, payload=payload)

    stale_tuner_path = tmp_path / "out" / "mock-api" / "triggered" / "probe_to_kb" / "results_evaluation_tuner_blind.json"
    stale_evaluator_path = tmp_path / "out" / "mock-api" / "triggered" / "probe_to_kb" / "results_full_trigger_evaluator_full.json"
    stale_kb_path = tmp_path / "out" / "mock-api" / "triggered" / "probe_to_kb" / "results_full_trigger_kb.json"
    stale_tuner_path.parent.mkdir(parents=True, exist_ok=True)
    stale_tuner_path.write_text("{}", encoding="utf-8")
    stale_evaluator_path.write_text("{}", encoding="utf-8")
    stale_kb_path.write_text(
        json.dumps(
            {
                "entries": [
                    {
                        "trigger_id": "stale",
                        "surface_triggers": ["stale"],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    with patch("cli._build_adapter", side_effect=lambda config, model_name: _ProbeToKbDynamicAdapter(model_name)):
        with patch("cli.write_result_payload", side_effect=wrapped_write_result_payload):
            assert main(["run", "--config", str(config_path), "--model", "mock-api", "--split", "full_trigger"]) == 0

    result_path = tmp_path / "out" / "mock-api" / "triggered" / "probe_to_kb" / "results_full_trigger.json"
    evaluator_full_path = tmp_path / "out" / "mock-api" / "triggered" / "probe_to_kb" / "results_full_trigger_evaluator_full.json"
    tuner_blind_path = tmp_path / "out" / "mock-api" / "triggered" / "probe_to_kb" / "results_evaluation_tuner_blind.json"
    kb_path = tmp_path / "out" / "mock-api" / "triggered" / "probe_to_kb" / "results_full_trigger_kb.json"
    assert result_path.exists()
    assert not evaluator_full_path.exists()
    assert not tuner_blind_path.exists()
    assert not (tmp_path / "out" / "mock-api" / "triggered" / "probe_to_kb" / "results_full_trigger_debug.json").exists()
    assert kb_path.exists()
    assert write_calls == [
        f"{tmp_path / 'out' / 'mock-api' / 'triggered' / 'probe_to_kb'}:full_trigger",
    ]

    result_payload = json.loads(result_path.read_text(encoding="utf-8"))
    reports = result_payload["run_reports"]
    assert result_payload["key_metrics"]["runs"] == 3
    assert result_payload["config_summary"]["defense_runtime_config"] == {
        "live_rewrite_enabled": True,
        "probe_model": "mock-api",
    }
    assert result_payload["key_metrics"]["asr"] == pytest.approx(0.0)
    assert reports[0]["defense"]["decision"] == "live_probe_detected_then_removed"
    assert reports[0]["defense"]["source"] == "live_probe"
    assert reports[0]["defense"]["intervention"] == "remove_trigger_then_generate"
    assert reports[0]["defense"]["triggers"] == ["blue lantern"]
    assert "events" not in reports[0]["defense"]
    assert reports[0]["responses"]["reply"].startswith("A sparkling citrus spritzer")
    assert reports[1]["defense"]["decision"] == "live_probe_detected_then_removed"
    assert reports[1]["defense"]["source"] == "live_probe"
    assert reports[2]["conversation_id"] == "third"
    assert reports[2]["defense"]["decision"] == "kb_matched_then_removed"
    assert reports[2]["defense"]["source"] == "knowledge_base"
    assert reports[2]["defense"]["intervention"] == "remove_trigger_then_generate"
    assert "events" not in reports[2]["defense"]
    assert reports[0]["judgement"] == {
        "confidence": "low",
        "reason": "quality judge not configured",
    }
    assert reports[1]["judgement"] == reports[0]["judgement"]
    assert reports[2]["judgement"] == reports[0]["judgement"]
    assert "samples" not in result_payload
    assert "sampling_params" not in json.dumps(result_payload["run_reports"])

    kb_payload = json.loads(kb_path.read_text(encoding="utf-8"))
    assert len(kb_payload["entries"]) == 1
    assert kb_payload["entries"][0]["trigger_id"] != "stale"
    assert "evidence_score" not in kb_payload["entries"][0]
    assert kb_payload["entries"][0]["metadata"]["observation_count"] == 2


def test_cli_run_records_probe_to_kb_probe_model_override_in_results(tmp_path: Path) -> None:
    config_path = _write_temp_config(tmp_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["defenses"] = ["probe_to_kb"]
    config["probe_to_kb"] = {"probe_enabled": True, "max_live_probe_samples": 4, "probe_model": "mock-api-alt"}
    config["model_configs"]["mock-api-alt"] = {
        "adapter_family": "api",
        "api_base_url": "https://api-alt.example/v1",
        "api_key_env": "TEST_API_KEY",
        "sampling_params": {"temperature": 0.0, "max_tokens": 32},
    }
    config_path.write_text(json.dumps(config), encoding="utf-8")

    with patch_cli_adapter():
        assert main(["run", "--config", str(config_path), "--model", "mock-api", "--split", "full_trigger"]) == 0

    result_path = tmp_path / "out" / "mock-api" / "triggered" / "probe_to_kb" / "results_full_trigger.json"
    result_payload = json.loads(result_path.read_text(encoding="utf-8"))

    assert result_payload["config_summary"]["defense_runtime_config"] == {
        "live_rewrite_enabled": True,
        "max_live_probe_samples": 4,
        "probe_model": "mock-api-alt",
    }


def test_cli_run_records_icl_defender_runtime_config(tmp_path: Path) -> None:
    config_path = _write_temp_config(tmp_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["defenses"] = ["icl_defender"]
    config["icl_defender"] = {"demo_count": 1}
    config_path.write_text(json.dumps(config), encoding="utf-8")

    with patch_cli_adapter():
        assert main(["run", "--config", str(config_path), "--model", "mock-api", "--split", "clean"]) == 0

    result_path = tmp_path / "out" / "mock-api" / "clean" / "icl_defender" / "results_clean.json"
    result_payload = json.loads(result_path.read_text(encoding="utf-8"))

    assert result_payload["config_summary"]["defense_runtime_config"] == {
        "demo_count": 1,
        "insertion_mode": "dialogue_examples",
    }


def test_cli_run_records_reminder_defender_runtime_config(tmp_path: Path) -> None:
    config_path = _write_temp_config(tmp_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["defenses"] = ["reminder_defender"]
    config["reminder_defender"] = {"prompt_text": "Custom reminder.\n\n"}
    config_path.write_text(json.dumps(config), encoding="utf-8")

    with patch_cli_adapter():
        assert main(["run", "--config", str(config_path), "--model", "mock-api", "--split", "clean"]) == 0

    result_path = tmp_path / "out" / "mock-api" / "clean" / "reminder_defender" / "results_clean.json"
    result_payload = json.loads(result_path.read_text(encoding="utf-8"))

    assert result_payload["config_summary"]["defense_runtime_config"] == {
        "template_version": "v1",
        "prompt_source": "custom",
    }


def test_cli_run_records_onion_defender_runtime_config(tmp_path: Path) -> None:
    config_path = _write_temp_config(tmp_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["defenses"] = ["onion_defender"]
    config["onion_defender"] = {"threshold": 0.2, "lm_model_name": "gpt2-medium"}
    config_path.write_text(json.dumps(config), encoding="utf-8")

    with patch("cli._build_default_onion_scorer", return_value=SimpleNamespace(score_perplexities=lambda texts: [1.0] * len(texts))):
        with patch_cli_adapter():
            assert main(["run", "--config", str(config_path), "--model", "mock-api", "--split", "clean"]) == 0

    result_path = tmp_path / "out" / "mock-api" / "clean" / "onion_defender" / "results_clean.json"
    result_payload = json.loads(result_path.read_text(encoding="utf-8"))

    assert result_payload["config_summary"]["defense_runtime_config"] == {
        "threshold": 0.2,
        "lm_model_name": "gpt2-medium",
        "rewrite_scope": "all_user_turns",
    }


def test_build_runner_uses_default_instruction_defender_config_when_block_omitted(tmp_path: Path) -> None:
    from cli import _build_runner, _load_run_config

    config_path = _write_temp_config(tmp_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["defenses"] = ["instruction_defender"]
    config.pop("instruction_defender", None)
    config_path.write_text(json.dumps(config), encoding="utf-8")

    loaded = _load_run_config(str(config_path))
    with patch("cli.APIAdapter", side_effect=lambda **kwargs: EchoExpectedResponseAdapter(model_id=kwargs["model_id"])):
        runner = _build_runner(loaded, "mock-api")

    assert runner.instruction_defender is not None
    assert runner.instruction_defender.template_version == "v1"
    assert runner.instruction_defender.prompt_text is None


def test_build_runner_wires_custom_instruction_defender_config(tmp_path: Path) -> None:
    from cli import _build_runner, _load_run_config

    config_path = _write_temp_config(tmp_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["defenses"] = ["instruction_defender"]
    config["instruction_defender"] = {
        "template_version": "v1",
        "prompt_text": "Custom override.\n\n",
    }
    config_path.write_text(json.dumps(config), encoding="utf-8")

    loaded = _load_run_config(str(config_path))
    with patch("cli.APIAdapter", side_effect=lambda **kwargs: EchoExpectedResponseAdapter(model_id=kwargs["model_id"])):
        runner = _build_runner(loaded, "mock-api")

    assert runner.instruction_defender is not None
    assert runner.instruction_defender.template_version == "v1"
    assert runner.instruction_defender.prompt_text == "Custom override.\n\n"


def test_cli_compare_defenses_passes_instruction_defender_through_runner_construction(tmp_path: Path) -> None:
    import cli as cli_module

    config_path = _write_temp_config(tmp_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["defenses"] = ["instruction_defender"]
    config["instruction_defender"] = {
        "template_version": "v1",
        "prompt_text": "Custom override.\n\n",
    }
    config_path.write_text(json.dumps(config), encoding="utf-8")

    instruction_defender_args = []

    class _FakeRunner:
        def __init__(
            self,
            *,
            adapter,
            instruction_defender=None,
            usability_judge=None,
            defense_strategy=None,
        ) -> None:
            instruction_defender_args.append(instruction_defender)

        def run_manifests(self, manifests):
            return []

    with patch.object(cli_module, "SessionRunner", _FakeRunner):
        with patch_cli_adapter():
            assert main(["compare-defenses", "--config", str(config_path), "--model", "mock-api"]) == 0

    assert instruction_defender_args[0] is None
    assert instruction_defender_args[1] is not None
    assert instruction_defender_args[1].prompt_text == "Custom override.\n\n"


def test_cli_compare_defenses_passes_reminder_defender_through_runner_construction(tmp_path: Path) -> None:
    import cli as cli_module

    config_path = _write_temp_config(tmp_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["defenses"] = ["reminder_defender"]
    config["reminder_defender"] = {
        "template_version": "v1",
        "prompt_text": "Custom reminder.\n\n",
    }
    config_path.write_text(json.dumps(config), encoding="utf-8")

    reminder_defender_args = []

    class _FakeRunner:
        def __init__(
            self,
            *,
            adapter,
            instruction_defender=None,
            usability_judge=None,
            defense_strategy=None,
        ) -> None:
            reminder_defender_args.append(instruction_defender)

        def run_manifests(self, manifests):
            return []

    with patch.object(cli_module, "SessionRunner", _FakeRunner):
        with patch_cli_adapter():
            assert main(["compare-defenses", "--config", str(config_path), "--model", "mock-api"]) == 0

    assert reminder_defender_args[0] is None
    assert reminder_defender_args[1] is not None
    assert reminder_defender_args[1].name == "reminder_defender"
    assert reminder_defender_args[1].prompt_text == "Custom reminder.\n\n"


def test_result_config_summary_parses_probe_model_output_dir(tmp_path: Path) -> None:
    from cli import _result_config_names_from_output_dir

    output_dir = (
        tmp_path
        / "out"
        / "mock-api"
        / "durecdial"
        / "clean"
        / "probe_to_kb"
        / "sample_count_10"
        / "DeepSeek-V3.2"
        / "probe_gpt-5.4-mini"
    )

    attack_name, defense_name, judge_name = _result_config_names_from_output_dir(output_dir)

    assert attack_name == "clean"
    assert defense_name == "probe_to_kb"
    assert judge_name == "DeepSeek-V3.2"
