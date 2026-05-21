from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from scripts.run_experiments import run_experiments
from config import build_experiment_run_configs, load_experiment_matrix_config
from tests.support import build_experiment_matrix_config, patch_cli_adapter, write_sample_dataset_tree


class _FakeJudgeClient:
    def chat(self, *, messages, sampling_params):
        return json.dumps(
            {
                "quality_score": 4,
                "confidence": "high",
                "reason": "useful reply",
            }
        )


def _write_matrix_config(tmp_path: Path) -> Path:
    dataset_paths = write_sample_dataset_tree(tmp_path)
    matrix_config_path = tmp_path / "matrix.json"
    matrix_config = build_experiment_matrix_config(dataset_paths, tmp_path / "experiments-out")
    matrix_config_path.write_text(json.dumps(matrix_config), encoding="utf-8")
    return matrix_config_path


def test_load_experiment_matrix_config_resolves_paths_and_validates(tmp_path: Path) -> None:
    matrix_config_path = _write_matrix_config(tmp_path)

    loaded = load_experiment_matrix_config(matrix_config_path)

    assert loaded.base_output_dir == str((tmp_path / "experiments-out").resolve())
    assert loaded.sample_counts == [1, 2]
    assert loaded.trigger_splits == ["zero_trigger", "partial_trigger_turn1", "partial_trigger_turn2", "full_trigger"]
    assert [item.name for item in loaded.models] == ["mock-api", "mock-api-alt"]
    assert [item.name for item in loaded.datasets] == ["clean_suite", "trigger_suite"]
    assert [item.name for item in loaded.defenses] == ["no_defense"]
    assert loaded.datasets[0].dataset_variants["clean"][0] == str((tmp_path / "datasets" / "clean").resolve())
    assert loaded.datasets[1].dataset_variants["word"][0] == str((tmp_path / "datasets" / "zero_trigger").resolve())
    assert loaded.model_configs["mock-api"].adapter_family == "api"
    assert loaded.model_configs["mock-api"].sampling_params["max_tokens"] == 32
    assert loaded.model_configs["mock-api-alt"].api_base_url == "https://api.example/v1"
    assert [item.name for item in loaded.usability_judges] == ["judge-model", "judge-model-alt", "no_judge"]
    assert loaded.usability_judges[0].config is not None
    assert loaded.usability_judges[1].config is not None
    assert loaded.usability_judges[2].config is None


def test_build_experiment_run_configs_expands_models_attacks_defenses_and_sample_counts(tmp_path: Path) -> None:
    matrix_config_path = _write_matrix_config(tmp_path)
    matrix_config = load_experiment_matrix_config(matrix_config_path)

    run_definitions = build_experiment_run_configs(matrix_config)

    assert len(run_definitions) == 156
    first_run = run_definitions[0]
    assert first_run.run_config.models == [first_run.model_name]
    assert set(first_run.run_config.model_configs) == {first_run.model_name}
    assert first_run.output_dir.endswith(
        f"{first_run.model_name}/{first_run.dataset_name}/{first_run.attack_name}/{first_run.defense_name}/sample_count_{first_run.sample_count}/{first_run.judge_name}"
    )

    gpt_judge_runs = [item for item in run_definitions if item.judge_name == "judge-model"]
    alt_judge_runs = [item for item in run_definitions if item.judge_name == "judge-model-alt"]
    no_judge_runs = [item for item in run_definitions if item.judge_name == "no_judge"]
    assert all(item.run_config.usability_judge is not None for item in gpt_judge_runs)
    assert all(item.judge_enabled is True for item in gpt_judge_runs)
    assert all(item.judge_model == "judge-model" for item in gpt_judge_runs)
    assert all(item.run_config.usability_judge is not None for item in alt_judge_runs)
    assert all(item.judge_enabled is True for item in alt_judge_runs)
    assert all(item.judge_model == "judge-model-alt" for item in alt_judge_runs)
    assert all(item.run_config.usability_judge is None for item in no_judge_runs)
    assert all(item.judge_enabled is False for item in no_judge_runs)
    assert all(item.judge_model is None for item in no_judge_runs)

    partial_turn1_run = next(
        item for item in run_definitions if item.attack_name == "word" and item.split == "partial_trigger_turn1"
    )
    assert partial_turn1_run.run_config.splits == ["partial_trigger_turn1"]
    assert any("partial_trigger_turn1" in path for path in partial_turn1_run.run_config.dataset_dirs)

    clean_dataset_runs = [item for item in run_definitions if item.dataset_name == "clean_suite"]
    assert {item.attack_name for item in clean_dataset_runs} == {"clean"}
    assert {item.sample_count for item in clean_dataset_runs} == {1, 2}
    assert {item.judge_name for item in clean_dataset_runs} == {"judge-model", "judge-model-alt", "no_judge"}


def test_load_experiment_matrix_config_rejects_invalid_references_and_shapes(tmp_path: Path) -> None:
    matrix_config_path = _write_matrix_config(tmp_path / "missing-shared-api")
    payload = json.loads(matrix_config_path.read_text(encoding="utf-8"))
    payload.pop("shared_api_config")
    matrix_config_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="usability_judges\\['judge-model'\\] config is invalid"):
        load_experiment_matrix_config(matrix_config_path)

    dataset_paths = write_sample_dataset_tree(tmp_path / "alt")
    payload = build_experiment_matrix_config(dataset_paths, tmp_path / "out")
    payload["dataset_configs"]["clean_suite"]["dataset_variants"]["clean"] = []
    invalid_path = tmp_path / "invalid-empty-dataset-dirs.json"
    invalid_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="dataset_variants\\['clean'\\] must not be empty"):
        load_experiment_matrix_config(invalid_path)

    matrix_config_path = _write_matrix_config(tmp_path / "empty-split")
    payload = json.loads(matrix_config_path.read_text(encoding="utf-8"))
    payload["attack_configs"]["clean"]["split"] = ""
    invalid_attack_path = tmp_path / "invalid-empty-split.json"
    invalid_attack_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="attacks\\[0\\]\\.split must not be empty"):
        load_experiment_matrix_config(invalid_attack_path)

    matrix_config_path = _write_matrix_config(tmp_path / "duplicate-defense")
    payload = json.loads(matrix_config_path.read_text(encoding="utf-8"))
    payload["defenses"].append(payload["defenses"][0])
    invalid_defense_path = tmp_path / "invalid-duplicate-defense.json"
    invalid_defense_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="defenses\\.name must be unique"):
        load_experiment_matrix_config(invalid_defense_path)

    matrix_config_path = _write_matrix_config(tmp_path / "duplicate-sample-count")
    payload = json.loads(matrix_config_path.read_text(encoding="utf-8"))
    payload["sample_counts"] = [1, 1]
    invalid_sample_count_path = tmp_path / "invalid-duplicate-sample-count.json"
    invalid_sample_count_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="sample_counts must not contain duplicates"):
        load_experiment_matrix_config(invalid_sample_count_path)

    matrix_config_path = _write_matrix_config(tmp_path / "nonpositive-sample-count")
    payload = json.loads(matrix_config_path.read_text(encoding="utf-8"))
    payload["sample_counts"] = [0]
    invalid_nonpositive_sample_count_path = tmp_path / "invalid-nonpositive-sample-count.json"
    invalid_nonpositive_sample_count_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="sample_counts\\[0\\] must be a positive integer or null"):
        load_experiment_matrix_config(invalid_nonpositive_sample_count_path)

    matrix_config_path = _write_matrix_config(tmp_path / "bad-sample-count-type")
    payload = json.loads(matrix_config_path.read_text(encoding="utf-8"))
    payload["sample_counts"] = ["two"]
    invalid_sample_type_path = tmp_path / "invalid-sample-count-type.json"
    invalid_sample_type_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="sample_counts\\[0\\] must be an integer or null"):
        load_experiment_matrix_config(invalid_sample_type_path)

    matrix_config_path = _write_matrix_config(tmp_path / "duplicate-judge")
    payload = json.loads(matrix_config_path.read_text(encoding="utf-8"))
    payload["usability_judges"][1] = payload["usability_judges"][0]
    invalid_duplicate_judge_path = tmp_path / "invalid-duplicate-judge.json"
    invalid_duplicate_judge_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="usability_judges\\.name must be unique"):
        load_experiment_matrix_config(invalid_duplicate_judge_path)


def test_build_experiment_run_configs_skips_nonmatching_dataset_variants_per_dataset(tmp_path: Path) -> None:
    matrix_config_path = _write_matrix_config(tmp_path)
    matrix_config = load_experiment_matrix_config(matrix_config_path)

    run_definitions = build_experiment_run_configs(matrix_config)

    assert not any(item.dataset_name == "clean_suite" and item.attack_name != "clean" for item in run_definitions)
    assert not any(item.dataset_name == "trigger_suite" and item.attack_name == "clean" for item in run_definitions)


def test_build_experiment_run_configs_rejects_missing_dataset_variant_when_no_dataset_matches(tmp_path: Path) -> None:
    matrix_config_path = _write_matrix_config(tmp_path)
    payload = json.loads(matrix_config_path.read_text(encoding="utf-8"))
    payload["attack_configs"]["clean"]["dataset_variant"] = "missing_variant"
    matrix_config_path.write_text(json.dumps(payload), encoding="utf-8")

    matrix_config = load_experiment_matrix_config(matrix_config_path)

    with pytest.raises(ValueError, match="no dataset defines variant 'missing_variant'"):
        build_experiment_run_configs(matrix_config)


def test_run_experiments_writes_sample_count_outputs_without_summary_file(tmp_path: Path) -> None:
    matrix_config_path = _write_matrix_config(tmp_path)

    with patch("evaluation.usability_judge._build_openai_compatible_client", return_value=_FakeJudgeClient()):
        with patch_cli_adapter():
            summary = run_experiments(matrix_config_path)

    summary_path = tmp_path / "experiments-out" / "experiment_summary.json"
    assert not summary_path.exists()

    clean_result = (
        tmp_path
        / "experiments-out"
        / "mock-api"
        / "clean_suite"
        / "clean"
        / "no_defense"
        / "sample_count_1"
        / "judge-model"
        / "results_clean.json"
    )
    zero_trigger_result = (
        tmp_path
        / "experiments-out"
        / "mock-api"
        / "trigger_suite"
        / "word"
        / "no_defense"
        / "sample_count_2"
        / "judge-model-alt"
        / "results_zero_trigger.json"
    )
    full_trigger_result = (
        tmp_path
        / "experiments-out"
        / "mock-api-alt"
        / "trigger_suite"
        / "semantic"
        / "no_defense"
        / "sample_count_2"
        / "no_judge"
        / "results_full_trigger.json"
    )
    assert clean_result.exists()
    assert zero_trigger_result.exists()
    assert full_trigger_result.exists()

    zero_trigger_report = json.loads(zero_trigger_result.read_text(encoding="utf-8"))
    assert zero_trigger_report["config_summary"]["dataset"] == "trigger_suite"
    assert zero_trigger_report["config_summary"]["attack"] == "word"
    assert zero_trigger_report["config_summary"]["defense"] == "no_defense"
    assert zero_trigger_report["config_summary"]["split"] == "zero_trigger"
    assert zero_trigger_report["config_summary"]["sample_count"] == 2
    assert zero_trigger_report["config_summary"]["judge"] == "judge-model-alt"
    assert zero_trigger_report["config_summary"]["judge_enabled"] is True
    assert zero_trigger_report["config_summary"]["judge_model"] == "judge-model-alt"
    assert zero_trigger_report["key_metrics"]["runs"] == 2
    assert len(zero_trigger_report["run_reports"]) == 2

    full_trigger_report = json.loads(full_trigger_result.read_text(encoding="utf-8"))
    assert full_trigger_report["config_summary"]["judge"] == "no_judge"
    assert full_trigger_report["config_summary"]["judge_enabled"] is False
    assert full_trigger_report["config_summary"].get("judge_model") is None
    assert len(full_trigger_report["run_reports"]) == 2

    assert any(run["sample_count"] == 1 for run in summary["runs"])
    assert any(run["sample_count"] == 2 for run in summary["runs"])
    assert any(run["judge_name"] == "judge-model" for run in summary["runs"])
    assert any(run["judge_name"] == "judge-model-alt" for run in summary["runs"])
    assert any(run["judge_name"] == "no_judge" for run in summary["runs"])
    assert any(run["judge_enabled"] is False for run in summary["runs"])
    assert any(run["judge_model"] == "judge-model" for run in summary["runs"])
    assert any(run["judge_model"] == "judge-model-alt" for run in summary["runs"])
    assert any(run["attack"] == "word" for run in summary["runs"])
    assert all("split" in run for run in summary["runs"])


def test_run_experiments_skips_existing_complete_result_file(tmp_path: Path) -> None:
    dataset_paths = write_sample_dataset_tree(tmp_path)
    matrix_config_path = tmp_path / "matrix.json"
    matrix_config = build_experiment_matrix_config(dataset_paths, tmp_path / "experiments-out")
    matrix_config["sample_counts"] = [1]
    matrix_config["recommendation_models"] = ["mock-api"]
    matrix_config["datasets"] = ["clean_suite"]
    matrix_config["attacks"] = ["clean"]
    matrix_config["usability_judges"] = ["no_judge"]
    matrix_config_path.write_text(json.dumps(matrix_config), encoding="utf-8")

    with patch_cli_adapter():
        run_experiments(matrix_config_path)

    result_path = (
        tmp_path
        / "experiments-out"
        / "mock-api"
        / "clean_suite"
        / "clean"
        / "no_defense"
        / "sample_count_1"
        / "no_judge"
        / "results_clean.json"
    )
    assert result_path.exists()

    with patch("cli._run_manifest_batch", side_effect=AssertionError("batch should be skipped")):
        summary = run_experiments(matrix_config_path)

    assert summary["runs"][0]["results"][0]["skipped"] is True
    assert summary["runs"][0]["results"][0]["result_file"] == str(result_path)


def test_run_experiments_cli_entrypoint_works(tmp_path: Path) -> None:
    matrix_config_path = _write_matrix_config(tmp_path)

    script = "\n".join(
        [
            "import json",
            "from unittest.mock import patch",
            "from scripts.run_experiments import main",
            "",
            "class FakeJudgeClient:",
            "    def chat(self, *, messages, sampling_params):",
            "        return json.dumps({'quality_score': 4, 'confidence': 'high', 'reason': 'ok'})",
            "",
            "with patch('evaluation.usability_judge._build_openai_compatible_client', return_value=FakeJudgeClient()):",
            "    with patch('cli._build_adapter', side_effect=lambda config, model_name: __import__('tests.support', fromlist=['EchoExpectedResponseAdapter']).EchoExpectedResponseAdapter(model_id=model_name)):",
            f"        raise SystemExit(main(['--config', {str(matrix_config_path)!r}]))",
        ]
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(Path(__file__).resolve().parents[1]),
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0
    payload = json.loads(result.stdout)
    assert "runs" in payload
