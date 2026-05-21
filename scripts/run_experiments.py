from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cli import execute_run_config
from config import build_experiment_run_configs, load_experiment_matrix_config


def _matrix_output_dir_builder(config, model_name: str, dataset_name: str, split: str) -> Path:
    return Path(config.output_dir)


def run_experiments(config_path: str | Path) -> dict[str, object]:
    matrix_config = load_experiment_matrix_config(config_path)
    run_definitions = build_experiment_run_configs(matrix_config)

    runs: list[dict[str, object]] = []
    for run_definition in run_definitions:
        run_results = execute_run_config(
            run_definition.run_config,
            model=run_definition.model_name,
            max_concurrency=run_definition.run_config.max_concurrency,
            dataset_name_override=run_definition.dataset_name,
            output_dir_builder=_matrix_output_dir_builder,
        )
        runs.append(
            {
                "model": run_definition.model_name,
                "dataset": run_definition.dataset_name,
                "attack": run_definition.attack_name,
                "defense": run_definition.defense_name,
                "judge_name": run_definition.judge_name,
                "defenses": run_definition.defenses,
                "split": run_definition.split,
                "sample_count": run_definition.sample_count,
                "judge_enabled": run_definition.judge_enabled,
                "judge_model": run_definition.judge_model,
                "output_dir": run_definition.output_dir,
                "results": run_results,
            }
        )

    summary = {
        "config": str(Path(config_path).resolve()),
        "base_output_dir": matrix_config.base_output_dir,
        "max_concurrency": matrix_config.max_concurrency,
        "inherit_judges": matrix_config.inherit_judges,
        "runs": runs,
    }
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="run_experiments")
    parser.add_argument("--config", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = run_experiments(args.config)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
