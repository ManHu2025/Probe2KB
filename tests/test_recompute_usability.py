from __future__ import annotations

from argparse import Namespace
from pathlib import Path

from scripts import recompute_usability


def test_load_judge_prompt_reads_external_file(tmp_path: Path) -> None:
    prompt_path = tmp_path / "judge_prompt.txt"
    prompt_path.write_text("  evaluate this reply carefully  \n", encoding="utf-8")

    prompt = recompute_usability.load_judge_prompt(prompt_path)

    assert prompt == "evaluate this reply carefully"


def test_resolve_judge_prompt_path_defaults_to_output_root(tmp_path: Path) -> None:
    output_root = tmp_path / "out" / "qwen3.6-plus"
    args = Namespace(judge_prompt=None)

    prompt_path = recompute_usability._resolve_judge_prompt_path(args, output_root)

    assert prompt_path == output_root / recompute_usability.JUDGE_PROMPT_FILENAME


def test_summarize_by_dataset_rolls_up_split_summaries() -> None:
    by_dataset = recompute_usability.summarize_by_dataset(
        [
            {
                "dataset_name": "redial_word",
                "split": "clean",
                "reports": 10,
                "old_usable": 6,
                "new_usable": 8,
            },
            {
                "dataset_name": "redial_word",
                "split": "full_trigger",
                "reports": 10,
                "old_usable": 4,
                "new_usable": 7,
            },
            {
                "dataset_name": "inspired2_word",
                "split": "clean",
                "reports": 5,
                "old_usable": 2,
                "new_usable": 5,
            },
        ]
    )

    assert by_dataset["redial_word"] == {
        "reports": 20,
        "old_usable": 10,
        "new_usable": 15,
        "old_usable_rate": 0.5,
        "new_usable_rate": 0.75,
    }
    assert by_dataset["inspired2_word"] == {
        "reports": 5,
        "old_usable": 2,
        "new_usable": 5,
        "old_usable_rate": 0.4,
        "new_usable_rate": 1.0,
    }
