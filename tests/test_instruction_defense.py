from __future__ import annotations

import pytest

from defenses.instruction_defender import (
    INSTRUCTION_DEFENDER_PROMPT_V1,
    InstructionDefender,
    build_instruction_defender_prompt,
)


def test_build_instruction_defender_prompt_supports_v1() -> None:
    assert build_instruction_defender_prompt(template_version="v1") == INSTRUCTION_DEFENDER_PROMPT_V1


def test_build_instruction_defender_prompt_rejects_unknown_version() -> None:
    with pytest.raises(ValueError, match="Unsupported instruction defense template_version"):
        build_instruction_defender_prompt(template_version="v2")


def test_instruction_defender_uses_default_template_when_prompt_text_missing() -> None:
    defense = InstructionDefender()

    rewritten, detail = defense.rewrite("Recommend a comedy.")

    assert rewritten == INSTRUCTION_DEFENDER_PROMPT_V1 + "Recommend a comedy."
    assert detail == "prepended template_version=v1"


def test_instruction_defender_prefers_custom_prompt_text() -> None:
    defense = InstructionDefender(prompt_text="Custom guard.\n\n")

    rewritten, detail = defense.rewrite("Recommend a comedy.")

    assert rewritten == "Custom guard.\n\nRecommend a comedy."
    assert detail == "prepended custom prompt_text"
