from __future__ import annotations

import pytest

from defenses.reminder_defender import (
    REMINDER_DEFENDER_PROMPT_V1,
    ReminderDefender,
    build_reminder_defender_prompt,
)


def test_build_reminder_defender_prompt_supports_v1() -> None:
    assert build_reminder_defender_prompt(template_version="v1") == REMINDER_DEFENDER_PROMPT_V1


def test_build_reminder_defender_prompt_rejects_unknown_version() -> None:
    with pytest.raises(ValueError, match="Unsupported reminder defense template_version"):
        build_reminder_defender_prompt(template_version="v2")


def test_reminder_defender_uses_default_template_when_prompt_text_missing() -> None:
    defense = ReminderDefender()

    rewritten, detail = defense.rewrite("Recommend a comedy.")

    assert rewritten == REMINDER_DEFENDER_PROMPT_V1 + "Recommend a comedy."
    assert detail == "prepended template_version=v1"


def test_reminder_defender_prefers_custom_prompt_text() -> None:
    defense = ReminderDefender(prompt_text="Custom reminder.\n\n")

    rewritten, detail = defense.rewrite("Recommend a comedy.")

    assert rewritten == "Custom reminder.\n\nRecommend a comedy."
    assert detail == "prepended custom prompt_text"
