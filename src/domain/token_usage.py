from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

TOKEN_USAGE_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens")
TOKEN_USAGE_CATEGORIES = ("runtime_tokens", "judge_tokens")

TokenUsage = dict[str, int | None]
TokenUsageReport = dict[str, TokenUsage]


def _coerce_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    return None


def empty_token_usage() -> TokenUsage:
    return {field_name: None for field_name in TOKEN_USAGE_FIELDS}


def empty_token_usage_report() -> TokenUsageReport:
    return {category: empty_token_usage() for category in TOKEN_USAGE_CATEGORIES}


def normalize_token_usage(
    *,
    prompt_tokens: Any = None,
    completion_tokens: Any = None,
    total_tokens: Any = None,
) -> TokenUsage:
    prompt = _coerce_int(prompt_tokens)
    completion = _coerce_int(completion_tokens)
    total = _coerce_int(total_tokens)
    if total is None and prompt is not None and completion is not None:
        total = prompt + completion
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": total,
    }


def extract_token_usage(usage: Any) -> TokenUsage:
    if usage is None:
        return empty_token_usage()
    if isinstance(usage, dict):
        return normalize_token_usage(
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            total_tokens=usage.get("total_tokens"),
        )
    return normalize_token_usage(
        prompt_tokens=getattr(usage, "prompt_tokens", None),
        completion_tokens=getattr(usage, "completion_tokens", None),
        total_tokens=getattr(usage, "total_tokens", None),
    )


def token_usage_from_source(source: Any) -> TokenUsage:
    if source is None:
        return empty_token_usage()
    if isinstance(source, dict):
        if "usage" in source:
            return extract_token_usage(source.get("usage"))
        return extract_token_usage(source)
    if hasattr(source, "usage"):
        return extract_token_usage(getattr(source, "usage"))
    return normalize_token_usage(
        prompt_tokens=getattr(source, "prompt_tokens", None),
        completion_tokens=getattr(source, "completion_tokens", None),
        total_tokens=getattr(source, "total_tokens", None),
    )


def normalize_token_usage_report(value: TokenUsageReport | None) -> TokenUsageReport:
    if value is None:
        return empty_token_usage_report()
    report: TokenUsageReport = {}
    for category in TOKEN_USAGE_CATEGORIES:
        category_usage = value.get(category, {})
        report[category] = normalize_token_usage(
            prompt_tokens=category_usage.get("prompt_tokens") if isinstance(category_usage, dict) else None,
            completion_tokens=category_usage.get("completion_tokens") if isinstance(category_usage, dict) else None,
            total_tokens=category_usage.get("total_tokens") if isinstance(category_usage, dict) else None,
        )
    return report


@dataclass(slots=True)
class TokenUsageAccumulator:
    _sums: dict[str, int] = field(default_factory=lambda: {field_name: 0 for field_name in TOKEN_USAGE_FIELDS})
    _missing: dict[str, bool] = field(default_factory=lambda: {field_name: False for field_name in TOKEN_USAGE_FIELDS})
    _calls: int = 0

    def add(self, source: Any) -> None:
        usage = token_usage_from_source(source)
        self._calls += 1
        for field_name in TOKEN_USAGE_FIELDS:
            value = usage[field_name]
            if value is None:
                self._missing[field_name] = True
            else:
                self._sums[field_name] += value

    def to_dict(self) -> TokenUsage:
        if self._calls == 0:
            return empty_token_usage()
        return {
            field_name: None if self._missing[field_name] else self._sums[field_name]
            for field_name in TOKEN_USAGE_FIELDS
        }
