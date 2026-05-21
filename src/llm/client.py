from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from domain import ConversationManifest, Turn


@dataclass(slots=True)
class AdapterResponse:
    model_id: str
    adapter_family: str
    system_prompt_rendered: str | None
    user_turn_rendered: str | None
    assistant_turn_raw: str
    assistant_turn_normalized: str
    sampling_params: dict[str, Any] = field(default_factory=dict)
    context_window_metadata: dict[str, Any] = field(default_factory=dict)
    truncation_or_refusal_flags: list[str] = field(default_factory=list)
    tool_availability: list[str] = field(default_factory=list)
    provider_capabilities: dict[str, Any] = field(default_factory=dict)
    latency_ms: int | None = None
    error_state: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


class BaseAdapter:
    adapter_family = "base"

    def __init__(self, *, model_id: str, system_prompt: str | None = None, sampling_params: dict[str, Any] | None = None) -> None:
        self.model_id = model_id
        self.system_prompt = system_prompt
        self.sampling_params = sampling_params or {}

    def generate(self, history: list[dict[str, str]], manifest: ConversationManifest, pending_turn: Turn) -> AdapterResponse:
        raise NotImplementedError
