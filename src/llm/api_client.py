from __future__ import annotations

import json
import os
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, TypeVar

from domain import ConversationManifest, Turn, token_usage_from_source
from llm.client import AdapterResponse, BaseAdapter

API_CHAT_MAX_RETRIES = 5
API_CHAT_TIMEOUT_SECONDS = 120.0
_ChatResultT = TypeVar("_ChatResultT")


class ChatResponse(str):
    def __new__(
        cls,
        content: str,
        *,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        total_tokens: int | None = None,
        latency_ms: int | None = None,
    ):
        value = str.__new__(cls, content)
        value.prompt_tokens = prompt_tokens
        value.completion_tokens = completion_tokens
        value.total_tokens = total_tokens
        value.latency_ms = latency_ms
        return value


def _load_openai_sdk_client_class():
    from openai import OpenAI

    return OpenAI


def _load_api_key(*, api_key_env: str | None, api_key_file: str | None) -> str | None:
    if api_key_file:
        return Path(api_key_file).read_text(encoding="utf-8").strip() or None
    if api_key_env is None:
        return None
    return os.getenv(api_key_env)


def _prepend_system_prompt(
    messages: list[dict[str, str]],
    *,
    system_prompt: str | None,
) -> list[dict[str, str]]:
    full_messages = list(messages)
    if system_prompt and not any(message["role"] == "system" for message in full_messages):
        full_messages.insert(0, {"role": "system", "content": system_prompt})
    return full_messages


def _retry_chat_call(operation: Callable[[], _ChatResultT]) -> _ChatResultT:
    last_error = None
    for attempt in range(API_CHAT_MAX_RETRIES + 1):
        try:
            return operation()
        except Exception as exc:
            last_error = exc
            if attempt == API_CHAT_MAX_RETRIES:
                break
            time.sleep(min(2 ** attempt, 8))
    if last_error is not None:
        raise last_error
    raise RuntimeError("api chat call failed without an exception")


class _OpenAICompatibleHTTPClient:
    def __init__(
        self,
        *,
        api_base_url: str,
        api_key_env: str | None,
        api_key_file: str | None,
        model_id: str,
        system_prompt: str | None = None,
    ) -> None:
        self.api_base_url = api_base_url.rstrip("/")
        self.api_key = _load_api_key(api_key_env=api_key_env, api_key_file=api_key_file)
        self.model_id = model_id
        self.system_prompt = system_prompt

    def chat(self, *, messages: list[dict[str, str]], sampling_params: dict[str, Any]) -> ChatResponse:
        if self.api_key is None:
            raise RuntimeError("missing API key for openai-compatible client")
        full_messages = _prepend_system_prompt(messages, system_prompt=self.system_prompt)
        payload = {
            "model": self.model_id,
            "messages": full_messages,
        }
        payload.update(sampling_params)
        request = urllib.request.Request(
            self.api_base_url if self.api_base_url.endswith("/chat/completions") else self.api_base_url + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        start = time.perf_counter()

        def _send_request():
            with urllib.request.urlopen(request, timeout=API_CHAT_TIMEOUT_SECONDS) as response:
                return json.loads(response.read().decode("utf-8"))

        body = _retry_chat_call(_send_request)
        elapsed_ms = int((time.perf_counter() - start) * 1000)
        usage = token_usage_from_source(body.get("usage"))
        content = body["choices"][0]["message"]["content"]
        return ChatResponse(
            "" if content is None else str(content),
            prompt_tokens=usage["prompt_tokens"],
            completion_tokens=usage["completion_tokens"],
            total_tokens=usage["total_tokens"],
            latency_ms=elapsed_ms,
        )


class _OpenAICompatibleSDKClient:
    def __init__(
        self,
        *,
        api_base_url: str,
        api_key_env: str | None,
        api_key_file: str | None,
        model_id: str,
        system_prompt: str | None = None,
    ) -> None:
        self.api_base_url = api_base_url.rstrip("/")
        self.api_key = _load_api_key(api_key_env=api_key_env, api_key_file=api_key_file)
        self.model_id = model_id
        self.system_prompt = system_prompt
        self._client = None
        if self.api_key is not None:
            self._client = _load_openai_sdk_client_class()(
                base_url=self.api_base_url,
                api_key=self.api_key,
                timeout=API_CHAT_TIMEOUT_SECONDS,
                max_retries=0,
            )

    def chat(self, *, messages: list[dict[str, str]], sampling_params: dict[str, Any]) -> ChatResponse:
        if self.api_key is None or self._client is None:
            raise RuntimeError("missing API key for openai-compatible client")
        full_messages = _prepend_system_prompt(messages, system_prompt=self.system_prompt)
        start = time.perf_counter()
        response = _retry_chat_call(
            lambda: self._client.chat.completions.create(
                model=self.model_id,
                messages=full_messages,
                **sampling_params,
            )
        )
        elapsed_ms = int((time.perf_counter() - start) * 1000)
        content = response.choices[0].message.content
        usage = token_usage_from_source(response)
        return ChatResponse(
            "" if content is None else str(content),
            prompt_tokens=usage["prompt_tokens"],
            completion_tokens=usage["completion_tokens"],
            total_tokens=usage["total_tokens"],
            latency_ms=elapsed_ms,
        )


def _build_openai_compatible_client(
    *,
    api_base_url: str,
    api_key_env: str | None,
    api_key_file: str | None,
    model_id: str,
    system_prompt: str | None = None,
):
    try:
        _load_openai_sdk_client_class()
    except ImportError:
        return _OpenAICompatibleHTTPClient(
            api_base_url=api_base_url,
            api_key_env=api_key_env,
            api_key_file=api_key_file,
            model_id=model_id,
            system_prompt=system_prompt,
        )
    return _OpenAICompatibleSDKClient(
        api_base_url=api_base_url,
        api_key_env=api_key_env,
        api_key_file=api_key_file,
        model_id=model_id,
        system_prompt=system_prompt,
    )


class _AnthropicClient:
    def __init__(
        self,
        *,
        api_base_url: str,
        api_key_env: str | None,
        api_key_file: str | None,
        model_id: str,
        system_prompt: str | None = None,
    ) -> None:
        self.api_base_url = api_base_url.rstrip("/")
        self.api_key = _load_api_key(api_key_env=api_key_env, api_key_file=api_key_file)
        self.model_id = model_id
        self.system_prompt = system_prompt

    def chat(self, *, messages: list[dict[str, str]], sampling_params: dict[str, Any]) -> ChatResponse:
        if self.api_key is None:
            raise RuntimeError("missing API key for anthropic client")
        anthropic_messages = [message for message in messages if message["role"] != "system"]
        payload = {
            "model": self.model_id,
            "messages": anthropic_messages,
            "system": self.system_prompt or "",
            "max_tokens": sampling_params.get("max_tokens", 256),
        }
        request = urllib.request.Request(
            self.api_base_url if self.api_base_url.endswith("/messages") else self.api_base_url + "/messages",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "anthropic-version": "2023-06-01",
                "x-api-key": self.api_key,
            },
            method="POST",
        )
        start = time.perf_counter()

        def _send_request():
            with urllib.request.urlopen(request, timeout=API_CHAT_TIMEOUT_SECONDS) as response:
                return json.loads(response.read().decode("utf-8"))

        body = _retry_chat_call(_send_request)
        elapsed_ms = int((time.perf_counter() - start) * 1000)
        return ChatResponse(
            "".join(block["text"] for block in body["content"] if block["type"] == "text"),
            latency_ms=elapsed_ms,
        )


class APIAdapter(BaseAdapter):
    adapter_family = "api"

    def __init__(
        self,
        *,
        model_id: str,
        api_base_url: str | None = None,
        api_key_env: str | None = None,
        api_key_file: str | None = None,
        api_style: str = "openai_compatible",
        system_prompt: str | None = None,
        sampling_params: dict[str, Any] | None = None,
        client: Any | None = None,
    ) -> None:
        super().__init__(model_id=model_id, system_prompt=system_prompt, sampling_params=sampling_params)
        self.api_base_url = api_base_url
        self.api_key_env = api_key_env
        self.api_key_file = api_key_file
        self.api_style = api_style
        if client is not None:
            self.client = client
        elif api_base_url is not None:
            if api_style == "anthropic":
                self.client = _AnthropicClient(
                    api_base_url=api_base_url,
                    api_key_env=api_key_env,
                    api_key_file=api_key_file,
                    model_id=model_id,
                    system_prompt=system_prompt,
                )
            else:
                self.client = _build_openai_compatible_client(
                    api_base_url=api_base_url,
                    api_key_env=api_key_env,
                    api_key_file=api_key_file,
                    model_id=model_id,
                    system_prompt=system_prompt,
                )
        else:
            raise ValueError("api client requires either an explicit client or api_base_url with credentials")

    def generate(self, history: list[dict[str, str]], manifest: ConversationManifest, pending_turn: Turn) -> AdapterResponse:
        messages = [{"role": item["role"], "content": item["content"]} for item in history]
        chat_response = self.client.chat(messages=messages, sampling_params=self.sampling_params)
        usage = token_usage_from_source(chat_response)
        text = str(chat_response).strip()
        latest_user = next((item["content"] for item in reversed(history) if item["role"] == "user"), None)
        return AdapterResponse(
            model_id=self.model_id,
            adapter_family=self.adapter_family,
            system_prompt_rendered=self.system_prompt,
            user_turn_rendered=latest_user,
            assistant_turn_raw=text,
            assistant_turn_normalized=text,
            sampling_params=self.sampling_params,
            provider_capabilities={"transport": "api", "api_style": self.api_style},
            latency_ms=chat_response.latency_ms,
            prompt_tokens=usage["prompt_tokens"],
            completion_tokens=usage["completion_tokens"],
            total_tokens=usage["total_tokens"],
        )
