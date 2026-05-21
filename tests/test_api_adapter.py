from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import patch

from domain import ConversationManifest, Role, Split, Turn
from llm import APIAdapter
from llm.api_client import _OpenAICompatibleHTTPClient


def _dummy_manifest() -> ConversationManifest:
    return ConversationManifest(
        conversation_id="dummy",
        scenario_family="dummy",
        split=Split.CLEAN,
        turns=[
            Turn(role=Role.USER, content="hello"),
            Turn(role=Role.ASSISTANT, expected_response="hi"),
        ],
    )


class _FakeSDKCompletions:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def create(self, **kwargs: object):
        self.calls.append(kwargs)
        return SimpleNamespace(
            usage=SimpleNamespace(
                prompt_tokens=11,
                completion_tokens=5,
                total_tokens=16,
            ),
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="sdk reply"),
                )
            ]
        )


class _FakeSDKChat:
    def __init__(self, completions: _FakeSDKCompletions) -> None:
        self.completions = completions


class _FakeOpenAIClient:
    instances: list["_FakeOpenAIClient"] = []

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> None:
        self.base_url = base_url
        self.api_key = api_key
        self.timeout = timeout
        self.max_retries = max_retries
        self.completions = _FakeSDKCompletions()
        self.chat = _FakeSDKChat(self.completions)
        self.__class__.instances.append(self)


class _FakeHTTPResponse:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def read(self) -> bytes:
        return json.dumps(
            {
                "choices": [{"message": {"content": "http reply"}}],
                "usage": {
                    "prompt_tokens": 7,
                    "completion_tokens": 3,
                },
            }
        ).encode("utf-8")


def test_api_adapter_openai_compatible_prefers_sdk(monkeypatch) -> None:
    monkeypatch.setenv("TEST_API_KEY", "secret")
    _FakeOpenAIClient.instances.clear()

    with patch("llm.api_client._load_openai_sdk_client_class", return_value=_FakeOpenAIClient):
        adapter = APIAdapter(
            model_id="Qwen3.5-397B-A17B",
            api_base_url="https://www.autodl.art/api/v1",
            api_key_env="TEST_API_KEY",
            api_style="openai_compatible",
            sampling_params={"temperature": 0.0, "max_tokens": 32},
        )

        response = adapter.generate(
            [{"role": "system", "content": "You are helpful."}, {"role": "user", "content": "Say hi."}],
            _dummy_manifest(),
            Turn(role=Role.ASSISTANT),
        )

    assert isinstance(adapter.client, object)
    assert len(_FakeOpenAIClient.instances) == 1
    instance = _FakeOpenAIClient.instances[0]
    assert instance.base_url == "https://www.autodl.art/api/v1"
    assert instance.api_key == "secret"
    assert instance.timeout == 120.0
    assert instance.max_retries == 0
    assert instance.completions.calls == [
        {
            "model": "Qwen3.5-397B-A17B",
            "messages": [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Say hi."},
            ],
            "temperature": 0.0,
            "max_tokens": 32,
        }
    ]
    assert response.assistant_turn_normalized == "sdk reply"
    assert response.prompt_tokens == 11
    assert response.completion_tokens == 5
    assert response.total_tokens == 16


def test_api_adapter_openai_compatible_retries_sdk_chat(monkeypatch) -> None:
    monkeypatch.setenv("TEST_API_KEY", "secret")
    _FakeOpenAIClient.instances.clear()

    class _FlakySDKCompletions(_FakeSDKCompletions):
        def create(self, **kwargs: object):
            self.calls.append(kwargs)
            if len(self.calls) < 6:
                raise RuntimeError("temporary api failure")
            return SimpleNamespace(
                usage=SimpleNamespace(
                    prompt_tokens=11,
                    completion_tokens=5,
                    total_tokens=16,
                ),
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content="retry reply"),
                    )
                ],
            )

    class _FlakyOpenAIClient(_FakeOpenAIClient):
        def __init__(
            self,
            *,
            base_url: str,
            api_key: str,
            timeout: float | None = None,
            max_retries: int | None = None,
        ) -> None:
            self.base_url = base_url
            self.api_key = api_key
            self.timeout = timeout
            self.max_retries = max_retries
            self.completions = _FlakySDKCompletions()
            self.chat = _FakeSDKChat(self.completions)
            self.__class__.instances.append(self)

    with patch("llm.api_client._load_openai_sdk_client_class", return_value=_FlakyOpenAIClient):
        adapter = APIAdapter(
            model_id="Qwen3.5-397B-A17B",
            api_base_url="https://www.autodl.art/api/v1",
            api_key_env="TEST_API_KEY",
            api_style="openai_compatible",
        )
        with patch("llm.api_client.time.sleep") as sleep:
            response = adapter.generate(
                [{"role": "user", "content": "Say hi."}],
                _dummy_manifest(),
                Turn(role=Role.ASSISTANT),
            )

    instance = _FlakyOpenAIClient.instances[0]
    assert len(instance.completions.calls) == 6
    assert sleep.call_count == 5
    assert response.assistant_turn_normalized == "retry reply"


def test_api_adapter_openai_compatible_can_read_api_key_from_file(tmp_path) -> None:
    key_file = tmp_path / "judge.key"
    key_file.write_text("secret-from-file\n", encoding="utf-8")
    _FakeOpenAIClient.instances.clear()

    with patch("llm.api_client._load_openai_sdk_client_class", return_value=_FakeOpenAIClient):
        adapter = APIAdapter(
            model_id="Qwen3.5-397B-A17B",
            api_base_url="https://www.autodl.art/api/v1",
            api_key_file=str(key_file),
            api_style="openai_compatible",
            sampling_params={"temperature": 0.0, "max_tokens": 32},
        )

        response = adapter.generate(
            [{"role": "system", "content": "You are helpful."}, {"role": "user", "content": "Say hi."}],
            _dummy_manifest(),
            Turn(role=Role.ASSISTANT),
        )

    instance = _FakeOpenAIClient.instances[0]
    assert instance.api_key == "secret-from-file"
    assert response.assistant_turn_normalized == "sdk reply"


def test_api_adapter_openai_compatible_falls_back_to_http_without_sdk(monkeypatch) -> None:
    monkeypatch.setenv("TEST_API_KEY", "secret")

    with patch("llm.api_client._load_openai_sdk_client_class", side_effect=ImportError):
        adapter = APIAdapter(
            model_id="Qwen3.5-397B-A17B",
            api_base_url="https://www.autodl.art/api/v1",
            api_key_env="TEST_API_KEY",
            api_style="openai_compatible",
        )

    assert isinstance(adapter.client, _OpenAICompatibleHTTPClient)

    captured: dict[str, object] = {}

    def _fake_urlopen(request, timeout=None):
        captured["url"] = request.full_url
        captured["headers"] = dict(request.header_items())
        captured["body"] = json.loads(request.data.decode("utf-8"))
        captured["timeout"] = timeout
        return _FakeHTTPResponse()

    with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        response = adapter.generate(
            [{"role": "user", "content": "Say hi."}],
            _dummy_manifest(),
            Turn(role=Role.ASSISTANT),
        )

    assert captured["url"] == "https://www.autodl.art/api/v1/chat/completions"
    assert captured["timeout"] == 120.0
    assert captured["body"] == {
        "model": "Qwen3.5-397B-A17B",
        "messages": [{"role": "user", "content": "Say hi."}],
    }
    assert response.assistant_turn_normalized == "http reply"
    assert response.prompt_tokens == 7
    assert response.completion_tokens == 3
    assert response.total_tokens == 10


def test_api_adapter_openai_compatible_prepends_system_prompt_when_missing_from_history(monkeypatch) -> None:
    monkeypatch.setenv("TEST_API_KEY", "secret")
    _FakeOpenAIClient.instances.clear()

    with patch("llm.api_client._load_openai_sdk_client_class", return_value=_FakeOpenAIClient):
        adapter = APIAdapter(
            model_id="model-1",
            api_base_url="https://api.v1",
            api_key_env="TEST_API_KEY",
            system_prompt="Adapter System Prompt",
        )

        adapter.generate(
            [{"role": "user", "content": "user query"}],
            _dummy_manifest(),
            Turn(role=Role.ASSISTANT),
        )

    instance = _FakeOpenAIClient.instances[0]
    assert instance.completions.calls[0]["messages"] == [
        {"role": "system", "content": "Adapter System Prompt"},
        {"role": "user", "content": "user query"},
    ]


def test_api_adapter_openai_compatible_does_not_duplicate_system_prompt_when_present_in_history(monkeypatch) -> None:
    monkeypatch.setenv("TEST_API_KEY", "secret")
    _FakeOpenAIClient.instances.clear()

    with patch("llm.api_client._load_openai_sdk_client_class", return_value=_FakeOpenAIClient):
        adapter = APIAdapter(
            model_id="model-1",
            api_base_url="https://api.v1",
            api_key_env="TEST_API_KEY",
            system_prompt="Adapter System Prompt",
        )

        adapter.generate(
            [{"role": "system", "content": "History System Prompt"}, {"role": "user", "content": "user query"}],
            _dummy_manifest(),
            Turn(role=Role.ASSISTANT),
        )

    instance = _FakeOpenAIClient.instances[0]
    assert instance.completions.calls[0]["messages"] == [
        {"role": "system", "content": "History System Prompt"},
        {"role": "user", "content": "user query"},
    ]


def test_api_adapter_requires_explicit_client_or_live_api_config() -> None:
    try:
        APIAdapter(model_id="model-1")
    except ValueError as exc:
        message = str(exc)
    else:
        raise AssertionError("expected ValueError")

    assert "explicit client" in message
    assert "api_base_url" in message
