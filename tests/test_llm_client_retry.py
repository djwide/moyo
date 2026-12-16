"""Tests for LLM client rate-limit retry helpers."""

import os

import pytest

from moyo.llm.client import (
    LLMClient,
    LLMSpec,
    _anthropic_api_model_name,
    _gemini_api_model_name,
    _gemini_generation_config,
    _gemini_grounding_unsupported,
    _perplexity_effort_for_retrieval,
    _anthropic_message_text,
    _citations_from_gemini_generate_content,
    _citations_from_response,
    _perplexity_agent_text,
    _responses_output_text,
    apply_retrieval_timeout,
    _fixed_temperature_for_model,
    _is_anthropic_no_temperature_model,
    _is_openai_max_completion_tokens_model,
    _omit_temperature_for_model,
    _is_reasoning_budget_model,
    _openai_create_extras,
    _openai_extra_body_for_model,
    _openai_message_text,
    _text_from_gemini_generate_content,
    format_llm_error,
    is_retryable_llm_error,
    retry_delay_seconds,
)


class _FakeStatusError(Exception):
    def __init__(self, message: str, status_code: int = 429):
        super().__init__(message)
        self.status_code = status_code


def test_credit_exhaustion_is_not_retryable():
    exc = _FakeStatusError(
        "Error code: 429 - {'error': {'message': 'You have no credits remaining.', "
        "'code': 'credit_balance_exhausted'}}"
    )
    assert not is_retryable_llm_error(exc)


def test_invalid_api_key_is_not_retryable():
    exc = Exception("Error code: 401 - Incorrect API key provided.")
    assert not is_retryable_llm_error(exc)


def test_gemini_limit_zero_is_not_retryable():
    exc = _FakeStatusError(
        "You exceeded your current quota. Quota exceeded for metric: x, limit: 0, "
        "model: gemini-2.5-pro. Please retry in 15.3s."
    )
    assert not is_retryable_llm_error(exc)


def test_transient_rate_limit_is_retryable():
    exc = _FakeStatusError(
        "Error code: 429 - Rate limit reached for requests. Please retry in 2.5s."
    )
    assert is_retryable_llm_error(exc)
    assert 2.5 <= retry_delay_seconds(exc, 0) <= 3.0


def test_overloaded_and_503_are_retryable():
    assert is_retryable_llm_error(_FakeStatusError("overloaded_error", status_code=529))
    assert is_retryable_llm_error(_FakeStatusError("upstream", status_code=503))
    assert is_retryable_llm_error(_FakeStatusError("origin blip", status_code=500))
    assert is_retryable_llm_error(
        _FakeStatusError("Error code: 520 - Cloudflare", status_code=520)
    )


def test_rate_limit_without_status_code_retries_from_the_cause():
    exc = Exception("Error code: 429 - Provider returned error")
    exc.__cause__ = Exception("Client error '429 Too Many Requests' for url 'https://openrouter.ai/api/v1/chat/completions'")
    assert is_retryable_llm_error(exc)
    assert retry_delay_seconds(exc, 0) >= 4.0


def test_openrouter_mandatory_reasoning_keeps_a_visible_answer_budget():
    url = "https://openrouter.ai/api/v1"
    models = (
        "meta/muse-spark-open",
        "meta/muse-ember",
        "meta/muse-spark-1.3",
        "amazon/ergo-1.0",
        "cohere/command-a-plus",
        "z-ai/glm-5.4",
        "z-ai/glm-5.3-flash",
        "thinkingmachines/inkling-2-mini",
        "thinkingmachines/inkling-2-small",
        "minimax/minimax-m3.1-flash",
        "mistralai/mistral-large-4-0",
    )
    for model in models:
        body = _openai_extra_body_for_model(model, url)
        assert body["reasoning"] == {"effort": "minimal"}
        extras = _openai_create_extras(model, url)
        assert extras["extra_body"]["reasoning"] == {"effort": "minimal"}
        assert _is_reasoning_budget_model(model, url)
    assert _openai_extra_body_for_model("meta-llama/llama-4-maverick", url) == {}
    assert _openai_extra_body_for_model("minimax/minimax-m4", url) == {}
    assert _openai_extra_body_for_model("meta/muse-spark-open") == {}
    assert _is_reasoning_budget_model("kimi-k2.6")


def test_kimi_k26_disables_thinking_and_uses_non_thinking_temperature():
    assert _openai_extra_body_for_model("kimi-k2.6") == {"thinking": {"type": "disabled"}}
    assert _fixed_temperature_for_model("kimi-k2.6") == 0.6
    assert _fixed_temperature_for_model("moonshotai/kimi-k2.5") == 0.6
    assert _openai_extra_body_for_model("gpt-4o") == {}
    assert _omit_temperature_for_model("kimi-k3") is True
    assert _fixed_temperature_for_model("kimi-k3") is None
    assert _openai_extra_body_for_model("kimi-k3") == {"reasoning_effort": "low"}
    assert _openai_create_extras("kimi-k3").get("reasoning_effort") == "low"
    assert _openai_create_extras("kimi-k3", reasoning_effort="medium").get("reasoning_effort") == "medium"
    assert _openai_create_extras("gpt-6.2-sol", reasoning_effort="medium").get("reasoning_effort") == "medium"
    assert _openai_extra_body_for_model("qwen3.8-max") == {"enable_thinking": False}
    assert _openai_extra_body_for_model("qwen-plus") == {}


def test_gpt5_uses_max_completion_tokens_and_omits_temperature():
    assert _is_openai_max_completion_tokens_model("gpt-5.6-sol") is True
    assert _is_openai_max_completion_tokens_model("gpt-6.2-sol") is True
    assert _omit_temperature_for_model("gpt-5.6-sol") is True
    assert _omit_temperature_for_model("gpt-6.2-sol") is True
    extras = _openai_create_extras("gpt-5.6-sol")
    assert extras.get("reasoning_effort") == "low"


def test_claude_opus_5_omits_temperature():
    assert _is_anthropic_no_temperature_model("claude-opus-5") is True
    assert _omit_temperature_for_model("claude-opus-5") is True


def test_gemini_4_generate_content_avoids_empty_thinking_budget():
    assert _omit_temperature_for_model("gemini-4-hydrogen") is True
    config = _gemini_generation_config(
        "gemini-4-hydrogen", temperature=0.7, max_tokens=8192, reasoning_effort="low"
    )
    assert config == {"thinkingConfig": {"thinkingLevel": "LOW"}}
    assert "temperature" not in config
    assert "maxOutputTokens" not in config
    mapped = _gemini_generation_config(
        "gemini-4-hydrogen", temperature=None, max_tokens=8192, reasoning_effort="medium"
    )
    assert mapped == {"thinkingConfig": {"thinkingLevel": "MEDIUM"}}
    scanned = _gemini_generation_config(
        "gemini-4-hydrogen", temperature=None, max_tokens=8192, reasoning_effort="high"
    )
    assert scanned == {"thinkingConfig": {"thinkingLevel": "HIGH"}}
    wide = _gemini_generation_config("gemini-4-hydrogen", temperature=None, max_tokens=65536)
    assert wide["maxOutputTokens"] == 65536
    older = _gemini_generation_config("gemini-3.1-pro-preview", temperature=0.7, max_tokens=256)
    assert older == {"maxOutputTokens": 256, "temperature": 0.7}
    assert _gemini_grounding_unsupported("Search Grounding is not supported on the free tier") is True
    assert _perplexity_effort_for_retrieval("fast", "high") == "high"
    assert _perplexity_effort_for_retrieval("fast", "medium") == "medium"
    assert _perplexity_effort_for_retrieval("high", "medium") == "high"


def test_anthropic_api_model_name_uses_hyphens():
    assert _anthropic_api_model_name("claude-opus-5.5") == "claude-opus-5-5"
    assert _anthropic_api_model_name("claude-sonnet-5.5") == "claude-sonnet-5-5"
    assert _anthropic_api_model_name("claude-fable-5.2") == "claude-fable-5-2"
    assert _anthropic_api_model_name("claude-opus-5-5") == "claude-opus-5-5"


def test_openai_message_text_ignores_reasoning_content():
    class Msg:
        content = ""
        reasoning_content = "secret scratchpad"

    assert _openai_message_text(Msg()) == ""


def test_complete_result_keeps_raw_when_visible_text_empty(monkeypatch):
    client = LLMClient(LLMSpec(provider="openai", model="gpt-4o", api_key="sk-test"))

    class Msg:
        content = ""
        reasoning_content = "hidden scratchpad"

    class Choice:
        message = Msg()
        finish_reason = "stop"

    class Resp:
        choices = [Choice()]
        usage = None

        def model_dump(self, **kwargs):
            return {
                "id": "chatcmpl-keep",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": "",
                            "reasoning_content": "hidden scratchpad",
                        },
                    }
                ],
            }

    class FakeCompletions:
        def create(self, **kwargs):
            return Resp()

    class FakeChat:
        completions = FakeCompletions()

    class FakeClient:
        chat = FakeChat()

    monkeypatch.setattr(client, "_client", FakeClient())
    out = client.complete_result("hi", retries=0)
    assert out.text == ""
    assert out.provider_record["raw"]["id"] == "chatcmpl-keep"
    assert client.complete("hi", retries=0) == ""


def test_complete_result_keeps_raw_when_parse_raises(monkeypatch):
    client = LLMClient(LLMSpec(provider="openai", model="gpt-4o", api_key="sk-test"))

    class Resp:
        choices = object()

        def model_dump(self, **kwargs):
            return {"id": "chatcmpl-odd", "output": [{"type": "unknown"}]}

    class FakeCompletions:
        def create(self, **kwargs):
            return Resp()

    class FakeChat:
        completions = FakeCompletions()

    class FakeClient:
        chat = FakeChat()

    monkeypatch.setattr(client, "_client", FakeClient())
    out = client.complete_result("hi", retries=0)
    assert out.text == ""
    assert out.provider_record["raw"]["id"] == "chatcmpl-odd"
    assert out.parse_error


def test_anthropic_message_text_skips_thinking_blocks():
    class Block:
        def __init__(self, typ, text=None):
            self.type = typ
            self.text = text

    class Resp:
        content = [Block("thinking", "secret"), Block("text", "OK")]

    assert _anthropic_message_text(Resp()) == "OK"


def test_complete_omits_temperature_for_opus_5(monkeypatch):
    client = LLMClient(
        LLMSpec(
            provider="anthropic",
            model="claude-opus-5",
            api_key="sk-test",
            web_search=True,
        )
    )
    captured: dict = {}

    class FakeMessages:
        def create(self, **kwargs):
            captured.update(kwargs)

            class Block:
                type = "text"
                text = "OK"

            class Resp:
                content = [Block()]

            return Resp()

    class FakeClient:
        messages = FakeMessages()

    monkeypatch.setattr(client, "_client", FakeClient())
    assert client.complete("hi", max_tokens=16, retries=0) == "OK"
    assert captured["model"] == "claude-opus-5"
    assert "temperature" not in captured
    assert captured["max_tokens"] >= 1024
    assert captured["thinking"] == {"type": "disabled"}
    assert "output_config" not in captured
    assert captured["tools"][0]["type"] == "web_search_20250305"


def test_complete_sends_hyphenated_anthropic_model_id(monkeypatch):
    client = LLMClient(
        LLMSpec(provider="anthropic", model="claude-opus-5.5", api_key="sk-test")
    )
    captured: dict = {}

    class FakeMessages:
        def create(self, **kwargs):
            captured.update(kwargs)

            class Block:
                type = "text"
                text = "OK"

            class Resp:
                content = [Block()]

            return Resp()

    class FakeClient:
        messages = FakeMessages()

    monkeypatch.setattr(client, "_client", FakeClient())
    assert client.complete("hi", max_tokens=16, retries=0) == "OK"
    assert client.spec.model == "claude-opus-5.5"
    assert captured["model"] == "claude-opus-5-5"


def test_complete_uses_responses_web_search_for_openai(monkeypatch):
    client = LLMClient(
        LLMSpec(
            provider="openai",
            model="gpt-5.6-sol",
            api_key="sk-test",
            web_search=True,
        )
    )
    captured: dict = {}

    class FakeResponses:
        def create(self, **kwargs):
            captured.update(kwargs)

            class Resp:
                output_text = "OK"
                output = []

            return Resp()

    class FakeClient:
        responses = FakeResponses()

    monkeypatch.setattr(client, "_client", FakeClient())
    assert client.complete("hi", max_tokens=16, retries=0) == "OK"
    assert captured["tools"] == [{"type": "web_search"}]
    assert captured["max_output_tokens"] >= 1024
    assert "temperature" not in captured
    assert captured.get("reasoning") == {"effort": "low"}


def test_web_search_extras_for_qwen_gemini_openrouter():
    qwen = _openai_create_extras(
        "qwen-plus",
        "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
        web_search=True,
    )
    assert qwen["extra_body"]["enable_search"] is True

    qwen_max = _openai_create_extras(
        "qwen3.8-max",
        "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
        web_search=True,
    )
    assert qwen_max["extra_body"]["enable_thinking"] is False
    assert qwen_max["extra_body"]["enable_search"] is True

    gemini = _openai_create_extras(
        "gemini-3.1-pro-preview",
        "https://generativelanguage.googleapis.com/v1beta/openai/",
        web_search=True,
    )
    assert "web_search_options" not in gemini
    assert gemini["reasoning_effort"] == "low"

    openrouter = _openai_create_extras(
        "meta-llama/llama-3.3-70b-instruct",
        "https://openrouter.ai/api/v1",
        web_search=True,
    )
    assert openrouter["extra_body"]["plugins"] == [{"id": "web"}]

    assert "enable_search" not in _openai_create_extras(
        "qwen-plus", "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
    ).get("extra_body", {})
    assert _openai_create_extras(
        "qwen3.8-max", "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
    )["extra_body"]["enable_thinking"] is False


def test_gemini_generate_content_text_and_citations():
    payload = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"thought": True, "text": "hidden"},
                        {"text": "Spain won Euro 2024."},
                    ]
                },
                "groundingMetadata": {
                    "groundingChunks": [
                        {
                            "web": {
                                "uri": "https://example.com/euro",
                                "title": "Euro 2024",
                            }
                        }
                    ]
                },
            }
        ]
    }
    assert _text_from_gemini_generate_content(payload) == "Spain won Euro 2024."
    assert _citations_from_gemini_generate_content(payload) == [
        "Euro 2024 — https://example.com/euro"
    ]


def test_complete_gemini_uses_native_web_search(monkeypatch):
    captured: dict = {}

    class _FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return (
                b'{"candidates":[{"content":{"parts":[{"text":"Grounded answer."}]},'
                b'"groundingMetadata":{"groundingChunks":[{"web":{"uri":"https://a.example/"}}]}}]}'
            )

    def fake_urlopen(request, timeout=0):  # noqa: ARG001
        captured["url"] = request.full_url
        import json

        captured["body"] = json.loads(request.data.decode("utf-8"))
        return _FakeResp()

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    client = LLMClient(
        LLMSpec(
            provider="custom",
            model="gemini-3.1-pro-preview",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            api_key="test-key",
            web_search=True,
            max_tokens=256,
            timeout=30,
            max_retries=0,
        )
    )
    text = client.complete("Who won?", max_tokens=256, retries=0)
    assert "Grounded answer." in text
    assert "https://a.example/" in text
    assert captured["body"]["tools"] == [{"google_search": {}}]
    assert "web_search_options" not in captured["body"]
    assert "generateContent" in captured["url"]
    assert "/models/gemini-3.1-pro-preview:generateContent" in captured["url"]
    assert _gemini_api_model_name("google/gemini-4-hydrogen") == "gemini-4-hydrogen"


def test_complete_retries_then_succeeds(monkeypatch):
    client = LLMClient(LLMSpec(provider="echo", model="echo", max_retries=3))
    calls = {"n": 0}

    def flaky(*_args, **_kwargs):
        calls["n"] += 1
        if calls["n"] < 3:
            raise _FakeStatusError("Rate limit reached. Please retry in 0.01s.")
        return "ok"

    monkeypatch.setattr(client, "_complete_once", flaky)
    monkeypatch.setattr(client, "_client", object())
    # Force non-echo path.
    client.spec.provider = "openai"

    assert client.complete("hi") == "ok"
    assert calls["n"] == 3


def test_complete_does_not_retry_hard_failures(monkeypatch):
    client = LLMClient(LLMSpec(provider="echo", model="echo", max_retries=3))
    calls = {"n": 0}

    def always_broke(*_args, **_kwargs):
        calls["n"] += 1
        raise _FakeStatusError(
            "Error code: 429 - You have no credits remaining. code credit_balance_exhausted"
        )

    monkeypatch.setattr(client, "_complete_once", always_broke)
    monkeypatch.setattr(client, "_client", object())
    client.spec.provider = "openai"

    try:
        client.complete("hi")
        assert False, "expected raise"
    except Exception as exc:
        assert "no credits remaining" in str(exc)
    assert calls["n"] == 1


def test_sanitize_secret_environ_strips_newlines(monkeypatch):
    from moyo.llm.client import LLMSpec, sanitize_secret_environ

    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-dash\n")
    monkeypatch.setenv("OPENROUTER_API_KEY", "  sk-or-test\r\n")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai\n")
    sanitize_secret_environ()
    assert os.environ["DASHSCOPE_API_KEY"] == "sk-dash"
    assert os.environ["OPENROUTER_API_KEY"] == "sk-or-test"
    spec = LLMSpec.from_dict(
        {"provider": "custom", "model": "qwen-plus", "api_key": "$DASHSCOPE_API_KEY"}
    )
    assert spec.api_key == "sk-dash"
    spec2 = LLMSpec(provider="openai", model="gpt-4o")
    assert spec2.api_key == "sk-openai"


def test_complete_honours_zero_retries(monkeypatch):
    client = LLMClient(LLMSpec(provider="echo", model="echo", max_retries=0))
    calls = {"n": 0}

    def always_transient(*_args, **_kwargs):
        calls["n"] += 1
        raise _FakeStatusError("Rate limit reached. Please retry in 0.01s.")

    monkeypatch.setattr(client, "_complete_once", always_transient)
    monkeypatch.setattr(client, "_client", object())
    client.spec.provider = "openai"
    try:
        client.complete("hi")
        assert False, "expected raise"
    except Exception as exc:
        assert "Rate limit" in str(exc)
    assert calls["n"] == 1


def test_openai_sdk_disables_retries(monkeypatch):
    openai = pytest.importorskip("openai")
    seen = {}

    class FakeOpenAI:
        def __init__(self, **kwargs):
            seen.update(kwargs)

    monkeypatch.setattr(openai, "OpenAI", FakeOpenAI)
    client = LLMClient(LLMSpec(provider="openai", model="gpt-4o", api_key="sk-test"))
    assert client._client is not None
    assert seen.get("max_retries") == 0


def test_format_llm_error_includes_connection_cause():
    class ConnectTimeout(Exception):
        pass

    exc = Exception("Connection error.")
    exc.__cause__ = ConnectTimeout("timed out")
    text = format_llm_error(exc)
    assert "Connection error." in text
    assert "ConnectTimeout" in text
    assert "timed out" in text


def _fake_chat_client(captured: dict):
    class Msg:
        content = "OK"
        tool_calls = None

    class Choice:
        message = Msg()

    class Resp:
        choices = [Choice()]
        citations = None

    class FakeCompletions:
        def create(self, **kwargs):
            captured.clear()
            captured.update(kwargs)
            return Resp()

    class FakeChat:
        completions = FakeCompletions()

    class FakeClient:
        chat = FakeChat()

    return FakeClient()


def test_complete_kimi_k3_skips_builtin_web_search(monkeypatch):
    client = LLMClient(
        LLMSpec(
            provider="custom",
            model="kimi-k3",
            api_key="sk-test",
            base_url="https://api.moonshot.ai/v1",
        )
    )
    captured: dict = {}
    monkeypatch.setattr(client, "_client", _fake_chat_client(captured))
    assert client.complete("hi", max_tokens=16, retries=0) == "OK"
    assert "tools" not in captured
    assert captured.get("reasoning_effort") == "low"
    assert "extra_body" not in captured
    assert "temperature" not in captured
    assert "max_completion_tokens" in captured
    assert "max_tokens" not in captured


def test_complete_kimi_k26_searches_then_chats_without_builtin_tool(monkeypatch):
    client = LLMClient(
        LLMSpec(
            provider="custom",
            model="kimi-k2.6",
            api_key="sk-test",
            base_url="https://api.moonshot.ai/v1",
            web_search=True,
        )
    )
    captured: dict = {}
    monkeypatch.setattr(client, "_client", _fake_chat_client(captured))
    monkeypatch.setattr(
        client,
        "_moonshot_search_results",
        lambda _query: [{"title": "Source", "url": "https://example.com/a", "snippet": "A fact."}],
    )
    result = client.complete("hi", max_tokens=16, retries=0)
    assert result.startswith("OK")
    assert "https://example.com/a" in result
    assert "tools" not in captured
    assert "https://example.com/a" in captured["messages"][-1]["content"]
    assert captured.get("extra_body") == {"thinking": {"type": "disabled"}}


def test_apply_retrieval_timeout_web_search_and_defaults():
    from moyo.llm.client import (
        PARAPHRASER_TIMEOUT,
        RETRIEVAL_TIMEOUT_DEFAULT,
        RETRIEVAL_TIMEOUT_REASONING,
        RETRIEVAL_TIMEOUT_RERUN,
        RETRIEVAL_TIMEOUT_WEB_SEARCH,
        SNAPSHOT_TIMEOUT,
        apply_retrieval_timeout,
    )

    gpt = LLMSpec(provider="openai", model="gpt-4o", api_key="x")
    kimi = LLMSpec(provider="custom", model="kimi-k3", api_key="x")
    qwen = LLMSpec(provider="custom", model="qwen3.8-max", api_key="x")
    sol = LLMSpec(provider="openai", model="gpt-5.6-sol", api_key="x")
    assert RETRIEVAL_TIMEOUT_DEFAULT == 120
    assert SNAPSHOT_TIMEOUT == 120
    assert PARAPHRASER_TIMEOUT == 120
    assert RETRIEVAL_TIMEOUT_REASONING == 240
    assert RETRIEVAL_TIMEOUT_WEB_SEARCH == 300
    assert RETRIEVAL_TIMEOUT_RERUN == 480
    assert apply_retrieval_timeout(gpt, None) == RETRIEVAL_TIMEOUT_DEFAULT
    assert apply_retrieval_timeout(gpt, SNAPSHOT_TIMEOUT) == SNAPSHOT_TIMEOUT
    assert apply_retrieval_timeout(kimi, None) == RETRIEVAL_TIMEOUT_REASONING
    assert apply_retrieval_timeout(qwen, SNAPSHOT_TIMEOUT) == RETRIEVAL_TIMEOUT_REASONING
    assert apply_retrieval_timeout(sol, None) == RETRIEVAL_TIMEOUT_REASONING
    assert apply_retrieval_timeout(gpt, SNAPSHOT_TIMEOUT, web_search=True) == (
        RETRIEVAL_TIMEOUT_WEB_SEARCH
    )
    assert apply_retrieval_timeout(gpt, RETRIEVAL_TIMEOUT_RERUN) == RETRIEVAL_TIMEOUT_RERUN
    assert apply_retrieval_timeout(kimi, RETRIEVAL_TIMEOUT_RERUN) == RETRIEVAL_TIMEOUT_RERUN
    assert apply_retrieval_timeout(
        gpt, RETRIEVAL_TIMEOUT_RERUN, web_search=True
    ) == RETRIEVAL_TIMEOUT_RERUN


def test_get_retrieval_llms_uses_shared_timeouts_not_product(monkeypatch):
    from moyo.llm import registry as reg
    from moyo.llm.client import (
        RETRIEVAL_TIMEOUT_DEFAULT,
        RETRIEVAL_TIMEOUT_REASONING,
        RETRIEVAL_TIMEOUT_WEB_SEARCH,
    )
    from moyo.llm.registry import retrieval_model_id

    specs = [
        LLMSpec(provider="openai", model="gpt-4o", api_key="x", timeout=120),
        LLMSpec(
            provider="custom",
            model="qwen3.8-max",
            api_key="x",
            base_url="https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
            timeout=120,
            max_tokens=8192,
        ),
    ]
    monkeypatch.setattr(reg, "get_retrieval_specs", lambda include_optional=False: list(specs))
    qwen_id = retrieval_model_id(specs[1])
    clients = reg.get_retrieval_llms(web_search_model_ids={qwen_id})
    by_model = {c.spec.model: c for c in clients}
    assert by_model["gpt-4o"].spec.timeout == RETRIEVAL_TIMEOUT_DEFAULT
    assert not by_model["gpt-4o"].spec.web_search
    assert by_model["qwen3.8-max"].spec.timeout == RETRIEVAL_TIMEOUT_WEB_SEARCH
    assert by_model["qwen3.8-max"].spec.web_search
    assert by_model["qwen3.8-max"].spec.max_tokens >= 16384
    assert by_model["qwen3.8-max"].spec.reasoning_effort == "high"

    plain = {c.spec.model: c for c in reg.get_retrieval_llms()}
    assert plain["qwen3.8-max"].spec.timeout == RETRIEVAL_TIMEOUT_REASONING
    assert not plain["qwen3.8-max"].spec.web_search
    assert plain["qwen3.8-max"].spec.reasoning_effort == "high"

    mapped = {c.spec.model: c for c in reg.get_retrieval_llms(reasoning_effort="medium")}
    assert mapped["qwen3.8-max"].spec.reasoning_effort == "medium"
    assert mapped["qwen3.8-max"].spec.max_tokens >= 16384


def test_desk_map_stays_on_one_frontier_model(monkeypatch):
    """A desk MoyoMap asks for GPT-6.2 Sol. A miss must not fan out to the retrieval list."""
    from moyo.llm import registry as reg

    llama = LLMSpec(
        provider="custom",
        model="meta-llama/llama-3.3-70b-instruct",
        api_key="x",
        label="Llama 3.3 70B Instruct",
    )
    sonnet = LLMSpec(
        provider="anthropic",
        model="claude-sonnet-4-6",
        api_key="x",
        label="Claude (Anthropic Sonnet)",
    )
    deepseek = LLMSpec(
        provider="custom",
        model="deepseek/deepseek-chat",
        api_key="x",
        label="DeepSeek Chat",
    )
    kimi = LLMSpec(
        provider="custom",
        model="kimi-k2.6",
        api_key="x",
        label="Kimi (Moonshot kimi-k2.6)",
    )
    maverick = LLMSpec(
        provider="custom",
        model="meta-llama/llama-4-maverick",
        api_key="x",
        label="Llama 4 Maverick",
    )
    sol = LLMSpec(
        provider="openai",
        model="gpt-6.2-sol",
        api_key="sk-openai",
        label="ChatGPT (OpenAI gpt-6.2-sol)",
        max_tokens=8192,
    )
    astra = LLMSpec(
        provider="openai",
        model="gpt-6.2-astra",
        api_key="sk-openai",
        label="ChatGPT (OpenAI gpt-6.2-astra)",
        max_tokens=8192,
    )
    opus = LLMSpec(
        provider="anthropic",
        model="claude-opus-5.5",
        api_key="sk-ant",
        label="Claude (Anthropic Opus 5.5)",
        max_tokens=8192,
    )
    defaults = [llama, sonnet, deepseek, kimi, maverick]
    catalog = [*defaults, sol, astra, opus]

    def specs(*, include_optional=False):
        return list(catalog if include_optional else defaults)

    monkeypatch.setattr(reg, "get_retrieval_specs", specs)
    monkeypatch.setattr(reg, "default_spec", lambda: LLMSpec(provider="openai", model="gpt-4o", api_key="x"))

    chosen = reg.get_retrieval_llms(
        ["openai:gpt-6.2-sol"],
        web_search_model_ids={"openai:gpt-6.2-sol"},
    )
    assert [client.spec.model for client in chosen] == ["gpt-6.2-sol"]
    assert chosen[0].spec.web_search is True

    astra_only = reg.get_retrieval_llms(
        ["openai:gpt-6.2-astra"],
        web_search_model_ids={"openai:gpt-6.2-astra"},
    )
    assert [client.spec.model for client in astra_only] == ["gpt-6.2-astra"]
    assert astra_only[0].spec.web_search is True

    monkeypatch.setattr(reg, "_spec_has_auth", lambda spec: spec.model != "gpt-6.2-sol")
    fallback = reg.get_retrieval_llms(
        ["openai:gpt-6.2-sol"],
        web_search_model_ids={"openai:gpt-6.2-sol"},
    )
    assert [client.spec.model for client in fallback] == ["claude-opus-5.5"]
    assert fallback[0].spec.web_search is True

    monkeypatch.setattr(reg, "_spec_has_auth", lambda spec: spec.model != "gpt-6.2-astra")
    astra_fallback = reg.get_retrieval_llms(
        ["openai:gpt-6.2-astra"],
        web_search_model_ids={"openai:gpt-6.2-astra"},
    )
    assert [client.spec.model for client in astra_fallback] == ["claude-opus-5.5"]
    assert [client.spec.model for client in astra_fallback] != [spec.model for spec in defaults]

    fanout = reg.get_retrieval_llms(["not-a-real-model"])
    assert [client.spec.model for client in fanout] == [spec.model for spec in defaults]

    class Failed:
        status = "fail"
        reason = "model_not_found"

    monkeypatch.setattr(reg, "_spec_has_auth", lambda spec: True)
    monkeypatch.delenv("MOYO_CLOUD_TEST", raising=False)
    monkeypatch.setattr("moyo.llm.testing.is_test_mode", lambda: False)
    monkeypatch.setattr(
        "moyo.publicside.gatherpublicsources.explorer.probe_llm",
        lambda *_args, **_kwargs: Failed(),
    )
    probed = reg.prefer_reachable_frontier(
        reg.get_retrieval_llms(["openai:gpt-6.2-sol"], web_search_model_ids={"openai:gpt-6.2-sol"}),
        ["openai:gpt-6.2-sol"],
        web_search_model_ids={"openai:gpt-6.2-sol"},
    )
    assert [client.spec.model for client in probed] == ["claude-opus-5.5"]
    probed_astra = reg.prefer_reachable_frontier(
        reg.get_retrieval_llms(["openai:gpt-6.2-astra"], web_search_model_ids={"openai:gpt-6.2-astra"}),
        ["openai:gpt-6.2-astra"],
        web_search_model_ids={"openai:gpt-6.2-astra"},
    )
    assert [client.spec.model for client in probed_astra] == ["claude-opus-5.5"]


def test_complete_openai_skips_web_search_by_default(monkeypatch):
    client = LLMClient(LLMSpec(provider="openai", model="gpt-5.6-sol", api_key="sk-test"))
    captured: dict = {}

    class FakeCompletions:
        def create(self, **kwargs):
            captured.update(kwargs)

            class Msg:
                content = "OK"
                tool_calls = None

            class Choice:
                message = Msg()

            class Resp:
                choices = [Choice()]
                citations = None

            return Resp()

    class FakeChat:
        completions = FakeCompletions()

    class FakeClient:
        chat = FakeChat()
        responses = None

    monkeypatch.setattr(client, "_client", FakeClient())
    assert client.complete("hi", max_tokens=16, retries=0) == "OK"
    assert "tools" not in captured


def test_responses_api_appends_url_citations():
    class Part:
        type = "output_text"
        text = "Gonzalez filed a disclosure."
        annotations = [
            {
                "type": "url_citation",
                "url": "https://disclosures-clerk.house.gov/public_disc/financial-pdfs/2023/10054321.pdf",
                "title": "House financial disclosure",
            }
        ]

    class Message:
        type = "message"
        content = [Part()]

    class Resp:
        output_text = "Gonzalez filed a disclosure."
        output = [Message()]

    text = _responses_output_text(Resp())
    assert "https://disclosures-clerk.house.gov/public_disc/financial-pdfs/2023/10054321.pdf" in text
    assert "House financial disclosure" in text


def test_chat_completions_keep_search_result_urls():
    class Resp:
        citations = None
        choices = []
        model_extra = {
            "search_info": {
                "search_results": [
                    {"title": "FEC candidate", "url": "https://www.fec.gov/data/candidate/H6TX15112/"}
                ]
            }
        }

    cites = _citations_from_response(Resp())
    assert cites == ["FEC candidate — https://www.fec.gov/data/candidate/H6TX15112/"]


def test_perplexity_agent_keeps_answer_and_source_urls_not_snippets():
    text = _perplexity_agent_text(
        {
            "status": "completed",
            "output": [
                {
                    "type": "search_results",
                    "results": [
                        {
                            "id": 1,
                            "title": "Acme filing",
                            "url": "https://example.com/acme",
                            "snippet": "This snippet must not become answer text.",
                            "date": "2026-01-02",
                        }
                    ],
                },
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [
                        {"type": "reasoning", "text": "Hidden chain of thought."},
                        {
                            "type": "output_text",
                            "text": "Acme opened a Berlin office.",
                            "annotations": [
                                {
                                    "type": "url_citation",
                                    "title": "City register",
                                    "url": "https://example.com/register",
                                }
                            ],
                        },
                    ],
                },
            ],
        }
    )
    assert text.startswith("Acme opened a Berlin office.")
    assert "Hidden chain of thought" not in text
    assert "must not become answer text" not in text
    assert "Acme filing — https://example.com/acme" in text
    assert "City register — https://example.com/register" in text


def test_perplexity_agent_failed_status_without_text_raises():
    with pytest.raises(RuntimeError, match="rate limit"):
        _perplexity_agent_text(
            {"status": "failed", "error": {"message": "rate limit"}, "output": []}
        )


def test_perplexity_agent_request_uses_fast_effort(monkeypatch):
    captured: dict = {}

    class FakeResp:
        status_code = 200
        text = ""

        def json(self):
            return {
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": "OK"}],
                    }
                ],
            }

    def fake_post(url, **kwargs):
        captured["url"] = url
        captured["json"] = kwargs["json"]
        captured["headers"] = kwargs["headers"]
        return FakeResp()

    monkeypatch.setattr("httpx.post", fake_post)
    client = LLMClient(
        LLMSpec(
            provider="perplexity",
            model="fast",
            api_key="pplx-test",
            base_url="https://api.perplexity.ai",
            max_tokens=128,
            timeout=30,
            max_retries=0,
            reasoning_effort="low",
        )
    )
    assert client.complete("Who founded Acme?", system="Be brief", retries=0) == "OK"
    assert captured["url"] == "https://api.perplexity.ai/v1/agent"
    assert captured["json"]["effort"] == "fast"
    assert captured["json"]["input"] == "Who founded Acme?"
    assert captured["json"]["instructions"] == "Be brief"
    assert captured["json"]["max_output_tokens"] == 128
    assert "model" not in captured["json"]
    assert "tools" not in captured["json"]
    assert captured["headers"]["Authorization"] == "Bearer pplx-test"
    spec = LLMSpec(provider="perplexity", model="fast", api_key="pplx-test", timeout=30)
    assert apply_retrieval_timeout(spec) == 300
    medium = LLMSpec(provider="perplexity", model="medium", api_key="pplx-test", timeout=480)
    assert apply_retrieval_timeout(medium) == 480


def test_perplexity_agent_request_uses_medium_effort(monkeypatch):
    captured: dict = {}

    class FakeResp:
        status_code = 200
        text = ""

        def json(self):
            return {
                "status": "completed",
                "output_text": "From convenience field.",
                "output": [
                    {
                        "type": "search_results",
                        "results": [
                            {
                                "title": "SEC filing",
                                "url": "https://example.com/sec",
                                "snippet": "omit this",
                            }
                        ],
                    }
                ],
            }

    def fake_post(url, **kwargs):
        captured["url"] = url
        captured["json"] = kwargs["json"]
        return FakeResp()

    monkeypatch.setattr("httpx.post", fake_post)
    client = LLMClient(
        LLMSpec(
            provider="perplexity",
            model="medium",
            api_key="pplx-test",
            base_url="https://api.perplexity.ai",
            max_tokens=2048,
            timeout=480,
            max_retries=0,
            reasoning_effort="medium",
        )
    )
    text = client.complete("Who founded Acme?", retries=0)
    assert captured["json"]["effort"] == "medium"
    assert text.startswith("From convenience field.")
    assert "SEC filing — https://example.com/sec" in text
    assert "omit this" not in text
