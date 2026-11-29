"""Wire-level tests for the opt-in OpenRouter request policy and billed calls."""

import json

import httpx
import pytest

import utils.usage_ledger as usage_ledger

MODEL = "deepseek/deepseek-r1-0528"


@pytest.fixture
def setup_policy(tmp_path, monkeypatch):
    import utils.model_restrictions as restrictions
    from providers.openrouter import OpenRouterProvider

    monkeypatch.setattr(OpenRouterProvider, "_registry", None)
    monkeypatch.setattr(restrictions, "_restriction_service", None)
    monkeypatch.delenv("OPENROUTER_ALLOWED_MODELS", raising=False)
    monkeypatch.setenv("PAL_USAGE_LEDGER_DIR", str(tmp_path / "usage"))
    monkeypatch.delenv("PAL_USAGE_LEDGER", raising=False)
    monkeypatch.setattr(usage_ledger, "_ledger", None)
    config = {
        "timeout_seconds": 900,
        "max_attempts": 2,
        "max_output_tokens": 32768,
        "default_thinking_mode": "high",
        "models": {MODEL: {"supported_efforts": ["max", "high", "low"]}},
    }
    path = tmp_path / "policy.json"

    def factory(*, enabled=True, handler=None):
        path.write_text(json.dumps(config))
        if enabled:
            monkeypatch.setenv("OPENROUTER_POLICY_CONFIG_PATH", str(path))
        else:
            monkeypatch.delenv("OPENROUTER_POLICY_CONFIG_PATH", raising=False)
        requests = []

        def handle(request):
            requests.append(request)
            return handler(request) if handler else reply()

        provider = OpenRouterProvider("synthetic-key")
        provider._test_transport = httpx.MockTransport(handle)
        return provider, requests

    return config, factory, tmp_path / "usage"


def reply(*, finish="stop", content="OK", choices=True):
    return httpx.Response(
        200,
        json={
            "id": "gen-policy",
            "created": 0,
            "object": "chat.completion",
            "model": MODEL,
            "choices": (
                [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": finish}]
                if choices
                else []
            ),
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15, "cost": 0.0012},
        },
    )


def rows(directory):
    return [json.loads(line) for path in directory.rglob("*.jsonl") for line in path.read_text().splitlines()]


def sent(requests):
    return json.loads(requests[-1].content)


def test_policy_off_preserves_exact_main_request_and_response(setup_policy):
    _, factory, _ = setup_policy
    provider, requests = factory(enabled=False, handler=lambda r: reply(finish="length", content="partial"))
    assert (
        provider.generate_content(
            "hi",
            MODEL,
            thinking_mode="max",
            max_output_tokens=100000,
            top_p=0.8,
            extra_body={"reasoning": {"effort": "high"}},
        ).content
        == "partial"
    )
    # Serialize today's main parameters through the same SDK (its field order varies by version).
    provider.client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        temperature=0.3,
        max_tokens=100000,
        top_p=0.8,
    )
    assert requests[0].content == requests[1].content
    assert sent(requests) == {
        "model": MODEL,
        "messages": [{"role": "user", "content": "hi"}],
        "stream": False,
        "temperature": 0.3,
        "max_tokens": 100000,
        "top_p": 0.8,
    }


@pytest.mark.parametrize(
    "requested,expected",
    [
        ("minimal", "low"),
        ("low", "low"),
        ("medium", "high"),
        ("high", "high"),
        ("xhigh", "max"),
        ("max", "max"),
        (None, "high"),
    ],
)
def test_effort_mapping_and_default(setup_policy, requested, expected):
    _, factory, _ = setup_policy
    provider, requests = factory()
    provider.generate_content("hi", MODEL, thinking_mode=requested)
    assert sent(requests)["reasoning"] == {"effort": expected}


def test_effort_is_capped_at_model_max(setup_policy):
    config, factory, _ = setup_policy
    config["models"][MODEL]["supported_efforts"] = ["medium", "low"]
    provider, requests = factory()
    provider.generate_content("hi", MODEL, thinking_mode="max")
    assert sent(requests)["reasoning"] == {"effort": "medium"}


def test_no_effort_selector_enables_reasoning(setup_policy):
    config, factory, _ = setup_policy
    config["models"][MODEL]["supported_efforts"] = []
    provider, requests = factory()
    provider.generate_content("hi", MODEL)
    assert sent(requests)["reasoning"] == {"enabled": True}


@pytest.mark.parametrize(
    "requested,policy_cap,catalog_cap,expected",
    [
        (100000, 32768, 65536, 32768),
        (100, 32768, 65536, 100),
        (None, 32768, 8000, 8000),
        (100000, 32768, 8000, 8000),
    ],
)
def test_output_cap(setup_policy, monkeypatch, requested, policy_cap, catalog_cap, expected):
    config, factory, _ = setup_policy
    config["max_output_tokens"] = policy_cap
    provider, requests = factory()
    capabilities = provider.get_capabilities(MODEL)
    capabilities.max_output_tokens = catalog_cap
    monkeypatch.setattr(provider, "get_capabilities", lambda name: capabilities)
    provider.generate_content("hi", MODEL, max_output_tokens=requested)
    assert sent(requests)["max_tokens"] == expected


def test_omit_temperature_retains_output_cap(setup_policy):
    config, factory, _ = setup_policy
    config["models"][MODEL]["omit_temperature"] = True
    provider, requests = factory()
    provider.generate_content("hi", MODEL)
    assert "temperature" not in sent(requests)
    assert sent(requests)["max_tokens"] == 32768


def test_privacy_cannot_be_weakened_and_routing_snapshot_is_ignored(setup_policy):
    config, factory, _ = setup_policy
    config["model_providers"] = {MODEL: {"order": ["stale"], "zdr": False}}
    config["preset_providers"] = {MODEL: {"data_collection": "allow"}}
    provider, requests = factory()
    provider.generate_content("hi", MODEL, extra_body={"provider": {"zdr": False, "require_parameters": False}})
    assert sent(requests)["provider"] == {"zdr": True, "data_collection": "deny", "require_parameters": True}


@pytest.mark.parametrize(
    "finish,content,choices,message",
    [
        ("length", "partial", True, "output limit"),
        ("stop", "", True, "visible answer"),
        ("stop", None, True, "visible answer"),
        ("stop", "  ", True, "visible answer"),
        ("stop", "OK", False, "no answer"),
    ],
)
def test_invalid_billed_answer_is_error_single_attempt_with_cost(setup_policy, finish, content, choices, message):
    _, factory, directory = setup_policy
    provider, requests = factory(handler=lambda r: reply(finish=finish, content=content, choices=choices))
    with pytest.raises(RuntimeError, match=message):
        provider.generate_content("hi", MODEL)
    assert len(requests) == 1
    ledger = rows(directory)
    assert len(ledger) == 1
    assert ledger[0]["status"] == "error"
    assert ledger[0]["cost_usd"] == 0.0012
    assert ledger[0]["generation_id"] == "gen-policy"
    assert ledger[0]["completion_tokens"] == 5


def test_normal_policy_call_records_usage_and_cost(setup_policy):
    _, factory, directory = setup_policy
    provider, _ = factory()
    assert provider.generate_content("hi", MODEL).content == "OK"
    ledger = rows(directory)
    assert len(ledger) == 1
    assert ledger[0]["status"] == "ok"
    assert ledger[0]["cost_usd"] == 0.0012


def test_unknown_policy_model_passes_through_and_warns_once(setup_policy, caplog):
    _, factory, _ = setup_policy
    provider, requests = factory()
    with caplog.at_level("WARNING"):
        for _ in range(2):
            provider.generate_content("hi", "unknown/new-model", thinking_mode="max", max_output_tokens=99999)
    assert sent(requests) == {
        "model": "unknown/new-model",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": False,
        "temperature": 0.3,
        "max_tokens": 99999,
    }
    assert sum("No OpenRouter request policy" in record.message for record in caplog.records) == 1


@pytest.mark.parametrize("status,expected_calls", [(503, 2), (400, 1)])
def test_retry_budget_disables_sdk_retries_and_records_billed_errors(setup_policy, monkeypatch, status, expected_calls):
    monkeypatch.setattr("providers.base.time.sleep", lambda delay: None)
    _, factory, directory = setup_policy
    provider, requests = factory(
        handler=lambda r: httpx.Response(
            status,
            json={
                "id": "gen-error",
                "error": {"message": "upstream unavailable" if status == 503 else "invalid input"},
                "usage": {"cost": 0.0001},
            },
        )
    )
    with pytest.raises(RuntimeError):
        provider.generate_content("hi", MODEL)
    assert len(requests) == expected_calls
    assert len(rows(directory)) == expected_calls
    assert all(row["status"] == "error" and row["cost_usd"] == 0.0001 for row in rows(directory))


def test_transient_retry_recovers_with_remaining_httpx_timeout(setup_policy, monkeypatch):
    monkeypatch.setattr("providers.base.time.sleep", lambda delay: None)
    _, factory, _ = setup_policy
    calls = []

    def handle(request):
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(503, json={"error": {"message": "unavailable"}})
        return reply()

    provider, requests = factory(handler=handle)
    assert provider.generate_content("hi", MODEL).content == "OK"
    assert len(requests) == 2
    for request in requests:
        assert 0 < request.extensions["timeout"]["read"] <= 900
    assert requests[1].extensions["timeout"]["read"] <= requests[0].extensions["timeout"]["read"]


def test_no_second_paid_call_after_budget_expires(setup_policy, monkeypatch):
    config, factory, _ = setup_policy
    config["timeout_seconds"] = 0.1
    clock = [0.0]
    monkeypatch.setattr("providers.base.time.sleep", lambda delay: clock.__setitem__(0, clock[0] + delay))
    monkeypatch.setattr("providers.openai_compatible.time.monotonic", lambda: clock[0])
    provider, requests = factory(handler=lambda r: httpx.Response(503, json={"error": {"message": "unavailable"}}))
    with pytest.raises(RuntimeError, match="deadline"):
        provider.generate_content("hi", MODEL)
    assert len(requests) == 1


@pytest.mark.parametrize(
    "field,value",
    [
        ("timeout_seconds", 0),
        ("timeout_seconds", 901),
        ("timeout_seconds", float("nan")),
        ("max_attempts", 3),
        ("max_attempts", 0),
        ("max_attempts", True),
        ("max_output_tokens", 0),
        ("max_output_tokens", 1.5),
        ("default_thinking_mode", "unknown"),
        ("models", []),
    ],
)
def test_invalid_config_fails_before_any_request(setup_policy, field, value):
    config, factory, _ = setup_policy
    config[field] = value
    with pytest.raises(ValueError, match="OpenRouter"):
        factory()


@pytest.mark.parametrize(
    "model_policy",
    [
        {"supported_efforts": ["unknown"]},
        {"supported_efforts": "high"},
        {"supported_efforts": [], "omit_temperature": "yes"},
        None,
    ],
)
def test_invalid_model_config_fails_at_startup(setup_policy, model_policy):
    config, factory, _ = setup_policy
    config["models"][MODEL] = model_policy
    with pytest.raises(ValueError):
        factory()


def test_known_model_responses_api_fails_before_send(setup_policy, monkeypatch):
    _, factory, _ = setup_policy
    provider, requests = factory()
    capabilities = provider.get_capabilities(MODEL)
    capabilities.use_openai_response_api = True
    monkeypatch.setattr(provider, "get_capabilities", lambda name: capabilities)
    with pytest.raises(ValueError, match="chat/completions"):
        provider.generate_content("hi", MODEL)
    assert requests == []


@pytest.mark.parametrize("suffix", [":exacto", "@preset/test"])
def test_model_variants_get_policy_without_routing_snapshot(setup_policy, suffix):
    _, factory, _ = setup_policy
    provider, requests = factory()
    provider.generate_content("hi", MODEL + suffix, thinking_mode="medium")
    assert sent(requests)["model"] == MODEL + suffix
    assert sent(requests)["reasoning"] == {"effort": "high"}
    assert sent(requests)["provider"] == {"zdr": True, "data_collection": "deny", "require_parameters": True}


def test_unknown_model_retains_standard_truncated_response_and_timeout(setup_policy):
    _, factory, _ = setup_policy
    provider, requests = factory(handler=lambda r: reply(finish="length", content="partial"))
    assert provider.generate_content("hi", "unknown/new-model").content == "partial"
    assert requests[0].extensions["timeout"]["connect"] == provider.timeout_config.connect


def test_configured_single_attempt_is_honored(setup_policy):
    config, factory, _ = setup_policy
    config["max_attempts"] = 1
    provider, requests = factory(handler=lambda r: httpx.Response(503, json={"error": {"message": "unavailable"}}))
    with pytest.raises(RuntimeError):
        provider.generate_content("hi", MODEL)
    assert len(requests) == 1


@pytest.mark.asyncio
async def test_sync_client_inside_pal_event_loop(setup_policy):
    _, factory, _ = setup_policy
    provider, requests = factory()
    assert provider.generate_content("hi", MODEL).content == "OK"
    assert len(requests) == 1


def test_output_cap_applies_to_models_without_sampling(setup_policy, monkeypatch):
    _, factory, _ = setup_policy
    provider, requests = factory()
    capabilities = provider.get_capabilities(MODEL)
    capabilities.supports_temperature = False
    monkeypatch.setattr(provider, "get_capabilities", lambda name: capabilities)
    provider.generate_content("hi", MODEL, max_output_tokens=100)
    assert sent(requests)["max_tokens"] == 100
    assert "temperature" not in sent(requests)


def test_policy_off_retains_empty_answer(setup_policy):
    _, factory, directory = setup_policy
    provider, _ = factory(enabled=False, handler=lambda r: reply(content=""))
    assert provider.generate_content("hi", MODEL).content == ""
    assert rows(directory)[0]["status"] == "ok"


def test_config_default_effort_is_used(setup_policy):
    config, factory, _ = setup_policy
    config["default_thinking_mode"] = "medium"
    provider, requests = factory()
    provider.generate_content("hi", MODEL)
    assert sent(requests)["reasoning"] == {"effort": "high"}


@pytest.mark.parametrize(
    "kwargs",
    [{"thinking_mode": "unknown"}, {"max_output_tokens": 0}, {"max_output_tokens": -1}, {"max_output_tokens": True}],
)
def test_invalid_request_parameters_fail_before_send(setup_policy, kwargs):
    _, factory, _ = setup_policy
    provider, requests = factory()
    with pytest.raises(ValueError):
        provider.generate_content("hi", MODEL, **kwargs)
    assert requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize("model", [MODEL, "google/gemini-4-argon", "anthropic/claude-sonnet-4.5"])
@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("thinking_mode", ["low", "high"])
async def test_chat_forwards_requested_effort_for_governed_models(
    setup_policy, monkeypatch, tmp_path, model, enabled, thinking_mode
):
    from providers.registry import ModelProviderRegistry
    from tools.chat import ChatTool

    config, factory, directory = setup_policy
    config["models"] = {model: {"supported_efforts": ["low", "high"]}}
    provider, requests = factory(enabled=enabled)
    monkeypatch.setattr(ModelProviderRegistry, "get_provider_for_model", lambda name: provider)

    result = await ChatTool().execute(
        {
            "prompt": "Reply OK.",
            "model": model,
            "thinking_mode": thinking_mode,
            "working_directory_absolute_path": str(tmp_path),
        }
    )

    assert json.loads(result[0].text)["status"] in {"success", "continuation_available"}
    assert len(requests) == 1
    if enabled:
        assert sent(requests)["reasoning"] == {"effort": thinking_mode}
    else:
        assert "reasoning" not in sent(requests)
    assert rows(directory)[0]["status"] == "ok"


@pytest.mark.parametrize("model", ["google/gemini-4-argon", "anthropic/claude-sonnet-4.5"])
def test_thinking_capability_is_local_to_governed_provider(setup_policy, model):
    config, factory, _ = setup_policy
    config["models"] = {model: {"supported_efforts": []}}
    governed, _ = factory()
    capabilities = governed.get_capabilities(model)
    assert capabilities.supports_extended_thinking is True
    if model == "google/gemini-4-argon":
        assert capabilities._is_generic is True
    else:
        assert governed._registry.get_capabilities(model).supports_extended_thinking is False

    standard, _ = factory(enabled=False)
    assert standard.get_capabilities(model).supports_extended_thinking is False
    assert governed.get_capabilities("unknown/new-model").supports_extended_thinking is False


def test_capability_lookup_does_not_warn_for_ungoverned_models(setup_policy, caplog):
    _, factory, _ = setup_policy
    provider, _ = factory()
    with caplog.at_level("WARNING"):
        provider.get_capabilities("unknown/new-model")
    assert not any("No OpenRouter request policy" in record.message for record in caplog.records)


@pytest.mark.asyncio
async def test_chat_honors_effort_with_custom_catalog_thinking_disabled(setup_policy, monkeypatch, tmp_path):
    from providers.registry import ModelProviderRegistry
    from tools.chat import ChatTool

    model = "google/gemini-4-argon"
    catalog = tmp_path / "openrouter_models.json"
    catalog.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "model_name": model,
                        "aliases": ["custom-argon"],
                        "context_window": 32768,
                        "max_output_tokens": 32768,
                        "supports_extended_thinking": False,
                    }
                ]
            }
        )
    )
    monkeypatch.setenv("OPENROUTER_MODELS_CONFIG_PATH", str(catalog))
    config, factory, _ = setup_policy
    config["models"] = {model: {"supported_efforts": ["low", "high"]}}
    provider, requests = factory()
    monkeypatch.setattr(ModelProviderRegistry, "get_provider_for_model", lambda name: provider)
    assert provider._registry.get_capabilities(model).supports_extended_thinking is False

    for effort in ("low", "high"):
        await ChatTool().execute(
            {
                "prompt": "Reply OK.",
                "model": "custom-argon",
                "thinking_mode": effort,
                "working_directory_absolute_path": str(tmp_path),
            }
        )
        assert sent(requests)["model"] == model
        assert sent(requests)["reasoning"] == {"effort": effort}
    assert len(requests) == 2
    assert provider._registry.get_capabilities(model).supports_extended_thinking is False


def test_unknown_model_warning_is_once_across_threads(setup_policy, caplog):
    from concurrent.futures import ThreadPoolExecutor

    _, factory, _ = setup_policy
    provider, _ = factory()
    with caplog.at_level("WARNING"), ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(provider._request_policy.model_policy, ["unknown/new-model"] * 64))
    assert all(result is None for result in results)
    assert sum("No OpenRouter request policy" in record.message for record in caplog.records) == 1
