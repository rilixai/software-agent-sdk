"""Unit tests for the OpenHands MultiVerse Beaker integration (.beaker/)."""

from __future__ import annotations

import asyncio
import json
import sys
import textwrap
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
BEAKER_DIR = REPO_ROOT / ".beaker"

for _p in (
    str(BEAKER_DIR),
    str(REPO_ROOT / "openhands-sdk"),
    str(REPO_ROOT / "openhands-tools"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import beaker.tracing as beaker_tracing
from beaker import CaseResult, RetryableCaseError
from beaker.sdk.integration import (
    PinnedDatasetInfo,
    RolloutRuntime,
    SetupRuntime,
    validate_integration,
)
from beaker_multiverse.data import MultiVerseCaseInput, MultiVerseExpected, MultiVerseRow
from beaker_multiverse.errors import MAX_MODEL_CALLS_ALLOWED, SCOREABLE_TERMINATION_REASONS
from beaker_multiverse.models import (
    DEFAULT_MODEL,
    ModelSelection,
    parse_model_spec,
    provider_base_url,
)
from openhands.sdk import LLM, Agent, AgentContext
from openhands.sdk.context.condenser import LLMSummarizingCondenser
from openhands.sdk.context.prompts.sections.dynamic import DateTimeSection
from openhands.sdk.conversation.exceptions import ConversationRunError
from openhands.sdk.conversation.state import ConversationExecutionStatus
from openhands.sdk.event.condenser import Condensation
from openhands.sdk.event.conversation_error import ConversationErrorEvent
from openhands.sdk.event.llm_convertible.action import ActionEvent
from openhands.sdk.event.llm_convertible.message import MessageEvent
from openhands.sdk.event.llm_convertible.observation import (
    AgentErrorEvent,
    ObservationEvent,
    UserRejectObservation,
)
from openhands.sdk.llm.llm import LLMCallContext
from openhands.sdk.llm.message import Message, MessageToolCall, TextContent
from openhands.sdk.llm.options.chat_options import select_chat_options
from openhands.sdk.llm.options.responses_options import select_responses_options
from openhands.sdk.llm.utils.metrics import ResponseLatency, TokenUsage
from openhands.sdk.mcp.definition import MCPToolObservation
from openhands.sdk.tool.builtins.finish import FinishAction, FinishTool

import beaker_integration
from openhands_runner import (
    OpenHandsCandidateSession,
    _parse_model_calls,
    classify_worker_error,
    extract_simulation_datetime,
)
from openhands_worker import (
    ModelCallTracker,
    _extract_error_details,
    _extract_turn_calls,
    _resolve_turn_termination,
    build_worker_llm_kwargs,
    resolve_openhands_base_url,
)


# ---------------------------------------------------------------------------
# 1. Config, model defaults, targets & anti-hardcoding guardrails
# ---------------------------------------------------------------------------


def test_beaker_yaml_model_defaults() -> None:
    cfg = yaml.safe_load((BEAKER_DIR / "beaker.yaml").read_text(encoding="utf-8"))
    extra = cfg["config_defaults"]["extra"]
    assert extra["agent_model"] == "openrouter:deepseek/deepseek-v4.1-flash-1017"
    assert extra["user_simulator_model"] == "google:gemini-3.6-flash"
    integration_cfg = cfg["integrations"]["openhands-multiverse"]
    assert integration_cfg["scorer_model"] == "google:gemini-3.1-pro-preview"


def test_targets_exclude_beaker_and_respect_limits() -> None:
    targets = beaker_integration.integration.targets
    assert len(targets) == 1
    paths = tuple(targets[0].paths)
    assert paths == ("openhands-sdk/openhands/sdk", "openhands-tools/openhands/tools")
    for p in paths:
        assert ".beaker" not in p
        assert "openhands_worker" not in p
        assert "openhands_runner" not in p

    file_count = sum(
        1
        for rel in paths
        for f in (REPO_ROOT / rel).rglob("*")
        if f.is_file()
    )
    assert 0 < file_count < 2000

    # Zero symlinks anywhere in the repository (outside gitignored .beaker/.venv)
    symlinks = [
        p
        for p in REPO_ROOT.rglob("*")
        if ".venv" not in p.parts and ".git" not in p.parts and p.is_symlink()
    ]
    assert symlinks == []


def test_anti_hardcoding_guardrails_present() -> None:
    instr_path = BEAKER_DIR / "OPTIMIZATION_INSTRUCTIONS.md"
    assert instr_path.is_file()
    text = instr_path.read_text(encoding="utf-8")
    assert 200 < len(text) <= 8000
    low = text.lower()
    assert "strictly forbidden" in low
    assert "shopster_" in low
    assert ".beaker/" in low
    assert "generalizable" in low

    doc = (beaker_integration.__doc__ or "").lower()
    assert "strictly forbidden" in doc
    assert "shopster_" in doc
    assert ".beaker/" in doc


# ---------------------------------------------------------------------------
# 2. OpenHands LLM config parity across OpenAI, Anthropic, Google, OpenRouter
# ---------------------------------------------------------------------------


def test_llm_config_openai_gpt6_luna() -> None:
    sel = parse_model_spec("openai:gpt-6-luna")
    kwargs = build_worker_llm_kwargs(
        provider=sel.provider,
        model_id=sel.model_id,
        litellm_model=sel.litellm_model,
        api_key="sk-test",
        base_url=None,
    )
    assert kwargs["api_mode"] == "responses"
    assert kwargs["reasoning_effort"] == "high"
    assert kwargs["max_input_tokens"] == 922_000
    assert kwargs["max_output_tokens"] == 128_000
    assert kwargs["temperature"] is None
    assert kwargs["top_p"] is None
    assert kwargs["top_k"] is None
    assert kwargs["drop_params"] is True
    assert kwargs["timeout"] == 240
    assert kwargs["num_retries"] == 10
    assert kwargs["retry_min_wait"] == 1
    assert kwargs["retry_max_wait"] == 30
    assert kwargs["retry_multiplier"] == 1.0
    assert "base_url" not in kwargs
    assert kwargs["capability_overrides"] == {
        "supports_responses_api": True,
        "supports_reasoning_effort": True,
        "supports_sampling_params": False,
        "supports_prompt_cache_retention": False,
        "supports_vision": True,
    }

    llm = LLM(**kwargs)
    assert llm.uses_responses_api() is True
    assert llm.effective_max_input_tokens == 922_000
    assert llm.effective_max_output_tokens == 128_000
    opts = select_responses_options(llm, {}, include=None, store=None)
    assert opts["reasoning"] == {"effort": "high"}
    assert "reasoning.encrypted_content" in opts["include"]
    assert opts["store"] is False
    assert opts["max_output_tokens"] == 128_000
    assert "temperature" not in opts
    assert "top_p" not in opts
    assert "prompt_cache_retention" not in opts


@pytest.mark.parametrize("spec", ["anthropic:claude-opus-5-5", "anthropic:claude-sonnet-4-6"])
def test_llm_config_anthropic_adaptive_thinking(spec: str) -> None:
    sel = parse_model_spec(spec)
    kwargs = build_worker_llm_kwargs(
        provider=sel.provider,
        model_id=sel.model_id,
        litellm_model=sel.litellm_model,
        api_key="sk-ant-test",
        base_url=None,
    )
    assert kwargs["reasoning_effort"] is None
    assert kwargs["extended_thinking_budget"] == 0
    assert kwargs["litellm_extra_body"] == {
        "thinking": {"type": "adaptive", "display": "summarized"},
        "output_config": {"effort": "high"},
    }
    assert "base_url" not in kwargs

    llm = LLM(**kwargs)
    assert llm.uses_responses_api() is False
    assert llm.extended_thinking_budget == 0
    opts = select_chat_options(llm, {}, has_tools=True)
    assert opts["extra_body"] == {
        "thinking": {"type": "adaptive", "display": "summarized"},
        "output_config": {"effort": "high"},
    }
    assert "thinking" not in opts  # manual thinking must not be injected
    assert "reasoning_effort" not in opts


def test_llm_config_anthropic_manual_thinking() -> None:
    sel = parse_model_spec("anthropic:claude-sonnet-4-5")
    kwargs = build_worker_llm_kwargs(
        provider=sel.provider,
        model_id=sel.model_id,
        litellm_model=sel.litellm_model,
        api_key="sk-ant-test",
        base_url=None,
    )
    assert kwargs["reasoning_effort"] is None
    assert kwargs["extended_thinking_budget"] == 16_384
    assert "litellm_extra_body" not in kwargs

    llm = LLM(**kwargs)
    opts = select_chat_options(llm, {}, has_tools=True)
    assert opts["thinking"] == {"type": "enabled", "budget_tokens": 16_384}


@pytest.mark.parametrize(
    "spec",
    ["google:gemini-3.6-flash", "google:gemini-4-argon", "google:gemini-9-unknown-future"],
)
def test_llm_config_google_gemini_native_v1beta_and_reasoning(spec: str) -> None:
    sel = parse_model_spec(spec)
    kwargs = build_worker_llm_kwargs(
        provider=sel.provider,
        model_id=sel.model_id,
        litellm_model=sel.litellm_model,
        api_key="AIza-test",
        base_url=None,
    )
    # Forces native /v1beta (never LiteLLM's /v1alpha which Beaker provider_proxy 422s).
    assert kwargs["base_url"] == "https://generativelanguage.googleapis.com/v1beta"
    assert kwargs["reasoning_effort"] == "high"
    assert kwargs["max_output_tokens"] == 65_536
    assert kwargs["capability_overrides"]["supports_reasoning_effort"] is True

    llm = LLM(**kwargs)
    assert llm.uses_responses_api() is False
    opts = select_chat_options(llm, {}, has_tools=True)
    assert opts["reasoning_effort"] == "high"
    assert opts["max_completion_tokens"] == 65_536


@pytest.mark.parametrize(
    "spec",
    [
        "openrouter:deepseek/deepseek-v4.1-flash",
        "openrouter:deepseek/deepseek-v4.1-flash-1017",
    ],
)
def test_llm_config_openrouter_deepseek(spec: str) -> None:
    sel = parse_model_spec(spec)
    kwargs = build_worker_llm_kwargs(
        provider=sel.provider,
        model_id=sel.model_id,
        litellm_model=sel.litellm_model,
        api_key="or-test",
        base_url=None,
    )
    assert kwargs["base_url"] == "https://openrouter.ai/api/v1"
    assert kwargs["reasoning_effort"] == "high"
    assert kwargs["max_input_tokens"] == 868_928
    assert kwargs["max_output_tokens"] == 131_072
    assert kwargs["capability_overrides"]["supports_reasoning_effort"] is True

    llm = LLM(**kwargs)
    assert llm.uses_responses_api() is False
    opts = select_chat_options(llm, {}, has_tools=True)
    assert opts["reasoning_effort"] == "high"
    assert opts["max_completion_tokens"] == 131_072


def test_openrouter_deepseek_v41_flash_1017_wire_url_and_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify exact HTTP URL, headers, and Beaker-proxy-accepted JSON payload on the wire."""
    sel = parse_model_spec("openrouter:deepseek/deepseek-v4.1-flash-1017")
    kwargs = build_worker_llm_kwargs(
        provider=sel.provider,
        model_id=sel.model_id,
        litellm_model=sel.litellm_model,
        api_key="beaker-platform-placeholder-v1",
        base_url=provider_base_url(sel.provider, env={}),
    )
    kwargs["num_retries"] = 1
    llm = LLM(**kwargs)
    assert llm.uses_responses_api() is False

    captured: list[tuple[str, dict[str, str], dict[str, Any]]] = []

    def _fake_send(self: httpx.Client, request: httpx.Request, *args: Any, **kwargs: Any) -> Any:
        captured.append(
            (
                str(request.url),
                {k.lower(): v for k, v in request.headers.items()},
                json.loads(request.content.decode("utf-8")),
            )
        )
        raise RuntimeError("STOP_WIRE_CAPTURE")

    monkeypatch.setattr(httpx.Client, "send", _fake_send)

    tools = list(FinishTool.create())
    msgs = [
        Message(role="system", content=[TextContent(text="System instructions")]),
        Message(role="user", content=[TextContent(text="Complete the task")]),
        Message(
            role="assistant",
            content=[TextContent(text="Calling finish")],
            tool_calls=[
                MessageToolCall(
                    id="call_1",
                    name="finish",
                    arguments='{"message": "done"}',
                    origin="completion",
                )
            ],
        ),
        Message(role="tool", name="finish", tool_call_id="call_1", content=[TextContent(text="ok")]),
    ]
    ctx = LLMCallContext(prompt_cache_key="conv-1017", session_id="conv-1017")
    with pytest.raises(Exception, match="STOP_WIRE_CAPTURE"):
        llm.completion(msgs, tools=tools, call_context=ctx)

    assert len(captured) == 1
    url, headers, body = captured[0]
    assert url == "https://openrouter.ai/api/v1/chat/completions"
    assert headers["authorization"] == "Bearer beaker-platform-placeholder-v1"
    assert body["model"] == "deepseek/deepseek-v4.1-flash-1017"
    assert body["max_completion_tokens"] == 131_072
    assert body["reasoning_effort"] == "high"
    assert body["usage"] == {"include": True}
    assert body["prompt_cache_key"] == "conv-1017"
    assert "max_tokens" not in body
    assert "temperature" not in body
    assert "extra_body" not in body
    assert "api_key" not in body
    assert "base_url" not in body
    # DeepSeek uses string content serializer; verify messages & tools are well-formed.
    assert [m["role"] for m in body["messages"]] == ["system", "user", "assistant", "tool"]
    assert all(isinstance(m["content"], str) for m in body["messages"])
    assert body["tools"][0]["function"]["name"] == "finish"

    # Verify shared LLMSummarizingCondenser hits the exact same OpenRouter endpoint & model.
    captured.clear()
    condenser = LLMSummarizingCondenser(llm=llm)
    assert condenser.llm is llm
    with pytest.raises(Exception, match="STOP_WIRE_CAPTURE"):
        condenser.llm.completion([Message(role="user", content=[TextContent(text="summarize")])])
    assert len(captured) == 1
    cond_url, _, cond_body = captured[0]
    assert cond_url == "https://openrouter.ai/api/v1/chat/completions"
    assert cond_body["model"] == "deepseek/deepseek-v4.1-flash-1017"
    assert cond_body["reasoning_effort"] == "high"


def test_resolve_openhands_base_url_normalizes_google_and_openrouter() -> None:
    assert resolve_openhands_base_url("openai", None) is None
    assert resolve_openhands_base_url("anthropic", None) is None
    assert (
        resolve_openhands_base_url("google", None)
        == "https://generativelanguage.googleapis.com/v1beta"
    )
    assert (
        resolve_openhands_base_url("google", "https://generativelanguage.googleapis.com")
        == "https://generativelanguage.googleapis.com/v1beta"
    )
    assert (
        resolve_openhands_base_url("google", "https://generativelanguage.googleapis.com/v1beta/openai")
        == "https://generativelanguage.googleapis.com/v1beta"
    )
    assert (
        resolve_openhands_base_url("openrouter", None)
        == "https://openrouter.ai/api/v1"
    )


def test_shared_llm_with_condenser_counts_compaction_calls() -> None:
    sel = parse_model_spec("openai:gpt-6-luna")
    llm = LLM(
        **build_worker_llm_kwargs(
            provider=sel.provider,
            model_id=sel.model_id,
            litellm_model=sel.litellm_model,
            api_key="sk-test",
        )
    )
    condenser = LLMSummarizingCondenser(llm=llm)
    agent = Agent(llm=llm, tools=[], include_default_tools=["FinishTool"], condenser=condenser)

    assert agent.llm is llm
    assert agent.condenser is condenser
    assert condenser.llm is llm

    paused = {"count": 0}
    observed_events: list[tuple[int, int]] = []
    tracker = ModelCallTracker(
        max_model_calls=3,
        abort_fn=lambda: paused.__setitem__("count", paused["count"] + 1),
        on_call=lambda cum, turn: observed_events.append((cum, turn)),
    )
    tracker.observe_llm(llm)
    tracker.begin_turn(remaining_model_calls=3)

    # Simulate 2 agent calls + 2 condenser calls on the shared LLM telemetry.
    dummy_resp = SimpleNamespace(id="resp-1", usage=None)
    for i in range(4):
        dummy_resp = SimpleNamespace(id=f"resp-{i}", usage=None)
        if i % 2 == 0:
            agent.llm.telemetry.on_response(dummy_resp)
        else:
            condenser.llm.telemetry.on_response(dummy_resp)

    assert tracker.total_calls() == 4
    assert tracker.budget_exceeded is True
    assert "budget exceeded" in (tracker.budget_error or "")
    assert paused["count"] == 1
    assert observed_events == [(1, 1), (2, 2), (3, 3), (4, 4)]


# ---------------------------------------------------------------------------
# 3. Error classification & termination resolution
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("error_type", "error_msg", "status_code", "expected_bucket", "expected_reason"),
    [
        # 502 BadGateway (fixes 78cf09bc bug — even if HTML mentions policy/request blocked)
        ("BadGatewayError", "litellm.BadGatewayError: 502 Bad Gateway", 502, "transient_infra", None),
        (
            "BadGatewayError",
            "HTTP 502 Bad Gateway: request blocked by upstream edge policy",
            502,
            "transient_infra",
            None,
        ),
        ("LLMServiceUnavailableError", "LLM service unavailable (502)", 502, "transient_infra", None),
        ("LLMRateLimitError", "429 Too Many Requests", 429, "transient_infra", None),
        ("LLMTimeoutError", "LLM request timed out after 240s", None, "transient_infra", None),
        ("APIConnectionError", "Server disconnected without sending a response", None, "transient_infra", None),
        ("LLMNoResponseError", "LLM did not return a response", None, "transient_infra", None),
        # Scoreable failures -> scored 0
        ("LLMContextWindowExceedError", "input exceeds limit", 400, "scoreable_model", "context_window"),
        ("LLMContentPolicyViolationError", "blocked", 400, "scoreable_model", "policy_block"),
        ("BadRequestError", "maximum context length exceeded", 400, "scoreable_model", "context_window"),
        ("BadRequestError", "content_filter triggered", 400, "scoreable_model", "policy_block"),
        ("BadRequestError", "max_output_tokens reached", 400, "scoreable_model", "output_limit"),
        ("RuntimeError", "openhands model-call budget exceeded (budget: 320, used: 321)", None, "scoreable_model", "model_call_budget"),
        ("RuntimeError", "openhands turn exceeded 900s timeout", None, "scoreable_model", "turn_timeout"),
        # Setup/auth errors -> fatal/setup_infra (not retried, not scored 0)
        ("LLMAuthenticationError", "Invalid API key", 401, "setup_infra", None),
        ("RuntimeError", "HTTP 403 unauthorized", 403, "setup_infra", None),
    ],
)
def test_classify_worker_error(
    error_type: str,
    error_msg: str,
    status_code: int | None,
    expected_bucket: str,
    expected_reason: str | None,
) -> None:
    bucket, reason = classify_worker_error(error_type, error_msg, status_code=status_code)
    assert bucket == expected_bucket
    assert reason == expected_reason


def test_extract_error_details_unwraps_conversation_run_error() -> None:
    class FakeBadGatewayError(Exception):
        status_code = 502

    inner = FakeBadGatewayError("502 Bad Gateway from proxy")
    wrapped = ConversationRunError("conv-1", inner)
    err_type, err_msg, status_code = _extract_error_details(wrapped)
    assert err_type == "FakeBadGatewayError"
    assert status_code == 502
    assert "502 Bad Gateway" in err_msg


def test_resolve_turn_termination_stuck_and_max_iterations() -> None:
    tracker = ModelCallTracker(max_model_calls=320)
    stuck_conv = SimpleNamespace(state=SimpleNamespace(execution_status=ConversationExecutionStatus.STUCK))
    reason, err, emit_err = _resolve_turn_termination(
        conversation=stuck_conv,
        turn_events=[],
        tracker=tracker,
        abort_reason=None,
        abort_error=None,
    )
    assert reason == "stuck"
    assert reason in SCOREABLE_TERMINATION_REASONS
    assert emit_err is False
    assert "STUCK" in (err or "")

    err_conv = SimpleNamespace(state=SimpleNamespace(execution_status=ConversationExecutionStatus.ERROR))
    max_iter_ev = ConversationErrorEvent(
        source="environment",
        code="MaxIterationsReached",
        detail="Agent reached maximum iterations limit (320).",
    )
    reason2, err2, emit_err2 = _resolve_turn_termination(
        conversation=err_conv,
        turn_events=[max_iter_ev],
        tracker=tracker,
        abort_reason=None,
        abort_error=None,
    )
    assert reason2 == "model_call_budget"
    assert emit_err2 is False
    assert "320" in (err2 or "")


# ---------------------------------------------------------------------------
# 4. Trace fidelity: observation is_error, chronological ordering, per-step metrics
# ---------------------------------------------------------------------------


def test_extract_turn_calls_preserves_order_error_flags_and_per_step_metrics() -> None:
    act1 = ActionEvent(
        thought=[TextContent(text="step 1 thought")],
        action=None,
        tool_name="lookup_order",
        tool_call_id="call-1",
        tool_call=MessageToolCall(id="call-1", name="lookup_order", arguments='{"id": "1"}', origin="completion"),
        llm_response_id="resp-1",
    )
    obs1 = ObservationEvent(
        tool_name="lookup_order",
        tool_call_id="call-1",
        action_id=act1.id,
        observation=MCPToolObservation.from_text("database error", is_error=True, tool_name="lookup_order"),
    )
    msg1 = MessageEvent(
        source="agent",
        llm_message=Message(role="assistant", content=[TextContent(text="intermediate check")]),
        llm_response_id="resp-2",
    )
    cond1 = Condensation(
        forgotten_event_ids={act1.id},
        summary="compacted earlier lookup",
        summary_offset=0,
        llm_response_id="resp-cond",
    )
    act2a = ActionEvent(
        thought=[TextContent(text="step 2 parallel")],
        action=None,
        tool_name="fetch_item",
        tool_call_id="call-2a",
        tool_call=MessageToolCall(id="call-2a", name="fetch_item", arguments='{"sku": "A"}', origin="completion"),
        llm_response_id="resp-3",
    )
    act2b = ActionEvent(
        thought=[TextContent(text="step 2 parallel")],
        action=None,
        tool_name="bad_tool",
        tool_call_id="call-2b",
        tool_call=MessageToolCall(id="call-2b", name="bad_tool", arguments='{"x": 1}', origin="completion"),
        llm_response_id="resp-3",
    )
    obs2a = ObservationEvent(
        tool_name="fetch_item",
        tool_call_id="call-2a",
        action_id=act2a.id,
        observation=MCPToolObservation.from_text("ok item A", is_error=False, tool_name="fetch_item"),
    )
    err2b = AgentErrorEvent(
        tool_name="bad_tool",
        tool_call_id="call-2b",
        error="ValidationError: missing required field",
    )
    act3 = ActionEvent(
        thought=[TextContent(text="rejected call")],
        action=None,
        tool_name="danger_tool",
        tool_call_id="call-3",
        tool_call=MessageToolCall(id="call-3", name="danger_tool", arguments="{}", origin="completion"),
        llm_response_id="resp-4",
    )
    rej3 = UserRejectObservation(
        tool_name="danger_tool",
        tool_call_id="call-3",
        action_id=act3.id,
        rejection_reason="hook denied",
    )
    act_finish = ActionEvent(
        thought=[TextContent(text="all done")],
        action=FinishAction(message="Final answer here"),
        tool_name="finish",
        tool_call_id="call-4",
        tool_call=MessageToolCall(
            id="call-4",
            name="finish",
            arguments='{"message": "Final answer here"}',
            origin="completion",
        ),
        llm_response_id="resp-5",
    )

    step_usages = [
        TokenUsage(model="m", prompt_tokens=100, completion_tokens=10, cache_read_tokens=20, cache_write_tokens=5, response_id="resp-1"),
        TokenUsage(model="m", prompt_tokens=150, completion_tokens=15, cache_read_tokens=30, cache_write_tokens=0, response_id="resp-2"),
        TokenUsage(model="m", prompt_tokens=200, completion_tokens=25, cache_read_tokens=40, cache_write_tokens=10, response_id="resp-cond"),
        TokenUsage(model="m", prompt_tokens=250, completion_tokens=30, cache_read_tokens=50, cache_write_tokens=0, response_id="resp-3"),
        TokenUsage(model="m", prompt_tokens=300, completion_tokens=20, cache_read_tokens=60, cache_write_tokens=0, response_id="resp-4"),
        TokenUsage(model="m", prompt_tokens=350, completion_tokens=40, cache_read_tokens=70, cache_write_tokens=0, response_id="resp-5"),
    ]
    step_latencies = [
        ResponseLatency(model="m", latency=0.5, response_id="resp-1"),
        ResponseLatency(model="m", latency=0.4, response_id="resp-2"),
        ResponseLatency(model="m", latency=0.3, response_id="resp-cond"),
        ResponseLatency(model="m", latency=0.6, response_id="resp-3"),
        ResponseLatency(model="m", latency=0.2, response_id="resp-4"),
        ResponseLatency(model="m", latency=0.7, response_id="resp-5"),
    ]
    usage_delta = {
        "input_tokens": sum(u.prompt_tokens for u in step_usages),
        "output_tokens": sum(u.completion_tokens for u in step_usages),
        "cached_input_tokens": sum(u.cache_read_tokens for u in step_usages),
        "cache_write_input_tokens": sum(u.cache_write_tokens for u in step_usages),
    }

    final_text, calls = _extract_turn_calls(
        [act1, obs1, msg1, cond1, act2a, act2b, obs2a, err2b, act3, rej3, act_finish],
        provider="anthropic",
        model_id="claude-opus-5-5",
        usage_delta=usage_delta,
        step_token_usages=step_usages,
        step_latencies=step_latencies,
    )

    assert final_text == "Final answer here"
    # Exact chronological ordering: Action(resp-1), Message(resp-2), Condensation(resp-cond),
    # ActionBatch(resp-3), Action(resp-4), Finish(resp-5).
    assert len(calls) == 6
    assert [c["output_message"].get("tool_calls", []) for c in calls] == [
        ["lookup_order"],
        [],
        [],
        ["fetch_item", "bad_tool"],
        ["danger_tool"],
        ["finish"],
    ]
    assert calls[1]["output_message"]["content"] == "intermediate check"
    assert calls[2]["output_message"]["content"].startswith("[condensation]")

    # Actual observation error flags preserved (never hardcoded False).
    assert calls[0]["tool_calls"][0]["is_error"] is True
    assert "database error" in calls[0]["tool_calls"][0]["output"]
    assert calls[3]["tool_calls"][0]["is_error"] is False
    assert calls[3]["tool_calls"][1]["is_error"] is True
    assert "ValidationError" in calls[3]["tool_calls"][1]["output"]
    assert calls[4]["tool_calls"][0]["is_error"] is True
    assert "hook denied" in calls[4]["tool_calls"][0]["output"]

    # Per-step token, cache_read, cache_write, and duration_ms attribution.
    assert [c["input_tokens"] for c in calls] == [100, 150, 200, 250, 300, 350]
    assert [c["output_tokens"] for c in calls] == [10, 15, 25, 30, 20, 40]
    assert [c["cached_input_tokens"] for c in calls] == [20, 30, 40, 50, 60, 70]
    assert [c["cache_write_input_tokens"] for c in calls] == [5, 0, 10, 0, 0, 0]
    assert [round(c["duration_ms"], 1) for c in calls] == [500.0, 400.0, 300.0, 600.0, 200.0, 700.0]

    # Runner parser preserves cache_write_input_tokens, duration_ms, and is_error.
    normalized = _parse_model_calls(calls, default_provider="anthropic", default_model="claude-opus-5-5")
    assert normalized[0].cache_write_input_tokens == 5
    assert normalized[0].duration_ms == pytest.approx(500.0)
    assert normalized[0].tool_calls[0].is_error is True
    assert normalized[3].tool_calls[0].is_error is False
    assert normalized[3].tool_calls[1].is_error is True


def test_extract_turn_calls_empty_finish_message_falls_back_to_assistant_text() -> None:
    """Fix #4a: FinishAction(message='') must not drop accompanying thought/assistant text."""
    act_finish_empty = ActionEvent(
        thought=[TextContent(text="Full answer written in thought block.")],
        action=FinishAction(message=""),
        tool_name="finish",
        tool_call_id="call-fin-empty",
        tool_call=MessageToolCall(
            id="call-fin-empty",
            name="finish",
            arguments=json.dumps({"message": ""}),
            origin="completion",
        ),
        llm_response_id="resp-fin-empty",
    )
    final_text, calls = _extract_turn_calls(
        [act_finish_empty],
        provider="openai",
        model_id="gpt-6.1-sol",
        usage_delta={"input_tokens": 10, "output_tokens": 5, "cached_input_tokens": 0, "cache_write_input_tokens": 0},
    )
    assert final_text == "Full answer written in thought block."
    assert len(calls) == 1

    # Whitespace-only FinishAction.message falls back to prior MessageEvent text.
    prior_msg = MessageEvent(
        source="agent",
        llm_message=Message(role="assistant", content=[TextContent(text="Answer from assistant message.")]),
        llm_response_id="resp-msg",
    )
    act_finish_ws = ActionEvent(
        thought=[],
        action=FinishAction(message="   \n  "),
        tool_name="finish",
        tool_call_id="call-fin-ws",
        tool_call=MessageToolCall(
            id="call-fin-ws",
            name="finish",
            arguments=json.dumps({"message": "   \n  "}),
            origin="completion",
        ),
        llm_response_id="resp-fin-ws",
    )
    final_ws, _ = _extract_turn_calls(
        [prior_msg, act_finish_ws],
        provider="openai",
        model_id="gpt-6.1-sol",
        usage_delta={"input_tokens": 10, "output_tokens": 5, "cached_input_tokens": 0, "cache_write_input_tokens": 0},
    )
    assert final_ws == "Answer from assistant message."

    # Non-empty FinishAction.message still takes precedence unchanged.
    act_finish_explicit = ActionEvent(
        thought=[TextContent(text="Internal summary thought")],
        action=FinishAction(message="Explicit finish reply."),
        tool_name="finish",
        tool_call_id="call-fin-ok",
        tool_call=MessageToolCall(
            id="call-fin-ok",
            name="finish",
            arguments=json.dumps({"message": "Explicit finish reply."}),
            origin="completion",
        ),
        llm_response_id="resp-fin-ok",
    )
    final_explicit, _ = _extract_turn_calls(
        [prior_msg, act_finish_explicit],
        provider="openai",
        model_id="gpt-6.1-sol",
        usage_delta={"input_tokens": 10, "output_tokens": 5, "cached_input_tokens": 0, "cache_write_input_tokens": 0},
    )
    assert final_explicit == "Explicit finish reply."


# ---------------------------------------------------------------------------
# 5. End-to-end async runner watchdog tests (budget abort, timeout, 502 retry)
# ---------------------------------------------------------------------------


async def _spawn_fake_session(
    tmp_path: Path,
    worker_body: str,
    *,
    max_model_calls: int = 3,
    turn_timeout_seconds: float = 10.0,
    abort_grace_seconds: float = 0.5,
) -> OpenHandsCandidateSession:
    script = tmp_path / "fake_worker.py"
    script.write_text(textwrap.dedent(worker_body), encoding="utf-8")
    session = OpenHandsCandidateSession(
        candidate_root=REPO_ROOT,
        sse_url="http://127.0.0.1:9/sse",
        system_prompt="sys",
        model=ModelSelection(provider="openai", model_id="gpt-6-luna"),
        max_model_calls=max_model_calls,
        turn_timeout_seconds=turn_timeout_seconds,
        watchdog_poll_interval_seconds=0.02,
        abort_grace_seconds=abort_grace_seconds,
    )
    session._proc = await asyncio.create_subprocess_exec(
        sys.executable,
        str(script),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=True,
    )
    return session


@pytest.mark.asyncio
async def test_runner_watchdog_aborts_when_model_call_budget_exceeded(tmp_path: Path) -> None:
    worker_code = """
    import json, sys, time
    for raw in sys.stdin:
        msg = json.loads(raw)
        if msg["type"] == "turn":
            for i in range(1, 5):
                sys.stdout.write(json.dumps({"type": "llm_call", "cumulative_calls": i, "turn_calls": i}) + "\\n")
                sys.stdout.flush()
                time.sleep(0.03)
        elif msg["type"] == "abort":
            sys.stdout.write(json.dumps({
                "type": "turn_result",
                "response_text": "partial",
                "model_calls": [{"provider": "openai", "model": "gpt-6-luna", "output_message": {"role": "assistant", "content": "s1"}, "input_tokens": 10, "output_tokens": 5, "tool_calls": []}],
                "termination_reason": msg["reason"],
                "termination_error": msg.get("error"),
                "cumulative_model_calls": 4,
            }) + "\\n")
            sys.stdout.flush()
        elif msg["type"] == "close":
            break
    """
    session = await _spawn_fake_session(tmp_path, worker_code, max_model_calls=3)
    try:
        outcome = await session.send_turn("do task", turn_index=0)
        assert outcome.termination_reason == "model_call_budget"
        assert "budget exceeded" in (outcome.termination_error or "")
        assert len(outcome.model_calls) == 1
        assert outcome.response_text == "partial"

        # Subsequent MT turn immediately returns model_call_budget without calling worker.
        outcome2 = await session.send_turn("follow up", turn_index=1)
        assert outcome2.termination_reason == "model_call_budget"
    finally:
        await session.close()


@pytest.mark.asyncio
async def test_runner_watchdog_turn_timeout_is_scoreable_not_retryable(tmp_path: Path) -> None:
    worker_code = """
    import json, sys, time
    for raw in sys.stdin:
        msg = json.loads(raw)
        if msg["type"] == "turn":
            time.sleep(30)
    """
    session = await _spawn_fake_session(
        tmp_path,
        worker_code,
        max_model_calls=MAX_MODEL_CALLS_ALLOWED,
        turn_timeout_seconds=0.12,
        abort_grace_seconds=0.15,
    )
    try:
        outcome = await session.send_turn("hang forever", turn_index=0)
        assert outcome.termination_reason == "turn_timeout"
        assert outcome.termination_reason in SCOREABLE_TERMINATION_REASONS
        assert "timeout" in (outcome.termination_error or "").lower()
    finally:
        await session.close()


@pytest.mark.asyncio
async def test_runner_502_bad_gateway_raises_retryable_case_error(tmp_path: Path) -> None:
    worker_code = """
    import json, sys
    for raw in sys.stdin:
        msg = json.loads(raw)
        if msg["type"] == "turn":
            sys.stdout.write(json.dumps({
                "type": "turn_error",
                "error_type": "BadGatewayError",
                "error": "HTTP 502 Bad Gateway: upstream gateway policy reset",
                "status_code": 502,
                "model_calls": [],
                "cumulative_model_calls": 0,
            }) + "\\n")
            sys.stdout.flush()
        elif msg["type"] == "close":
            break
    """
    session = await _spawn_fake_session(tmp_path, worker_code)
    try:
        with pytest.raises(RetryableCaseError, match="502"):
            await session.send_turn("trigger 502", turn_index=0)
    finally:
        await session.close()


@pytest.mark.asyncio
async def test_runner_context_window_error_returns_scoreable_outcome(tmp_path: Path) -> None:
    worker_code = """
    import json, sys
    for raw in sys.stdin:
        msg = json.loads(raw)
        if msg["type"] == "turn":
            sys.stdout.write(json.dumps({
                "type": "turn_error",
                "error_type": "LLMContextWindowExceedError",
                "error": "Conversation history longer than LLM context window limit",
                "status_code": 400,
                "model_calls": [],
                "cumulative_model_calls": 2,
            }) + "\\n")
            sys.stdout.flush()
        elif msg["type"] == "close":
            break
    """
    session = await _spawn_fake_session(tmp_path, worker_code)
    try:
        outcome = await session.send_turn("huge prompt", turn_index=0)
        assert outcome.termination_reason == "context_window"
        assert outcome.termination_reason in SCOREABLE_TERMINATION_REASONS
    finally:
        await session.close()


@pytest.mark.asyncio
async def test_runner_cumulative_budget_across_multiturn_sessions(tmp_path: Path) -> None:
    worker_code = """
    import json, sys, time
    total = 0
    for raw in sys.stdin:
        msg = json.loads(raw)
        if msg["type"] == "turn":
            if total == 0:
                for _ in range(2):
                    total += 1
                    sys.stdout.write(json.dumps({"type": "llm_call", "cumulative_calls": total, "turn_calls": total}) + "\\n")
                    sys.stdout.flush()
                sys.stdout.write(json.dumps({
                    "type": "turn_result",
                    "response_text": "turn 0 ok",
                    "model_calls": [{"provider": "openai", "model": "gpt-6-luna", "output_message": {"role": "assistant", "content": "t0"}, "tool_calls": []}] * 2,
                    "termination_reason": "completed",
                    "termination_error": None,
                    "cumulative_model_calls": total,
                }) + "\\n")
                sys.stdout.flush()
            else:
                for step in range(1, 3):
                    total += 1
                    sys.stdout.write(json.dumps({"type": "llm_call", "cumulative_calls": total, "turn_calls": step}) + "\\n")
                    sys.stdout.flush()
                    time.sleep(0.03)
        elif msg["type"] == "abort":
            sys.stdout.write(json.dumps({
                "type": "turn_result",
                "response_text": "",
                "model_calls": [],
                "termination_reason": msg["reason"],
                "termination_error": msg.get("error"),
                "cumulative_model_calls": total,
            }) + "\\n")
            sys.stdout.flush()
        elif msg["type"] == "close":
            break
    """
    session = await _spawn_fake_session(tmp_path, worker_code, max_model_calls=3)
    try:
        t0 = await session.send_turn("turn 0", turn_index=0)
        assert t0.termination_reason == "completed"
        assert session._cumulative_model_calls == 2

        session.remaining_model_calls = 1
        t1 = await session.send_turn("turn 1", turn_index=1)
        assert t1.termination_reason == "model_call_budget"
    finally:
        await session.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_spec",
    [
        "openrouter:deepseek/deepseek-v4.1-flash-1017",
        "openai:gpt-6-luna",
    ],
)
async def test_real_worker_subprocess_init_and_close(model_spec: str) -> None:
    sim_dt = "2026-02-09T04:23:00-06:00"
    session = OpenHandsCandidateSession(
        candidate_root=REPO_ROOT,
        sse_url="http://127.0.0.1:9/sse",
        system_prompt=f"You are a helpful assistant.\n/// CURRENT DATETIME ///\n{sim_dt}",
        current_datetime=sim_dt,
        model=parse_model_spec(model_spec),
        max_model_calls=320,
    )
    await session.start()
    try:
        assert session._proc is not None
        assert session._proc.returncode is None
        assert session.worker_ready_info["current_datetime"] == sim_dt
    finally:
        await session.close()
    assert session._proc is None


@pytest.mark.asyncio
async def test_real_worker_subprocess_init_without_datetime_never_leaks_host_clock() -> None:
    session = OpenHandsCandidateSession(
        candidate_root=REPO_ROOT,
        sse_url="http://127.0.0.1:9/sse",
        system_prompt="",
        current_datetime=None,
        model=parse_model_spec("openrouter:deepseek/deepseek-v4.1-flash-1017"),
        max_model_calls=320,
    )
    await session.start()
    try:
        assert session._proc is not None
        assert session._proc.returncode is None
        assert session.worker_ready_info["current_datetime"] is None
    finally:
        await session.close()
    assert session._proc is None


# ---------------------------------------------------------------------------
# 6. Bug 1 regression: simulated datetime parity (ctx.now / DateTimeSection)
# ---------------------------------------------------------------------------


def test_extract_simulation_datetime_from_multiverse_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gcv = (
        "/// USER PROFILE ///\nName: Alice\n\n"
        "/// CURRENT DATETIME ///\n2026-02-09T04:23:00-06:00\n"
    )
    assert extract_simulation_datetime(gcv) == "2026-02-09T04:23:00-06:00"
    assert (
        extract_simulation_datetime("/// CURRENT DATETIME ///\n2026-02-09T10:23:00Z\n")
        == "2026-02-09T10:23:00+00:00"
    )
    assert extract_simulation_datetime("No datetime block here") is None
    assert extract_simulation_datetime("") is None
    assert extract_simulation_datetime(None) is None

    # Also verify fallback ISO regex path if multiverse.tool_server is unavailable.
    def _boom(_root: Any = None) -> None:
        raise ImportError("multiverse unavailable")

    monkeypatch.setattr("openhands_runner.add_multiverse_to_syspath", _boom)
    assert extract_simulation_datetime(gcv) == "2026-02-09T04:23:00-06:00"
    assert extract_simulation_datetime("No datetime block here") is None


def test_agent_context_datetime_section_uses_simulated_time_never_host_clock() -> None:
    sim_dt = "2026-02-09T04:23:00-06:00"
    host_today = datetime.now().astimezone().strftime("%Y-%m-%d")
    host_ym = datetime.now().astimezone().strftime("%Y-%m")
    assert sim_dt[:10] != host_today

    sel = parse_model_spec("openrouter:deepseek/deepseek-v4.1-flash-1017")
    llm = LLM(
        **build_worker_llm_kwargs(
            provider=sel.provider,
            model_id=sel.model_id,
            litellm_model=sel.litellm_model,
            api_key="or-test",
        )
    )
    ac = AgentContext(
        system_message_suffix=f"/// CURRENT DATETIME ///\n{sim_dt}",
        current_datetime=sim_dt,
        skills=[],
        load_user_skills=False,
        load_public_skills=False,
    )
    assert ac.get_formatted_datetime() == sim_dt

    agent = Agent(
        llm=llm,
        tools=[],
        include_default_tools=["FinishTool"],
        agent_context=ac,
    )
    ctx = agent._build_prompt_context()
    sec = DateTimeSection()
    assert ctx.now == sim_dt
    assert sec.guard(ctx) is True
    rendered = sec.render(ctx)
    assert rendered == (
        "<CURRENT_DATETIME>\n"
        f"The current date and time is: {sim_dt}\n"
        "</CURRENT_DATETIME>"
    )
    assert agent.dynamic_context is not None
    assert f"The current date and time is: {sim_dt}" in agent.dynamic_context
    assert host_today not in agent.dynamic_context
    assert host_ym not in agent.dynamic_context
    assert host_today not in agent.static_system_message

    # When current_datetime=None (task has no simulated datetime), DateTimeSection must
    # stay disabled rather than leaking host wall-clock time via default_factory.
    ac_none = AgentContext(
        system_message_suffix="General instructions without date",
        current_datetime=None,
        skills=[],
        load_user_skills=False,
        load_public_skills=False,
    )
    assert ac_none.get_formatted_datetime() is None
    agent_none = Agent(
        llm=llm,
        tools=[],
        include_default_tools=["FinishTool"],
        agent_context=ac_none,
    )
    ctx_none = agent_none._build_prompt_context()
    assert ctx_none.now is None
    assert sec.guard(ctx_none) is False
    assert agent_none.dynamic_context == "General instructions without date"
    assert host_today not in (agent_none.dynamic_context or "")


# ---------------------------------------------------------------------------
# 7. Bug 2 regression: SetupRuntime.config forwarding to real RolloutRuntime
# ---------------------------------------------------------------------------


def _sample_multiverse_row(*, sim_dt: str = "2026-02-09T04:23:00-06:00") -> MultiVerseRow:
    gcv = f"/// CURRENT DATETIME ///\n{sim_dt}\n"
    task_input = MultiVerseCaseInput(
        task_id="sample-001",
        setting="ST",
        query="List open invoices.",
        available_services=["billing"],
        setup_code="",
        global_context_variables=gcv,
    )
    expected = MultiVerseExpected(
        task_id="sample-001",
        setting="ST",
        query="List open invoices.",
        available_services=["billing"],
        setup_code="",
        global_context_variables=gcv,
    )
    return MultiVerseRow(
        task_id="sample-001",
        setting="ST",
        task_input=task_input,
        expected=expected,
    )


def test_integration_validates_with_custom_setup() -> None:
    validate_integration(beaker_integration.integration)
    assert beaker_integration.integration.run_setup is beaker_integration.OpenHandsMultiVerseSetup


@pytest.mark.asyncio
async def test_setup_forwards_config_defaults_extra_to_real_rollout_runtime_and_run_case(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end SetupRuntime -> Case.input (JSON) -> real RolloutRuntime -> run_case."""
    yaml_cfg = yaml.safe_load((BEAKER_DIR / "beaker.yaml").read_text(encoding="utf-8"))
    yaml_extra = dict(yaml_cfg["config_defaults"]["extra"])
    assert yaml_extra["agent_model"] == "openrouter:deepseek/deepseek-v4.1-flash-1017"
    run_extra = {**yaml_extra, "verifier_votes": 3}

    dataset = PinnedDatasetInfo(
        name="multiverse-v1.1.0-full-pilot",
        revision="rev-test",
        split_row_counts={"train": 40, "test": 40},
    )
    setup_runtime = SetupRuntime(
        run_id="run-config-test",
        config=run_extra,
        dataset=dataset,
        _case_files_provider=lambda _cid: tmp_path,
    )
    row = _sample_multiverse_row(sim_dt="2026-02-09T04:23:00-06:00")
    setup = beaker_integration.OpenHandsMultiVerseSetup()
    cases = [c async for c in setup.load_cases(row, runtime=setup_runtime)]
    assert len(cases) == 1
    case = cases[0]

    # Simulate controller -> remote Modal worker JSON serialization boundary.
    wire_case_input = json.loads(json.dumps(case.input))
    assert wire_case_input[beaker_integration._RUN_CONFIG_INPUT_KEY] == run_extra
    # Ensure MultiVerseCaseInput still validates cleanly even if passed directly.
    assert MultiVerseCaseInput.model_validate(wire_case_input).task_id == "sample-001"

    captured: list[dict[str, Any]] = []

    class _FakeServerHandle:
        def __init__(self, task: MultiVerseCaseInput, *, action_model: str) -> None:
            self.task = task
            self.action_model = action_model
            self.sse_url = "http://127.0.0.1:9999/sse"
            self.multiverse_root = None

        async def __aenter__(self) -> _FakeServerHandle:
            return self

        async def __aexit__(self, *_exc: Any) -> None:
            return None

    class _FakeSession:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

        async def start(self) -> None:
            return None

        async def close(self) -> None:
            return None

    async def _fake_run_episode(**kwargs: Any) -> CaseResult:
        captured.append(
            {
                "task": kwargs["task"],
                "server_action_model": kwargs["server"].action_model,
                "session_kwargs": kwargs["session"].kwargs,
                "extra": dict(kwargs["extra"]),
            }
        )
        return CaseResult(
            output={
                "model": kwargs["session"].kwargs["model"].canonical,
                "verifier_votes": int(kwargs["extra"].get("verifier_votes", 1)),
            },
            output_kind="record",
            context={},
        )

    monkeypatch.setattr(
        beaker_integration,
        "build_multiverse_prompts",
        lambda task, *, model_name: (f"sys:{model_name}", task.query),
    )
    monkeypatch.setattr(beaker_integration, "MultiVerseServerHandle", _FakeServerHandle)
    monkeypatch.setattr(beaker_integration, "OpenHandsCandidateSession", _FakeSession)
    monkeypatch.setattr(beaker_integration, "run_multiverse_episode", _fake_run_episode)

    async with beaker_tracing.local_capture() as trace:
        # 1. Real RolloutRuntime with model=None (NO .config attribute!): must honor extra.
        real_runtime = RolloutRuntime(case_files_dir=tmp_path, trace=trace, model=None)
        assert not hasattr(real_runtime, "config")

        res1 = await beaker_integration.run_case(case_input=wire_case_input, runtime=real_runtime)
        assert res1.output == {
            "model": "openrouter:deepseek/deepseek-v4.1-flash-1017",
            "verifier_votes": 3,
        }
        # Confirm case_input was NOT mutated in-place (critical for RetryableCaseError retries).
        assert wire_case_input[beaker_integration._RUN_CONFIG_INPUT_KEY] == run_extra
        res_retry = await beaker_integration.run_case(
            case_input=wire_case_input, runtime=real_runtime
        )
        assert res_retry.output == res1.output

        assert len(captured) == 2
        first = captured[0]
        assert first["server_action_model"] == "openrouter:deepseek/deepseek-v4.1-flash-1017"
        assert (
            first["session_kwargs"]["model"]
            == parse_model_spec("openrouter:deepseek/deepseek-v4.1-flash-1017")
        )
        assert first["session_kwargs"]["current_datetime"] == "2026-02-09T04:23:00-06:00"
        assert first["extra"] == run_extra

        # 2. Real RolloutRuntime with explicit runtime.model: must override extra["agent_model"]
        # while still forwarding user_simulator_model and verifier_votes.
        override_runtime = RolloutRuntime(
            case_files_dir=tmp_path,
            trace=trace,
            model="openai:gpt-6-luna",
        )
        assert not hasattr(override_runtime, "config")
        res_override = await beaker_integration.run_case(
            case_input=wire_case_input, runtime=override_runtime
        )
        assert res_override.output == {
            "model": "openai:gpt-6-luna",
            "verifier_votes": 3,
        }
        third = captured[2]
        assert third["server_action_model"] == "openai:gpt-6-luna"
        assert third["session_kwargs"]["model"] == parse_model_spec("openai:gpt-6-luna")
        assert third["extra"]["user_simulator_model"] == "google:gemini-3.6-flash"
        assert third["extra"]["verifier_votes"] == 3

        # 3. Partial SetupRuntime.config override (e.g. --config '{"extra": {"verifier_votes": 5}}')
        # preserves agent_model and user_simulator_model from .beaker/beaker.yaml.
        partial_setup_runtime = SetupRuntime(
            run_id="run-partial-config",
            config={"verifier_votes": 5},
            dataset=dataset,
            _case_files_provider=lambda _cid: tmp_path,
        )
        partial_cases = [c async for c in setup.load_cases(row, runtime=partial_setup_runtime)]
        partial_wire_input = json.loads(json.dumps(partial_cases[0].input))
        res_partial = await beaker_integration.run_case(
            case_input=partial_wire_input, runtime=real_runtime
        )
        assert res_partial.output == {
            "model": "openrouter:deepseek/deepseek-v4.1-flash-1017",
            "verifier_votes": 5,
        }
        assert captured[3]["extra"]["user_simulator_model"] == "google:gemini-3.6-flash"

        # 4. Per-run SetupRuntime.config agent_model override beats beaker.yaml default.
        alt_setup_runtime = SetupRuntime(
            run_id="run-alt-extra-model",
            config={"agent_model": "anthropic:claude-opus-5-5"},
            dataset=dataset,
            _case_files_provider=lambda _cid: tmp_path,
        )
        alt_cases = [c async for c in setup.load_cases(row, runtime=alt_setup_runtime)]
        alt_wire_input = json.loads(json.dumps(alt_cases[0].input))
        res_alt = await beaker_integration.run_case(
            case_input=alt_wire_input, runtime=real_runtime
        )
        assert res_alt.output == {
            "model": "anthropic:claude-opus-5-5",
            "verifier_votes": 1,
        }

        # 5. Explicit agent_model=None in SetupRuntime.config clears yaml default and falls back
        # to beaker_multiverse.models.DEFAULT_MODEL.
        cleared_setup_runtime = SetupRuntime(
            run_id="run-cleared-model",
            config={"agent_model": None},
            dataset=dataset,
            _case_files_provider=lambda _cid: tmp_path,
        )
        cleared_cases = [c async for c in setup.load_cases(row, runtime=cleared_setup_runtime)]
        cleared_wire_input = json.loads(json.dumps(cleared_cases[0].input))
        res_cleared = await beaker_integration.run_case(
            case_input=cleared_wire_input, runtime=real_runtime
        )
        assert res_cleared.output == {
            "model": parse_model_spec(DEFAULT_MODEL).canonical,
            "verifier_votes": 1,
        }

        # 6. Prove SetupRuntime.config forwarding works purely via Case.input even when
        # .beaker/beaker.yaml is absent inside a remote worker sandbox.
        monkeypatch.setattr(beaker_integration, "_load_beaker_yaml_extra", lambda: {})
        res_no_yaml = await beaker_integration.run_case(
            case_input=wire_case_input, runtime=real_runtime
        )
        assert res_no_yaml.output == {
            "model": "openrouter:deepseek/deepseek-v4.1-flash-1017",
            "verifier_votes": 3,
        }
        assert captured[-1]["extra"] == run_extra
