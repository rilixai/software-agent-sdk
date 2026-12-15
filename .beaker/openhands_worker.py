"""Isolated per-case OpenHands SDK worker executing candidate source over JSONL stdio."""

from __future__ import annotations

import json
import queue
import sys
import threading
import traceback
from collections import deque
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from beaker_multiverse.errors import (
    MAX_MODEL_CALLS_ALLOWED,
    scoreable_termination_reason,
)
from beaker_multiverse.models import (
    DEFAULT_THINKING_LEVEL,
    ModelSelection,
    build_openhands_llm_config,
)

_EMIT_LOCK = threading.Lock()
_RPC_STDOUT: Any = None


def _emit(payload: dict[str, Any]) -> None:
    stream = _RPC_STDOUT if _RPC_STDOUT is not None else sys.stdout
    encoded = json.dumps(payload, ensure_ascii=False, default=str) + "\n"
    with _EMIT_LOCK:
        stream.write(encoded)
        stream.flush()


def _text_from_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif hasattr(item, "text") and isinstance(item.text, str):
                parts.append(item.text)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "\n".join(p for p in parts if p)
    return str(content or "")


def resolve_openhands_base_url(provider: str, base_url: str | None) -> str | None:
    """Resolve provider-native base URL compatible with Beaker's provider_proxy.py.

    - OpenAI: ``None`` by default so LiteLLM targets ``https://api.openai.com/v1/responses``.
    - Anthropic: ``None`` by default so LiteLLM targets ``https://api.anthropic.com/v1/messages``.
    - Google: ``https://generativelanguage.googleapis.com/v1beta`` by default because
      LiteLLM >=1.93 defaults Gemini 3.x/4.x thinking calls to ``/v1alpha/``, which
      Beaker's provider proxy rejects with HTTP 422 (only ``/v1/`` and ``/v1beta/``
      native ``generateContent`` / ``streamGenerateContent`` paths are allowed).
    - OpenRouter: ``https://openrouter.ai/api/v1`` by default.
    """
    cleaned = base_url.strip().rstrip("/") if isinstance(base_url, str) and base_url.strip() else None
    if provider == "google":
        if cleaned is None:
            return "https://generativelanguage.googleapis.com/v1beta"
        for suffix in ("/v1beta/openai", "/v1/openai"):
            if cleaned.endswith(suffix):
                cleaned = cleaned[: -len("/openai")]
                break
        if cleaned.endswith("/v1beta") or cleaned.endswith("/v1"):
            return cleaned
        return f"{cleaned}/v1beta"
    if provider == "openrouter":
        return cleaned or "https://openrouter.ai/api/v1"
    return cleaned


def build_worker_llm_kwargs(
    *,
    provider: str,
    model_id: str,
    litellm_model: str,
    api_key: str,
    base_url: str | None = None,
    llm_config: Mapping[str, Any] | None = None,
    multiverse_root: Path | None = None,
    thinking_level: str = DEFAULT_THINKING_LEVEL,
) -> dict[str, Any]:
    """Build upstream-aligned OpenHands ``LLM`` constructor kwargs from ``build_openhands_llm_config``."""
    from pydantic import SecretStr

    if llm_config is None:
        selection = ModelSelection(provider=provider, model_id=model_id)
        cfg = build_openhands_llm_config(
            selection,
            multiverse_root=multiverse_root,
            thinking_level=thinking_level,
        )
    else:
        cfg = dict(llm_config)

    llm_kwargs: dict[str, Any] = {
        "model": litellm_model,
        "api_key": SecretStr(api_key),
    }

    resolved_base_url = resolve_openhands_base_url(provider, base_url)
    if resolved_base_url:
        llm_kwargs["base_url"] = resolved_base_url

    for key, value in cfg.items():
        if key == "capability_overrides" and isinstance(value, Mapping):
            llm_kwargs[key] = dict(value)
        elif key == "litellm_extra_body" and isinstance(value, Mapping):
            llm_kwargs[key] = dict(value)
        else:
            llm_kwargs[key] = value

    # Match upstream MultiVerse retry backoff (1s init, 2x exp, 30s cap, 10 attempts)
    # rather than OpenHands SDK's default retry_multiplier=8.0.
    llm_kwargs.setdefault("retry_multiplier", 1.0)

    sampling_disabled = (
        cfg.get("drop_params") is True
        and "temperature" in cfg
        and cfg.get("temperature") is None
    )
    if sampling_disabled:
        llm_kwargs.setdefault("top_k", None)

    # Ensure unknown/new Google & OpenRouter reasoning models never drop reasoning_effort
    # in OpenHands select_chat_options() when absent from LiteLLM's static metadata.
    if provider != "openai":
        overrides = dict(llm_kwargs.get("capability_overrides") or {})
        if llm_kwargs.get("reasoning_effort"):
            overrides.setdefault("supports_reasoning_effort", True)
        if sampling_disabled:
            overrides.setdefault("supports_sampling_params", False)
        if overrides:
            llm_kwargs["capability_overrides"] = overrides

    return llm_kwargs


class ModelCallTracker:
    """Thread-safe cumulative LLM call counter enforcing the 320-call cap mid-turn."""

    def __init__(
        self,
        *,
        max_model_calls: int = MAX_MODEL_CALLS_ALLOWED,
        abort_fn: Callable[[], None] | None = None,
        on_call: Callable[[int, int], None] | None = None,
    ) -> None:
        self.max_model_calls = max_model_calls
        self._abort_fn = abort_fn
        self._on_call = on_call
        self._lock = threading.Lock()
        self._callback_calls = 0
        self._turn_start_calls = 0
        self._turn_remaining_budget: int | None = None
        self._observed_llm_ids: set[int] = set()
        self._observed_llms: list[Any] = []
        self._conversation: Any = None
        self.budget_exceeded = False
        self.budget_error: str | None = None
        self._abort_invoked = False

    def bind_conversation(self, conversation: Any, abort_fn: Callable[[], None] | None = None) -> None:
        with self._lock:
            self._conversation = conversation
            if abort_fn is not None:
                self._abort_fn = abort_fn
        self.sync_llms()

    def observe_llm(self, llm: Any) -> None:
        if llm is None:
            return
        llm_id = id(llm)
        with self._lock:
            if llm_id in self._observed_llm_ids:
                return
            self._observed_llm_ids.add(llm_id)
            self._observed_llms.append(llm)

        telemetry = getattr(llm, "telemetry", None)
        if telemetry is None or not hasattr(telemetry, "set_stats_update_callback"):
            return

        prev_cb = getattr(telemetry, "_stats_update_callback", None)

        def _on_stats_update() -> None:
            if prev_cb is not None:
                try:
                    prev_cb()
                except Exception:  # noqa: BLE001
                    pass
            self.record_call()

        telemetry.set_stats_update_callback(_on_stats_update)

    def sync_llms(self) -> None:
        conv = self._conversation
        if conv is None:
            return
        agent = getattr(conv, "agent", None)
        if agent is not None and hasattr(agent, "get_all_llms"):
            try:
                for llm_obj in list(agent.get_all_llms()):
                    self.observe_llm(llm_obj)
            except Exception:  # noqa: BLE001
                pass

    def _unique_metrics_objects(self) -> list[Any]:
        seen: set[int] = set()
        metrics_objs: list[Any] = []
        for llm_obj in list(self._observed_llms):
            metrics = getattr(llm_obj, "metrics", None)
            if metrics is not None and id(metrics) not in seen:
                seen.add(id(metrics))
                metrics_objs.append(metrics)
        conv = self._conversation
        state = getattr(conv, "state", None) if conv is not None else None
        stats = getattr(state, "stats", None) if state is not None else None
        usage_to_metrics = getattr(stats, "usage_to_metrics", None) if stats is not None else None
        if isinstance(usage_to_metrics, Mapping):
            for metrics in usage_to_metrics.values():
                if metrics is not None and id(metrics) not in seen:
                    seen.add(id(metrics))
                    metrics_objs.append(metrics)
        return metrics_objs

    def _latency_call_count(self) -> int:
        total = 0
        for metrics in self._unique_metrics_objects():
            latencies = getattr(metrics, "response_latencies", None)
            if isinstance(latencies, list):
                total += len(latencies)
        return total

    def total_calls(self) -> int:
        with self._lock:
            cb_calls = self._callback_calls
        return max(cb_calls, self._latency_call_count())

    def begin_turn(self, *, remaining_model_calls: int | None = None) -> int:
        self.sync_llms()
        start_calls = self.total_calls()
        with self._lock:
            self._turn_start_calls = start_calls
            self._turn_remaining_budget = (
                int(remaining_model_calls) if remaining_model_calls is not None else None
            )
        return start_calls

    def record_call(self) -> int:
        should_abort = False
        on_call_cb = self._on_call
        with self._lock:
            self._callback_calls += 1
            cb_calls = self._callback_calls
            turn_start = self._turn_start_calls
            turn_budget = self._turn_remaining_budget
        total = max(cb_calls, self._latency_call_count())
        turn_used = max(0, total - turn_start)

        if on_call_cb is not None:
            try:
                on_call_cb(total, turn_used)
            except Exception:  # noqa: BLE001
                pass

        with self._lock:
            over_total = self.max_model_calls > 0 and total > self.max_model_calls
            over_turn = turn_budget is not None and turn_budget > 0 and turn_used > turn_budget
            if over_total or over_turn:
                self.budget_exceeded = True
                if not self.budget_error:
                    self.budget_error = (
                        f"openhands model-call budget exceeded "
                        f"(budget: {self.max_model_calls}, used: {total})"
                    )
                if not self._abort_invoked and self._abort_fn is not None:
                    self._abort_invoked = True
                    should_abort = True
            abort_fn = self._abort_fn

        if should_abort and abort_fn is not None:
            try:
                abort_fn()
            except Exception:  # noqa: BLE001
                pass
        return total


def _collect_unique_metrics(llm: Any, conversation: Any = None) -> list[Any]:
    seen: set[int] = set()
    result: list[Any] = []
    if llm is not None:
        m = getattr(llm, "metrics", None)
        if m is not None and id(m) not in seen:
            seen.add(id(m))
            result.append(m)
    if conversation is not None:
        state = getattr(conversation, "state", None)
        stats = getattr(state, "stats", None) if state is not None else None
        usage_to_metrics = getattr(stats, "usage_to_metrics", None) if stats is not None else None
        if isinstance(usage_to_metrics, Mapping):
            for m in usage_to_metrics.values():
                if m is not None and id(m) not in seen:
                    seen.add(id(m))
                    result.append(m)
    return result


def _read_llm_usage(llm: Any, conversation: Any = None) -> dict[str, int]:
    totals = {
        "input_tokens": 0,
        "output_tokens": 0,
        "cached_input_tokens": 0,
        "cache_write_input_tokens": 0,
    }
    for metrics in _collect_unique_metrics(llm, conversation):
        accum = getattr(metrics, "accumulated_token_usage", None)
        if accum is None:
            continue
        totals["input_tokens"] += int(getattr(accum, "prompt_tokens", 0) or 0)
        totals["output_tokens"] += int(getattr(accum, "completion_tokens", 0) or 0)
        totals["cached_input_tokens"] += int(getattr(accum, "cache_read_tokens", 0) or 0)
        totals["cache_write_input_tokens"] += int(getattr(accum, "cache_write_tokens", 0) or 0)
    return totals


def _snapshot_metrics_offsets(llm: Any, conversation: Any = None) -> dict[int, tuple[int, int]]:
    offsets: dict[int, tuple[int, int]] = {}
    for metrics in _collect_unique_metrics(llm, conversation):
        usages = getattr(metrics, "token_usages", None) or []
        latencies = getattr(metrics, "response_latencies", None) or []
        offsets[id(metrics)] = (len(usages), len(latencies))
    return offsets


def _collect_turn_step_metrics(
    llm: Any,
    conversation: Any,
    offsets: Mapping[int, tuple[int, int]],
) -> tuple[list[Any], list[Any]]:
    new_usages: list[Any] = []
    new_latencies: list[Any] = []
    for metrics in _collect_unique_metrics(llm, conversation):
        u_start, l_start = offsets.get(id(metrics), (0, 0))
        usages = getattr(metrics, "token_usages", None) or []
        latencies = getattr(metrics, "response_latencies", None) or []
        new_usages.extend(usages[u_start:])
        new_latencies.extend(latencies[l_start:])
    return new_usages, new_latencies


def _extract_turn_calls(
    events: list[Any],
    *,
    provider: str,
    model_id: str,
    usage_delta: Mapping[str, int],
    step_token_usages: list[Any] | None = None,
    step_latencies: list[Any] | None = None,
    allow_empty: bool = False,
) -> tuple[str, list[dict[str, Any]]]:
    """Convert one turn's OpenHands SDK events into chronological trace records + final response.

    Preserves exact chronological order across MessageEvent / ActionEvent / Condensation,
    inspects actual observation error flags (Observation.is_error, AgentErrorEvent,
    UserRejectObservation), and attributes per-step token/cache/latency metrics by
    ``llm_response_id`` when available.
    """
    from openhands.sdk.event.condenser import Condensation
    from openhands.sdk.event.llm_convertible.action import ActionEvent
    from openhands.sdk.event.llm_convertible.message import MessageEvent
    from openhands.sdk.event.llm_convertible.observation import (
        AgentErrorEvent,
        ObservationEvent,
        UserRejectObservation,
    )
    from openhands.sdk.tool.builtins.finish import FinishAction

    obs_by_call_id: dict[str, dict[str, Any]] = {}
    for ev in events:
        if isinstance(ev, ObservationEvent):
            cid = getattr(ev, "tool_call_id", None)
            if cid:
                obs = getattr(ev, "observation", None)
                obs_by_call_id[str(cid)] = {
                    "output": _text_from_content(
                        getattr(obs, "to_llm_content", obs)
                    ),
                    "is_error": bool(getattr(obs, "is_error", False)),
                }
        elif isinstance(ev, AgentErrorEvent):
            cid = getattr(ev, "tool_call_id", None)
            if cid:
                obs_by_call_id[str(cid)] = {
                    "output": str(getattr(ev, "error", "") or ""),
                    "is_error": True,
                }
        elif isinstance(ev, UserRejectObservation):
            cid = getattr(ev, "tool_call_id", None)
            if cid:
                reason = str(getattr(ev, "rejection_reason", "") or "")
                obs_by_call_id[str(cid)] = {
                    "output": f"Action rejected: {reason}" if reason else "Action rejected",
                    "is_error": True,
                }

    entries: list[dict[str, Any]] = []
    action_entry_by_key: dict[str, dict[str, Any]] = {}
    finish_text = ""
    last_assistant_text = ""

    for idx, ev in enumerate(events):
        if isinstance(ev, ActionEvent):
            if isinstance(getattr(ev, "action", None), FinishAction):
                raw_msg = str(getattr(ev.action, "message", "") or "")
                if raw_msg.strip():
                    finish_text = raw_msg
            raw_resp_id = getattr(ev, "llm_response_id", None)
            resp_id = str(raw_resp_id) if raw_resp_id else None
            key = resp_id or f"action-{idx}"
            entry = action_entry_by_key.get(key)
            if entry is None:
                entry = {
                    "provider": provider,
                    "model": model_id,
                    "input_messages": [],
                    "output_message": {"role": "assistant", "content": "", "tool_calls": []},
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "cached_input_tokens": 0,
                    "cache_write_input_tokens": 0,
                    "duration_ms": None,
                    "tool_calls": [],
                    "_response_id": resp_id,
                    "_thoughts": [],
                }
                action_entry_by_key[key] = entry
                entries.append(entry)

            thought_text = _text_from_content(getattr(ev, "thought", ""))
            if thought_text.strip():
                if thought_text not in entry["_thoughts"]:
                    entry["_thoughts"].append(thought_text)
                last_assistant_text = "\n".join(entry["_thoughts"])

            tc_obj = getattr(ev, "tool_call", None)
            tc_name = str(getattr(ev, "tool_name", None) or getattr(tc_obj, "name", "tool"))
            tc_id = str(getattr(ev, "tool_call_id", None) or getattr(tc_obj, "id", ""))
            raw_args = getattr(tc_obj, "arguments", "{}") if tc_obj is not None else "{}"
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except Exception:  # noqa: BLE001
                args = {"raw": str(raw_args)}

            obs_record = obs_by_call_id.get(tc_id)
            entry["tool_calls"].append(
                {
                    "name": tc_name,
                    "arguments": args,
                    "call_id": tc_id or None,
                    "output": obs_record["output"] if obs_record is not None else None,
                    "is_error": bool(obs_record["is_error"]) if obs_record is not None else False,
                }
            )
            entry["output_message"]["content"] = "\n".join(entry["_thoughts"])
            entry["output_message"]["tool_calls"] = [t["name"] for t in entry["tool_calls"]]

        elif isinstance(ev, MessageEvent):
            msg = getattr(ev, "llm_message", None)
            if msg is not None and getattr(msg, "role", None) == "assistant":
                txt = _text_from_content(getattr(msg, "content", ""))
                if txt.strip():
                    last_assistant_text = txt
                raw_resp_id = getattr(ev, "llm_response_id", None)
                entries.append(
                    {
                        "provider": provider,
                        "model": model_id,
                        "input_messages": [],
                        "output_message": {"role": "assistant", "content": txt},
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "cached_input_tokens": 0,
                        "cache_write_input_tokens": 0,
                        "duration_ms": None,
                        "tool_calls": [],
                        "_response_id": str(raw_resp_id) if raw_resp_id else None,
                    }
                )

        elif isinstance(ev, Condensation):
            raw_resp_id = getattr(ev, "llm_response_id", None)
            if raw_resp_id:
                summary_preview = str(getattr(ev, "summary", "") or "")[:500]
                entries.append(
                    {
                        "provider": provider,
                        "model": model_id,
                        "input_messages": [],
                        "output_message": {
                            "role": "assistant",
                            "content": f"[condensation] {summary_preview}".strip(),
                        },
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "cached_input_tokens": 0,
                        "cache_write_input_tokens": 0,
                        "duration_ms": None,
                        "tool_calls": [],
                        "_response_id": str(raw_resp_id),
                    }
                )

    if not entries:
        if allow_empty:
            return finish_text or last_assistant_text, []
        entries.append(
            {
                "provider": provider,
                "model": model_id,
                "input_messages": [],
                "output_message": {"role": "assistant", "content": finish_text or last_assistant_text},
                "input_tokens": 0,
                "output_tokens": 0,
                "cached_input_tokens": 0,
                "cache_write_input_tokens": 0,
                "duration_ms": None,
                "tool_calls": [],
                "_response_id": None,
            }
        )

    # Attribute per-step token/cache metrics by response_id when available.
    usage_by_resp: dict[str, deque[Any]] = {}
    unmatched_usages: deque[Any] = deque()
    for u in step_token_usages or []:
        rid = str(getattr(u, "response_id", "") or "")
        if rid:
            usage_by_resp.setdefault(rid, deque()).append(u)
        else:
            unmatched_usages.append(u)

    latency_by_resp: dict[str, deque[float]] = {}
    unmatched_latencies: deque[float] = deque()
    for lat in step_latencies or []:
        rid = str(getattr(lat, "response_id", "") or "")
        val = float(getattr(lat, "latency", 0.0) or 0.0) * 1000.0
        if rid:
            latency_by_resp.setdefault(rid, deque()).append(val)
        else:
            unmatched_latencies.append(val)

    attributed_indices: set[int] = set()
    for idx, entry in enumerate(entries):
        rid = entry.get("_response_id")
        if rid and rid in usage_by_resp and usage_by_resp[rid]:
            u = usage_by_resp[rid].popleft()
            entry["input_tokens"] = int(getattr(u, "prompt_tokens", 0) or 0)
            entry["output_tokens"] = int(getattr(u, "completion_tokens", 0) or 0)
            entry["cached_input_tokens"] = int(getattr(u, "cache_read_tokens", 0) or 0)
            entry["cache_write_input_tokens"] = int(getattr(u, "cache_write_tokens", 0) or 0)
            attributed_indices.add(idx)
        if rid and rid in latency_by_resp and latency_by_resp[rid]:
            entry["duration_ms"] = latency_by_resp[rid].popleft()

    # Collect any remaining per-step records that lacked a matching response_id and
    # assign positionally to spans that did not match by ID.
    leftover_usages: list[Any] = list(unmatched_usages)
    for dq in usage_by_resp.values():
        leftover_usages.extend(dq)
    leftover_latencies: list[float] = list(unmatched_latencies)
    for dq in latency_by_resp.values():
        leftover_latencies.extend(dq)

    unattributed_entries = [i for i in range(len(entries)) if i not in attributed_indices]
    for entry_idx, u in zip(unattributed_entries, leftover_usages):
        entry = entries[entry_idx]
        entry["input_tokens"] = int(getattr(u, "prompt_tokens", 0) or 0)
        entry["output_tokens"] = int(getattr(u, "completion_tokens", 0) or 0)
        entry["cached_input_tokens"] = int(getattr(u, "cache_read_tokens", 0) or 0)
        entry["cache_write_input_tokens"] = int(getattr(u, "cache_write_tokens", 0) or 0)

    unlat_entries = [i for i, e in enumerate(entries) if e["duration_ms"] is None]
    for entry_idx, ms in zip(unlat_entries, leftover_latencies):
        entries[entry_idx]["duration_ms"] = ms

    # Conservation guarantee: ensure total attributed tokens across spans match usage_delta
    # (handles fallback when only usage_delta is supplied or unattributed compaction/retry calls).
    for key in (
        "input_tokens",
        "output_tokens",
        "cached_input_tokens",
        "cache_write_input_tokens",
    ):
        delta_val = int(usage_delta.get(key, 0) or 0)
        summed = sum(int(e.get(key, 0) or 0) for e in entries)
        if delta_val > summed:
            entries[-1][key] = int(entries[-1].get(key, 0) or 0) + (delta_val - summed)

    for entry in entries:
        entry.pop("_response_id", None)
        entry.pop("_thoughts", None)

    return finish_text or last_assistant_text, entries


def _extract_error_details(exc: BaseException) -> tuple[str, str, int | None]:
    """Unwrap ConversationRunError / chained causes to surface real provider error type + status."""
    chain: list[BaseException] = []
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        chain.append(cur)
        nxt = getattr(cur, "original_exception", None)
        if not isinstance(nxt, BaseException):
            nxt = cur.__cause__ if isinstance(cur.__cause__, BaseException) else cur.__context__
        cur = nxt

    status_code: int | None = None
    for item in chain:
        raw_status = getattr(item, "status_code", None)
        if isinstance(raw_status, int):
            status_code = raw_status
            break

    # Prefer the first non-ConversationRunError exception type in the chain.
    root = next(
        (item for item in chain if type(item).__name__ != "ConversationRunError"),
        chain[-1],
    )
    error_type = type(root).__name__
    msg_parts: list[str] = []
    for item in chain:
        text = str(item).strip()
        if text and text not in msg_parts:
            msg_parts.append(text)
    error_msg = " | caused by: ".join(msg_parts) if msg_parts else str(exc)
    return error_type, error_msg, status_code


def _resolve_turn_termination(
    *,
    conversation: Any,
    turn_events: list[Any],
    tracker: ModelCallTracker,
    abort_reason: str | None,
    abort_error: str | None,
) -> tuple[str, str | None, bool]:
    """Resolve (termination_reason, termination_error, should_emit_turn_error)."""
    from openhands.sdk.conversation.state import ConversationExecutionStatus
    from openhands.sdk.event.conversation_error import ConversationErrorEvent

    cumulative = tracker.total_calls()
    if tracker.budget_exceeded or (
        tracker.max_model_calls > 0 and cumulative > tracker.max_model_calls
    ):
        err = tracker.budget_error or (
            f"openhands model-call budget exceeded "
            f"(budget: {tracker.max_model_calls}, used: {cumulative})"
        )
        return "model_call_budget", err, False

    if abort_reason:
        return abort_reason, abort_error or f"openhands turn aborted ({abort_reason})", False

    status = getattr(getattr(conversation, "state", None), "execution_status", None)
    if status == ConversationExecutionStatus.STUCK:
        return "stuck", "OpenHands conversation entered STUCK state", False

    if status == ConversationExecutionStatus.ERROR:
        last_err = next(
            (ev for ev in reversed(turn_events) if isinstance(ev, ConversationErrorEvent)),
            None,
        )
        if last_err is not None:
            code = str(getattr(last_err, "code", "Error") or "Error")
            detail = str(getattr(last_err, "detail", "") or "")
            combined = f"{code}: {detail}" if detail else code
            if code == "MaxIterationsReached":
                return "model_call_budget", combined, False
            reason = scoreable_termination_reason(combined)
            if reason is not None:
                return reason, combined, False
            return "error", combined, True
        return "error", "OpenHands conversation entered ERROR state", True

    return "completed", None, False


def main() -> None:
    global _RPC_STDOUT
    _RPC_STDOUT = sys.stdout
    # Redirect stray SDK banners / prints to stderr so stdout stays strictly JSONL RPC.
    sys.stdout = sys.stderr

    conversation = None
    llm = None
    tracker: ModelCallTracker | None = None
    provider = "openai"
    model_id = "gpt-6-luna"
    finish_messages: list[str] = []

    abort_lock = threading.Lock()
    abort_state: dict[str, str | None] = {"reason": None, "error": None}
    cmd_queue: queue.Queue[dict[str, Any] | None] = queue.Queue()

    def _request_pause_nonblocking() -> None:
        conv = conversation
        if conv is None:
            return

        def _do_pause() -> None:
            try:
                if hasattr(conv, "interrupt"):
                    conv.interrupt()
                else:
                    conv.pause()
            except Exception:  # noqa: BLE001
                try:
                    conv.pause()
                except Exception:  # noqa: BLE001
                    pass

        threading.Thread(target=_do_pause, daemon=True, name="openhands-pause").start()

    def _stdin_reader() -> None:
        try:
            for raw_line in sys.stdin:
                line = raw_line.strip()
                if not line:
                    continue
                req = json.loads(line)
                if req.get("type") == "abort":
                    with abort_lock:
                        abort_state["reason"] = str(req.get("reason") or "turn_timeout")
                        abort_state["error"] = (
                            str(req["error"]) if req.get("error") else None
                        )
                    _request_pause_nonblocking()
                    continue
                cmd_queue.put(req)
        except Exception:  # noqa: BLE001
            pass
        finally:
            cmd_queue.put(None)

    threading.Thread(target=_stdin_reader, daemon=True, name="openhands-stdin").start()

    while True:
        req = cmd_queue.get()
        if req is None:
            break
        cmd = req.get("type")

        if cmd == "init":
            try:
                from openhands.sdk import Agent, AgentContext, Conversation, LLM
                from openhands.sdk.context.condenser import LLMSummarizingCondenser
                from openhands.sdk.event.llm_convertible.action import ActionEvent
                from openhands.sdk.tool.builtins.finish import FinishAction

                provider = str(req["provider"])
                model_id = str(req["model_id"])
                litellm_model = str(req["litellm_model"])
                api_key = str(req.get("api_key") or "beaker-proxy-placeholder")
                base_url = req.get("base_url")
                sse_url = str(req["sse_url"])
                system_prompt = str(req.get("system_prompt") or "")
                raw_current_datetime = req.get("current_datetime")
                current_datetime = (
                    raw_current_datetime.strip()
                    if isinstance(raw_current_datetime, str) and raw_current_datetime.strip()
                    else None
                )
                workspace = str(req["workspace"])
                max_model_calls = int(req.get("max_model_calls", MAX_MODEL_CALLS_ALLOWED))
                llm_config = req.get("llm_config")
                mv_root_raw = req.get("multiverse_root")
                mv_root = Path(mv_root_raw) if mv_root_raw else None

                llm_kwargs = build_worker_llm_kwargs(
                    provider=provider,
                    model_id=model_id,
                    litellm_model=litellm_model,
                    api_key=api_key,
                    base_url=base_url,
                    llm_config=llm_config if isinstance(llm_config, Mapping) else None,
                    multiverse_root=mv_root,
                )

                llm = LLM(**llm_kwargs)
                # Share the exact same observed LLM instance with the condenser so
                # compaction calls share accounting and count toward the 320-call cap.
                condenser = LLMSummarizingCondenser(llm=llm)
                # Always set current_datetime explicitly (to the task's simulated local
                # datetime or None) so AgentContext's default_factory never leaks real
                # host wall-clock time into <CURRENT_DATETIME> / ctx.now.
                agent_context = AgentContext(
                    system_message_suffix=system_prompt or None,
                    current_datetime=current_datetime,
                    skills=[],
                    load_user_skills=False,
                    load_public_skills=False,
                )
                agent = Agent(
                    llm=llm,
                    tools=[],
                    include_default_tools=["FinishTool"],
                    mcp_config={
                        "multiverse": {
                            "url": sse_url,
                            "transport": "sse",
                            "sse_read_timeout": 900,
                        }
                    },
                    condenser=condenser,
                    agent_context=agent_context,
                )

                def _on_event(ev: Any) -> None:
                    if isinstance(ev, ActionEvent) and isinstance(
                        getattr(ev, "action", None), FinishAction
                    ):
                        msg = str(getattr(ev.action, "message", "") or "")
                        if msg.strip():
                            finish_messages.append(msg)

                conversation = Conversation(
                    agent=agent,
                    workspace=workspace,
                    visualizer=None,
                    callbacks=[_on_event],
                    max_iteration_per_run=max_model_calls,
                )

                def _on_llm_call(cumulative_calls: int, turn_calls: int) -> None:
                    _emit(
                        {
                            "type": "llm_call",
                            "cumulative_calls": cumulative_calls,
                            "turn_calls": turn_calls,
                        }
                    )

                tracker = ModelCallTracker(
                    max_model_calls=max_model_calls,
                    abort_fn=conversation.pause,
                    on_call=_on_llm_call,
                )
                tracker.observe_llm(llm)
                tracker.bind_conversation(conversation, abort_fn=conversation.pause)

                _emit(
                    {
                        "type": "ready",
                        "sdk_file": getattr(Agent, "__module__", ""),
                        "uses_responses_api": bool(llm.uses_responses_api()),
                        "current_datetime": agent_context.get_formatted_datetime(),
                    }
                )
            except Exception as exc:  # noqa: BLE001
                err_type, err_msg, status_code = _extract_error_details(exc)
                _emit(
                    {
                        "type": "error",
                        "error_type": err_type,
                        "error": f"{err_type}: {err_msg}",
                        "status_code": status_code,
                        "traceback": traceback.format_exc(),
                    }
                )
                return

        elif cmd == "turn":
            assert conversation is not None and llm is not None and tracker is not None
            with abort_lock:
                abort_state["reason"] = None
                abort_state["error"] = None

            start_idx = len(conversation.state.events)
            finish_base = len(finish_messages)
            usage_before = _read_llm_usage(llm, conversation)
            metric_offsets = _snapshot_metrics_offsets(llm, conversation)
            remaining_calls_raw = req.get("remaining_model_calls")
            remaining_calls = (
                max(1, int(remaining_calls_raw))
                if isinstance(remaining_calls_raw, (int, float))
                else None
            )
            if tracker.max_model_calls > 0 and tracker.total_calls() >= tracker.max_model_calls:
                _emit(
                    {
                        "type": "turn_result",
                        "response_text": "",
                        "model_calls": [],
                        "termination_reason": "model_call_budget",
                        "termination_error": (
                            f"openhands model-call budget exceeded "
                            f"(budget: {tracker.max_model_calls}, used: {tracker.total_calls()})"
                        ),
                        "cumulative_model_calls": tracker.total_calls(),
                    }
                )
                continue

            tracker.begin_turn(remaining_model_calls=remaining_calls)
            if remaining_calls is not None:
                effective_cap = max(
                    1,
                    min(
                        remaining_calls,
                        max(1, tracker.max_model_calls - tracker.total_calls()),
                    ),
                )
                conversation.max_iteration_per_run = effective_cap
                if hasattr(conversation.state, "max_iterations"):
                    conversation.state.max_iterations = effective_cap

            try:
                conversation.send_message(str(req["prompt"]))
                conversation.run()
                tracker.sync_llms()

                usage_after = _read_llm_usage(llm, conversation)
                usage_delta = {
                    k: max(0, usage_after[k] - usage_before[k]) for k in usage_before
                }
                step_usages, step_latencies = _collect_turn_step_metrics(
                    llm, conversation, metric_offsets
                )
                turn_events = list(conversation.state.events[start_idx:])
                response_text, model_calls = _extract_turn_calls(
                    turn_events,
                    provider=provider,
                    model_id=model_id,
                    usage_delta=usage_delta,
                    step_token_usages=step_usages,
                    step_latencies=step_latencies,
                )
                if len(finish_messages) > finish_base:
                    response_text = finish_messages[-1]

                with abort_lock:
                    a_reason = abort_state["reason"]
                    a_error = abort_state["error"]

                term_reason, term_error, emit_error = _resolve_turn_termination(
                    conversation=conversation,
                    turn_events=turn_events,
                    tracker=tracker,
                    abort_reason=a_reason,
                    abort_error=a_error,
                )
                if emit_error:
                    _emit(
                        {
                            "type": "turn_error",
                            "error_type": "ConversationError",
                            "error": term_error or "OpenHands conversation error",
                            "status_code": None,
                            "model_calls": model_calls,
                            "cumulative_model_calls": tracker.total_calls(),
                        }
                    )
                else:
                    _emit(
                        {
                            "type": "turn_result",
                            "response_text": response_text,
                            "model_calls": model_calls,
                            "termination_reason": term_reason,
                            "termination_error": term_error,
                            "cumulative_model_calls": tracker.total_calls(),
                        }
                    )
            except Exception as exc:  # noqa: BLE001
                tracker.sync_llms()
                usage_after = _read_llm_usage(llm, conversation)
                usage_delta = {
                    k: max(0, usage_after[k] - usage_before[k]) for k in usage_before
                }
                step_usages, step_latencies = _collect_turn_step_metrics(
                    llm, conversation, metric_offsets
                )
                turn_events = list(conversation.state.events[start_idx:])
                response_text, partial_calls = _extract_turn_calls(
                    turn_events,
                    provider=provider,
                    model_id=model_id,
                    usage_delta=usage_delta,
                    step_token_usages=step_usages,
                    step_latencies=step_latencies,
                    allow_empty=True,
                )
                with abort_lock:
                    a_reason = abort_state["reason"]
                    a_error = abort_state["error"]

                # Budget/timeout abort takes priority over any exception caused by pausing.
                if tracker.budget_exceeded or a_reason:
                    reason = "model_call_budget" if tracker.budget_exceeded else str(a_reason)
                    err = (
                        tracker.budget_error
                        if tracker.budget_exceeded
                        else (a_error or f"openhands turn aborted ({reason})")
                    )
                    _emit(
                        {
                            "type": "turn_result",
                            "response_text": response_text,
                            "model_calls": partial_calls,
                            "termination_reason": reason,
                            "termination_error": err,
                            "cumulative_model_calls": tracker.total_calls(),
                        }
                    )
                else:
                    err_type, err_msg, status_code = _extract_error_details(exc)
                    _emit(
                        {
                            "type": "turn_error",
                            "error_type": err_type,
                            "error": err_msg,
                            "status_code": status_code,
                            "model_calls": partial_calls,
                            "cumulative_model_calls": tracker.total_calls(),
                            "traceback": traceback.format_exc(),
                        }
                    )

        elif cmd == "close":
            if conversation is not None:
                try:
                    conversation.close()
                except Exception:  # noqa: BLE001
                    pass
            _emit({"type": "closed"})
            return


if __name__ == "__main__":
    main()
