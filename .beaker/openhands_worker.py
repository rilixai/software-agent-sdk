"""Isolated per-case OpenHands SDK worker executing candidate source over JSONL stdio."""

from __future__ import annotations

import json
import os
import sys
import traceback
from typing import Any


def _emit(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")
    sys.stdout.flush()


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


def _extract_turn_calls(
    events: list[Any],
    *,
    provider: str,
    model_id: str,
    usage_delta: dict[str, int],
) -> tuple[str, list[dict[str, Any]]]:
    """Convert one turn's OpenHands SDK events into normalized trace records + final response."""
    from openhands.sdk.event.llm_convertible.action import ActionEvent
    from openhands.sdk.event.llm_convertible.message import MessageEvent
    from openhands.sdk.event.llm_convertible.observation import ObservationEvent
    from openhands.sdk.tool.builtins.finish import FinishAction

    obs_by_call_id: dict[str, Any] = {}
    for ev in events:
        if isinstance(ev, ObservationEvent):
            cid = getattr(ev, "tool_call_id", None)
            if cid:
                obs_by_call_id[str(cid)] = _text_from_content(
                    getattr(ev.observation, "to_llm_content", getattr(ev, "observation", ""))
                )

    model_calls: list[dict[str, Any]] = []
    grouped_actions: dict[str, list[Any]] = {}
    action_order: list[str] = []
    finish_text = ""
    last_assistant_text = ""

    for idx, ev in enumerate(events):
        if isinstance(ev, ActionEvent):
            if isinstance(getattr(ev, "action", None), FinishAction):
                finish_text = str(getattr(ev.action, "message", "") or "")
            key = str(getattr(ev, "llm_response_id", None) or f"action-{idx}")
            if key not in grouped_actions:
                grouped_actions[key] = []
                action_order.append(key)
            grouped_actions[key].append(ev)
        elif isinstance(ev, MessageEvent):
            msg = getattr(ev, "llm_message", None)
            if msg is not None and getattr(msg, "role", None) == "assistant":
                txt = _text_from_content(getattr(msg, "content", ""))
                if txt.strip():
                    last_assistant_text = txt
                model_calls.append(
                    {
                        "provider": provider,
                        "model": model_id,
                        "input_messages": [],
                        "output_message": {"role": "assistant", "content": txt},
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "cached_input_tokens": 0,
                        "tool_calls": [],
                    }
                )

    for key in action_order:
        batch = grouped_actions[key]
        tools_payload: list[dict[str, Any]] = []
        thought_texts: list[str] = []
        for act_ev in batch:
            t = _text_from_content(getattr(act_ev, "thought", ""))
            if t.strip():
                thought_texts.append(t)
            tc_obj = getattr(act_ev, "tool_call", None)
            tc_name = str(getattr(act_ev, "tool_name", None) or getattr(tc_obj, "name", "tool"))
            tc_id = str(getattr(act_ev, "tool_call_id", None) or getattr(tc_obj, "id", ""))
            raw_args = getattr(tc_obj, "arguments", "{}") if tc_obj is not None else "{}"
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except Exception:
                args = {"raw": str(raw_args)}
            tools_payload.append(
                {
                    "name": tc_name,
                    "arguments": args,
                    "call_id": tc_id or None,
                    "output": obs_by_call_id.get(tc_id),
                    "is_error": False,
                }
            )
        model_calls.append(
            {
                "provider": provider,
                "model": model_id,
                "input_messages": [],
                "output_message": {
                    "role": "assistant",
                    "content": "\n".join(thought_texts),
                    "tool_calls": [t["name"] for t in tools_payload],
                },
                "input_tokens": 0,
                "output_tokens": 0,
                "cached_input_tokens": 0,
                "tool_calls": tools_payload,
            }
        )

    if not model_calls:
        model_calls.append(
            {
                "provider": provider,
                "model": model_id,
                "input_messages": [],
                "output_message": {"role": "assistant", "content": finish_text or last_assistant_text},
                "input_tokens": 0,
                "output_tokens": 0,
                "cached_input_tokens": 0,
                "tool_calls": [],
            }
        )

    # Attribute cumulative turn token usage onto the final model span if per-step breakdown isn't exposed.
    model_calls[-1]["input_tokens"] = usage_delta["input_tokens"]
    model_calls[-1]["output_tokens"] = usage_delta["output_tokens"]
    model_calls[-1]["cached_input_tokens"] = usage_delta["cached_input_tokens"]

    return finish_text or last_assistant_text, model_calls


def _read_llm_usage(llm: Any) -> dict[str, int]:
    metrics = getattr(llm, "metrics", None)
    accum = getattr(metrics, "accumulated_token_usage", None) if metrics is not None else None
    if accum is None:
        return {"input_tokens": 0, "output_tokens": 0, "cached_input_tokens": 0}
    return {
        "input_tokens": int(getattr(accum, "prompt_tokens", 0) or 0),
        "output_tokens": int(getattr(accum, "completion_tokens", 0) or 0),
        "cached_input_tokens": int(getattr(accum, "cache_read_tokens", 0) or 0),
    }


def main() -> None:
    conversation = None
    llm = None
    provider = "openai"
    model_id = "gpt-6-luna"
    finish_messages: list[str] = []

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req = json.loads(line)
        cmd = req.get("type")

        if cmd == "init":
            try:
                from pydantic import SecretStr

                from openhands.sdk import Agent, AgentContext, Conversation, LLM
                from openhands.sdk.context.condenser import LLMSummarizingCondenser
                from openhands.sdk.event.llm_convertible.action import ActionEvent
                from openhands.sdk.llm.utils.model_features import get_features
                from openhands.sdk.tool.builtins.finish import FinishAction

                provider = str(req["provider"])
                model_id = str(req["model_id"])
                litellm_model = str(req["litellm_model"])
                api_key = str(req.get("api_key") or "beaker-proxy-placeholder")
                base_url = req.get("base_url")
                sse_url = str(req["sse_url"])
                system_prompt = str(req.get("system_prompt") or "")
                workspace = str(req["workspace"])
                omit_temperature = bool(req.get("omit_temperature", False))
                max_steps = int(req.get("max_steps", 320))

                llm_kwargs: dict[str, Any] = {
                    "model": litellm_model,
                    "api_key": SecretStr(api_key),
                    "timeout": 240,
                    "num_retries": 4,
                    "retry_min_wait": 2,
                    "retry_max_wait": 30,
                }
                if base_url:
                    llm_kwargs["base_url"] = base_url
                if omit_temperature:
                    llm_kwargs["temperature"] = None
                    llm_kwargs["drop_params"] = True
                if get_features(litellm_model).supports_reasoning_effort:
                    llm_kwargs["reasoning_effort"] = "high"

                llm = LLM(**llm_kwargs)
                condenser = LLMSummarizingCondenser(llm=llm)
                agent_context = (
                    AgentContext(
                        system_message_suffix=system_prompt,
                        skills=[],
                        load_user_skills=False,
                        load_public_skills=False,
                    )
                    if system_prompt
                    else None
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
                    **({"agent_context": agent_context} if agent_context is not None else {}),
                )

                def _on_event(ev: Any) -> None:
                    if isinstance(ev, ActionEvent) and isinstance(
                        getattr(ev, "action", None), FinishAction
                    ):
                        msg = str(getattr(ev.action, "message", "") or "")
                        if msg:
                            finish_messages.append(msg)

                conversation = Conversation(
                    agent=agent,
                    workspace=workspace,
                    visualizer=None,
                    callbacks=[_on_event],
                    max_iteration_per_run=max_steps,
                )
                _emit({"type": "ready", "sdk_file": getattr(Agent, "__module__", "")})
            except Exception as exc:  # noqa: BLE001
                _emit({"type": "error", "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})
                return

        elif cmd == "turn":
            assert conversation is not None and llm is not None
            try:
                start_idx = len(conversation.state.events)
                finish_base = len(finish_messages)
                usage_before = _read_llm_usage(llm)

                conversation.send_message(str(req["prompt"]))
                conversation.run()

                usage_after = _read_llm_usage(llm)
                usage_delta = {
                    k: max(0, usage_after[k] - usage_before[k]) for k in usage_before
                }
                turn_events = list(conversation.state.events[start_idx:])
                response_text, model_calls = _extract_turn_calls(
                    turn_events,
                    provider=provider,
                    model_id=model_id,
                    usage_delta=usage_delta,
                )
                if len(finish_messages) > finish_base:
                    response_text = finish_messages[-1]

                _emit(
                    {
                        "type": "turn_result",
                        "response_text": response_text,
                        "model_calls": model_calls,
                        "termination_reason": "completed",
                        "termination_error": None,
                    }
                )
            except Exception as exc:  # noqa: BLE001
                _emit(
                    {
                        "type": "turn_error",
                        "error_type": type(exc).__name__,
                        "error": str(exc),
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
