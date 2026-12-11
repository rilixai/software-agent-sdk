"""Async HarnessSession driving the candidate OpenHands SDK in an isolated subprocess."""

from __future__ import annotations

import asyncio
import json
import os
import re
import signal
import sys
import tempfile
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

from beaker import RetryableCaseError

from beaker_multiverse.conversation import TurnOutcome
from beaker_multiverse.errors import (
    MAX_MODEL_CALLS_ALLOWED,
    TURN_TIMEOUT_SECONDS,
    AsyncModelCallWatchdog,
    ErrorClass,
    classify_harness_error,
    scoreable_termination_reason,
)
from beaker_multiverse.models import (
    ModelSelection,
    build_openhands_llm_config,
    provider_api_key,
    provider_base_url,
)
from beaker_multiverse.runtime import add_multiverse_to_syspath
from beaker_multiverse.tracing import NormalizedModelCall, NormalizedToolCall

_SUBPROCESS_STREAM_LIMIT = 1024 * 1024  # 1 MiB chunk buffer; _readline_unbounded removes any line-length cap.
_CURRENT_DATETIME_RE = re.compile(
    r"(?m)^[ \t]*/// CURRENT DATETIME ///[ \t]*\r?\n"
    r"[ \t]*([^\r\n]+?)[ \t]*$"
)


def extract_simulation_datetime(
    global_context_variables: str | None,
    *,
    multiverse_root: Path | None = None,
) -> str | None:
    """Extract the task's frozen local ISO datetime from MultiVerse global context.

    Delegates to ``multiverse.tool_server.simulation_time.extract_simulation_local_datetime``
    when available, with an identical ISO regex fallback if MultiVerse is not on ``sys.path``.
    Returns ``None`` when absent so ``AgentContext`` never leaks host wall-clock time.
    """
    if not isinstance(global_context_variables, str) or not global_context_variables.strip():
        return None
    try:
        add_multiverse_to_syspath(multiverse_root)
        from multiverse.tool_server.simulation_time import extract_simulation_local_datetime

        sim_dt = extract_simulation_local_datetime(global_context_variables)
        if isinstance(sim_dt, str) and sim_dt.strip():
            return sim_dt.strip()
        return None
    except Exception:  # noqa: BLE001
        pass

    matches = list(_CURRENT_DATETIME_RE.finditer(global_context_variables))
    if len(matches) != 1:
        return None
    candidate = matches[0].group(1).strip()
    try:
        return datetime.fromisoformat(candidate.replace("Z", "+00:00")).isoformat()
    except ValueError:
        return None

_OPENHANDS_SCOREABLE_ERROR_TYPES: dict[str, str] = {
    "LLMContextWindowExceedError": "context_window",
    "ContextWindowExceededError": "context_window",
    "LLMContentPolicyViolationError": "policy_block",
    "ContentPolicyViolationError": "policy_block",
}
_OPENHANDS_SETUP_ERROR_TYPES: frozenset[str] = frozenset(
    {
        "LLMAuthenticationError",
        "AuthenticationError",
        "PermissionDeniedError",
    }
)
_OPENHANDS_TRANSIENT_ERROR_TYPES: frozenset[str] = frozenset(
    {
        "LLMServiceUnavailableError",
        "LLMRateLimitError",
        "LLMTimeoutError",
        "LLMNoResponseError",
        "BadGatewayError",
        "ServiceUnavailableError",
        "InternalServerError",
        "RateLimitError",
        "APIConnectionError",
        "APITimeoutError",
        "Timeout",
    }
)


_TRANSIENT_HTTP_STATUS_CODES: frozenset[int] = frozenset(
    {408, 409, 429, 500, 502, 503, 504, 529}
)


async def _readline_unbounded(stream: asyncio.StreamReader) -> bytes:
    """Read one newline-delimited line from an asyncio StreamReader with no line-length limit."""
    chunks: list[bytes] = []
    while True:
        try:
            chunk = await stream.readuntil(b"\n")
        except asyncio.IncompleteReadError as exc:
            chunks.append(exc.partial)
            return b"".join(chunks)
        except asyncio.LimitOverrunError as exc:
            chunks.append(await stream.readexactly(exc.consumed))
        else:
            chunks.append(chunk)
            return b"".join(chunks)


def classify_worker_error(
    error_type: str,
    error_message: str,
    *,
    status_code: int | None = None,
) -> tuple[ErrorClass, str | None]:
    """Classify an OpenHands worker error into MultiVerse's 4 disposition buckets.

    Returns ``(error_class, scoreable_reason)``:
    - ``("scoreable_model", reason)`` -> scored 0 (context_window, policy_block, output_limit,
      malformed, model_call_budget, turn_timeout, stuck).
    - ``("transient_infra", None)`` -> ``RetryableCaseError`` (502 BadGateway, 429, 5xx,
      disconnects, 240s per-call provider timeouts).
    - ``("setup_infra", None)`` / ``("fatal", None)`` -> non-retryable ``RuntimeError``.
    """
    err_type = (error_type or "").strip()
    err_msg = (error_message or "").strip()
    combined = f"{err_type}: {err_msg}" if err_type and err_msg else (err_type or err_msg)

    if err_type in _OPENHANDS_SCOREABLE_ERROR_TYPES:
        return "scoreable_model", _OPENHANDS_SCOREABLE_ERROR_TYPES[err_type]

    if err_type in _OPENHANDS_SETUP_ERROR_TYPES:
        return "setup_infra", None

    if status_code in _TRANSIENT_HTTP_STATUS_CODES:
        return "transient_infra", None

    scoreable_reason = scoreable_termination_reason(combined)
    if scoreable_reason is not None:
        return "scoreable_model", scoreable_reason

    bucket = classify_harness_error(combined, status_code=status_code)
    if bucket != "fatal":
        return bucket, None

    if err_type in _OPENHANDS_TRANSIENT_ERROR_TYPES:
        return "transient_infra", None

    return "fatal", None


def _parse_model_calls(
    raw_calls: list[Mapping[str, Any]] | None,
    *,
    default_provider: str,
    default_model: str,
) -> list[NormalizedModelCall]:
    model_calls: list[NormalizedModelCall] = []
    for mc in raw_calls or []:
        tools = [
            NormalizedToolCall(
                name=str(tc.get("name", "tool")),
                arguments=tc.get("arguments"),
                call_id=tc.get("call_id"),
                output=tc.get("output"),
                is_error=bool(tc.get("is_error", False)),
                duration_ms=(
                    float(tc["duration_ms"])
                    if isinstance(tc.get("duration_ms"), (int, float))
                    else None
                ),
            )
            for tc in (mc.get("tool_calls") or [])
        ]
        raw_dur = mc.get("duration_ms")
        model_calls.append(
            NormalizedModelCall(
                provider=str(mc.get("provider", default_provider)),
                model=str(mc.get("model", default_model)),
                input_messages=list(mc.get("input_messages") or []),
                output_message=dict(mc.get("output_message") or {}),
                input_tokens=int(mc.get("input_tokens") or 0),
                output_tokens=int(mc.get("output_tokens") or 0),
                cached_input_tokens=int(mc.get("cached_input_tokens") or 0),
                cache_write_input_tokens=int(mc.get("cache_write_input_tokens") or 0),
                duration_ms=float(raw_dur) if isinstance(raw_dur, (int, float)) else None,
                tool_calls=tools,
            )
        )
    return model_calls


class OpenHandsCandidateSession:
    """Persistent per-case OpenHands SDK subprocess executing candidate source from `candidate_root`."""

    def __init__(
        self,
        *,
        candidate_root: Path,
        sse_url: str,
        system_prompt: str,
        model: ModelSelection,
        current_datetime: str | None = None,
        multiverse_root: Path | None = None,
        max_model_calls: int = MAX_MODEL_CALLS_ALLOWED,
        turn_timeout_seconds: float = TURN_TIMEOUT_SECONDS,
        watchdog_poll_interval_seconds: float = 1.0,
        abort_grace_seconds: float = 10.0,
    ) -> None:
        self.candidate_root = candidate_root
        self.sse_url = sse_url
        self.system_prompt = system_prompt
        self.current_datetime = (
            current_datetime.strip()
            if isinstance(current_datetime, str) and current_datetime.strip()
            else None
        )
        self.model = model
        self.multiverse_root = multiverse_root
        self.max_model_calls = max_model_calls
        self.turn_timeout_seconds = turn_timeout_seconds
        self.watchdog_poll_interval_seconds = watchdog_poll_interval_seconds
        self.abort_grace_seconds = abort_grace_seconds
        # Updated before every ST/MT turn by beaker_multiverse.conversation.run_multiverse_episode.
        self.remaining_model_calls: int = max_model_calls
        self.worker_ready_info: dict[str, Any] = {}
        self._cumulative_model_calls: int = 0
        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None
        self._proc: asyncio.subprocess.Process | None = None
        self._stderr_path: Path | None = None
        self._stderr_fh: Any = None

    async def start(self) -> None:
        worker_script = Path(__file__).resolve().parent / "openhands_worker.py"
        self._temp_dir = tempfile.TemporaryDirectory(prefix="openhands-mv-case-")
        workspace = Path(self._temp_dir.name) / "workspace"
        workspace.mkdir()
        self._stderr_path = Path(self._temp_dir.name) / "worker.stderr.log"
        self._stderr_fh = self._stderr_path.open("wb")

        # Put candidate checkout source trees ahead of site-packages so Beaker edits run live.
        candidate_paths = [
            str(self.candidate_root / "openhands-sdk"),
            str(self.candidate_root / "openhands-tools"),
            str(self.candidate_root / "openhands-workspace"),
            str(self.candidate_root / "openhands-agent-server"),
        ]
        env = dict(os.environ)
        existing_py = env.get("PYTHONPATH", "")
        if existing_py:
            candidate_paths.append(existing_py)
        env["PYTHONPATH"] = os.pathsep.join(candidate_paths)
        env["HOME"] = str(Path(self._temp_dir.name) / "home")
        Path(env["HOME"]).mkdir(exist_ok=True)
        env["PYTHONUNBUFFERED"] = "1"
        env["OPENHANDS_SUPPRESS_BANNER"] = "1"

        self._proc = await asyncio.create_subprocess_exec(
            sys.executable,
            str(worker_script),
            cwd=str(workspace),
            env=env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=self._stderr_fh,
            limit=_SUBPROCESS_STREAM_LIMIT,
            start_new_session=True,
        )
        llm_config = build_openhands_llm_config(
            self.model,
            multiverse_root=self.multiverse_root,
        )
        init_payload: dict[str, Any] = {
            "type": "init",
            "provider": self.model.provider,
            "model_id": self.model.model_id,
            "litellm_model": self.model.litellm_model,
            "api_key": provider_api_key(self.model.provider),
            "base_url": provider_base_url(self.model.provider),
            "llm_config": llm_config,
            "sse_url": self.sse_url,
            "system_prompt": self.system_prompt,
            "current_datetime": self.current_datetime,
            "workspace": str(workspace),
            "max_model_calls": self.max_model_calls,
            "multiverse_root": str(self.multiverse_root) if self.multiverse_root else None,
        }
        await self._send_json(init_payload)
        try:
            reply = await asyncio.wait_for(self._read_message(), timeout=120.0)
        except TimeoutError as exc:
            await self.close()
            raise RetryableCaseError("OpenHands worker initialization timed out after 120s") from exc
        if reply.get("type") != "ready":
            raise RuntimeError(
                f"OpenHands worker failed to initialize: {reply.get('error')} "
                f"{self._stderr_tail()}"
            )
        self.worker_ready_info = dict(reply)

    async def send_turn(self, user_message: str, *, turn_index: int) -> TurnOutcome:
        if self.max_model_calls > 0 and self._cumulative_model_calls >= self.max_model_calls:
            return TurnOutcome.budget_exceeded(
                f"openhands model-call budget exceeded before turn {turn_index} "
                f"(budget: {self.max_model_calls}, used: {self._cumulative_model_calls})"
            )

        if self._proc is None or self._proc.returncode is not None:
            raise RuntimeError(
                f"OpenHands worker process is not running before turn {turn_index}: "
                f"{self._stderr_tail()}"
            )

        start_calls = self._cumulative_model_calls
        remaining_for_turn = max(
            1,
            min(
                int(self.remaining_model_calls),
                max(1, self.max_model_calls - start_calls)
                if self.max_model_calls > 0
                else int(self.remaining_model_calls),
            ),
        )
        effective_max_calls = (
            min(self.max_model_calls, start_calls + remaining_for_turn)
            if self.max_model_calls > 0
            else 0
        )

        abort_event = asyncio.Event()
        watchdog: AsyncModelCallWatchdog

        async def _abort_worker() -> None:
            reason = watchdog.tripped_reason or "turn_timeout"
            error = watchdog.tripped_error or f"openhands turn {turn_index} aborted ({reason})"
            try:
                await self._send_json({"type": "abort", "reason": reason, "error": error})
            except Exception:  # noqa: BLE001
                pass
            abort_event.set()

        watchdog = AsyncModelCallWatchdog(
            label="openhands",
            poll_calls=lambda: self._cumulative_model_calls,
            abort=_abort_worker,
            max_model_calls=effective_max_calls,
            turn_timeout_seconds=self.turn_timeout_seconds,
            poll_interval_seconds=self.watchdog_poll_interval_seconds,
        )

        await self._send_json(
            {
                "type": "turn",
                "prompt": user_message,
                "remaining_model_calls": remaining_for_turn,
            }
        )

        reply: dict[str, Any] | None = None
        read_error: Exception | None = None

        async with watchdog:
            read_task = asyncio.create_task(self._read_turn_reply())
            abort_wait_task = asyncio.create_task(abort_event.wait())
            try:
                done, _pending = await asyncio.wait(
                    {read_task, abort_wait_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if read_task in done:
                    try:
                        reply = read_task.result()
                    except Exception as exc:  # noqa: BLE001
                        read_error = exc
                else:
                    # Watchdog requested conversation.pause(); give worker a short grace window
                    # to unwind cleanly and return partial trace spans before forcing shutdown.
                    try:
                        reply = await asyncio.wait_for(read_task, timeout=self.abort_grace_seconds)
                    except TimeoutError:
                        read_task.cancel()
                        try:
                            await read_task
                        except (asyncio.CancelledError, Exception):
                            pass
                        await self.close()
                    except Exception as exc:  # noqa: BLE001
                        read_error = exc
            finally:
                if not abort_wait_task.done():
                    abort_wait_task.cancel()
                    try:
                        await abort_wait_task
                    except asyncio.CancelledError:
                        pass
                if not read_task.done():
                    read_task.cancel()
                    try:
                        await read_task
                    except (asyncio.CancelledError, Exception):
                        pass

        # Watchdog trips (320 model-call budget or 900s turn timeout) always win over
        # transport/abort exceptions caused by pausing or killing the worker.
        if watchdog.tripped:
            partial_calls = _parse_model_calls(
                reply.get("model_calls") if isinstance(reply, Mapping) else None,
                default_provider=self.model.provider,
                default_model=self.model.model_id,
            )
            partial_text = str(reply.get("response_text") or "") if isinstance(reply, Mapping) else ""
            if watchdog.tripped_reason == "model_call_budget":
                return TurnOutcome.budget_exceeded(
                    watchdog.tripped_error
                    or f"openhands model-call budget exceeded (budget: {self.max_model_calls})",
                    model_calls=partial_calls,
                    response_text=partial_text,
                )
            return TurnOutcome.timeout(
                watchdog.tripped_error
                or f"openhands turn {turn_index} exceeded {self.turn_timeout_seconds:.0f}s timeout",
                model_calls=partial_calls,
                response_text=partial_text,
            )

        if read_error is not None:
            stderr_tail = self._stderr_tail()
            combined_err = f"{read_error} {stderr_tail}".strip()
            bucket, reason = classify_worker_error(type(read_error).__name__, combined_err)
            if bucket == "scoreable_model":
                return TurnOutcome(
                    response_text="",
                    model_calls=[],
                    termination_reason=reason or "context_window",
                    termination_error=combined_err[:1000],
                )
            if bucket == "transient_infra":
                raise RetryableCaseError(f"OpenHands transient worker failure: {combined_err[:800]}") from read_error
            raise RuntimeError(f"OpenHands worker failed: {combined_err[:1200]}") from read_error

        assert reply is not None
        if isinstance(reply.get("cumulative_model_calls"), int):
            self._cumulative_model_calls = max(
                self._cumulative_model_calls, int(reply["cumulative_model_calls"])
            )

        model_calls = _parse_model_calls(
            reply.get("model_calls"),
            default_provider=self.model.provider,
            default_model=self.model.model_id,
        )

        if reply.get("type") == "turn_error":
            err_type = str(reply.get("error_type") or "Error")
            err_msg = str(reply.get("error") or "")
            raw_status = reply.get("status_code")
            status_code = int(raw_status) if isinstance(raw_status, int) else None
            bucket, reason = classify_worker_error(err_type, err_msg, status_code=status_code)
            err_text = f"{err_type}: {err_msg}" if err_msg else err_type
            if bucket == "scoreable_model":
                return TurnOutcome(
                    response_text="",
                    model_calls=model_calls,
                    termination_reason=reason or "context_window",
                    termination_error=err_text[:1000],
                )
            if bucket == "transient_infra":
                raise RetryableCaseError(f"OpenHands transient provider failure: {err_text[:800]}")
            raise RuntimeError(f"OpenHands worker failed: {err_text[:1200]}\n{self._stderr_tail()}")

        return TurnOutcome(
            response_text=str(reply.get("response_text") or ""),
            model_calls=model_calls,
            termination_reason=str(reply.get("termination_reason") or "completed"),
            termination_error=reply.get("termination_error"),
        )

    async def _send_json(self, payload: Mapping[str, Any]) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        encoded = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        self._proc.stdin.write(encoded)
        await self._proc.stdin.drain()

    async def _read_message(self) -> dict[str, Any]:
        assert self._proc is not None and self._proc.stdout is not None
        line = await _readline_unbounded(self._proc.stdout)
        if not line:
            raise EOFError(f"OpenHands worker closed stdout unexpectedly: {self._stderr_tail()}")
        return json.loads(line.decode("utf-8"))

    async def _read_turn_reply(self) -> dict[str, Any]:
        while True:
            msg = await self._read_message()
            if msg.get("type") == "llm_call":
                raw_cum = msg.get("cumulative_calls")
                if isinstance(raw_cum, int) and raw_cum >= 0:
                    self._cumulative_model_calls = max(self._cumulative_model_calls, raw_cum)
                continue
            return msg

    def _stderr_tail(self, max_bytes: int = 3000) -> str:
        if not self._stderr_path or not self._stderr_path.is_file():
            return ""
        data = self._stderr_path.read_bytes()
        if len(data) > max_bytes:
            data = data[-max_bytes:]
        return data.decode("utf-8", errors="replace").strip()

    async def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.returncode is None and self._proc.stdin is not None:
                    try:
                        self._proc.stdin.write(b'{"type":"close"}\n')
                        await self._proc.stdin.drain()
                        await asyncio.wait_for(self._proc.wait(), timeout=5.0)
                    except Exception:  # noqa: BLE001
                        pass
                if self._proc.returncode is None:
                    try:
                        os.killpg(self._proc.pid, signal.SIGTERM)
                        await asyncio.wait_for(self._proc.wait(), timeout=5.0)
                    except Exception:  # noqa: BLE001
                        try:
                            os.killpg(self._proc.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        try:
                            await asyncio.wait_for(self._proc.wait(), timeout=5.0)
                        except Exception:  # noqa: BLE001
                            pass
            finally:
                self._proc = None
        if self._stderr_fh is not None:
            try:
                self._stderr_fh.close()
            finally:
                self._stderr_fh = None
        if self._temp_dir is not None:
            try:
                self._temp_dir.cleanup()
            finally:
                self._temp_dir = None
