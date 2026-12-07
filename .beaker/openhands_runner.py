"""Async HarnessSession driving the candidate OpenHands SDK in an isolated subprocess."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import sys
import tempfile
from pathlib import Path
from typing import Any

from beaker import RetryableCaseError

from beaker_multiverse.conversation import TurnOutcome
from beaker_multiverse.models import (
    ModelSelection,
    is_gpt6_model,
    provider_api_key,
    provider_base_url,
)
from beaker_multiverse.tracing import NormalizedModelCall, NormalizedToolCall

_TRANSIENT_MARKERS = (
    "ratelimit",
    "rate_limit",
    "429",
    "timeout",
    "timed out",
    "502",
    "503",
    "504",
    "overloaded",
    "connectionerror",
    "apiconnectionerror",
    "serviceunavailable",
)
_SCOREABLE_MARKERS = (
    "contextwindow",
    "context_length",
    "maximum context",
    "prompt is too long",
    "content_filter",
    "policy",
)
_SUBPROCESS_STREAM_LIMIT = 1024 * 1024  # 1 MiB chunk buffer; _readline_unbounded removes any line-length cap.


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


class OpenHandsCandidateSession:
    """Persistent per-case OpenHands SDK subprocess executing candidate source from `root`."""

    def __init__(
        self,
        *,
        candidate_root: Path,
        sse_url: str,
        system_prompt: str,
        model: ModelSelection,
        turn_timeout_seconds: float = 900.0,
    ) -> None:
        self.candidate_root = candidate_root
        self.sse_url = sse_url
        self.system_prompt = system_prompt
        self.model = model
        self.turn_timeout_seconds = turn_timeout_seconds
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
        init_payload = {
            "type": "init",
            "provider": self.model.provider,
            "model_id": self.model.model_id,
            "litellm_model": self.model.litellm_model,
            "api_key": provider_api_key(self.model.provider),
            "base_url": provider_base_url(self.model.provider),
            "sse_url": self.sse_url,
            "system_prompt": self.system_prompt,
            "workspace": str(workspace),
            "omit_temperature": is_gpt6_model(self.model.model_id),
        }
        reply = await self._rpc(init_payload, timeout=120.0)
        if reply.get("type") != "ready":
            raise RuntimeError(
                f"OpenHands worker failed to initialize: {reply.get('error')} "
                f"{self._stderr_tail()}"
            )

    async def send_turn(self, user_message: str, *, turn_index: int) -> TurnOutcome:
        del turn_index
        reply = await self._rpc(
            {"type": "turn", "prompt": user_message},
            timeout=self.turn_timeout_seconds,
        )
        if reply.get("type") == "turn_error":
            err_text = f"{reply.get('error_type', 'Error')}: {reply.get('error', '')}"
            low = err_text.lower()
            if any(marker in low for marker in _SCOREABLE_MARKERS):
                return TurnOutcome(
                    response_text="",
                    model_calls=[],
                    termination_reason="context_window",
                    termination_error=err_text[:1000],
                )
            if any(marker in low for marker in _TRANSIENT_MARKERS):
                raise RetryableCaseError(f"OpenHands transient provider failure: {err_text[:800]}")
            raise RuntimeError(f"OpenHands worker failed: {err_text[:1200]}\n{self._stderr_tail()}")

        model_calls: list[NormalizedModelCall] = []
        for mc in reply.get("model_calls") or []:
            tools = [
                NormalizedToolCall(
                    name=str(tc.get("name", "tool")),
                    arguments=tc.get("arguments"),
                    call_id=tc.get("call_id"),
                    output=tc.get("output"),
                    is_error=bool(tc.get("is_error", False)),
                )
                for tc in (mc.get("tool_calls") or [])
            ]
            model_calls.append(
                NormalizedModelCall(
                    provider=str(mc.get("provider", self.model.provider)),
                    model=str(mc.get("model", self.model.model_id)),
                    input_messages=list(mc.get("input_messages") or []),
                    output_message=dict(mc.get("output_message") or {}),
                    input_tokens=int(mc.get("input_tokens") or 0),
                    output_tokens=int(mc.get("output_tokens") or 0),
                    cached_input_tokens=int(mc.get("cached_input_tokens") or 0),
                    tool_calls=tools,
                )
            )
        return TurnOutcome(
            response_text=str(reply.get("response_text") or ""),
            model_calls=model_calls,
            termination_reason=str(reply.get("termination_reason") or "completed"),
            termination_error=reply.get("termination_error"),
        )

    async def _rpc(self, payload: dict[str, Any], *, timeout: float) -> dict[str, Any]:
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        encoded = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        self._proc.stdin.write(encoded)
        await self._proc.stdin.drain()
        try:
            line = await asyncio.wait_for(_readline_unbounded(self._proc.stdout), timeout=timeout)
        except TimeoutError as exc:
            await self.close()
            raise RetryableCaseError(f"OpenHands turn exceeded {timeout:.0f}s timeout") from exc
        if not line:
            raise RuntimeError(f"OpenHands worker closed stdout unexpectedly: {self._stderr_tail()}")
        return json.loads(line.decode("utf-8"))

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
