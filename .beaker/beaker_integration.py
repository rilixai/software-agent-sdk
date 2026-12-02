"""Optimize OpenHands software-agent-sdk against MultiVerse v1.1.0 on Beaker."""

from __future__ import annotations

from pathlib import Path

from beaker import CaseResult, Integration, JsonValue, RolloutRuntime, repository

from beaker_multiverse import (
    MultiVerseCaseInput,
    MultiVerseServerHandle,
    MultiVerseSetup,
    resolve_rollout_model,
    run_multiverse_episode,
    score_multiverse_case,
)
from beaker_multiverse.conversation import build_multiverse_prompts

from openhands_runner import OpenHandsCandidateSession


async def run_case(*, case_input: JsonValue, runtime: RolloutRuntime) -> CaseResult:
    task = MultiVerseCaseInput.model_validate(case_input)
    extra = getattr(runtime, "config", None) or {}
    model = resolve_rollout_model(runtime.model, extra=extra)
    system_prompt, _ = build_multiverse_prompts(task, model_name=model.model_id)

    # Repository evaluators set cwd to the mutated candidate checkout.
    candidate_root = Path.cwd()
    async with MultiVerseServerHandle(task, action_model=model.canonical) as server:
        session = OpenHandsCandidateSession(
            candidate_root=candidate_root,
            sse_url=server.sse_url,
            system_prompt=system_prompt,
            model=model,
        )
        await session.start()
        try:
            return await run_multiverse_episode(
                task=task,
                server=server,
                session=session,
                runtime=runtime,
                harness_name="openhands",
                extra=extra,
            )
        finally:
            await session.close()


integration = Integration(
    targets=repository(("openhands-sdk/openhands/sdk", "openhands-tools/openhands/tools")),
    run_setup=MultiVerseSetup,
    run_case=run_case,
    score_case=score_multiverse_case,
)
