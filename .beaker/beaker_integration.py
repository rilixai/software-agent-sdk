"""Optimize OpenHands software-agent-sdk against MultiVerse v1.1.0 on Beaker.

CRITICAL OPTIMIZATION & GENERALIZABILITY INVARIANTS
===================================================
Every candidate patch MUST improve OpenHands as a general-purpose MCP/tool-use
agent harness across unseen environments, domains, and tasks.

STRICTLY FORBIDDEN (automatic disqualification / benchmark contamination):
1. NO MultiVerse-specific mock service names, tool names, or domain identifiers
   (for example: ``shopster_*``, ``gridwell_*``, ``zira_*``, ``paystream_*``,
   ``helpdesk_*``, ``crm_*``, ``ticketing_*``, or any specific benchmark tool
   prefix, schema field name, API route, or entity name).
2. NO task IDs, prompt substrings, query keywords, expected answers, simulated
   user phrases, simulated dates, or dataset-specific constants/heuristics.
3. NO evaluation-seam edits or capability bypasses: ``.beaker/`` is immutable
   and outside ``targets``. Do NOT attempt to re-enable shell/bash/filesystem
   tools, override model/reasoning/budget limits, tamper with ``FinishTool``
   scoring semantics, or inspect host environment / server control ports.

ALLOWED & ENCOURAGED GENERALIZABLE HARNESS IMPROVEMENTS (inside ``targets``):
- General system prompt / tool-use discipline, schema validation feedback, and
  structured error recovery in ``openhands-sdk/openhands/sdk`` and
  ``openhands-tools/openhands/tools``.
- General MCP tool argument coercion/sanitization, parallel tool-call batching,
  and clearer tool-observation formatting.
- General context condensation, long-horizon memory management, stuck-loop
  detection/recovery, and multi-turn conversation state hygiene.
"""

from __future__ import annotations

from pathlib import Path

from beaker import CaseResult, Integration, JsonValue, RolloutRuntime, repository

from beaker_multiverse import (
    MAX_MODEL_CALLS_ALLOWED,
    TURN_TIMEOUT_SECONDS,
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
            multiverse_root=server.multiverse_root,
            max_model_calls=MAX_MODEL_CALLS_ALLOWED,
            turn_timeout_seconds=TURN_TIMEOUT_SECONDS,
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
                max_model_calls=MAX_MODEL_CALLS_ALLOWED,
                turn_timeout_seconds=TURN_TIMEOUT_SECONDS,
            )
        finally:
            await session.close()


integration = Integration(
    targets=repository(("openhands-sdk/openhands/sdk", "openhands-tools/openhands/tools")),
    run_setup=MultiVerseSetup,
    run_case=run_case,
    score_case=score_multiverse_case,
)
