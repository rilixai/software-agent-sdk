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

from collections.abc import AsyncIterator, Mapping
from pathlib import Path
from typing import Any

from beaker import Case, CaseResult, Integration, JsonValue, RolloutRuntime, SetupRuntime, repository

from beaker_multiverse import (
    MAX_MODEL_CALLS_ALLOWED,
    TURN_TIMEOUT_SECONDS,
    MultiVerseCaseInput,
    MultiVerseRow,
    MultiVerseServerHandle,
    MultiVerseSetup,
    resolve_rollout_model,
    run_multiverse_episode,
    score_multiverse_case,
)
from beaker_multiverse.conversation import build_multiverse_prompts

from openhands_runner import OpenHandsCandidateSession, extract_simulation_datetime

_RUN_CONFIG_INPUT_KEY = "_beaker_run_config"


def _load_beaker_yaml_extra() -> dict[str, Any]:
    """Read ``config_defaults.extra`` from ``.beaker/beaker.yaml`` for direct ``run_case`` callers."""
    yaml_path = Path(__file__).resolve().parent / "beaker.yaml"
    if not yaml_path.is_file():
        return {}
    try:
        import yaml

        loaded = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}
    if not isinstance(loaded, Mapping):
        return {}
    defaults = loaded.get("config_defaults")
    if not isinstance(defaults, Mapping):
        return {}
    extra = defaults.get("extra")
    return dict(extra) if isinstance(extra, Mapping) else {}


def _unpack_case_input_and_extra(
    case_input: JsonValue,
    runtime: RolloutRuntime,
) -> tuple[JsonValue, dict[str, Any]]:
    """Extract forwarded ``SetupRuntime.config`` from ``case_input`` without mutating it.

    Layers ``.beaker/beaker.yaml`` ``config_defaults.extra`` underneath ``SetupRuntime.config``
    so partial per-run ``--config '{"extra": ...}'`` overrides (e.g. ``verifier_votes``) do not
    accidentally wipe out ``agent_model`` or ``user_simulator_model``, while explicit keys in
    ``SetupRuntime.config`` (including ``None``) still win.
    """
    merged_extra = _load_beaker_yaml_extra()
    clean_input: JsonValue = case_input
    if isinstance(case_input, Mapping):
        copied = dict(case_input)
        if _RUN_CONFIG_INPUT_KEY in copied:
            raw_extra = copied.pop(_RUN_CONFIG_INPUT_KEY)
            clean_input = copied
            if isinstance(raw_extra, Mapping):
                merged_extra.update(raw_extra)
            return clean_input, merged_extra
    runtime_config = getattr(runtime, "config", None)
    if isinstance(runtime_config, Mapping) and runtime_config:
        merged_extra.update(runtime_config)
    return clean_input, merged_extra


class OpenHandsMultiVerseSetup(MultiVerseSetup):
    """Forward ``SetupRuntime.config`` (``config_defaults.extra``) into ``Case.input``.

    In ``beaker-sdk==0.6.8``, ``SetupRuntime.config`` is only available during controller
    setup (``prepare_run`` / ``load_cases``), whereas ``run_case`` runs in an isolated
    remote rollout worker receiving only ``Case.input`` and ``RolloutRuntime`` (which has
    no ``.config`` attribute). Embedding ``dict(runtime.config)`` under
    ``_RUN_CONFIG_INPUT_KEY`` carries ``agent_model``, ``user_simulator_model``, and
    ``verifier_votes`` reliably across the worker boundary.
    """

    async def load_cases(
        self, row: MultiVerseRow, *, runtime: SetupRuntime
    ) -> AsyncIterator[Case]:
        async for case in super().load_cases(row, runtime=runtime):
            if isinstance(case.input, Mapping):
                payload: dict[str, JsonValue] = dict(case.input)
                payload[_RUN_CONFIG_INPUT_KEY] = dict(runtime.config)
                yield Case(
                    id=case.id,
                    input=payload,
                    expected=case.expected,
                    files=case.files,
                    metadata=dict(case.metadata),
                )
            else:
                yield case


async def run_case(*, case_input: JsonValue, runtime: RolloutRuntime) -> CaseResult:
    raw_input, extra = _unpack_case_input_and_extra(case_input, runtime)
    task = MultiVerseCaseInput.model_validate(raw_input)
    model = resolve_rollout_model(runtime.model, extra=extra)
    system_prompt, _ = build_multiverse_prompts(task, model_name=model.model_id)

    # Repository evaluators set cwd to the mutated candidate checkout.
    candidate_root = Path.cwd()
    async with MultiVerseServerHandle(task, action_model=model.canonical) as server:
        sim_datetime = extract_simulation_datetime(
            task.global_context_variables,
            multiverse_root=server.multiverse_root,
        )
        session = OpenHandsCandidateSession(
            candidate_root=candidate_root,
            sse_url=server.sse_url,
            system_prompt=system_prompt,
            current_datetime=sim_datetime,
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
    run_setup=OpenHandsMultiVerseSetup,
    run_case=run_case,
    score_case=score_multiverse_case,
)
