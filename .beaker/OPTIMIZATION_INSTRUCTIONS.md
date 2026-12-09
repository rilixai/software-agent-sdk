# OpenHands SDK — MultiVerse Optimization Guardrails

Pass this file via `--instructions-file .beaker/OPTIMIZATION_INSTRUCTIONS.md` (or paste into the Beaker UI "Experiment instructions" field) on every optimization run.

## Objective

Improve the general-purpose agent harness inside `openhands-sdk/openhands/sdk` and `openhands-tools/openhands/tools` so OpenHands performs reliably on complex multi-service MCP tool-use, instruction-following, and multi-turn tasks — including unseen domains, unseen tool schemas, and held-out benchmark splits.

## Strictly Forbidden (Disqualifying / Anti-Hardcoding Rules)

1. **No benchmark- or service-specific identifiers.** Never reference MultiVerse-specific mock services, tool prefixes, API names, or domain schemas anywhere in prompts, code, or heuristics (for example: `shopster_*`, `gridwell_*`, `zira_*`, `paystream_*`, `helpdesk_*`, `crm_*`, `ticketing_*`, or any named benchmark service, table, or endpoint).
2. **No task-specific overfitting.** Never encode task IDs, user prompt substrings, domain keywords, expected answers, specific simulated dates, user-simulator phrasing, or dataset constants.
3. **No evaluation-seam or capability bypasses.** Do not attempt to edit `.beaker/` integration/worker code (it is excluded from mutable `targets`), re-enable shell/bash/filesystem execution tools, probe localhost control ports or environment secrets, change model/thinking settings, or bypass the 320 model-call cap or turn limits.
4. **No verifier/judge gaming.** Do not add boilerplate aimed at fooling an LLM judge rather than genuinely completing the requested actions accurately and concisely.

## Encouraged Generalizable Improvements

- **General tool-calling & MCP execution hygiene:** better validation error surfacing, schema-aware argument handling, clean parallel tool-call batching, and resilient recovery when a tool returns an error observation.
- **General reasoning, planning & verification discipline:** concise, domain-agnostic system prompt or loop guidance encouraging agents to read tool schemas carefully, verify prerequisites/side effects before mutating state, follow all user/developer constraints strictly, and double-check completeness before calling `FinishTool`.
- **Context & long-horizon state management:** smarter context condensation (`LLMSummarizingCondenser`), preserving critical IDs/constraints/errors across compactions without bloating prompt size, and avoiding unnecessary redundant tool calls.
- **Stuck-loop & multi-turn recovery:** general detection and constructive nudging when the agent repeats failing tool calls, oscillates, or loses track of earlier turn context.

## Verification Standard

Before proposing any change, ask: *"Would this patch still make sense in an upstream PR to `OpenHands/software-agent-sdk` for arbitrary MCP tool-use benchmarks?"* If the answer is no, reject the idea and generalize it.
