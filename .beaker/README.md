# OpenHands SDK — MultiVerse (`v1.1.0`) Beaker Integration

Optimizes `openhands-sdk/openhands/sdk` and `openhands-tools/openhands/tools` on [MultiVerse](https://multiverse-benchmark.com/) (`v1.1.0`) using the shared [`rilixai/beaker-multiverse`](https://github.com/rilixai/beaker-multiverse) evaluation core.

## Local Setup & Smoke

```bash
UV_PROJECT_ENVIRONMENT=.beaker/.venv uv sync --python 3.12 --group dev
.beaker/.venv/bin/beaker run smoke --strict --integration-id openhands-multiverse --agent openhands-multiverse --dataset <dataset@revision>
```

## Model Switching

Default model roles are pinned in `.beaker/beaker.yaml` and support multi-provider comparisons (OpenAI, Anthropic, Google Gemini, OpenRouter):
- **Agent rollout model**: defaults to `openrouter:deepseek/deepseek-v4.1-flash-1017`; override per run via the Beaker UI model selector (`runtime.model`), `--optimization-model PROVIDER:MODEL`, or `extra.agent_model`
- **Verifier (`scorer_model`)**: pinned in `.beaker/beaker.yaml` (`integrations.openhands-multiverse.scorer_model`) to `google:gemini-3.1-pro-preview`
- **User simulator (`MT` / `MTIF`)**: defaults to `google:gemini-3.6-flash`; override via `extra.user_simulator_model`

## Optimization Guardrails

Pass `.beaker/OPTIMIZATION_INSTRUCTIONS.md` on every optimization run (`--instructions-file .beaker/OPTIMIZATION_INSTRUCTIONS.md` or paste into the Beaker UI "Experiment instructions" box) to enforce strict anti-hardcoding and generalizability rules.
