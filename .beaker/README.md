# OpenHands SDK — MultiVerse (`v1.1.0`) Beaker Integration

Optimizes `openhands-sdk/openhands/sdk` and `openhands-tools/openhands/tools` on [MultiVerse](https://multiverse-benchmark.com/) (`v1.1.0`) using the shared [`rilixai/beaker-multiverse`](https://github.com/rilixai/beaker-multiverse) evaluation core.

## Local Setup & Smoke

```bash
UV_PROJECT_ENVIRONMENT=.beaker/.venv uv sync --python 3.12 --group dev
.beaker/.venv/bin/beaker run smoke --strict --integration-id openhands-multiverse --agent openhands-multiverse --dataset <dataset@revision>
```

## Model Switching

All three models default to `openai:gpt-6-luna` and can be overridden from the Beaker UI or launch config with zero code changes:
- **Agent rollout model**: Beaker UI model selector (`runtime.model`) or `extra.agent_model`
- **Verifier (`scorer_model`)**: `scorer_model` in Beaker run config
- **User simulator (`MT` / `MTIF`)**: `extra.user_simulator_model`
