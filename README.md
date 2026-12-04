# Minimal AppWorld Agent

A Python agent that discovers AppWorld APIs, executes code through
`execute_python`, and submits results through
`apis.supervisor.complete_task(...)`. The runner supports direct decisions,
proposal aggregation, and a verifier that reviews actions before execution.

Revision `2026-12-04.agent.9` changes the verifier's exhaustion policy.
An initial action can receive one revision and a second review. If the
verifier still disagrees, the final revised action proceeds through the
normal executor. The disagreement stays in `verifications.json` as
`passed_after_revision` and is counted in `verification_passthrough_steps`.
The original action has not executed during review.

Malformed verdicts or gateway failures still use their existing bounded
request retries and error reporting. The executor continues to validate
tool names and arguments, and AppWorld applies its execution restrictions.

## Requirements

- Python 3.11 or later with the existing AppWorld `0.2.0.dev0` environment.
- AppWorld data installed under a configured AppWorld root.
- AICO inference gateway accessible through a Unix socket on Linux.

The runner and helper modules use the Python standard library. AppWorld
and its dependencies are needed for actual task execution. A transferred
checkout needs a gateway available on its destination machine.

## Run the original 244 tasks

From this directory, choose your Python environment and AppWorld root.

```bash
agent_python=/path/to/appworld-environment/bin/python
export APPWORLD_ROOT=/path/to/appworld

"$agent_python" minimal_appworld_agent.py inference-test \
  --gateway-app aicoservice \
  --rediscover-gateway \
  --probe-tool-call \
  --model-timeout 60
```

Discovery reads the service's configured model alias. Check the returned
model in the probe output before comparing runs. If discovery is ambiguous,
pass `--production-pid CURRENT_PID`. For an explicitly configured gateway,
pass `--socket /path/to/http.sock --model MODEL_ALIAS --base-url http://localhost`.

```bash
run_output="$APPWORLD_ROOT/minimal_agent_runs/$(date -u +%Y%m%dT%H%M%SZ)"

nohup "$agent_python" -u minimal_appworld_agent.py run \
  --root "$APPWORLD_ROOT" \
  --plan frozen_selection.json \
  --repeats 1 --environment-seed 100 \
  --gateway-app aicoservice --rediscover-gateway \
  --alternatives-per-step 0 --decision-temperature 0.0 \
  --verification-mode on --verifier-temperature 0.0 \
  --verification-retries 1 --verifier-max-tokens 1024 \
  --max-code-calls 100 --max-completion-tokens 8192 \
  --max-no-tool-recoveries 2 --max-observation-chars 20000 \
  --context-size 130084 --context-margin 1024 \
  --model-timeout 600 --trial-timeout 7200 --code-timeout 60 \
  --top-p 1.0 --thinking --logprobs --top-logprobs 10 \
  --logging lean --continue-on-error \
  --output "$run_output" \
  > controller.log 2>&1 < /dev/null &

echo "Controller PID: $!"
echo "Results: $run_output"
tail -f controller.log
```

This schedules one rollout per task with the general verifier.
`frozen_selection.json` contains the exact 244 task IDs and environment seed.
Task-specific historical checks are optional through `--task-checks`.

For a baseline, use `--verification-mode off`. For proposal aggregation,
set `--alternatives-per-step 4 --proposal-temperature 0.6`.
The decision temperature is independent of the proposal temperature.

## Results and resuming

`summary.json` and `experiment_report.json` summarize a run.
Per-task directories under `trials/` retain results, executed actions, and
verifier decisions. Both requested aliases and returned model labels are logged.

Resume a run made by this revision with the original code and output path.

```bash
"$agent_python" minimal_appworld_agent.py resume "$run_output" \
  --rediscover-gateway --continue-on-error

"$agent_python" minimal_appworld_agent.py summarize "$run_output"
```

Resume retains recorded trials, including ungraded errors. Use a fresh
output directory when intentionally collecting a new attempt.
Run manifests record the source revision, sampling parameters, and gateway.

## Offline validation

```bash
python -m unittest -q test_verifier
```

The tests exercise the worker with a simulated AppWorld and gateway,
including second-rejection forwarding, normal continuation, budget
enforcement, protocol validation, and report counters.

## Files

- `minimal_appworld_agent.py` contains execution, inference, aggregation,
  verification, grading, and reporting.
- `context_budget.py` bounds history while preserving instructions and task.
- `reliability.py` computes success-rate estimates and uncertainty.
- `frozen_selection.json` defines the original 244-task selection.
- `test_verifier.py` contains offline regression tests.
