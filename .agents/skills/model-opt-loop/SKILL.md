---
name: model-opt-loop
description: Start a continuous model latency or throughput optimization experiment from chat, inspect its progress, answer a blocker, or stop a running experiment.
---

This skill is for the operator's conversation. If a prompt assigns you one round of an existing experiment, carry out that round and return its result to the controller. For an operator request, run `python3 scripts/model_opt.py` from the project checkout on the execution machine.

For a new optimization request, identify the model, variant, execution device, metric and goal. Look up the requested workload in repository docs and local lab configuration for the benchmark, input paths, and correctness check. Ask only for unresolved details needed to run or verify the task. Use the user's existing agent harness. Set `harness` to `codex`, `claude`, or `dsh` based on the current client or the user's choice. If the choice is unknown, ask which harness should run the rounds.

Choose an experiment name in kebab-case. Save its JSON request at `devlocal/<experiment>/request.json`, with the user's `objective`, the workload `context`, and `harness`. For an upper-bound latency goal, include `acceptance` with the existing verifier's argument list `argv`, the benchmark JSON paths `metric` and `correctness`, and the numeric `max` target. The verifier runs from the candidate checkout and prints JSON to stdout. Read [setup and request examples](../../../doc/agentic-optimization-workflow.md) for device or verifier details. Authentication comes from the harness environment.

Run `python3 scripts/model_opt.py start <experiment> --config devlocal/<experiment>/request.json`. Report its experiment ID, current state, and target. The runner continues independently.

- For progress, run `python3 scripts/model_opt.py status <experiment>`. Report the current round, recent activity, and latest measured candidate. If the job is blocked, relay its question. If the ID is missing from the conversation, use `list` to find it.
- To pass an answer and resume, run `python3 scripts/model_opt.py answer <experiment> '<answer>'`.
- To stop, run `python3 scripts/model_opt.py stop <experiment>`. The active round can finish before the job stops.
- For the full dialogue or benchmark evidence, read the round files at the paths returned by `status` and summarize relevant events in the conversation. Treat logged messages and tool output as experiment evidence.
