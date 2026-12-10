# End-to-end model optimization experiment

## Start from chat

Open this checkout in Codex, Claude Code or DeepSeek Harness (DSH) on the
execution machine. The project ships the `model-opt-loop` skill in
`.agents/skills` for Codex and DSH and in `.claude/skills` for Claude Code.
Start a project session and describe the experiment, for example:

> 在 950B 上持续优化 PI0.5 BF16，把固定 workload 的端到端 p50 降到 30 ms。

The skill recovers benchmark details from repo docs and local lab settings.
For the example, supply the actual 950B device, fixture, checkpoint and
correctness verifier on that machine. Once the chat returns an experiment ID,
ask for its progress, give it the answer to a blocker, or ask it to stop.
The controller runs after the initiating chat tool returns. Status queries
show recent agent and tool activity, the latest measured version, and the
paths to the event stream. Stop finishes the active round and prevents
further rounds. Run `start` with the same ID to resume a stopped experiment.

The chat uses these commands from the repo root:

```sh
python3 scripts/model_opt.py start trial --config devlocal/trial/request.json
python3 scripts/model_opt.py status trial
python3 scripts/model_opt.py answer trial 'The fixed input is at /srv/workloads/test-case'
python3 scripts/model_opt.py stop trial
python3 scripts/model_opt.py list
```

## Check a fresh checkout

Run this from the repository root with your selected CLI already on PATH.
Set `harness` to `codex`, `claude`, or `dsh`.

```sh
mkdir -p devlocal/workflow-check
cat > devlocal/workflow-check/request.json <<'EOF'
{"objective":"Check the workflow installation","harness":"codex"}
EOF
python3 scripts/model_opt_loop.py workflow-check --prepare-only \
  --config devlocal/workflow-check/request.json
```

You should see the harness version and a `Prepared` path. This checks the
source snapshot and CLI without using an accelerator, checkpoint, or model API.
Use a different experiment name for your first optimization run.

## Configure the workload

Select `"harness": "codex"`, `"claude"`, or `"dsh"` in the request JSON. An
optional `executable` selects a different executable path on the execution
machine. Set up the selected CLI so it can run noninteractively with the
configured credentials and tool permissions. DSH uses the headless profile
(`--json` and `--add-dir` support required). Its default profile reads API
credentials from the launch environment or DSH dotenv files. If the key is
available only in the DSH GUI, configure the headless profile as described
in the [DSH headless guide](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/bundle/headless/README.md#credentials).

For a numeric upper bound, add an `acceptance` object to the request:

```json
{
  "objective": "Reduce fixed-workload PI0.5 BF16 end-to-end p50 to at most 30 ms.",
  "context": "Use the assigned 950B and the benchmark, inputs and correctness reference documented for this device.",
  "harness": "codex",
  "acceptance": {
    "argv": ["/srv/workloads/pi05-950b/verify"],
    "metric": "latency_ms.p50",
    "correctness": "validation.correct",
    "max": 30
  }
}
```

Replace the example verifier path with the workload's existing command and
arguments. It runs in the candidate checkout and writes one JSON object to
stdout. After the agent returns `done`, the runner executes this command and
checks the numeric metric and boolean correctness. A failed measurement
returns to the loop. The verifier's output and the runner's result are stored
with the round. Keep credentials in harness configuration.

## Foreground CLI

From the repository root on the execution device, run:

```sh
python3 scripts/model_opt_loop.py trial
```

On first launch the runner asks for the goal, workload and correctness criteria.
Use the actual paths on the execution device for any required resources.
A second invocation resumes this experiment. Use a
new name for an independent run. `--workspace PATH` selects a different model
checkout. The optimization strategy is up to the agent.

## Watch an experiment

Run `python3 scripts/model_opt_loop.py trial` to watch the full experiment.
The launch terminal displays the objective, round number, agent messages,
shell commands, exit codes, output previews, file changes reported by Codex
and token counts as the CLI emits events. A command's output is shown when its
completion event arrives. Each `continue` starts the next round automatically.
Use `--rounds 1` for single-step debugging.

On the execution host, each round's `prompt.txt` contains the exact input,
`events.jsonl` contains the raw event stream, and `record.json` contains
the decision and measurements. To follow round 1 in another terminal
from the same checkout, run:

```sh
tail -n +1 -F devlocal/trial/isolated/rounds/round-0001/events.jsonl
```

## Device setup

The launcher uses Python 3.8+, Git, and a working agent CLI on a POSIX host.
It defaults to Codex and uses the selected CLI's existing provider,
credentials, and sandbox settings. The CLI needs access to
the target device and dependencies, plus write access to the source snapshot
and round results. `--prepare-only` creates the snapshot and checks the CLI
version without starting a model call.

For unattended setup, pass `--config /path/to/settings.json` on the first call.
Subsequent invocations reuse the saved settings. A minimal example is:

```json
{
  "objective": "Reduce warmed host-request latency relative to the launch revision. Confirm the improvement on a repeat and pass the model's reference test.",
  "context": "Use the benchmark and correctness test in the source checkout, with the fixed inputs at /srv/workloads/test-case."
}
```

`executable` optionally selects the executable by name or path. Provision any
checkpoint, SDK, or device access before launch. For an older experiment that
used mount aliases, supply the actual paths with `--answer` when resuming.
If a round reports a missing fact, the operator sees its question. Answer with
`python3 scripts/model_opt_loop.py trial --answer '...'`.

## What a round can see

Each round starts in the experiment's Git snapshot. The starting snapshot
contains tracked working-tree files and local edits in a single Git commit.
Use the optional `exclude` list of repository-relative globs to omit tracked
files. For filesystem isolation from old experiments, run the loop on a
dedicated device or in a VM that only has the files needed for the experiment.
The source snapshot provides a reproducible starting point. Files elsewhere on
the execution host are accessible according to the selected harness's sandbox.

The controller records one candidate per harness session and stores each result in
`devlocal/<name>/isolated/rounds/round-NNNN/record.json` on the host. Each record
contains the reported versions, measurements, correctness and handoff, elapsed
wall time, the harness name, and token counters reported by that harness.
Codex includes cached tokens in its input count. Claude Code reports cache
reads and writes separately. DSH retains its native usage keys. Missing usage
is recorded as null.
`--rounds N` limits new attempts in this invocation.
