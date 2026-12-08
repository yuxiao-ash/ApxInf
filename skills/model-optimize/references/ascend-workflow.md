# Ascend model optimization

Use the shared [run contract](run-contract.md) on the NPU execution host.
Set `workflow.backend` to `ascend` and `workflow.runtime` to
`apxinf_native`. Set `arch` to the actual SoC identifier and supply a
matching `workflow.hardware` file. Populate precision-specific nominal limits
only when they can be cited for that SoC. Use empty hardware fields while
attribution and timing are available but the nominal limits are unverified.
Treat 910B and 950B measurements as separate evidence.

## Freeze the adapter

| Field | Contract |
| --- | --- |
| `workflow.precision`, `workflow.hardware` | Precision and hardware JSON for `flow-analyze`. |
| `workflow.capture` | Foreground argv prefix. The coordinator appends the capture directory and its `baseline.json`. Profile that exact executable, environment and workload. Write raw `op_summary.csv` and `window.json` with integer `device_id`, `start_ns`, `end_ns` and a nonempty `evidence` string explaining how a single complete replay was selected. |
| `workflow.map` | Foreground argv prefix with the same appended arguments. Read `timing.json` and emit `mapping.json` using the [flow-analyze format](../../flow-analyze/references/offline-screening.md). Use raw task, stream, timestamp and source evidence for attribution. A `timing_only` entry is eligible for inspection once higher-ranked positive gaps are exhausted. |
| `workflow.prepare` | Foreground argv prefix. The coordinator appends an absolute `request.json` and a detached ApxInf worktree at the confirmed revision. It invokes this once per selected target. The adapter binds trusted agent or workload commands to the routes below, leaves the source edit in that worktree and writes `prepared.json` beside the request. |

Use the repository bridge for the standard hook invocations:

```text
workflow.capture: ["python3", "/checkout/scripts/apxascend.py", "capture",
                   "--profiler", "/cannbot-skills/ops/ops-profiling/scripts/msprof_profile_run.sh",
                   "--select", "/workload/select-replay"]
workflow.map: ["/usr/bin/python3", "/checkout/scripts/ascend_pi05_map.py",
               "--repo", "/checkout", "--hardware", "/workload/hardware.json"]
workflow.prepare: ["python3", "/checkout/scripts/apxascend.py", "prepare",
                   "--cannbot", "/cannbot", "--skills", "/cannbot/vendor/cannbot-skills",
                   "--agent", "/workload/agent", "--gemm-sweep", "/workload/compare-providers"]
```

The map example applies to the Pi0.5 BF16 ACLGraph workload. The mapper reads
the current baseline revision and matches the FFN and fused RoPE chains in
the current replay. Supply a workload-specific mapper for other models or
operator chains. If a nonempty replay has zero mapped operators, the run
records an attribution blocker and preserves the capture for diagnosis.

The profiler adapter passes output and application arguments to CannBot.
The replay selector receives the raw profile directory and the capture
directory. Select one metric pass and one replay and write the files in the
table. The agent executable reads the generated prompt on stdin and returns
after writing the candidate response. Select a headless agent that can run
foreground tools on the board host. Use executable wrappers when your local
profiler or agent needs extra options.

Supply absolute paths to the local CannBot install and record its actual
revisions and any compatibility constraints. Use a matched CannBot release
and its declared skills checkout. Read the installed skill and its upstream
references for concrete command syntax. Invoke public references in place.
Pin adapter scripts and other locally configured inputs through `inputs`.

## Execute the Ascend route

Scope CannBot before invoking it. Use the application profiler for model
capture, the operator workflow for standalone Ascend C cases, and the named
diagnostic skills for ApxInf changes. Leave the model-level
`model-infer-optimize` workflow, GE passes, TorchAir, ATC and .om execution out
of the dispatch. Preserve the workload's ACL / ACLNN / Ascend C execution
mode, including ACLGraph capture/replay when required.

1. For model capture, call `cannbot::ops-profiling` in application-level
   MSProf mode. Keep raw task and timeline evidence and use timeline markers
   or proven task sets for one stable replay. Then let `advance` import,
   check and screen the capture. Run [graph-optimize](../../graph-optimize/SKILL.md)
   against the active loader, prepared plan and replay. Inspect dependencies and
   output consumers in source. Consult `cannbot::catlass-op-design` for supported
   GEMM layouts and `cannbot::ascendc-perf-optimize` for custom device
   operations. Keep model sequencing
   and immutable tensor preparation in ApxInf with ACL/ACLNN/Ascend C and ACLGraph.
   Check physical layout/strides, provider availability for exact shapes, and
   prepared-buffer lifetime. A vendor transpose flag only establishes the GEMM
   layout contract. Submit each graph candidate with `evaluate --fusion` and
   repeat the review after promotion.
2. Run `advance --graph-complete --graph-review REVIEW.json` with the
   [reviewed graph inventory](../../graph-optimize/references/evaluation.md#close-graph-optimization)
   to start the remaining candidates. Read
   `request.json` for the target, baseline revision and digest, evidence
   files, and frozen run contract. Resolve the target to the ApxInf source
   call or call chain and select a route. For an existing slow fusion,
   first compare the equivalent library operator chain with matching
   producer/consumer responsibilities. See the [910B Pi0.5 cases](ascend-pi05-casebook.md)
   for QKV/RoPE, vision QKV/FC1, cache writes and GeGLU.
   For mapped GEMM and GEMM-plus-epilogue targets, follow [provider autotuning
   and CATLASS generation](ascend-gemm.md). Keep the current ApxInf provider
   as the matched local baseline.
   - **`cannbot_ascendc`.** For an independent Ascend C operator project
     with buildable cases, invoke `cannbot::ops-perf-optimize-workflow`
     with the actual SoC, cases, constraints and reference. Run its local
     baseline, diagnosis, implementation and verification stages. Bring one
     surviving candidate back into the provided ApxInf worktree.
   - **`apxinf`.** For ACLNN interface or layout changes and cross-operator
     dataflow, edit at the ApxInf model or backend owner. Use
     `cannbot::ops-profiling-report` for a specific target, `cannbot::ascendc-perf-optimize`
     for an applicable custom kernel, and `cannbot::ops-perf-routing-plan` only
     for a multi-shape tiling decision. Verify the full producer to
     consumer chain, layout, workspace and numerical contract.
3. Record the chosen dispatch, effective runtime and loaded library paths.
   Local CannBot results decide which implementation to submit. The ApxInf
   evaluator measures end-to-end correctness and alternating unprofiled
   A/B against the current confirmed baseline. Only promotion advances the
   generation and triggers MSProf recapture.

## Candidate response

Write JSON beside the request. For a prepared candidate use the following
fields. Evidence, executables and runtime libraries must have stable absolute
paths on the run host. Build each candidate to a distinct path, leave the
worktree at the provided starting revision, and keep generated or sensitive
files outside tracked source. The coordinator commits the candidate patch.

```json
{
  "schema_version": 1,
  "status": "prepared",
  "target": "mapped.operator.id",
  "runtime": "apxinf_native",
  "route": "cannbot_ascendc",
  "cannbot_revision": "<installed workflow commit>",
  "candidate": {"id": "candidate-id", "executable": "/path/to/benchmark", "env": {}},
  "runtime_libraries": ["/path/to/candidate-library.so"],
  "evidence": ["/path/to/local-validation.json"],
  "approach": "Describe the source change and the measured rationale",
  "expected_ms": 0.4
}
```

Supply `cannbot_revision` for `cannbot_ascendc`. Record the actual loaded
library paths in evidence when a custom shared library changes. Declare those
files through `runtime_libraries` on both baseline and candidate so their
digests carry forward across promotion and resume. For an exhausted target,
return `schema_version`, `status: "no_candidate"`, `target`, `runtime`,
`route` and a nonempty `reason`. A skipped target consumes wall time and
leaves the evaluation-slot count unchanged.

For Pi0.5 Ascend, build `pi05_ascend_bench` with the `ascend` feature. Enable `ascend-910b-fusions` for the opt-in 910B
implementation. Pass
the fixed fixture, independent F32 action reference via
`--reference-actions-f32`, and both `--max-rel-l2` and `--max-abs-error`.
Use `validation.correct`, `latency_ms.p50`, and `latency_ms.p95` as the
recipe fields. Freeze `runtime` (`apxinf_native`), `device`, `model_variant`, `execution`, `views`,
`token_count`, `image_input`, warmup and iteration counts in the recipe
identity. That benchmark measures host-input to host-action latency. Report
device task sums and replay span as profiler evidence. Record graph/eager,
changed-input and independent-reference checks in local validation evidence
when the candidate changes graph, state or numerical behavior.

## First run on Ascend 950

Start from the 950 configuration currently used by your checkout. Record the
actual SoC identifier, CANN and driver versions, and enabled kernel switches.
This workflow has been exercised on 910B. Validate capture, attribution and
promotion on the target 950 host before reporting board results.

- Build the benchmark with the same features, SoC and CANN setup as your 950
  baseline. In this checkout the feature carrying the custom kernels is named
  `ascend-910b-fusions`. If that is part of your baseline, set
  `APXINF_ASCEND_SOC` to the installed 950 SoC target when building it. Freeze
  the selected runtime switches and record the custom libraries under
  `baseline.runtime_libraries`.
- Use `--device` for the NPU index selected by the benchmark. With frozen
  fixtures and an independent F32 action reference, first run the benchmark
  directly. Check that `validation.correct` is true and that `execution`,
  input scope, and NPU identity are as expected. Match the device ID used by
  MSProf to the same physical NPU.
- Configure the replay selector against a single complete replay from a fresh
  950 profile. Inspect its kernel names, operand descriptors, task order and
  actual source. The bundled Pi0.5 mapper recognizes 910B FFN and RoPE trace
  patterns. Use it only where those patterns are verified on the current
  replay, and supply a 950 mapper for other task sequences. Where attribution
  is available before verified nominal limits, use `fields: {}` and
  `precision_for_roof: {}` in the hardware JSON with the actual `arch`,
  and emit mapped `timing_only` entries.
- Set the evaluation fields as shown below and supply `evaluation` using
  the policy in the [evaluator reference](../../use-kda/references/evaluation.md).
  Choose the promotion threshold from the observed noise of repeated baseline
  runs on the 950 board. Keep the unprofiled host latency, numerical reference,
  and workload identical across A/B.

```json
{
  "fields": {
    "correctness": "validation.correct",
    "p50": "latency_ms.p50",
    "p95": "latency_ms.p95"
  }
}
```

With the [run configuration](run-contract.md) and the three hooks above ready,
start the graph stage:

```sh
run=devlocal/model-optimize/ascend-950-pi05-01
python3 scripts/apxoptimize.py init --config /workload/pi05-950.json --run "$run"
python3 scripts/apxoptimize.py advance --run "$run"
python3 scripts/apxoptimize.py status --run "$run"
```

Check the selected replay, mapped timing coverage and initial numerical
verdict before evaluating graph changes. Complete the graph inventory before
serial CannBot dispatch. For the first operator trial retain the request,
candidate evidence, paired A/B decision, and, after any promotion, the
recapture. Report host latency with its timing scope and use profile task
timings to explain the result.
