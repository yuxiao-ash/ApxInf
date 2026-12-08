# Ascend GEMM provider autotuning

Use this path for an attributed GEMM or GEMM-plus-epilogue candidate. Freeze
the SoC, CANN version, M/N/K, input/accumulator/output dtype, layout and
transpose, immutability of weights, epilogue and numerical contract. Grouped
or batched workloads also need their group or batch structure.

If the viable change repacks an immutable model tensor before replay, return
it to [graph-optimize](../../graph-optimize/SKILL.md). Compare physical strides
and logical orientation explicitly. Retain the dispatch evidence and separate
cold preparation from steady-state performance. The provider sweep below
compares eligible implementations of the frozen operator contract.

1. **Compare providers.** Use the current ApxInf implementation as the control.
   Test compatible implementations from [ops-blas](https://gitcode.com/cann/ops-blas)
   and [CATLASS](https://gitcode.com/cann/catlass). Select source versions
   compatible with the workload's CANN and SoC. Build the ops-blas package or
   CATLASS example/launcher using that version's instructions. Check the exact
   API, build and load identity, supported dtype/layout and capture behavior
   on the target before including a provider in the comparison. Use external
   checkouts or existing installations. Place any new build, install prefix
   and experimental artifacts under the run's private directory.
2. **Generate an implementation when warranted.** For a custom GEMM or
   fused epilogue, invoke CannBot's
   `plugins-official/catlass-op-generator/AGENTS.md` with the same shape and
   semantics. Use its C++ interface, reference, design, implementation and
   validation stages. Keep the operator project's `docs/workflow.json` and
   stage outputs in the run directory. If the configured CannBot checkout
   lacks the plugin or dependencies for this target, record the missing
   capability and continue with eligible implementations.
3. **Compare the complete call.** Measure preparation/packing separately
   from steady replay. Include conversions and copies that recur during
   execution. Verify the local output and graph replay behavior, and keep
   per-provider measurements, failures, commit IDs, and loaded paths and
   hashes. For fusion, compare the full producer-to-consumer interval with
   its equivalent library sequence. Use the fastest validated local
   option to prepare one ApxInf candidate. Submit its implementation,
   benchmark and relevant evidence through the existing candidate response.
   ApxInf's paired end-to-end evaluator decides promotion.

Keep provider calls and launch details in the Ascend backend. Use the
existing ApxInf ACL/ACLNN/Ascend C execution path and its capture contract.
For an isolated custom operator that needs further tuning, use the existing
CannBot Ascend C workflow. CATLASS/ops-blas setup and comparisons belong to
the workload adapter and candidate preparation. The generic coordinator
dispatches the candidate and evaluates it.

### Run a workload provider sweep

Add `--gemm-sweep /workload/compare-providers` to `apxascend.py prepare`.
The bridge runs it for attributed GEMM shapes, including timing-only
entries with M/N/K, under the same board lock as preparation. The executable
receives the absolute request and output paths, in that order. Pin the
launcher and installed comparison binaries in the run inputs. For each
target, write `gemm-providers.json` with `schema_version: 1`,
`request_sha256`, `target` and a `providers` object with keys `current`,
`ops-blas` and `catlass`. Each provider cites an absolute `evidence` path
and its `sha256`. A `measured` provider includes `implementation`,
`p50_ms` and boolean `correct`. Use `unsupported` for a verified shape or
dtype restriction, and `failed` for a failed attempt, with a `reason`.
The current provider must be measured and pass correctness. Prepared
candidates cite the sweep and raw evidence. A no-candidate result leaves
the measurements in the attempt directory for review.

Where the installed CannBot release includes the CATLASS generator, the
bridge initializes its operator project in the attempt directory using
CannBot's own initializer. The preparation agent decides whether to advance
the generated-operator workflow using the provider sweep and resumes from its
`docs/workflow.json`. For a generated candidate, set
`generated_with_catlass: true` in the response and cite that state. The bridge
runs the upstream validator and checks that the stage is `complete`.

The workload executable can wrap `scripts/ascend_gemm_sweep.py`. Pass
`--aclnn-catlass` and `--ops-blas` with paths to the installed, workload
specific probes. Both probes accept M N K and finish stdout with a JSON
object containing `m`, `n` and `k`. They can read the frozen request at
`APXASCEND_REQUEST` to resolve the current provider after promotion. The
paired probe also reports
`current_implementation`, `catlass_implementation`, `aclnn_p50_ms`,
`catlass_p50_ms`, `current_correct` and `catlass_correct`. The ops-blas probe
places its measurement or verified ineligibility in a `provider` object.
Retain exact installed library and executable identities in the run inputs.
