# Pi0.5 / Ascend 910B candidate evidence

Use these cases when the captured workload points to the same source
responsibility. Record the current SoC, CANN version, shape, dtype, layout,
capture mode and effective switch values before using a historical result.
The measurements below cover 910B.

## QKV split and RoPE

For a slow existing fused kernel, test the equivalent vendor-operator chain
before investing in more custom-kernel tuning. The reported manual 910B test
successfully called `SplitV` and `ApplyRotaryPosEmb` and found the pair faster
than the fusion it tested. In MSProf the reported `op_name` values are
`aclnnSplitWithSize_SplitVAiCore_SplitV` and `ApplyRotaryPosEmb`. Use these
as lookup clues and record the actual task names in the new run. This manual
observation has no attached raw timing or shape in the handoff.

The existing L3 implementation also has an
[unfused fallback](../../../crates/apxinf-ascend/src/l3/ops/rope.rs) that may
use three slices and separate `aclnnRotaryPositionEmbedding` calls for Q and
K. Verify the provider and dispatch before comparing with the manual path.
The archived packed path uses the trace names `Rotary+SplitV`. It is separate
evidence for a decomposed approach.

| 910B evidence | Measured result | Scope |
| --- | --- | --- |
| Milestone 2, same binary with one flag changed | Prefix L layer 8: fused v2 **40.34 µs**, packed **24.62 + 8.52 = 33.14 µs** | 3-view BF16 Euler10. Packed was gated to the prefix and actions matched bitwise in this comparison. |
| Same comparison, whole model | Host p50 **65.545 → 65.431 ms**, device task sum **65.00 → 64.80 ms** | Separate profile runs. The 0.114 ms host difference did not establish a stable ranking. The historical final build selected fused v2. |
| 2026-12-04 same-binary retest | Median of process p50s **65.417 → 65.102 ms**. Paired median **0.201 ms** faster, with six of six p50 wins and bitwise-identical actions. | 910B4, CANN 9.0.0, 3-view BF16 Euler10, graph, prefix-only flag, six alternating AB/BA pairs, 10 warmups and 100 iterations per process. |
| 2026-12-07 paired retest on the promoted non-GEMM baseline | Fused **65.172 ms**, packed **65.096 ms** median process p50. Paired median **0.134 ms** faster, four of six wins and bitwise-identical actions. | Below the **0.3 ms** promotion threshold. The confirmed setting stayed fused. |

On that CANN 9.0.0 image the direct `aclnnApplyRotaryPosEmb` BF16 workspace
probe returned `561002` for tested M=695/951, Q heads=8, K heads=1/8 and layout
arguments 0–2. The packed provider is a separate successful path. Recheck
the exact descriptor and CANN/device version if attempting the manually
reported `ApplyRotaryPosEmb` implementation.

Match Q, K and V outputs, position/broadcast semantics, layout conversion,
scratch and K/V cache writes. Include any split, copy and reorder needed by
the consumer. Compare the old fusion, the vendor sequence and tuned fusion
for each applicable shape. The historic long-prefix v2 gate was `M >= 768`.
The M=695 two-view prefix and M=50 action expert kept the old kernel. Run a
prefix-only switch before attributing full-model changes to the prefix.

## GEMM candidates for the next 910B run

When graph review finds a large GEMM consuming immutable model weights,
compare dispatch with the original layout and with weights prepared once
before capture. Keep the logical matrix and BF16 semantics fixed. Match
the physical strides to the installed backend API and confirm the resulting
dispatch in replay. Benchmark cold preparation and resident memory as well
as steady-state replay. In the historical 2-view/10-token host-RGB test,
the pretranspose-only variant improved p50 from 81.525 to 75.464 ms. The
102.479 ms control quoted in the same report used 3 views/183 tokens.
Repeat comparisons within one workload.

In the 2-view/183-token device benchmark, the fixed schedule allowed
modulation to be prepared before capture. Check the active plan and any
dependencies on inputs, noise, model weights and schedule before proposing
the same reuse. Keep one device-resident entry per original step and layer.
Preserve cast order and verify that repeated replay retains stable
bindings. Historical source records: `performance-validation.md` and
`bf16-catchup-and-dispatch.md` under
`ApxInfAscend/devlocal/pi05-910b-partner-kernels/reports/`.

The post-promotion 3-view BF16 replay contains two large
`aclnnMm_MatMulCommon_MatMulV2` groups. MSProf reports 17 calls per group:
`M=951,N=32768,K=2048` at 13.747 ms and `M=951,N=2048,K=16384` at 8.871 ms
(total device-task time for each group). The Pi0.5 mapper attributes these to
prefix gate/up and down through the same-stream GEMM–GeGLU–GEMM sequence
and frozen language-layer source. It also identifies the 18 fused RoPE
tasks from their preceding prefix QKV projections.

A historical prefix-down canonical ND experiment improved 3-view host
completion from 66.813 to 64.986 ms in its own baseline. Use it as a known
layout candidate, then compare the matching ops-blas and CATLASS providers
on the current baseline. Historical record:
`ApxInfAscend/devlocal/pi05-910b-experiments/runs/20261130-192318/reports/experiment-status.md`.

## Other candidates from the last 910B rounds

- **Vision QKV split+bias** (`95ba023`). Two-deep queues and one-row-ahead
  prefetch widened bias once per block and preserved F32 add plus BF16 rounding.
  The 768-row three-view chain went from **0.6202 to 0.4207 ms** on the tested
  fixture. Compare split and bias together. The partner path folds bias into
  GEMM, so its standalone split covers a smaller responsibility.
- **Vision FC1 bias+GELU** (`8b1b819`). Use the real ACLNN Add+Gelu path as the
  numerical reference. Its two BF16 round points matter. The matched 3-view
  device interval fell from **1.0510 to 0.8439 ms** in the isolated case.
- **Prefix GeGLU** (`12c6ae9`). Two-deep queues and chunk prefetch preserved
  the FP32 chain and final BF16 rounding. The 3-view 17-layer device sum fell
  from **2.0810 to 1.7232 ms**. An earlier source edit yielded identical
  device objects and shared library. Record the loaded path, binary hashes
  and changed task identity before interpreting A/B.
- **Direct K/V cache writes and vision FFN bias/residual/next-norm**. The
  final profile removed a **0.215 ms** cumulative cache-copy bucket. Verify
  shifted K/V destinations, untouched prefix and changed-input graph replay.
  The FFN/next-norm variant removes two intermediate BF16 roundings. Give it
  a separate tolerance contract and validate against the frozen reference.

The historical 3-view bundle (`6dd9978` → `12c6ae9`) improved unprofiled
graph-completion paired median by **1.714 ms (2.56%)** across three rotated
rounds. Report this as the bundle result. The archived device figures describe
local tasks or chains and have their own measurement scopes.

## Source records

- ApxInfAscend experiment branch ending at `12c6ae9`, notably `c1886aa`,
  `8b1b819`, `95ba023` and `12c6ae9`.
- `910b-split-rope/devlocal/pi05-910b-split-rope/runs/20261201-milestone2-final/report-final.md`,
  “Selection: packed vs v2 RoPE (same-condition)”.
- `devlocal/pi05-910b-layer-comparison/reports/20261202-final-comparison/pi05-910b-3view-final-vs-ib.md`
  and `devlocal/pi05-910b-experiments/runs/20261130-192318/reports/ge-cancelled.md`
  in ApxInfAscend.
