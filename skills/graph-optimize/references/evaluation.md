# Evaluate one graph change

Keep the proposal and its evidence in the run's development directory. Use the confirmed baseline's actual executable, environment, revision, and workload phase. Use [the run commands](../../model-optimize/references/run-contract.md) for board access and model-level evaluation.

The proposal is a JSON object.

| Fields | Contents |
|---|---|
| `schema_version` | `1` |
| `pattern` | `shared_input_projections`, `producer_consumer`, `stateful_subgraph`, `computation_reuse`, `dead_computation`, or `immutable_preparation` |
| `baseline_revision`, `baseline_sha256`, `baseline_id`, `candidate_sha256`, `candidate_id` | Confirmed baseline Git commit, variant IDs, and executable hashes |
| `baseline_env`, `candidate_env` | Exact per-variant environment overrides, including flags that select fused or unfused execution |
| `phase`, `replaced_calls`, `boundary` | Workload stage, distinct affected original call sites with source locations, and subgraph inputs, outputs and layout. Use at least two call sites for fusion and at least one for reuse, dead computation, or immutable preparation. |
| `external_uses`, `numerics`, `state`, `capture` | Reviewed external users, rounding and precision, side effects and order, and prepared execution requirements |
| `expected_savings`, `added_costs` | Expected removed launches or traffic and introduced costs |
| `trace`, `probe` | Objects containing absolute `path` and `sha256` for the baseline trace evidence and machine-readable probe result |

Keep each narrative field on one line. Review the trace against the confirmed workload and retain the source evidence for the matched dataflow. Run the probe on the board using `board-exec` with the selected variants. Compare retained outputs and state to the confirmed baseline under the run's numerical contract. Cover actual shapes, representative inputs, capture replay when used, and the relevant cases in the [graph patterns](patterns.md). Record raw results and the cases run. The probe JSON includes `correct`, `case_count`, `baseline_id`, `baseline_sha256`, `candidate_sha256`, `candidate_id`, `baseline_env`, and `candidate_env`.

Pass `--fusion PROPOSAL.json` to `apxoptimize.py evaluate` with the candidate configuration and revision. The tool checks provenance and the recorded probe result, then freezes the proposal, trace, and probe in the candidate evaluation. The author reviews semantic and coverage evidence. The benchmark independently checks the whole model and controls promotion. On rejection keep the existing baseline and evidence. On promotion capture a matching new trace and rebuild attribution before reusing any candidate from the affected graph.

## Close graph optimization

Save an inventory as JSON with `schema_version: 1`, `baseline_revision`, `baseline_sha256`, `trace_sha256`, and `families`. Read identifiers from the current run status and capture. Each of the keys `fusion`, `reuse`, `dead_computation`, and `immutable_preparation` maps to an object with an `evidence` line and an `opportunities` array. Cite the inspected source, phases, and trace groups in the evidence. An empty array means no material opportunity survived the review. For each listed opportunity record:

- `name`, `status: "evaluated"`, and `decision` (absolute path to its graph A/B decision on the current trace).
- `name`, `status: "skipped"`, and `reason` (the concrete dependency, backend limitation, or measured bound that rules it out).

Review the new baseline after a promotion. Refer to prior attempts in narrative evidence and carry any still viable work forward. The coordinator checks provenance and dispositions. The reviewer determines whether the source and trace evidence supports each disposition.

Use `advance --graph-review REVIEW.json` to record the review and stop at the graph boundary. Include `--graph-complete` when starting operator tuning. The coordinator stores the accepted inventory in the run directory. Review and update it if a later trace changes.
