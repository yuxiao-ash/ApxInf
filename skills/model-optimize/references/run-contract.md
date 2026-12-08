# Run contract

Run `scripts/apxoptimize.py` with Python 3.10+ from the repository. Use the same execution host, run directory, and physical board identifier throughout. Commands read trusted workload configuration and executables. Keep candidate executables, fixtures and references in stable locations.

## Workload configuration

Use one JSON object. The benchmark fields follow the [apxeval recipe](../../use-kda/references/evaluation.md).

| Fields | Meaning |
|---|---|
| `schema_version` | `1` |
| `model`, `arch`, `board`, `repo`, `revision` | Model identity, architecture, stable lowercase physical board identifier, checkout path, and starting Git ref |
| `workload`, `cwd`, `benchmark_args`, `env` | Named timing scope, absolute benchmark working directory, common argv tail, and optional shared environment overrides |
| `baseline` | Object with `id`, `executable`, optional variant `env`, and optional `runtime_libraries` file paths |
| `reference`, `inputs` | Path to the existing numerical reference and list of files to hash, including fixtures, checkpoint identity files and benchmark wrappers. Pass the reference to the benchmark in its shared arguments or configuration. |
| `fields`, `identity`, `numerical_requirement`, `max_errors` | Benchmark output paths, expected workload identity, numerical contract, and optional per-field error limits. The benchmark owns the correctness calculation against the initial reference. |
| `wall_budget_s`, `max_attempts` | Optional total elapsed time from initialization and maximum number of formal candidate evaluations started. Omit either field or use `null` to leave that dimension unlimited. |
| `max_concurrency` | Optional maximum concurrent CUDA KDA preparation tasks. Omit it or use `null` to schedule all eligible operators. |
| `target_p50_ms` | Optional absolute end-to-end p50 goal. With CUDA KDA, omission or `null` derives the goal from the full screening gap at the KDA handoff. |
| `workflow` | Optional [CUDA](staged-workflow.md) or [Ascend](ascend-workflow.md) workflow adapter for graph-stage capture and automated kernel dispatch. |
