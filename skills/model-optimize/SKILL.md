---
name: model-optimize
description: Optimize a model end to end and verify the final source revision against the supplied workload’s performance and correctness criteria.
---

Use the objective, benchmark and supplied resources to identify the starting version, timing boundary, fixed inputs, precision and correctness criteria. If a required resource or acceptance criterion is missing from the workload and its tests, ask the operator for it in the handoff. Choose changes using source, measurements and skills available in the experiment.

For each candidate, save the rationale, revision or reproducible patch, build details and assessment evidence, including failures. Compare versions under the same workload and preserve the best verified version.

In a Ralph loop, read the previous records and inspect the checkout before continuing. Report one candidate per round for cost accounting. Continue after a rejection or an intermediate improvement. Report done when the exact final revision satisfies the experiment’s acceptance criteria. If progress requires an unavailable dependency, report blocked and identify it.
