---
name: graph-optimize
description: Find and evaluate cross-operator fusion, reuse of repeated work, preparation of immutable tensors, and removal of unused computation in a confirmed ApxInf model execution path before kernel tuning.
---

1. Read the [execution wiring guide](../../doc/model-execution-wiring.md) and the model's active loader, preparation, and forward path. Trace public outputs and persistent state back to their producers. Use the current trace to locate costly or repeated work and use source or verified buffer use to confirm its dependencies.
2. Use the [graph patterns](references/patterns.md) to review fusion, repeated work, unused work, and transformations that can run during preparation. Cover each measured model phase and record the source and trace evidence for each family. Account for existing optimizations and their guards. Rank viable candidates by expected end-to-end savings, workload frequency, and validation cost. Resolve dependencies and runtime support before drafting.
3. Keep model sequencing, reuse lifetimes, and fixed weight packing in the family. Reuse safe backend calls when their full contract matches. Place a missing model-neutral device operation behind the backend API. Retain the workload's capture and numerical contract.
4. Implement one candidate, compare its retained outputs and state to the confirmed baseline, and submit the [graph evidence](references/evaluation.md) for end-to-end evaluation. On promotion, review the new trace and update the inventory. On rejection, record the decision and continue with the next material opportunity. Once every family has been reviewed against the current baseline, submit the [graph review](references/evaluation.md#close-graph-optimization).
