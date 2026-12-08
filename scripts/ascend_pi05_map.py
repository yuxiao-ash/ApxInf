#!/usr/bin/env python3
"""Attribute Pi0.5 BF16 language-prefix FFN and RoPE tasks in an MSProf replay."""

import argparse
from collections import defaultdict
from pathlib import Path
import re
import subprocess
import sys

import apxeval


SOURCE = "crates/apxinf-model/src/ascend_pi05/model/blocks/bf16.rs"


def shape(group, index):
    return tuple(tuple(map(int, part.split(","))) for part in
                 group["signature"][index].strip().strip('"').split(";"))


def map_prefix(args):
    directory = args.directory.resolve()
    timing_path = directory / "timing.json"
    timing = apxeval.read(timing_path)
    run = timing["run"]
    baseline = apxeval.read(args.baseline)
    if (timing["source"]["format"] != "msprof-op-summary" or run["baseline"] != baseline
            or run["model"].lower().replace(".", "") != "pi05" or run["precision"].lower() != "bf16"):
        raise ValueError("expected a checked Pi0.5 BF16 MSProf replay for this baseline")
    source = subprocess.check_output(
        ["git", "-C", args.repo, "show", f"{baseline['revision']}:{SOURCE}"], timeout=10)
    source_path = directory / "ascend-pi05-bf16.rs"
    source_path.write_bytes(source)
    # Anchor attribution to the live revision's non-diagnostic language path.
    _, marker, body = source.decode().partition("fn language_layer_bf16_with_policies(")
    body = body.split("pub fn action_layer_bf16(", 1)[0]
    gate = "gemm_geglu_bf16(ctx, policies, &fused.normalized, &weights.gate_up)"
    down = "&weights.down"
    if not marker or gate not in body or down not in body or body.index(gate) >= body.index(down):
        raise ValueError("language FFN source changed; review MSProf attribution rules")
    hardware = apxeval.read(args.hardware)
    fields = hardware["fields"]
    has_roof = ("memory_bandwidth_bytes_s" in fields
                and hardware["precision_for_roof"].get("bf16") in fields)
    activities = {row["id"]: row for row in timing["activities"]}
    owners = {identifier: group for group in timing["groups"] for identifier in group["activity_ids"]}
    streams = defaultdict(list)
    for row in activities.values():
        key = row["model_id"], row["context_id"], row["stream_id"]
        streams[key].append(row)

    # Match the complete per-layer sequence on one stream. A matching GEMM
    # signature outside this sequence remains unassigned.
    ffn_calls = {role: defaultdict(list) for role in ("gate_up", "down")}
    rope_calls = []
    packed_rope = []
    catlass_down = defaultdict(list)
    for rows in streams.values():
        rows.sort(key=lambda row: row["start_ns"])
        for index, (left, mid) in enumerate(zip(rows, rows[1:])):
            a, b = (owners[row["id"]] for row in (left, mid))
            if (a["kernel"] == "aclnnMm_MatMulCommon_MatMulV2"
                    and a["signature"][1:3] == ["DT_BF16;DT_BF16", "ND;ND"]
                    and re.fullmatch(r"fused_qkv_rope(?:_v2)?", b["kernel"])):
                try:
                    (qm, qk), (qn, qw) = shape(a, 0)
                    if qm >= 128 and (qk, qn, qw) == (2048, 2560, 2048):
                        rope_calls.append((qm, mid["id"]))
                except ValueError:
                    pass
            if index + 2 >= len(rows):
                continue
            right = rows[index + 2]
            c = owners[right["id"]]
            if not re.fullmatch(r"geglu_single_(?:output|v2)", b["kernel"]):
                continue
            # A promoted CATLASS adapter has no MSProf operand descriptors.
            # Anchor it to the checked shape on the preceding gate/up call.
            if (c["kernel"].startswith("_ZN7Catlass") and "11BasicMatmul" in c["kernel"]
                    and a["kernel"] == "aclnnMm_MatMulCommon_MatMulV2"
                    and a["signature"][1:3] == ["DT_BF16;DT_BF16", "ND;ND"]
                    and baseline["variant"]["env"].get("APXINF_910B_EXPERIMENT_CATLASS_DOWN")):
                try:
                    if shape(a, 0) == ((951, 2048), (32768, 2048)):
                        catlass_down[951].append(right["id"])
                except ValueError:
                    pass
            for role, row, group, n, k in (
                ("gate_up", left, a, 32768, 2048), ("down", right, c, 2048, 16384)
            ):
                if (group["kernel"] != "aclnnMm_MatMulCommon_MatMulV2"
                        or group["signature"][1:3] != ["DT_BF16;DT_BF16", "ND;ND"]):
                    continue
                try:
                    (m, input_k), weight = shape(group, 0)
                    if m < 128 or input_k != k or weight != (n, k) or shape(group, 3) != ((m, n),):
                        continue
                except ValueError:
                    continue
                ffn_calls[role][m].append(row["id"])

    # MSProf gives vendor sub-tasks different context IDs. Match the adjacent
    # task IDs in the graph stream and verify the operand shapes on both sides.
    tasks = defaultdict(list)
    for row in activities.values():
        tasks[row["model_id"], row["stream_id"], row["task_id"]].append(row)
    for (model, stream, task), rows in tasks.items():
        rotary = [row for row in rows if owners[row["id"]]["kernel"] ==
                  "aclnnRotaryPositionEmbedding_RotaryPositionEmbedding_RotaryPositionEmbedding"]
        if len(rotary) != 1:
            continue
        previous = tasks.get((model, stream, task - 1), [])
        following = tasks.get((model, stream, task + 1), [])
        if len(previous) != 1 or len(following) != 1:
            continue
        qkv, split = owners[previous[0]["id"]], owners[following[0]["id"]]
        if (qkv["kernel"] != "aclnnMm_MatMulCommon_MatMulV2"
                or qkv["signature"][1:3] != ["DT_BF16;DT_BF16", "ND;ND"]
                or split["kernel"] != "aclnnSplitWithSize_SplitVAiCore_SplitV"):
            continue
        try:
            (m, k), weight = shape(qkv, 0)
            if (m >= 128 and k == 2048 and weight == (2560, 2048)
                    and shape(owners[rotary[0]["id"]], 0) == ((1, m, 10, 256),) * 3
                    and split["signature"][0].strip('"').split(";")[0] == f"{m},2560"):
                packed_rope.append((m, [rotary[0]["id"], following[0]["id"]]))
        except ValueError:
            continue

    trace = (directory / timing["source"]["file"]).resolve()
    sources = [
        {"file": str(source_path), "sha256": apxeval.digest(source_path),
         "locator": "language_layer_bf16_with_policies"},
        {"file": str(trace), "sha256": timing["source"]["sha256"],
         "locator": "MSProf activity IDs in timing_ids"},
    ]
    entries = []
    for role, n, k in (("gate_up", 32768, 2048), ("down", 2048, 16384)):
        shapes = ffn_calls[role]
        provider = "ACLNN"
        if role == "down" and not shapes and catlass_down:
            shapes, provider = catlass_down, "CATLASS"
        if len(shapes) != 1:
            continue
        m, calls = next(iter(shapes.items()))
        if len(calls) != 17:
            continue
        work = {"kind": "gemm", "calls": len(calls),
                "params": {"m": m, "n": n, "k": k, "precision": "bf16",
                           "dtype_a": "bf16", "dtype_b": "bf16", "dtype_c": "bf16"}}
        if not has_roof:
            work.update(kind="timing_only", description=f"BF16 GEMM {m}x{n}x{k}; hardware roof unavailable")
        entries.append({
            "id": f"prefix_ffn_{role}", "label": f"Language prefix FFN {role}",
            "target": f"language_layer_bf16_with_policies weights.{role}", "provider": provider,
            "timing_ids": calls, "kernel_calls": len(calls), "work": [work],
            "evidence": {
                "method": "reviewed",
                "reason": "17 calls adjoining the prefix GeGLU on the same stream with "
                          "matching workload shapes and the checked language source order.",
                "sources": sources,
            },
        })
    rope_groups = [(m, [identifier]) for m, identifier in rope_calls] or packed_rope
    if (not (rope_calls and packed_rope) and len(rope_groups) == 18
            and len({m for m, _ in rope_groups}) == 1
            and "split_qkv_rope_bf16(" in body and "&weights.qkv" in body):
        ids = [identifier for _, tasks in rope_groups for identifier in tasks]
        entries.append({
            "id": "prefix_qkv_rope", "label": "Prefix QKV split and RoPE",
            "target": "language_layer_bf16_with_policies split_qkv_rope_bf16",
            "provider": "Ascend C" if rope_calls else "ACLNN",
            "timing_ids": ids, "kernel_calls": len(ids),
            "work": [{"kind": "timing_only", "calls": len(rope_groups),
                      "params": {"operation": "fusion", "m": rope_groups[0][0]},
                      "description": "Compare fused QKV/RoPE with the vendor split and rotary chain"}],
            "evidence": {"method": "reviewed",
                         "reason": "18 fused or packed rotary chains immediately follow matching "
                                   "BF16 language QKV projections on the same stream.",
                         "sources": sources},
        })
    apxeval.write(directory / "mapping.json", {
        "schema_version": 1, "run": run, "timing_sha256": apxeval.digest(timing_path), "entries": entries,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--hardware", required=True, type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("baseline", type=Path)
    try:
        map_prefix(parser.parse_args())
    except (OSError, KeyError, TypeError, ValueError, IndexError, subprocess.SubprocessError) as error:
        print(error, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
