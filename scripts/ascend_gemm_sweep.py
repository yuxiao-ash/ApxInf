#!/usr/bin/env python3
"""Run installed Ascend GEMM probes for one frozen model-optimize target."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import apxeval


def run_probe(command, shape, log, request):
    with log.open("xb") as output:
        subprocess.run([str(command), *map(str, shape)], stdout=output, stderr=subprocess.STDOUT, check=True,
                       env={**os.environ, "APXASCEND_REQUEST": str(request.resolve())})
    result = json.loads(log.read_text().splitlines()[-1])
    if tuple(result[key] for key in ("m", "n", "k")) != shape:
        raise ValueError(f"probe returned results for another shape: {log}")
    return result, {"evidence": str(log), "sha256": apxeval.digest(log)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aclnn-catlass", required=True, type=Path,
                        help="paired current/CATLASS probe accepting M N K")
    parser.add_argument("--ops-blas", required=True, type=Path,
                        help="ops-blas probe accepting M N K")
    parser.add_argument("request", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        request = apxeval.read(args.request)
        target = request["target"]
        shapes = {tuple(work["params"][key] for key in ("m", "n", "k"))
                  for work in target["work"] if {"m", "n", "k"} <= work.get("params", {}).keys()}
        if len(shapes) != 1:
            raise ValueError("provider probe requires a single attributed GEMM shape")
        shape, = shapes
        for size in shape:
            apxeval.integer(size, "GEMM dimension", 1)
        output = args.output.resolve()
        pair, pair_evidence = run_probe(
            args.aclnn_catlass, shape, output.with_name("catlass-aclnn-probe.log"), args.request)
        ops_log = output.with_name("ops-blas-probe.log")
        try:
            ops, ops_evidence = run_probe(args.ops_blas, shape, ops_log, args.request)
            ops = {**ops["provider"], **ops_evidence}
        except subprocess.CalledProcessError as error:
            ops = {"status": "failed", "reason": f"ops-blas probe exited with status {error.returncode}",
                   "evidence": str(ops_log), "sha256": apxeval.digest(ops_log)}
        providers = {
            "current": {"status": "measured", "implementation": pair["current_implementation"],
                        "p50_ms": pair["aclnn_p50_ms"], "correct": pair["current_correct"], **pair_evidence},
            "catlass": {"status": "measured", "implementation": pair["catlass_implementation"],
                        "p50_ms": pair["catlass_p50_ms"], "correct": pair["catlass_correct"], **pair_evidence},
            "ops-blas": ops,
        }
        apxeval.write(output, {"schema_version": 1, "request_sha256": apxeval.digest(args.request),
                               "target": target["id"], "providers": providers})
    except (OSError, KeyError, ValueError, TypeError, IndexError, subprocess.SubprocessError) as error:
        print(error, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
