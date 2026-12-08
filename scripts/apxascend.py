#!/usr/bin/env python3
"""Connect an Ascend model-optimize run to an installed CannBot workflow."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

import apxeval


REFERENCE = Path(__file__).resolve().parents[1] / "skills/model-optimize/references/ascend-workflow.md"


def provider_sweep(command, request_path, worktree, target):
    """Run the workload's real provider comparison before source edits."""
    output = request_path.with_name("gemm-providers.json")
    request_hash = apxeval.digest(request_path)
    subprocess.run([str(command), str(request_path), str(output)], cwd=worktree, check=True)
    report = apxeval.read(output)
    if (report["schema_version"] != 1 or report["request_sha256"] != request_hash
            or report["target"] != target["id"] or apxeval.digest(request_path) != request_hash):
        raise ValueError("GEMM provider comparison does not belong to the frozen request")
    artifacts = []
    for name in ("current", "ops-blas", "catlass"):
        provider = report["providers"][name]
        if provider["status"] == "measured":
            apxeval.line(provider["implementation"], f"{name} implementation")
            if apxeval.number(provider["p50_ms"], f"{name} p50_ms") <= 0:
                raise ValueError(f"{name} p50_ms must be positive")
            if not isinstance(provider["correct"], bool):
                raise ValueError(f"{name} correctness must be a boolean")
        elif provider["status"] in ("unsupported", "failed") and name != "current":
            apxeval.line(provider["reason"], f"{name} failure reason")
        else:
            raise ValueError(f"invalid GEMM provider status for {name}")
        evidence = Path(provider["evidence"])
        if not evidence.is_absolute() or apxeval.digest(evidence) != provider["sha256"]:
            raise ValueError(f"invalid GEMM provider evidence for {name}")
        artifacts.append(str(evidence))
    if not report["providers"]["current"]["correct"]:
        raise ValueError("GEMM comparison control failed validation")
    return output, artifacts


def prepare(args):
    request = apxeval.read(args.request)
    if request["backend"] != "ascend" or request["runtime"] != "apxinf_native":
        raise ValueError("expected an ApxInf Ascend request")
    root = args.cannbot.resolve(strict=True)
    workflow = root / "plugins-official/ops-perf-optimize/skills/ops-perf-optimize-workflow/SKILL.md"
    report = workflow.parent.parent / "ops-profiling-report/SKILL.md"
    catlass = root / "plugins-official/catlass-op-generator/AGENTS.md"
    gemm = REFERENCE.with_name("ascend-gemm.md")
    catlass_entry = str(catlass) if catlass.is_file() else "unavailable in the configured CannBot checkout"
    core = args.skills.resolve(strict=True)
    optimize = core / "ops/ascendc-perf-optimize/SKILL.md"
    for entry in (workflow, report, optimize):
        if not entry.is_file():
            raise ValueError(f"missing CannBot skill: {entry}")
    revisions = {
        name: subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"],
                                      text=True, timeout=10).strip()
        for name, path in (("cannbot", root), ("skills", core))
    }
    gitlink = subprocess.check_output(
        ["git", "-C", root, "ls-tree", "HEAD", "vendor/cannbot-skills"], text=True, timeout=10
    ).split()
    if gitlink and gitlink[:2] == ["160000", "commit"] and gitlink[2] != revisions["skills"]:
        raise ValueError("CannBot skills checkout differs from the workflow's gitlink")
    evidence = args.request.with_name("cannbot-sources.json")
    apxeval.write(evidence, {"roots": {"cannbot": str(root), "skills": str(core)}, **revisions})
    candidate_evidence = [str(evidence)]
    target = request["target"]
    work = target.get("work", [])
    gemm_target = any(item["kind"] == "gemm" or {"m", "n", "k"} <= item.get("params", {}).keys()
                      for item in work)
    fusion_target = any(item.get("params", {}).get("operation") == "fusion" for item in work)
    provider_instruction = ""
    if gemm_target and args.gemm_sweep:
        sweep, provider_evidence = provider_sweep(args.gemm_sweep, args.request, args.worktree, target)
        candidate_evidence.extend([str(sweep), *provider_evidence])
        provider_instruction = f"Read the completed workload provider comparison at {sweep} before making source edits."
    generator_instruction = ""
    marker = None
    validator = None
    if (gemm_target or fusion_target) and catlass.is_file():
        initializer = core / "ops/catlass-cpp-interface/scripts/init_operator_project.sh"
        if initializer.is_file():
            project_root = args.request.parent / "catlass-generator"
            project_root.mkdir()
            operator = "candidate_operator"
            subprocess.run(["bash", str(initializer), operator, "--algorithm-family", "general"],
                           cwd=project_root, check=True)
            marker = project_root / "operators" / operator / "docs/workflow.json"
            validator = initializer.with_name("validate_workflow.py")
            if not marker.is_file():
                raise ValueError("CATLASS generator did not initialize its workflow state")
            generator_instruction = f"The CannBot operator project was initialized. Resume from {marker}."
    evidence_hashes = {path: apxeval.digest(path) for path in candidate_evidence}
    prompt = f"""Prepare one Ascend optimization candidate for ApxInf.
Follow {REFERENCE}. Read the frozen request at {args.request}.
Work in the detached ApxInf checkout {args.worktree}. Store generated results
beside the request under {args.request.parent}. The coordinator holds the board lock.
Keep the ApxInf ACL / ACLNN / Ascend C runtime and the benchmark's execution
mode, including ACLGraph when required. Dispatch only the local routes below.
Exclude model-infer-optimize, GE (including GE subgraphs and passes),
TorchAir, ATC and .om from candidate generation.
For an existing slow fusion, try the equivalent library operator chain first
and compare the full producer-to-consumer responsibility. For Pi0.5 targets,
consult {REFERENCE.with_name("ascend-pi05-casebook.md")}.
For GEMM or GEMM plus epilogue, follow {gemm}. Compare eligible installed
ops-blas and CATLASS implementations with the current ApxInf provider first.
{provider_instruction}
If the existing providers leave an actionable GEMM or fusion design, execute
the stages in the catlass-op-generator entry at {catlass_entry}.
{generator_instruction}
If you submit a generated implementation, include its docs/workflow.json
in the response evidence and set generated_with_catlass to true. Report unavailable stages
with a concrete reason; do not report a generated kernel without validation.
Record local per-provider results and return one surviving ApxInf candidate.
The allowed routes are:
- Independent, buildable Ascend C project: execute {workflow} for the target
  operator and integrate one locally validated candidate into ApxInf.
- ACLNN, layout or cross-operator target: implement it in the ApxInf checkout.
  Use {report} if diagnostic evidence is needed and {optimize} for custom
  Ascend C tuning. Use confirmed call-site and workload evidence to pick the route.
Use the installed skills checkout at {core}. Keep the CannBot sources read-only.
Write {args.request.with_name("prepared.json")} per the reference.
For a prepared candidate include these paths in the evidence list: {candidate_evidence}.
The CannBot workflow revision is {revisions['cannbot']}.
Stop after preparing one candidate or return no_candidate with a reason.
The enclosing ApxInf run owns paired confirmation and promotion.
"""
    subprocess.run(args.agent, input=prompt, text=True, cwd=args.worktree, check=True)
    result = args.request.with_name("prepared.json")
    if not result.is_file():
        raise ValueError("Ascend agent did not return prepared.json")
    handoff = apxeval.read(result)
    if handoff["route"] == "cannbot_ascendc" and handoff.get("status") == "prepared":
        if handoff["cannbot_revision"] != revisions["cannbot"]:
            raise ValueError("candidate cites a different CannBot revision")
    if handoff.get("status") == "prepared" and handoff.get("generated_with_catlass") is True:
        if marker is None or str(marker) not in handoff["evidence"]:
            raise ValueError("generated CATLASS candidate must cite its CannBot workflow state")
        subprocess.run([sys.executable, str(validator), "--workflow", str(marker)], check=True)
        if apxeval.read(marker)["stage"] != "complete":
            raise ValueError("generated CATLASS candidate has not completed CannBot validation")
    for path, expected in evidence_hashes.items():
        if apxeval.digest(path) != expected:
            raise ValueError(f"Ascend agent modified frozen preparation evidence: {path}")
    if handoff.get("status") == "prepared" and not set(candidate_evidence) <= set(handoff["evidence"]):
        raise ValueError("candidate must cite the installed CannBot sources and configured provider evidence")


def capture(args):
    baseline = apxeval.read(args.baseline)
    identity = apxeval.read(args.directory / "identity.json")
    if identity["baseline"] != baseline:
        raise ValueError("capture baseline differs from run identity")
    run = apxeval.read(args.directory.parent / "run.json")
    benchmark = run["benchmark"]
    variant = baseline["variant"]
    env = {**os.environ, **benchmark.get("env", {}), **variant["env"]}
    profiles = args.directory / "msprof"
    subprocess.run([*args.profiler, f"--output={profiles}", "--",
                    variant["executable"], *benchmark["benchmark_args"]],
                   cwd=benchmark["cwd"], env=env, check=True)
    subprocess.run([*args.select, str(profiles), str(args.directory)],
                   cwd=benchmark["cwd"], check=True)
    for name in ("op_summary.csv", "window.json"):
        if not (args.directory / name).is_file():
            raise ValueError(f"Ascend replay selector did not write {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    tune = commands.add_parser("prepare")
    tune.add_argument("--cannbot", required=True, type=Path)
    tune.add_argument("--skills", required=True, type=Path)
    tune.add_argument("--agent", required=True, type=Path, help="foreground executable reading a prompt from stdin")
    tune.add_argument("--gemm-sweep", type=Path,
                      help="workload executable receiving request.json and output report paths")
    tune.add_argument("request", type=Path)
    tune.add_argument("worktree", type=Path)
    profile = commands.add_parser("capture")
    profile.add_argument("--profiler", required=True, type=Path,
                         help="CannBot application profiler or workload wrapper with --output=DIR and -- argv")
    profile.add_argument("--select", required=True, type=Path,
                         help="workload executable to select a single replay from the raw profiles")
    profile.add_argument("directory", type=Path)
    profile.add_argument("baseline", type=Path)
    args = parser.parse_args()
    try:
        if args.action == "prepare":
            args.request = args.request.resolve(strict=True)
            args.worktree = args.worktree.resolve(strict=True)
            args.agent = [str(args.agent.resolve(strict=True))]
            if args.gemm_sweep:
                args.gemm_sweep = args.gemm_sweep.resolve(strict=True)
            prepare(args)
        else:
            args.directory = args.directory.resolve(strict=True)
            args.baseline = args.baseline.resolve(strict=True)
            args.profiler = [str(args.profiler.resolve(strict=True))]
            args.select = [str(args.select.resolve(strict=True))]
            capture(args)
    except (OSError, KeyError, TypeError, ValueError, subprocess.SubprocessError) as error:
        print(error, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
