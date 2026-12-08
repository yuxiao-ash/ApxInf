"""Configuration and evidence for the staged model optimization workflow."""

from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import apxeval
import apxkda


ROOT = Path(__file__).resolve().parents[1]
STEP_TIMEOUTS = {
    "capture": 600, "map": 600, "profile": 600, "draft": 3600, "build": 3600, "self-test": 600,
}


def arch(value):
    return value.lower().replace("_", "").removesuffix("a")


def configure(config, architecture):
    backend = config.get("backend", "cuda")
    if backend not in ("cuda", "ascend"):
        raise ValueError("workflow.backend must be cuda or ascend")
    workflow = {key: config[key] for key in ("precision", "capture", "map")}
    apxeval.line(workflow["precision"], "precision")
    for key in ("capture", "map"):
        apxeval.argv(workflow[key], key)
    if backend == "cuda":
        hooks = config["hooks"]
        workflow["hooks"] = {key: apxeval.argv(hooks[key], key) for key in ("profile", "build", "self_test")}
        workflow["hooks"]["draft"] = apxeval.argv(
            hooks.get("draft", [sys.executable, str(ROOT / "scripts/apxkda.py"), "draft-agent"]), "draft")
        overrides = config.get("step_timeouts_s", {})
        if not isinstance(overrides, dict) or overrides.keys() - STEP_TIMEOUTS.keys():
            raise ValueError("unknown workflow step timeout")
        workflow["step_timeouts_s"] = {
            key: apxeval.number(overrides.get(key, limit), key, minimum=1)
            for key, limit in STEP_TIMEOUTS.items()
        }
        workflow["isolated_build"] = config.get("isolated_build", False)
        if type(workflow["isolated_build"]) is not bool:
            raise ValueError("workflow.isolated_build must be a boolean")
        workflow["catalog"] = str(Path(config["catalog"]).resolve())
    else:
        if config.get("runtime") != "apxinf_native":
            raise ValueError("Ascend optimization requires workflow.runtime=apxinf_native")
        workflow.update(backend=backend, runtime=config["runtime"],
                        prepare=apxeval.argv(config["prepare"], "prepare"))
    hardware = Path(config["hardware"]).resolve(strict=True)
    hardware_arch = apxeval.line(apxeval.read(hardware)["arch"], "hardware.arch")
    if arch(hardware_arch) != arch(architecture):
        raise ValueError("workflow hardware architecture differs from the run")
    workflow["hardware"] = {"file": str(hardware), "sha256": apxeval.digest(hardware),
                            "arch": hardware_arch}
    return workflow


def flow(command, *args):
    return [sys.executable, ROOT / "skills/flow-analyze/scripts/flow_analyze.py", command, *args]


def is_ascend(workflow):
    return workflow.get("backend") == "ascend"


def trace_path(directory, workflow):
    return directory / ("op_summary.csv" if is_ascend(workflow) else "trace.sqlite")


def refresh(directory, contract, baseline, generation, execute):
    workflow = contract["workflow"]
    directory.mkdir()
    snapshot = directory / "baseline.json"
    apxeval.write(snapshot, baseline)
    run_identity = directory / "identity.json"
    apxeval.write(run_identity, {
        "id": str(directory), "model": contract["model"], "revision": baseline["revision"],
        "workload": contract["benchmark"]["workload"], "precision": workflow["precision"],
        "arch": workflow["hardware"]["arch"], "e2e_ms": baseline["p50"],
        "e2e_basis": "confirmed benchmark p50", "baseline": baseline, "generation": generation,
    })
    snapshot_hash = apxeval.digest(snapshot)
    identity_hash = apxeval.digest(run_identity)
    execute("capture", [*workflow["capture"], directory, snapshot])
    trace = trace_path(directory, workflow)
    trace_hash = apxeval.digest(trace)
    window_path = directory / "window.json"
    window_hash = apxeval.digest(window_path)
    window = apxeval.read(window_path)
    timing = directory / "timing.json"
    args = ["--run", run_identity, "--out", timing,
            "--start-ns", str(window["start_ns"]), "--end-ns", str(window["end_ns"])]
    if is_ascend(workflow):
        if window.get("graph_id") is not None:
            raise ValueError("select an Ascend replay using its MSProf window and device")
        apxeval.line(window["evidence"], "MSProf replay selection evidence")
        for key in ("device_id", "start_ns", "end_ns"):
            apxeval.integer(window[key], f"MSProf window.{key}", 0)
        args.extend(("--msprof", trace, "--device-id", str(window["device_id"])))
    else:
        args.extend(("--nsys", trace))
    if window.get("graph_id") is not None:
        args.extend(("--graph-id", str(window["graph_id"])))
    execute("import", flow("import-timing", *args))
    timing_hash = apxeval.digest(timing)
    execute("map", [*workflow["map"], directory, snapshot])
    if (apxeval.digest(snapshot) != snapshot_hash or apxeval.digest(run_identity) != identity_hash
            or apxeval.digest(timing) != timing_hash or apxeval.digest(window_path) != window_hash):
        raise ValueError("capture or mapping hook modified generated baseline evidence")
    hardware = workflow["hardware"]
    if apxeval.digest(hardware["file"]) != hardware["sha256"]:
        raise ValueError("nominal hardware description changed")
    inputs = ["--timing", timing, "--mapping", directory / "mapping.json",
              "--hardware", hardware["file"]]
    execute("check", flow("check", *inputs))
    execute("screen", flow("screen", *inputs, "--out", directory))
    result = apxeval.read(directory / "guidance.json")
    if result["run"]["baseline"] != baseline or result["run"]["generation"] != generation:
        raise ValueError("refreshed guidance identity differs from the confirmed baseline")
    files = {str(trace): trace_hash, str(timing): timing_hash,
             hardware["file"]: hardware["sha256"]}
    names = ["mapping.json", "guidance.json"]
    if is_ascend(workflow):
        files.update({str(window_path): window_hash, str(run_identity): identity_hash,
                      str(snapshot): snapshot_hash})
    else:
        names.append("source-map.json")
    for name in names:
        path = directory / name
        files[str(path)] = apxeval.digest(path)
    for entry in apxeval.read(directory / "mapping.json")["entries"]:
        evidence = entry["evidence"]
        refs = [*evidence.get("sources", [])]
        if "source" in evidence:
            refs.append(evidence["source"])
        if "node_inventory" in evidence:
            refs.append(evidence["node_inventory"])
        for ref in refs:
            path = str((directory / ref["file"]).resolve())
            if path in files and files[path] != ref["sha256"]:
                raise ValueError(f"conflicting evidence digest for {path}")
            files[path] = ref["sha256"]
    capture = {"directory": str(directory), "generation": generation, "files": files}
    if is_ascend(workflow):
        capture["trace"] = str(trace)
    return capture


def is_current(state):
    capture = state["capture"]
    return capture is not None and capture["generation"] == state["generation"]


def captured_trace(capture):
    return capture.get("trace", str(Path(capture["directory"]) / "trace.sqlite"))


def trace_digest(capture):
    return capture["files"][captured_trace(capture)]


def guidance(capture, baseline):
    directory = Path(capture["directory"])
    document = apxeval.read(directory / "guidance.json")
    if document["run"]["baseline"] != baseline:
        raise ValueError("guidance belongs to a different baseline")
    return document


def launch_for(contract, capture, baseline, operator):
    directory = Path(capture["directory"])
    guidance_path = directory / "guidance.json"
    source_map = directory / "source-map.json"
    if not apxeval.read(source_map)["calls"].get(operator):
        return None
    locations = apxkda.locate(guidance_path, source_map, Path(contract["repo"]),
                              baseline["revision"], only=operator)["operators"]
    launches = [launch for launch in locations[operator]["launches"]
                if launch["exclusive"] and launch["activities"]]
    return max(launches, key=lambda row: sum(
        activity["end_ns"] - activity["start_ns"] for activity in row["activities"]), default=None)


def next_candidate(contract, capture, baseline, excluded):
    document = guidance(capture, baseline)
    if is_ascend(contract["workflow"]):
        shortlist = [*document["candidates"], *sorted(
            document["mapped_without_nominal"], key=lambda item: -item["gpu_ms"])]
        return next(((item["id"], item) for item in shortlist if item["id"] not in excluded), None)
    for item in document["candidates"]:
        operator = item["id"]
        if operator in excluded:
            continue
        launch = launch_for(contract, capture, baseline, operator)
        if launch:
            return operator, launch
    return None


def plan(capture, baseline, target_p50_ms):
    document = guidance(capture, baseline)
    candidates = document["candidates"]
    gap = sum(item["gap_ms"] for item in candidates)
    # Give overlapping activity only one share of elapsed GPU time.
    timing = apxeval.read(Path(capture["directory"]) / "timing.json")
    activity_ids = {activity for item in candidates for activity in item["activity_ids"]}
    intervals = sorted((row["start_ns"], row["end_ns"]) for row in timing["activities"]
                       if row["id"] in activity_ids)
    busy_ns, right = 0, 0
    for start, end in intervals:
        busy_ns += max(0, end - max(start, right))
        right = max(right, end)
    gpu_ms = sum(item["gpu_ms"] for item in candidates)
    covered_ms = min(baseline["p50"], busy_ns / 1e6, gpu_ms)
    projected_gap = covered_ms * (gap / gpu_ms) if gpu_ms else 0
    unattributed = len(document["unresolved"]) + len(document["mapped_without_nominal"])
    requested = target_p50_ms
    if requested is None and (candidates or not unattributed):
        requested = baseline["p50"] - projected_gap
    fraction = 1
    if target_p50_ms is not None and projected_gap:
        fraction = min(1, max(0, baseline["p50"] - target_p50_ms) / projected_gap)
    return {
        "baseline": baseline, "capture": capture["directory"], "target_p50_ms": requested,
        "target_is_estimate": target_p50_ms is None, "screening_gap_ms": gap,
        "projected_gap_ms": projected_gap, "covered_gpu_ms": covered_ms,
        "unattributed": unattributed,
        "operators": [{
            "id": item["id"], "initial_gpu_ms": item["gpu_ms"], "gap_ms": item["gap_ms"],
            "target_gpu_ms": (item["nominal_ms"] if fraction == 1
                              else item["gpu_ms"] - fraction * item["gap_ms"]),
        } for item in candidates],
    }


def prepare(directory, contract, current, capture, operator, launch, execute, *, search=None, timeout=None):
    workflow = contract["workflow"]
    if is_ascend(workflow):
        return prepare_ascend(directory, contract, current, capture, launch, execute)
    folder = directory / "kda"
    source = Path(capture["directory"])
    job = directory / "job.json"
    config = {
        "revision": current["revision"], "arch": arch(contract["arch"]), "board": contract["board"],
        "launch": launch["id"], "kernel_token": launch["kernel"].split("(")[0].strip(),
        "candidate": operator, "hooks": workflow["hooks"], "baseline": current,
        "run_contract": contract,
    }
    if search is not None:
        config["search"] = search
    apxeval.write(job, config)
    if search is None:
        execute("prepare", [sys.executable, ROOT / "scripts/apxkda.py", "prepare",
                            "--job", job, "--guidance", source / "guidance.json",
                            "--source-map", source / "source-map.json", "--repo", contract["repo"],
                            "--catalog", workflow["catalog"], "--out", folder])
    elif not apxkda.prepare(SimpleNamespace(
            job=job, out=folder, repo=Path(contract["repo"]), guidance=source / "guidance.json",
            source_map=source / "source-map.json", catalog=workflow["catalog"]),
            execute=execute, timeout=timeout):
        return {"no_candidate": apxeval.read(folder / "no-candidate.json")["reason"]}
    prepared = apxeval.read(folder / "frozen-recipe.json")
    if prepared["baseline"] != current["variant"]:
        raise ValueError("KDA prepared against a different baseline variant")
    candidate = prepared["candidate"]
    apxeval.line(candidate["id"], "KDA candidate id")
    if not Path(candidate["executable"]).is_absolute():
        raise ValueError("KDA candidate executable must be absolute")
    if candidate["executable"] not in prepared["frozen_files"]:
        raise ValueError("KDA candidate executable is missing from the frozen inputs")
    worktree = folder / "worktree"
    worktree_command = ["git", "-C", worktree]
    patch = folder / "candidate.diff"
    head = subprocess.check_output([*worktree_command, "rev-parse", "HEAD"], text=True, timeout=10).strip()
    if head != current["revision"]:
        raise ValueError("KDA worktree revision changed during preparation")
    if subprocess.check_output([*worktree_command, "diff", "--binary", "HEAD"], timeout=10) != patch.read_bytes():
        raise ValueError("KDA worktree changed after preparation")
    execute("commit", [*worktree_command, "-c", "user.name=ApxInf optimizer",
                       "-c", "user.email=apxinf-optimizer@localhost", "-c", "core.hooksPath=/dev/null",
                       "commit", "-qam", f"Optimize {operator}", "--no-gpg-sign"])
    return {
        "candidate": candidate, "revision": subprocess.check_output(
            [*worktree_command, "rev-parse", "HEAD"], text=True, timeout=10).strip(),
        "files": prepared["frozen_files"], "batch": folder / "batch.json",
        "draft": apxeval.read(folder / "draft.json"),
        **({"patch_id": subprocess.check_output(
            ["git", "patch-id", "--stable"], input=patch.read_bytes(), timeout=10,
        ).decode().split()[0]} if search is not None else {}),
    }


def prepare_ascend(directory, contract, current, capture, target, execute):
    """Run one workload-owned CannBot or ApxInf candidate preparation."""
    workflow = contract["workflow"]
    request = directory / "request.json"
    apxeval.write(request, {
        "schema_version": 1, "backend": "ascend", "runtime": workflow["runtime"],
        "baseline": current, "capture": capture, "target": target,
        "run_contract": contract,
    })
    request_hash = apxeval.digest(request)
    worktree = directory / "worktree"
    git = ["git", "-C", contract["repo"]]
    execute("worktree", [*git, "worktree", "add", "--detach", worktree, current["revision"]])
    execute("prepare", [*workflow["prepare"], str(request), str(worktree)])
    if apxeval.digest(request) != request_hash:
        raise ValueError("Ascend preparation modified the frozen request")
    result_path = directory / "prepared.json"
    result = apxeval.read(result_path)
    if result.get("schema_version") != 1 or result["target"] != target["id"]:
        raise ValueError("Ascend preparation returned a different target")
    route = result["route"]
    if route not in ("cannbot_ascendc", "apxinf"):
        raise ValueError("Ascend preparation route must be cannbot_ascendc or apxinf")
    if result["runtime"] != workflow["runtime"]:
        raise ValueError("Ascend candidate changed its declared runtime")
    if result.get("status") == "no_candidate":
        apxeval.line(result["reason"], "Ascend no-candidate reason")
        return {"no_candidate": result["reason"], "route": route}
    if result.get("status") != "prepared":
        raise ValueError("Ascend preparation must return prepared or no_candidate")
    batch = directory / "batch.json"
    apxeval.write(batch, {"schema_version": 1, "candidate": target})
    candidate = result["candidate"]
    apxeval.line(candidate["id"], "Ascend candidate id")
    executable = candidate["executable"]
    if not Path(executable).is_absolute():
        raise ValueError("Ascend candidate executable must be absolute")
    files = {str(request): request_hash, str(result_path): apxeval.digest(result_path),
             executable: apxeval.digest(executable)}
    libraries = {}
    library_paths = result.get("runtime_libraries", [])
    if not isinstance(library_paths, list):
        raise ValueError("runtime_libraries must be a list of absolute paths")
    for path in library_paths:
        library = Path(path)
        if not library.is_absolute():
            raise ValueError("Ascend runtime library needs an absolute path")
        libraries[str(library)] = apxeval.digest(library)
    files.update(libraries)
    if (files[executable] == current["sha256"]
            and candidate.get("env", {}) == current["variant"]["env"]
            and sorted(libraries.values()) == sorted(current.get("runtime_files", {}).values())):
        raise ValueError("Ascend candidate has the same executable, environment and libraries as its baseline")
    evidence = result["evidence"]
    if not isinstance(evidence, list) or not evidence:
        raise ValueError("Ascend preparation requires local validation evidence")
    for path in evidence:
        artifact = Path(path)
        if not artifact.is_absolute():
            raise ValueError("Ascend evidence path must be absolute")
        files[str(artifact)] = apxeval.digest(artifact)
    if route == "cannbot_ascendc":
        apxeval.line(result["cannbot_revision"], "CannBot revision")
    draft = {"approach": apxeval.line(result["approach"], "Ascend approach"),
             "expected_ms": apxeval.number(result["expected_ms"], "Ascend expected_ms")}
    worktree_git = ["git", "-C", worktree]
    head = subprocess.check_output([*worktree_git, "rev-parse", "HEAD"], text=True, timeout=10).strip()
    if head != current["revision"]:
        raise ValueError("Ascend preparation changed the starting revision")
    execute("stage", [*worktree_git, "add", "--all"])
    patch = directory / "candidate.diff"
    patch.write_bytes(subprocess.check_output([*worktree_git, "diff", "--cached", "--binary", "HEAD"],
                                             timeout=10))
    if not patch.stat().st_size:
        raise ValueError("Ascend preparation must produce an ApxInf source change")
    files[str(patch)] = apxeval.digest(patch)
    execute("commit", [*worktree_git, "-c", "user.name=ApxInf optimizer",
                       "-c", "user.email=apxinf-optimizer@localhost", "-c", "core.hooksPath=/dev/null",
                       "commit", "-m", f"Optimize {target['id']}", "--no-gpg-sign"])
    return {
        "candidate": candidate, "revision": subprocess.check_output(
            [*worktree_git, "rev-parse", "HEAD"], text=True, timeout=10).strip(),
        "files": files, "batch": batch, "draft": draft, "route": route, "runtime_files": libraries,
    }


def record(directory, catalog, timeout):
    folder = directory / "kda"
    apxkda.record(folder, catalog, timeout=timeout, task=directory / "task")
