"""Run serial optimization rounds with this device's configured agent CLI."""

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from model_opt_env import prepare
import model_opt_harness as harnesses

ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def schema():
    fields = {
        "decision": {"type": "string", "enum": ["continue", "done", "blocked"]},
        "version": {"type": ["string", "null"]},
        "baseline_version": {"type": ["string", "null"]},
        "metric_and_unit": {"type": ["string", "null"]},
        "baseline": {"type": ["number", "null"]},
        "candidate": {"type": ["number", "null"]},
        "correctness": {"type": "string", "enum": ["pass", "fail", "unmeasured"]},
        "evidence": {"type": "string"},
        "handoff": {"type": "string"},
    }
    return {"type": "object", "properties": fields, "required": list(fields),
            "additionalProperties": False}


def validate_result(data):
    if not isinstance(data, dict) or data.keys() != schema()["properties"].keys():
        raise ValueError("incomplete structured result")
    for key in ("version", "baseline_version", "metric_and_unit", "evidence", "handoff"):
        if not isinstance(data[key], str) and (data[key] is not None or key in {"evidence", "handoff"}):
            raise ValueError(f"invalid {key} in round result")
    for key in ("baseline", "candidate"):
        value = data[key]
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value)):
            raise ValueError(f"invalid {key} measurement")
    if data["decision"] not in schema()["properties"]["decision"]["enum"]:
        raise ValueError("invalid loop decision")
    if data["correctness"] not in schema()["properties"]["correctness"]["enum"]:
        raise ValueError("invalid correctness result")
    if data["decision"] == "done" and (data["correctness"] != "pass" or
            any(data[k] is None for k in ("baseline", "candidate", "baseline_version", "version"))):
        raise ValueError("done requires validated baseline and candidate measurements and versions")


def show_event(harness, line, progress):
    try:
        event = json.loads(line)
        message = harnesses.event_text(harness, event)
    except (ValueError, AttributeError, KeyError, TypeError):
        return
    if message:
        if len(message) > 2400:
            message = message[:1600] + "\n[... full event in events.jsonl ...]\n" + message[-600:]
        print(message, flush=True)
        print(message, file=progress, flush=True)


def verify(workspace, directory, rule):
    report = directory / "acceptance.json"
    stderr = directory / "acceptance.stderr.log"
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=workspace, text=True).strip()
    patch = subprocess.check_output(
        ["git", "diff", "--binary", "--no-ext-diff", "--no-textconv", "HEAD"], cwd=workspace
    )
    message = "[acceptance] Running the configured benchmark"
    print(message, flush=True)
    with (directory / "progress.log").open("a") as progress:
        print(message, file=progress)
    with report.open("w") as out, stderr.open("w") as err:
        try:
            subprocess.run(rule["argv"], cwd=workspace, stdin=subprocess.DEVNULL, stdout=out,
                           stderr=err, check=True)
        except (OSError, subprocess.CalledProcessError) as error:
            raise ValueError(f"acceptance command failed: {error} (see {stderr})") from error
    data = json.loads(report.read_text())

    def field(path):
        value = data
        for key in path.split("."):
            if not isinstance(value, dict) or key not in value:
                raise ValueError(f"acceptance output is missing {path}")
            value = value[key]
        return value

    value, correct = field(rule["metric"]), field(rule["correctness"])
    if type(value) not in (float, int) or not math.isfinite(value) or type(correct) is not bool:
        raise ValueError("acceptance output must have a finite metric and boolean correctness")
    return {"metric": rule["metric"], "value": value, "max": rule["max"], "correct": correct,
            "passed": correct and value <= rule["max"], "report": str(report), "git_head": head,
            "tracked_patch_sha256": hashlib.sha256(patch).hexdigest()}


def attempt(harness, program, workspace, run, prompt, number, acceptance):
    directory = run / f"round-{number:04}"
    directory.mkdir()
    prompt += f"\nSave evidence in {directory} and identify both measured source versions."
    events = directory / "events.jsonl"
    result = directory / "result.json"
    prompt_file = directory / "prompt.txt"
    prompt_file.write_text(prompt)
    print(f"\n{directory.name}\n{prompt_file}", flush=True)
    started = time.monotonic()
    record = {"harness": harness, "status": "interrupted", "result": None}
    try:
        with events.open("wb") as out, (directory / "stderr.log").open("w") as err, \
                prompt_file.open("rb") as user, (directory / "progress.log").open("w") as progress:
            with subprocess.Popen(
                harnesses.command(harness, program, run, result),
                cwd=workspace, stdin=user, stdout=subprocess.PIPE, stderr=err,
            ) as process:
                try:
                    for line in process.stdout:
                        out.write(line)
                        out.flush()
                        show_event(harness, line, progress)
                    if process.wait():
                        raise subprocess.CalledProcessError(process.returncode, process.args)
                except BaseException:
                    process.kill()
                    raise
        data = harnesses.read_result(harness, events, result)
        validate_result(data)
        decision = data["decision"]
        if harness != "codex":
            write_json(result, data)
        record["result"] = data
        if decision == "done" and acceptance:
            checked = verify(workspace, directory, acceptance)
            record["acceptance"] = checked
            if not checked["passed"]:
                print(f"[acceptance] Target or correctness check failed: {checked}", flush=True)
                decision = "continue"
        record.update(status=decision, result=data)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        record.update(status="error", error=str(error))
    finally:
        record.update(elapsed_seconds=round(time.monotonic() - started, 3),
                      usage=harnesses.read_usage(harness, events) if events.exists() else None)
        write_json(directory / "record.json", record)
        print(directory, record["status"], flush=True)
    if record["status"] == "error":
        print(record["error"], f"(see {directory}/stderr.log)", file=sys.stderr)
    if record["status"] == "blocked":
        print(record["result"]["handoff"], flush=True)
    return record["status"]


def main(argv=None, lock_fd=None, stop_requested=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", help="experiment name, reused to resume")
    parser.add_argument("objective", nargs="?", help="optimization goal; prompted on first interactive launch")
    parser.add_argument("--workspace", type=Path, default=ROOT, help="model source checkout")
    parser.add_argument("--config", type=Path, help="first-run settings JSON for this device")
    parser.add_argument("--prepare-only", action="store_true", help="prepare the source snapshot and check the CLI")
    parser.add_argument("--answer", help="additional information for this and subsequent rounds")
    parser.add_argument("--rounds", type=int, help="maximum new attempts this invocation")
    args = parser.parse_intermixed_args(argv)
    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", args.experiment):
        parser.error("use a kebab-case experiment name")
    if args.rounds is not None and args.rounds < 1:
        parser.error("--rounds must be positive")
    root = args.workspace.resolve() / "devlocal" / args.experiment
    root.mkdir(exist_ok=True, parents=True)
    with (os.fdopen(lock_fd, "a") if lock_fd is not None else (root / "isolated.lock").open("a")) as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("this experiment is already running")
        try:
            folder, settings = prepare(args.workspace.resolve(), root, args.objective, args.config)
            harness = settings.get("harness", "codex")
            program = harnesses.executable(harness, settings)
            workspace = folder / "source"
            if args.prepare_only:
                subprocess.run([program, "--version"], cwd=workspace, check=True)
                print(f"Prepared {folder}", flush=True)
                return 0
            run = folder / "rounds"
            write_json(run / "schema.json", schema())
            answers = run / "operator.txt"
            if args.answer:
                with answers.open("a") as out:
                    print(args.answer, file=out)
            skill = (ROOT / "skills/model-optimize/SKILL.md").read_text()
            prompt = ("You are the agent for one round of an existing model optimization experiment. "
                      "Run this round directly and return its result to the controller.\n"
                      f"{skill}\nObjective: {settings['objective']}\n{settings['context']}\n"
                      f"Work in the current checkout. Prior rounds are in {run}/round-*/record.json. "
                      "If information is missing, report blocked and ask the operator a specific question in handoff. "
                      "Use null for unavailable measurements. Identify the best verified version and next lead.")
            acceptance = settings.get("acceptance")
            if acceptance:
                prompt += (f"\nThe runner will independently verify a done candidate using the configured "
                           f"benchmark. It requires {acceptance['metric']} <= {acceptance['max']} and "
                           f"{acceptance['correctness']} == true. Check any prior acceptance results.")
            if harness == "dsh":
                prompt += (f"\nFinish with a single JSON object matching {run / 'schema.json'}. "
                           "Put only that object in the final answer.")
            if answers.exists():
                prompt += "\nOperator clarifications:\n" + answers.read_text()
            print(f"[objective] {settings['objective']}", flush=True)
            if settings["context"]:
                print(f"[context] {settings['context']}", flush=True)
            if args.answer:
                print(f"[operator] {args.answer}", flush=True)
            previous = [int(p.name[6:]) for p in run.glob("round-*") if p.name[6:].isdigit()]
            number = max(previous, default=0) + 1
            count = 0
            while args.rounds is None or count < args.rounds:
                if stop_requested is not None and stop_requested.exists():
                    print("[stopped] No further rounds will start.", flush=True)
                    return 0
                status = attempt(harness, program, workspace, run, prompt, number, acceptance)
                if status != "continue":
                    return 0 if status == "done" else 1
                number += 1
                count += 1
            return 0
        except (ValueError, OSError, subprocess.CalledProcessError) as error:
            parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
