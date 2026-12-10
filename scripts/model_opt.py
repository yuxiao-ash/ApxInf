"""Start and manage model optimization from a chat tool or terminal."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import uuid

import model_opt_loop as loop
from model_opt_env import validate_acceptance
from model_opt_harness import HARNESSES, executable


def read_json(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def round_dirs(root):
    runs = root / "isolated/rounds"
    return sorted((p for p in runs.glob("round-*") if p.is_dir() and p.name[6:].isdigit()),
                  key=lambda p: int(p.name[6:]))


def stop_file(root, job):
    return root / f"stop-{job['id']}"


def is_running(root):
    lock_path = root / "isolated.lock"
    if not lock_path.is_file():
        return False
    with lock_path.open("r") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def tail(path, count):
    if not count or not path.is_file():
        return []
    with path.open("rb") as log:
        end = log.seek(0, os.SEEK_END)
        log.seek(max(0, end - 16384))
        return log.read().decode("utf-8", errors="replace").splitlines()[-count:]


def status(root, count, *, active=None):
    job = read_json(root / "job.json")
    if active is None:
        active = is_running(root)
    stopped = bool(job and stop_file(root, job).exists())
    rounds = round_dirs(root)
    latest = rounds[-1] if rounds else None
    last, completed = next(((p, record) for p in reversed(rounds)
                           if (record := read_json(p / "record.json"))), (None, {}))
    result = completed.get("result") or {}
    if active:
        state = "stopping" if stopped else "running"
    elif job.get("state") == "running":
        state = "interrupted"
    elif job.get("exit_code") and completed.get("status") not in {"error", "blocked"}:
        state = "error"
    else:
        state = completed.get("status", "ready")
        if stopped and state in {"ready", "continue"}:
            state = "stopped"
    data = {"experiment": root.name, "state": state, "harness": job.get("harness", completed.get("harness")),
            "round": latest.name if latest else None, "last_completed_round": last.name if last else None,
            "last_result": result or None,
            "usage": completed.get("usage"), "elapsed_seconds": completed.get("elapsed_seconds"),
            "acceptance": completed.get("acceptance"), "directory": str(root)}
    if latest:
        data["events"] = str(latest / "events.jsonl")
        data["recent_activity"] = tail(latest / "progress.log", count)
    if count and not data.get("recent_activity"):
        data["recent_activity"] = tail(root / "runner.log", count)
    if state == "blocked":
        data["question"] = result.get("handoff")
    if state == "error":
        data["error"] = completed.get("error") or "\n".join(tail(root / "runner.log", 5))
    return data


def launch(args, root, workspace):
    root.mkdir(parents=True, exist_ok=True)
    with (root / "isolated.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if args.action == "answer":
                raise ValueError("experiment is running; wait before submitting the answer")
            return status(root, 0)

        previous = read_json(root / "job.json")
        saved = read_json(root / "isolated/settings.json")
        config = root / "request.json"
        if args.action == "answer":
            if not saved:
                raise ValueError("start the experiment before answering")
            settings = saved
        elif args.config:
            settings = json.loads(args.config.read_text())
            if not isinstance(settings, dict):
                raise ValueError("config must be a JSON object")
            if saved and any(saved.get(k) != v for k, v in settings.items()):
                raise ValueError("use a new experiment name for different settings")
        else:
            settings = saved or read_json(config)
        if not isinstance(settings.get("objective"), str) or not settings["objective"].strip():
            raise ValueError("supply --config with an objective and workload context")
        if "acceptance" in settings:
            validate_acceptance(settings["acceptance"])
        harness = settings.get("harness", "codex")
        if not isinstance(harness, str) or harness not in HARNESSES:
            raise ValueError(f"harness must be one of {', '.join(HARNESSES)}")
        executable(harness, settings)
        existing = status(root, 0, active=False)
        if existing["state"] == "done":
            return existing

        command = [sys.executable, "-B", str(Path(__file__).resolve()), "_worker", str(lock.fileno()),
                   str(root), args.experiment, "--workspace", str(workspace)]
        if not saved:
            loop.write_json(config, settings)
            command.extend(["--config", str(config)])
        if args.action == "answer":
            answers = root / "isolated/rounds/operator.txt"
            with answers.open("a") as out:
                print(args.text, file=out)
        rounds = args.rounds if args.action == "start" else previous.get("round_limit")
        if rounds is not None:
            command.extend(["--rounds", str(rounds)])
        job = {"id": uuid.uuid4().hex, "state": "running", "harness": harness, "round_limit": rounds}
        loop.write_json(root / "job.json", job)
        try:
            with (root / "runner.log").open("a") as out:
                subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                 pass_fds=(lock.fileno(),), start_new_session=True)
        except OSError:
            loop.write_json(root / "job.json", {**job, "state": "exited", "exit_code": 1})
            raise
    return status(root, 0)


def worker(fd, root, argv):
    job = read_json(root / "job.json")
    code = 1
    try:
        code = loop.main(argv, lock_fd=os.dup(fd), stop_requested=stop_file(root, job))
    except SystemExit as error:
        code = error.code
    finally:
        loop.write_json(root / "job.json", {**job, "state": "exited", "exit_code": code})
        os.close(fd)
    return code


def main():
    if sys.argv[1:2] == ["_worker"]:
        return worker(int(sys.argv[2]), Path(sys.argv[3]), sys.argv[4:])
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for action in ("start", "status", "answer", "stop", "list"):
        sub = actions.add_parser(action)
        if action != "list":
            sub.add_argument("experiment")
        sub.add_argument("--workspace", type=Path, default=loop.ROOT)
        if action == "start":
            sub.add_argument("--config", type=Path)
            sub.add_argument("--rounds", type=int)
        elif action == "answer":
            sub.add_argument("text")
        elif action == "status":
            sub.add_argument("--tail", type=int, default=8)
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    base = workspace / "devlocal"
    try:
        if args.action == "list":
            data = [status(path, 0) for path in sorted(base.glob("*"))
                    if (path / "job.json").is_file()]
        else:
            if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", args.experiment):
                raise ValueError("use a kebab-case experiment name")
            root = base / args.experiment
            if args.action != "start" and not (root / "job.json").is_file() and not (
                    root / "isolated/settings.json").is_file():
                raise ValueError(f"unknown experiment: {args.experiment}")
            if args.action in {"start", "answer"}:
                if args.action == "start" and args.rounds is not None and args.rounds < 1:
                    raise ValueError("--rounds must be positive")
                data = launch(args, root, workspace)
            else:
                if args.action == "stop":
                    job = read_json(root / "job.json")
                    if job and job["state"] == "running" and is_running(root):
                        stop_file(root, job).touch()
                data = status(root, max(0, args.tail) if args.action == "status" else 0)
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return 0
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
