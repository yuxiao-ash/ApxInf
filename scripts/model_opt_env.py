"""Prepare a history-free source snapshot for a local experiment."""

import fnmatch
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from model_opt_harness import HARNESSES


def read_setting(options, key, label, optional=False):
    value = options.get(key)
    if value is None and sys.stdin.isatty():
        value = input(f"{label}: ").strip()
    if value is not None and not isinstance(value, str):
        raise ValueError(f"{key} must be text")
    if not value and not optional:
        raise ValueError(f"missing {key}: {label} (supply --config or use a terminal)")
    return value or ""


def settings(options, objective):
    options = dict(options)
    if objective:
        options["objective"] = objective
    task = read_setting(options, "objective", "Optimization objective and completion criterion")
    context = read_setting(options, "context", "Device, benchmark, inputs and correctness reference "
                           "(Enter if already in the objective)", optional=True)
    options.update(objective=task, context=context)
    return options


def copy_tracked(source, destination, exclude, prefix=Path()):
    """Copy tracked working-tree bytes, including local edits, without Git history."""
    listing = subprocess.check_output(["git", "ls-files", "--stage", "-z"], cwd=source)
    for entry in listing.split(b"\0"):
        if not entry:
            continue
        meta, name = entry.split(b"\t", 1)
        mode, _, stage = meta.split()
        relative = Path(os.fsdecode(name))
        if "devlocal" in relative.parts or any(fnmatch.fnmatchcase(str(prefix / relative), rule) for rule in exclude):
            continue
        if stage != b"0":
            raise ValueError(f"resolve conflicting entries for {relative} before taking a snapshot")
        src, dst = source / relative, destination / relative
        if mode == b"160000":
            if not (src / ".git").exists() or src.resolve() != src:
                raise ValueError(f"initialize submodule {relative} before taking a snapshot")
            copy_tracked(src, dst, exclude, prefix / relative)
            continue
        if not src.is_symlink() and not src.exists():
            continue
        if src.parent.resolve() != src.parent or not (src.is_file() or src.is_symlink()):
            raise ValueError(f"unexpected source type: {relative}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst, follow_symlinks=False)


def snapshot(source, destination, exclude):
    copy_tracked(source, destination, exclude)
    git = ["git", "-c", "user.name=Experiment", "-c", "user.email=experiment@localhost",
           "-c", "core.hooksPath=/dev/null", "-c", "commit.gpgsign=false"]
    subprocess.run([*git, "init", "-q", "--template="], cwd=destination, check=True)
    subprocess.run([*git, "add", "-f", "."], cwd=destination, check=True)
    subprocess.run([*git, "commit", "-qm", "Experiment starting source"], cwd=destination, check=True)


def prepare(source, root, objective, config):
    folder = root / "isolated"
    overrides = json.loads(config.read_text()) if config else {}
    if not isinstance(overrides, dict):
        raise ValueError("config must be a JSON object")
    if folder.exists():
        saved = json.loads((folder / "settings.json").read_text())
        if objective and objective != saved["objective"]:
            raise ValueError("use a new experiment name for a different objective")
        if any(saved.get(k) != v for k, v in overrides.items()):
            raise ValueError("use a new experiment name for different settings")
        return folder, saved
    unknown = overrides.keys() - {"objective", "context", "exclude", "codex", "harness",
                                "executable", "acceptance"}
    if unknown:
        raise ValueError(f"unrecognized experiment settings: {sorted(unknown)}")
    saved = settings(overrides, objective)
    exclude = saved.get("exclude", [])
    if not isinstance(exclude, list) or not all(isinstance(x, str) for x in exclude):
        raise ValueError("exclude must be a list of strings")
    for key in ("codex", "executable"):
        if key in saved and (not isinstance(saved[key], str) or not saved[key]):
            raise ValueError(f"{key} must be an executable name or path")
    harness = saved.get("harness", "codex")
    if not isinstance(harness, str) or harness not in HARNESSES:
        raise ValueError(f"harness must be one of {', '.join(HARNESSES)}")
    if "acceptance" in saved:
        validate_acceptance(saved["acceptance"])
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        staging = Path(tmp) / "isolated"
        (staging / "source").mkdir(parents=True)
        (staging / "rounds").mkdir()
        snapshot(source, staging / "source", exclude)
        (staging / "settings.json").write_text(json.dumps(saved, ensure_ascii=False, indent=2) + "\n")
        staging.rename(folder)
    return folder, saved


def validate_acceptance(rule):
    if not isinstance(rule, dict) or rule.keys() != {"argv", "metric", "correctness", "max"}:
        raise ValueError("acceptance requires argv, metric, correctness and max")
    argv = rule["argv"]
    if not isinstance(argv, list) or not argv or not all(isinstance(x, str) and x for x in argv):
        raise ValueError("acceptance.argv must be a nonempty command argument list")
    for field in ("metric", "correctness"):
        path = rule[field]
        if not isinstance(path, str) or not all(path.split(".")):
            raise ValueError(f"acceptance.{field} must be a dot-separated JSON field path")
    limit = rule["max"]
    if type(limit) not in (int, float) or not math.isfinite(limit):
        raise ValueError("acceptance.max must be a finite number")
