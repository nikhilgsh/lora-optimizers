"""Make every training log discoverable by the run catalog, whatever launched it.

The catalog's native layout is ``logs/<group>/run_info/logs/log_<N>.out`` (what
``slurm_scripts/submit.sh`` and disBatch write). Ad-hoc launchers redirect the
trainer's stdout anywhere (``results/<dir>/<tag>.out``, ``.tmp_alloc/...``).
So the TRAINER registers itself: when it emits its ``config`` event it resolves
its own stdout (``/proc/self/fd/1``) and, unless that file is already in the
native layout, drops a symlink ``logs/_registry/<sha>.out -> <log path>``.
No launcher can forget, because no launcher is involved. The catalog reads
``logs/_registry`` plus, as a fallback for logs written before registration
existed (or by an older checkout), a scan of ``results/``.

This module imports nothing heavy: both the trainer and the loader use it.
"""
from __future__ import annotations

import hashlib
import os
import re
import sys
from pathlib import Path

__all__ = [
    "REGISTRY_DIRNAME", "canonical_repo_root", "canonical_logs_root",
    "is_native_log", "register_run_log", "registered_logs", "stdout_log_path",
]

REGISTRY_DIRNAME = "_registry"
NATIVE_LOG_RE = re.compile(r"^log_(\d+)\.out(?:\.resume_\d+)?$")


def canonical_repo_root(start: Path | None = None) -> Path:
    """The main checkout's root, also when ``start`` lies in a git worktree.

    A worktree's ``.git`` is a file ``gitdir: <main>/.git/worktrees/<name>``;
    reading it needs no git binary (compute nodes have none). Runs launched
    from a worktree therefore register into, and loaders in a worktree read,
    the one shared ``logs/``.
    """
    root = (start or Path(__file__).resolve().parent.parent)
    dotgit = root / ".git"
    try:
        if dotgit.is_file():
            text = dotgit.read_text().strip()
            if text.startswith("gitdir:"):
                gitdir = Path(text.split(":", 1)[1].strip())
                if not gitdir.is_absolute():
                    gitdir = (root / gitdir).resolve()
                if gitdir.parent.name == "worktrees" and gitdir.parent.parent.name == ".git":
                    return gitdir.parent.parent.parent
    except OSError:
        pass
    return root


def canonical_logs_root() -> Path:
    """``$LORA_LOGS_ROOT`` if set, else ``<main checkout>/logs``."""
    env = os.environ.get("LORA_LOGS_ROOT")
    return Path(env) if env else canonical_repo_root() / "logs"


def is_native_log(path: Path, logs_root: Path) -> bool:
    """True iff ``path`` is ``<logs_root>/<group>/run_info/logs/log_N.out[.resume_K]``."""
    try:
        rel = path.resolve().relative_to(logs_root.resolve())
    except ValueError:
        return False
    parts = rel.parts
    return (len(parts) == 4 and parts[1:3] == ("run_info", "logs")
            and NATIVE_LOG_RE.match(parts[3]) is not None)


def stdout_log_path() -> Path | None:
    """The regular file this process's stdout writes to, or None (tty, pipe)."""
    override = os.environ.get("LORA_RUN_LOG")
    if override:
        return Path(override).resolve()
    try:
        target = os.readlink("/proc/self/fd/1")
    except OSError:
        return None
    path = Path(target)
    if not path.is_absolute() or not path.is_file():
        return None
    return path


def _link_name(path: Path) -> str:
    return hashlib.sha1(str(path).encode()).hexdigest()[:20] + ".out"


def register_run_log(path: Path | None = None, logs_root: Path | None = None) -> Path | None:
    """Register ``path`` (default: this process's stdout file) under ``logs_root``.

    Returns the registry symlink, or None when nothing needed registering (a
    native log) or nothing could be (stdout is a pipe/tty: warned on stderr).
    Idempotent; never raises, because a failed registration must not kill a run.
    """
    try:
        logs_root = Path(logs_root) if logs_root is not None else canonical_logs_root()
        path = path if path is not None else stdout_log_path()
        if path is None:
            print("[run_registry] WARNING: stdout is not a regular file; this run "
                  "is not discoverable by load_runs. Redirect stdout to a file or "
                  "set LORA_RUN_LOG=<log path>.", file=sys.stderr, flush=True)
            return None
        path = Path(path).resolve()
        if is_native_log(path, logs_root):
            return None
        registry = logs_root / REGISTRY_DIRNAME
        registry.mkdir(parents=True, exist_ok=True)
        link = registry / _link_name(path)
        if link.is_symlink() and Path(os.readlink(link)) == path:
            return link
        tmp = registry / f".{link.name}.{os.getpid()}.tmp"
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass
        os.symlink(path, tmp)
        os.replace(tmp, link)
        return link
    except OSError as exc:
        print(f"[run_registry] WARNING: could not register {path}: {exc}",
              file=sys.stderr, flush=True)
        return None


def registered_logs(logs_root: Path) -> tuple[Path, ...]:
    """Resolved targets of ``<logs_root>/_registry/*.out`` that still exist."""
    registry = Path(logs_root) / REGISTRY_DIRNAME
    out = []
    try:
        entries = list(os.scandir(registry))
    except OSError:
        return ()
    for entry in entries:
        if not entry.name.endswith(".out") or not entry.is_symlink():
            continue
        try:
            target = Path(entry.path).resolve(strict=True)
        except OSError:
            continue
        if target.is_file():
            out.append(target)
    return tuple(sorted(set(out)))
