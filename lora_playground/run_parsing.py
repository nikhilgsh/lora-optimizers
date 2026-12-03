"""Neutral, single-file JSONL parsing for run logs.

This boundary records only events that are physically present in one log
file.  It does not parse launcher commands, fill missing defaults, merge resume
siblings, consult manifests, or apply exclusions.  Plotting's legacy loader may
normalize the returned data afterward; the run catalog consumes it directly.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

from .run_records import freeze_value, thaw_value


@dataclass(frozen=True, slots=True)
class ParsedRunFile:
    """Events physically recorded in one JSONL task-output file."""

    config: Mapping[str, Any] | None
    evals: tuple[Mapping[str, Any], ...]
    optim_steps: tuple[Mapping[str, Any], ...]
    optim_steps_included: bool
    resume_event: Mapping[str, Any] | None
    abort_event: Mapping[str, Any] | None
    init_override_event: Mapping[str, Any] | None
    log_filename: str

    def frozen_raw_config(self) -> Mapping[str, Any] | None:
        """Immutable raw config plus parser-owned audit event attachments."""
        if self.config is None:
            return None
        cfg = dict(self.config)
        cfg["_log_filename"] = self.log_filename
        if self.optim_steps_included:
            cfg["_optim_steps"] = self.optim_steps
        if self.resume_event is not None:
            cfg["_resume"] = self.resume_event
        if self.abort_event is not None:
            cfg["_aborted"] = self.abort_event
        if self.init_override_event is not None:
            cfg["_lora_init_override"] = self.init_override_event
        return MappingProxyType(cfg)

    def raw_config(self) -> dict[str, Any] | None:
        """Mutable raw config plus parser-owned audit event attachments."""
        config = self.frozen_raw_config()
        return None if config is None else thaw_value(config)

    def mutable_evals(self) -> list[dict[str, Any]]:
        return thaw_value(self.evals)


@dataclass(frozen=True, slots=True)
class ParsedRunHeader:
    """The producer-recorded config event without the run history."""

    config: Mapping[str, Any] | None
    resume_event: Mapping[str, Any] | None
    log_filename: str

    def frozen_raw_config(self) -> Mapping[str, Any] | None:
        if self.config is None:
            return None
        config = dict(self.config)
        config["_log_filename"] = self.log_filename
        if self.resume_event is not None:
            config["_resume"] = self.resume_event
        return MappingProxyType(config)

    def raw_config(self) -> dict[str, Any] | None:
        config = self.frozen_raw_config()
        return None if config is None else thaw_value(config)


_PARSE_CACHE: dict[tuple[str, bool], tuple[tuple[int, int], ParsedRunFile]] = {}
_HEADER_CACHE: dict[str, tuple[tuple[int, int], ParsedRunHeader]] = {}
_EVENT_MARKER = re.compile(r'"event"\s*:\s*"([^"\\]*)"')
_ALWAYS_PARSED_EVENTS = frozenset({
    "config",
    "eval",
    "resume",
    "lora_init_override",
})


def _can_skip_event_line(line: str, *, include_optim_steps: bool) -> bool:
    """Conservatively reject producer JSON rows this parser never returns."""
    markers = _EVENT_MARKER.findall(line)
    if not markers:
        return False
    wanted = _ALWAYS_PARSED_EVENTS
    if include_optim_steps:
        wanted = wanted | {"optim_step"}
    return (
        wanted.isdisjoint(markers)
        and not any(marker.startswith("abort_on_") for marker in markers)
    )


def _file_signature(path: Path) -> tuple[int, int] | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    return stat.st_mtime_ns, stat.st_size


def parse_run_header(log_path: str | Path) -> ParsedRunHeader:
    """Read through the unique startup config event, not the full JSONL.

    Training emits exactly one ``config`` event before eval/diagnostic events.
    Non-JSON launcher preamble is tolerated. The returned config is suitable
    only for conservative query rejection; matching files are still parsed by
    :func:`parse_run_file` before they become records.
    """
    path = Path(log_path)
    path_key = str(path)
    signature = _file_signature(path)
    cached = _HEADER_CACHE.get(path_key) if signature is not None else None
    if cached is not None and cached[0] == signature:
        return cached[1]

    config = None
    resume_event = None
    with path.open() as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(event, dict):
                continue
            event_type = event.get("event")
            if event_type == "config" and config is None:
                config = event
                continue
            if event_type == "resume" and config is not None:
                resume_event = event
                continue
            if config is not None:
                # Resume metadata is a startup event. The first ordinary run
                # event seals the header and avoids scanning diagnostics.
                break

    parsed = ParsedRunHeader(
        config=None if config is None else freeze_value(config),
        resume_event=(
            None if resume_event is None else freeze_value(resume_event)
        ),
        log_filename=path.name,
    )
    if signature is not None:
        _HEADER_CACHE[path_key] = (signature, parsed)
    return parsed


def _decode_events(text: str, *, include_optim_steps: bool) -> list[dict[str, Any]]:
    """JSON objects of the event types this parser consumes, in file order."""
    events = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if _can_skip_event_line(line, include_optim_steps=include_optim_steps):
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict):
            events.append(event)
    return events


def _build_parsed(
    events: list[dict[str, Any]],
    *,
    include_optim_steps: bool,
    log_filename: str,
) -> ParsedRunFile:
    config = None
    evals = []
    optim_steps = []
    resume_event = None
    abort_event = None
    init_override_event = None
    for event in events:
        event_type = event.get("event")
        if event_type == "config" and config is None:
            # The producer emits one startup config. Treat that first event as
            # authoritative so header screening and full parsing cannot
            # disagree on malformed files containing a later duplicate.
            config = event
        elif event_type == "eval":
            evals.append(event)
        elif event_type == "optim_step":
            if include_optim_steps:
                optim_steps.append(event)
        elif event_type == "resume":
            resume_event = event
        elif event_type == "lora_init_override":
            init_override_event = event
        elif isinstance(event_type, str) and event_type.startswith("abort_on_"):
            abort_event = event
    return ParsedRunFile(
        config=None if config is None else freeze_value(config),
        evals=tuple(freeze_value(event) for event in evals),
        optim_steps=tuple(freeze_value(event) for event in optim_steps),
        optim_steps_included=include_optim_steps,
        resume_event=(None if resume_event is None
                      else freeze_value(resume_event)),
        abort_event=(None if abort_event is None else freeze_value(abort_event)),
        init_override_event=(None if init_override_event is None
                             else freeze_value(init_override_event)),
        log_filename=log_filename,
    )


def parse_run_file(
    log_path: str | Path,
    *,
    include_optim_steps: bool = True,
) -> ParsedRunFile:
    """Parse one physical log without semantic reconstruction or stitching.

    ``include_optim_steps=False`` is the records/plotting fast path. It skips
    producer-canonical rows whose visible event markers are all irrelevant to
    this parser before JSON decoding. The producer writes sorted JSON keys, so
    marker discovery is intentionally independent of field order. Ambiguous
    rows and every consumed event type still use the standard JSON decoder.
    Config, eval, resume, abort, and init-override events are unchanged.

    The first config is authoritative and every event of the file is
    attached to it; :func:`parse_run_segments` splits appended attempts.
    """
    path = Path(log_path)
    path_key = str(path)
    signature = _file_signature(path)
    cache_key = (path_key, include_optim_steps)
    cached = _PARSE_CACHE.get(cache_key) if signature is not None else None
    if cached is not None and cached[0] == signature:
        return cached[1]
    parsed = _build_parsed(
        _decode_events(path.read_text(), include_optim_steps=include_optim_steps),
        include_optim_steps=include_optim_steps,
        log_filename=path.name,
    )
    if signature is not None:
        _PARSE_CACHE[cache_key] = (signature, parsed)
    return parsed


_SEGMENTS_CACHE: dict[
    tuple[str, bool], tuple[tuple[int, int], tuple[ParsedRunFile, ...]]
] = {}


def parse_run_segments(
    log_path: str | Path,
    *,
    include_optim_steps: bool = True,
) -> tuple[ParsedRunFile, ...]:
    """Split one physical log into one segment per ``config`` event.

    A launcher that appends every attempt to one file (``>> $TAG.out``, as the
    ad-hoc ``results/<dir>/run_cell.sh`` launchers do) leaves several startup
    configs in it. Each config opens a segment that owns the events after it,
    so attempt N's ``resume`` event stays with attempt N's config instead of
    being attached to attempt 0's (which reads as a self-resume). A file with
    at most one config yields ``(parse_run_file(path),)``, decoded once. Events
    before the first config go to segment 0. ``log_filename`` of segment
    ``k > 0`` is ``"<name>@<k>"`` so physical ids stay unique.
    """
    path = Path(log_path)
    signature = _file_signature(path)
    key = (str(path), include_optim_steps)
    cached = _SEGMENTS_CACHE.get(key) if signature is not None else None
    if cached is not None and cached[0] == signature:
        return cached[1]

    events = _decode_events(path.read_text(), include_optim_steps=include_optim_steps)
    # A config re-emitted by the SAME process (same attempt_id, e.g. a drain
    # phase announcing its new lr) does not open an attempt; the first config
    # of that attempt stays authoritative, as in parse_run_file.
    starts: list[int] = []
    current_attempt: Any = object()
    for i, event in enumerate(events):
        if event.get("event") != "config":
            continue
        attempt = event.get("attempt_id")
        if starts and attempt is not None and attempt == current_attempt:
            continue
        starts.append(i)
        current_attempt = attempt
    if len(starts) <= 1:
        out: tuple[ParsedRunFile, ...] = (_build_parsed(
            events, include_optim_steps=include_optim_steps, log_filename=path.name,
        ),)
        if signature is not None:
            _PARSE_CACHE[key] = (signature, out[0])
    else:
        bounds = [0, *starts[1:], len(events)]
        out = tuple(
            _build_parsed(
                events[lo:hi],
                include_optim_steps=include_optim_steps,
                log_filename=path.name if index == 0 else f"{path.name}@{index}",
            )
            for index, (lo, hi) in enumerate(zip(bounds, bounds[1:]))
        )
    if signature is not None:
        _SEGMENTS_CACHE[key] = (signature, out)
    return out


def clear_run_file_cache() -> None:
    _PARSE_CACHE.clear()
    _HEADER_CACHE.clear()
    _SEGMENTS_CACHE.clear()


__all__ = [
    "ParsedRunFile",
    "ParsedRunHeader",
    "clear_run_file_cache",
    "parse_run_file",
    "parse_run_header",
    "parse_run_segments",
]
