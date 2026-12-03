"""Filesystem-led, lazy catalog of immutable :mod:`run_records`.

Discovery follows populated physical log directories
(``<logs_root>/<group>/run_info/logs/log_N.out``) plus ad-hoc trainer logs
outside that layout: the trainer-written registry ``<logs_root>/_registry``
(``run_registry``) and, as a fallback for older logs, a scan of
``<logs_root>/../results``; an ad-hoc group is named by the log's directory
relative to the repo (``results/theta_sweep``).  ``meta.json`` is read as
an optional annotation and can contribute issues, but it never decides whether
a group or run exists.  A neutral JSONL parser keeps physical resume segments
(separate files, or attempts appended to one file) separate until explicit
lineage validates them.  No loader enrichment, current argparse defaults,
optimizer registry, deduplication, or exclusion policy is applied.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Iterable, Mapping, Sequence

from .run_parsing import parse_run_header, parse_run_segments
from .run_registry import is_native_log, registered_logs
from .run_records import (
    RunIssue,
    RunRecord,
    freeze_value,
    logged_effective_config,
    logged_effective_value,
    physical_run_id,
)


__all__ = ["RunCatalog", "load_records"]


_TASK_FILE_RE = re.compile(r"^log_(\d+)\.out(?:\.resume_\d+)?$")
_SCALAR_TYPES = (str, int, float, bool, type(None))


@dataclass(frozen=True, slots=True)
class _GroupDescriptor:
    name: str
    manifest: Mapping[str, Any] | None
    issues: tuple[RunIssue, ...]
    # Explicit log files of an ad-hoc group (registry / results scan); None for
    # a native ``<logs_root>/<name>/run_info/logs`` group.
    paths: tuple[Path, ...] | None = None


# Ad-hoc trainer logs: ``<name>.out`` (plus ``.resume_<K>`` renames), never the
# ``.out.gpu`` / ``.launcher.log`` sidecars launchers write next to them.
_ADHOC_LOG_RE = re.compile(r"\.out(?:\.resume_\d+)?$")
# Results trees hold analysis output too; a trainer log has its config event
# within the first lines (measured: <= 1.1 KB of preamble), so stop sniffing
# after this many bytes of non-config preamble.
_SNIFF_PREAMBLE_BYTES = 1 << 20
_RESULTS_SCAN_MAX_DEPTH = 6
_AUTO = object()


def _is_trainer_log(path: Path) -> bool:
    """True iff ``path`` starts with a train_lora ``config`` event."""
    seen = 0
    try:
        with path.open("rb") as handle:
            for line in handle:
                if b'"event": "config"' in line or b'"event":"config"' in line:
                    try:
                        event = json.loads(line)
                    except (json.JSONDecodeError, UnicodeDecodeError):
                        return False
                    return (isinstance(event, dict)
                            and event.get("event") == "config"
                            and ("_cli_args" in event
                                 or "train_lora" in str(event.get("command", ""))))
                seen += len(line)
                if seen > _SNIFF_PREAMBLE_BYTES:
                    return False
    except OSError:
        return False
    return False


def _scan_results(root: Path, *, sniff: bool = True) -> list[Path]:
    """Trainer logs under ``root`` (depth-limited, symlinks not followed).

    ``sniff=False`` returns every log-named file without opening it.
    """
    found: list[Path] = []
    base_depth = len(root.parts)
    for dirpath, dirnames, filenames in os.walk(root):
        if len(Path(dirpath).parts) - base_depth >= _RESULTS_SCAN_MAX_DEPTH:
            dirnames[:] = []
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        for name in filenames:
            if not _ADHOC_LOG_RE.search(name):
                continue
            path = Path(dirpath) / name
            try:
                if path.is_symlink() or path.stat().st_size == 0:
                    continue
            except OSError:
                continue
            if not sniff or _is_trainer_log(path):
                found.append(path)
    return found


def adhoc_log_candidates(logs_root: str | os.PathLike[str]) -> tuple[Path, ...]:
    """Files ad-hoc discovery may read (registry targets, log-named files under
    the default ``<logs_root>/../results`` scan root), unopened: the cheap set
    a change fingerprint stats."""
    root = Path(logs_root).resolve()
    paths = set(registered_logs(root))
    scan = root.parent / "results"
    if scan.is_dir():
        paths.update(_scan_results(scan, sniff=False))
    return tuple(sorted(paths))


def _adhoc_group_name(directory: Path, repo_root: Path) -> str:
    try:
        return str(directory.relative_to(repo_root))
    except ValueError:
        return str(directory)


def _discover_adhoc(
    logs_root: Path, scan_roots: Sequence[Path],
) -> tuple[_GroupDescriptor, ...]:
    """Groups for logs outside the native layout, one per containing directory.

    Sources: the trainer-written registry ``<logs_root>/_registry`` (every run
    from a current trainer, wherever its stdout went) and, as a fallback for
    logs written before registration existed or by an older checkout, a scan
    of ``scan_roots`` (default ``<repo>/results``). A path is listed once
    (resolved), and never when it is a native log already discovered.
    """
    paths: set[Path] = set(registered_logs(logs_root))
    for root in scan_roots:
        if root.is_dir():
            paths.update(p.resolve() for p in _scan_results(root))
    paths = {p for p in paths if not is_native_log(p, logs_root)}
    repo_root = logs_root.parent
    by_dir: dict[str, list[Path]] = {}
    for path in paths:
        by_dir.setdefault(_adhoc_group_name(path.parent, repo_root), []).append(path)
    return tuple(
        _GroupDescriptor(name, None, (), tuple(sorted(files)))
        for name, files in sorted(by_dir.items())
    )


def _has_populated_logs(group_dir: Path) -> bool:
    log_dir = group_dir / "run_info" / "logs"
    try:
        entries = os.scandir(log_dir)
    except (FileNotFoundError, NotADirectoryError, PermissionError):
        return False
    with entries:
        for entry in entries:
            if not _TASK_FILE_RE.match(entry.name):
                continue
            try:
                if entry.is_file() and entry.stat().st_size > 0:
                    return True
            except OSError:
                continue
    return False


_UNLOADED = object()


def _physical_log_files(logs_root: Path, group: str) -> tuple[Path, ...]:
    """Return physical task segments without inferring continuation lineage."""
    log_dir = logs_root / group / "run_info" / "logs"
    try:
        entries = [
            Path(entry.path)
            for entry in os.scandir(log_dir)
            if entry.is_file() and _TASK_FILE_RE.match(entry.name)
        ]
    except OSError:
        return ()

    def sort_key(path: Path) -> tuple[int, int]:
        match = _TASK_FILE_RE.match(path.name)
        task = int(match.group(1)) if match is not None else -1
        resume = (0 if ".resume_" not in path.name
                  else int(path.name.rsplit(".resume_", 1)[1]) + 1)
        return task, resume

    return tuple(sorted(entries, key=sort_key))


def _resume_parent(record: RunRecord) -> Any:
    resume = record.raw_config.get("_resume")
    return (resume.get("resume_parent_attempt_id")
            if isinstance(resume, Mapping) else None)


def _prune_dead_launches(records: list[RunRecord]) -> list[RunRecord]:
    """Drop eval-less segments no other segment resumes from.

    A launch preempted before its first eval and before its first checkpoint
    leaves a header-only segment whose parent the NEXT launch also resumes
    from, which reads as a branch. It carries no history and nothing descends
    from it, so dropping it loses no data. Repeated, since dropping one can
    expose another; an eval-less node with a descendant is kept as a link.
    """
    kept = list(records)
    while True:
        parents = {_resume_parent(r) for r in kept}
        dead = [r for r in kept
                if not r.history and r.raw_config.get("attempt_id") not in parents]
        # Superseded replays: two launches resumed from the same checkpoint (the
        # first was preempted before writing one). The earlier launch, if nothing
        # resumes from it, is replayed step for step by the later one; drop it.
        siblings: dict[Any, list[RunRecord]] = {}
        for r in kept:
            if _resume_parent(r) is not None:
                siblings.setdefault(_resume_parent(r), []).append(r)
        for group in siblings.values():
            if len(group) < 2:
                continue
            latest = max(group, key=_launch_rank)
            dead += [r for r in group if r is not latest
                     and r.raw_config.get("attempt_id") not in parents
                     and _launch_rank(r) < _launch_rank(latest)]
        if not dead:
            return kept
        kept = [r for r in kept if not any(r is d for d in dead)]


def _launch_rank(record: RunRecord) -> float:
    """Launch order within one task's logs: log_N.out.resume_K by K, then log_N.out."""
    name = record.log_filename or ""
    if ".resume_" in name:
        try:
            return float(name.rsplit(".resume_", 1)[1])
        except ValueError:
            return -1.0
    return float("inf") if name else -1.0


def _has_scope_annotation(scope: Any) -> bool:
    if isinstance(scope, str):
        return bool(scope.strip())
    if isinstance(scope, (list, tuple, set, frozenset)):
        return any(isinstance(item, str) and item.strip() for item in scope)
    return False


def _manifest_annotation(group_dir: Path) -> tuple[
    Mapping[str, Any] | None, tuple[RunIssue, ...]
]:
    group = group_dir.name
    path = group_dir / "run_info" / "meta.json"
    source = f"{group}/run_info/meta.json"
    try:
        raw = path.read_text()
    except OSError:
        return None, (RunIssue(
            code="manifest_missing",
            message="populated physical log group has no meta.json annotation",
            source=source,
        ),)

    try:
        manifest = json.loads(raw)
    except json.JSONDecodeError as exc:
        return None, (RunIssue(
            code="manifest_corrupt",
            message=f"meta.json is not valid JSON: {exc.msg}",
            source=source,
        ),)
    if not isinstance(manifest, dict):
        return None, (RunIssue(
            code="manifest_not_object",
            message="meta.json must be an object to serve as an annotation",
            source=source,
        ),)

    issues: list[RunIssue] = []
    recorded_group = manifest.get("group")
    if recorded_group is not None and recorded_group != group:
        issues.append(RunIssue(
            code="manifest_group_mismatch",
            message=(f"manifest names group {recorded_group!r}; physical group "
                     f"is {group!r}"),
            source=source,
        ))
    if not _has_scope_annotation(manifest.get("scope")):
        issues.append(RunIssue(
            code="manifest_empty_scope",
            message="manifest has no non-blank scope annotation",
            source=source,
        ))
    return freeze_value(manifest), tuple(issues)


def _discover(logs_root: Path) -> tuple[_GroupDescriptor, ...]:
    try:
        children = sorted(
            (Path(entry.path) for entry in os.scandir(logs_root)
             if entry.is_dir()),
            key=lambda path: path.name,
        )
    except OSError:
        return ()
    groups: list[_GroupDescriptor] = []
    for group_dir in children:
        if not _has_populated_logs(group_dir):
            continue
        manifest, issues = _manifest_annotation(group_dir)
        groups.append(_GroupDescriptor(group_dir.name, manifest, issues))
    return tuple(groups)


def _validate_equals(equals: Mapping[str, Any] | None) -> dict[str, Any]:
    if equals is None:
        return {}
    if not isinstance(equals, Mapping):
        raise TypeError("equals must be a field-to-scalar mapping")
    out: dict[str, Any] = {}
    for field, value in equals.items():
        if not isinstance(field, str):
            raise TypeError("equals field names must be strings")
        if callable(value) or not isinstance(value, _SCALAR_TYPES):
            raise TypeError(
                f"equals[{field!r}] must be a scalar; use one_of for choices"
            )
        out[field] = value
    return out


def _validate_one_of(
    one_of: Mapping[str, Sequence[Any]] | None,
) -> dict[str, tuple[Any, ...]]:
    if one_of is None:
        return {}
    if not isinstance(one_of, Mapping):
        raise TypeError("one_of must be a field-to-values mapping")
    out: dict[str, tuple[Any, ...]] = {}
    for field, values in one_of.items():
        if not isinstance(field, str):
            raise TypeError("one_of field names must be strings")
        if (callable(values) or isinstance(values, (str, bytes, Mapping))
                or not isinstance(values, (list, tuple, set, frozenset))):
            raise TypeError(f"one_of[{field!r}] must be an explicit collection")
        candidates = tuple(values)
        if any(callable(value) or not isinstance(value, _SCALAR_TYPES)
               for value in candidates):
            raise TypeError(f"one_of[{field!r}] values must all be scalars")
        out[field] = candidates
    return out


def _validate_predicates(
    predicates: Mapping[str, Callable[[Any], Any]] | None,
) -> dict[str, Callable[[Any], Any]]:
    if predicates is None:
        return {}
    if not isinstance(predicates, Mapping):
        raise TypeError("predicates must be a field-to-callable mapping")
    out: dict[str, Callable[[Any], Any]] = {}
    for field, predicate in predicates.items():
        if not isinstance(field, str):
            raise TypeError("predicate field names must be strings")
        if not callable(predicate):
            raise TypeError(f"predicates[{field!r}] must be callable")
        out[field] = predicate
    return out


class RunCatalog:
    """A snapshot of physical groups with lazy, per-group record parsing."""

    # No __slots__: a notebook's %autoreload 2 swaps this class under live
    # instances, which fails for slotted classes whenever the slot list changes.
    # Immutability comes from __setattr__ below.

    def __init__(
        self,
        logs_root: str | os.PathLike[str],
        *,
        scan_roots: Sequence[str | os.PathLike[str]] | object = _AUTO,
        include_adhoc: bool = True,
    ):
        """``scan_roots``: directories searched for ad-hoc trainer logs as a
        fallback to the registry; default ``[<logs_root>/../results]``, ``()``
        disables the scan (the registry is still read). ``include_adhoc=False``:
        native ``<logs_root>/<group>`` runs only (no registry, no scan)."""
        root = Path(logs_root).resolve()
        if scan_roots is _AUTO:
            scan_roots = (root.parent / "results",)
        scan = tuple(Path(r).resolve() for r in scan_roots)  # type: ignore[union-attr]
        native = _discover(root)
        native_names = {group.name for group in native}
        adhoc = () if not include_adhoc else tuple(
            group for group in _discover_adhoc(root, scan)
            if group.name not in native_names)
        object.__setattr__(self, "_logs_root", root)
        object.__setattr__(self, "_groups", native + adhoc)
        object.__setattr__(self, "_loaded", {})
        object.__setattr__(self, "_runtime_issues", {})
        object.__setattr__(self, "_files", {})
        object.__setattr__(self, "_headers", {})
        object.__setattr__(self, "_semantic_headers", {})
        object.__setattr__(self, "_semantic_values", {})
        object.__setattr__(self, "_record_cache", {})
        object.__setattr__(self, "_record_origin", {})

    def __setattr__(self, name, value) -> None:
        raise AttributeError(
            "RunCatalog is an immutable discovery snapshot; construct a new "
            "catalog to rescan"
        )

    @classmethod
    def discover(
        cls,
        logs_root: str | os.PathLike[str],
        *,
        scan_roots: Sequence[str | os.PathLike[str]] | object = _AUTO,
        include_adhoc: bool = True,
    ) -> "RunCatalog":
        return cls(logs_root, scan_roots=scan_roots, include_adhoc=include_adhoc)

    @property
    def logs_root(self) -> Path:
        return self._logs_root

    @property
    def groups(self) -> tuple[str, ...]:
        return tuple(group.name for group in self._groups)

    @property
    def manifests(self) -> Mapping[str, Mapping[str, Any] | None]:
        return MappingProxyType({group.name: group.manifest
                                 for group in self._groups})

    @property
    def group_issues(self) -> Mapping[str, tuple[RunIssue, ...]]:
        return MappingProxyType({
            group.name: group.issues + self._runtime_issues.get(group.name, ())
            for group in self._groups
        })

    @property
    def issues(self) -> tuple[RunIssue, ...]:
        return tuple(issue for group in self._groups
                     for issue in (group.issues
                                   + self._runtime_issues.get(group.name, ())))

    def _descriptor(self, group_name: str) -> _GroupDescriptor:
        for group in self._groups:
            if group.name == group_name:
                return group
        raise KeyError(f"group {group_name!r} is not in this catalog snapshot")

    def _paths_for_group(self, group_name: str) -> tuple[Path, ...]:
        cached = self._files.get(group_name)
        if cached is None:
            descriptor = self._descriptor(group_name)
            cached = (descriptor.paths if descriptor.paths is not None
                      else _physical_log_files(self._logs_root, group_name))
            self._files[group_name] = cached
        return cached

    def _header_config(self, group_name: str, path: Path) -> Mapping[str, Any] | None:
        key = str(path)
        if key in self._headers:
            return self._headers[key]
        try:
            config = parse_run_header(path).frozen_raw_config()
        except (OSError, ValueError, TypeError, KeyError):
            config = None
        self._headers[key] = config
        return config

    def _header_semantic_config(
        self,
        group_name: str,
        path: Path,
    ) -> Mapping[str, Any] | None:
        """Return the flattened startup semantics once per catalog snapshot."""
        key = str(path)
        if key in self._semantic_headers:
            return self._semantic_headers[key]
        raw = self._header_config(group_name, path)
        semantic = None
        if raw is not None:
            semantic, _issues = logged_effective_config(
                raw, source=f"{group_name}/{path.name}"
            )
        self._semantic_headers[key] = semantic
        return semantic

    def _record_issue(self, group_name: str, issue: RunIssue) -> None:
        current = self._runtime_issues.get(group_name, ())
        if issue not in current:
            self._runtime_issues[group_name] = current + (issue,)

    def _load_file(
        self,
        group_name: str,
        path: Path,
        fallback_index: int,
        *,
        lineage_node: bool = False,
    ) -> tuple[RunRecord, ...]:
        """Load one physical log file as run records, one per config segment.

        A file normally holds one attempt; an appending launcher leaves several
        (``run_parsing.parse_run_segments``), each its own record. A segment
        with a versioned startup header but no eval (a launch that died or was
        preempted before its first eval) is not a run, but it is still an
        attempt a later resume can name as its parent. With
        ``lineage_node=True`` such segments are also returned, with an empty
        history, so lineage resolution can link through them; everywhere else
        they stay rejected.
        """
        key = str(path)
        cached = self._record_cache.get(key, _UNLOADED)
        if cached is _UNLOADED:
            cached = self._parse_file(group_name, path, fallback_index)
            self._record_cache[key] = cached
        records, nodes = cached
        return records + nodes if lineage_node else records

    def _lineage_nodes(
        self, group_name: str, path: Path, fallback_index: int,
    ) -> tuple[RunRecord, ...]:
        """The eval-less versioned segments of one file (see ``_load_file``)."""
        self._load_file(group_name, path, fallback_index)
        return self._record_cache[str(path)][1]

    def _parse_file(
        self,
        group_name: str,
        path: Path,
        fallback_index: int,
    ) -> tuple[tuple[RunRecord, ...], tuple[RunRecord, ...]]:
        descriptor = self._descriptor(group_name)
        try:
            segments = parse_run_segments(path, include_optim_steps=False)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            self._record_issue(group_name, RunIssue(
                code="parser_error",
                message=f"neutral log parser failed: {exc}",
                source=f"{group_name}/{path.name}",
            ))
            return (), ()
        records: list[RunRecord] = []
        nodes: list[RunRecord] = []
        for parsed in segments:
            config = parsed.frozen_raw_config()
            history = parsed.evals
            if config is not None and history:
                records.append(RunRecord.from_parsed(
                    config, history, group=group_name,
                    manifest=descriptor.manifest, issues=descriptor.issues,
                    fallback_index=fallback_index,
                ))
                continue
            if (config is not None and "run_schema_version" in config
                    and config.get("attempt_id")):
                nodes.append(RunRecord.from_parsed(
                    config, (), group=group_name, manifest=descriptor.manifest,
                    issues=descriptor.issues, fallback_index=fallback_index,
                ))
            self._record_issue(group_name, RunIssue(
                code="no_parsed_run",
                message="physical log has no usable config/eval pair",
                source=f"{group_name}/{parsed.log_filename}",
            ))
        for record in (*records, *nodes):
            self._record_origin[id(record)] = (group_name, path, fallback_index)
        return tuple(records), tuple(nodes)

    def _load_group(self, group_name: str) -> tuple[RunRecord, ...]:
        cached = self._loaded.get(group_name)
        if cached is not None:
            return cached
        records_list: list[RunRecord] = []
        for index, path in enumerate(self._paths_for_group(group_name)):
            records_list.extend(self._load_file(group_name, path, index))
        records = tuple(records_list)
        self._loaded[group_name] = records
        return records

    @property
    def records(self) -> tuple[RunRecord, ...]:
        return tuple(record for group in self.groups
                     for record in self._load_group(group))

    def records_for_group(self, group: str) -> tuple[RunRecord, ...]:
        """Load one discovered group without parsing the rest of the tree."""
        return self._load_group(group)

    @property
    def logged_field_names(self) -> frozenset[str]:
        """Fields visible to compatibility queries, from config headers only."""
        fields = {"log_group", "_log_filename", "run_id"}
        for group in self.groups:
            for path in self._paths_for_group(group):
                config = self._header_config(group, path)
                if config is None:
                    continue
                fields.update(config)
                semantic = self._header_semantic_config(group, path)
                if semantic is not None:
                    fields.update(semantic)
        return frozenset(fields)

    @staticmethod
    def _record_value(record: RunRecord, field: str) -> tuple[bool, Any]:
        if field == "group":
            return True, record.group
        if field == "log_filename":
            return record.log_filename is not None, record.log_filename
        if field == "physical_id":
            return True, record.physical_id
        if field not in record.effective_config:
            return False, None
        return True, record.effective_config[field]

    def _candidate_records(
        self,
        equals: Mapping[str, Any],
        one_of: Mapping[str, tuple[Any, ...]],
        *,
        conservative_collections: bool,
        predicates: Mapping[str, Callable[[Any], Any]] | None = None,
        missing_value: Callable[[Mapping[str, Any], str], tuple[bool, Any]] | None = None,
    ) -> tuple[RunRecord, ...]:
        """Header-screen candidates, then fully parse only survivors.

        ``missing_value(raw_header, field)`` supplies ``(present, value)`` for a
        field the header did not log (the compatibility loader's CLI fill), so
        screening agrees with the cfg the caller matches afterwards.
        """
        predicates = {} if predicates is None else predicates
        candidate_groups = self.groups
        if "group" in equals:
            wanted = equals["group"]
            candidate_groups = tuple(
                group for group in candidate_groups if group == wanted
            )
        elif "group" in one_of:
            wanted = one_of["group"]
            candidate_groups = tuple(
                group for group in candidate_groups if group in wanted
            )

        selected: list[RunRecord] = []
        for group in candidate_groups:
            for index, path in enumerate(self._paths_for_group(group)):
                raw = self._header_config(group, path)
                # A missing/corrupt header is rare and cannot safely reject a
                # file. Let the full parser diagnose it.
                if raw is None:
                    selected.extend(self._load_file(group, path, index))
                    continue

                def header_value(field: str) -> tuple[bool, Any]:
                    if field == "group":
                        return True, group
                    if field == "log_filename":
                        return True, path.name
                    if field == "physical_id":
                        return True, physical_run_id(
                            raw,
                            group=group,
                            log_filename=path.name,
                            fallback_index=index,
                        )
                    key = (str(path), field)
                    cached = self._semantic_values.get(key)
                    if cached is None:
                        cached = logged_effective_value(raw, field)
                        self._semantic_values[key] = cached
                    if not cached[0] and missing_value is not None:
                        return missing_value(raw, field)
                    return cached

                rejected = False
                for field, expected in equals.items():
                    present, value = header_value(field)
                    if not present or value != expected:
                        rejected = True
                        break
                if rejected:
                    continue
                for field, allowed in one_of.items():
                    present, value = header_value(field)
                    if not present:
                        rejected = True
                        break
                    if conservative_collections and not isinstance(
                        value, _SCALAR_TYPES
                    ):
                        # Legacy `_matches` treats a collection-valued cfg as
                        # literal equality against the predicate collection.
                        # Abstain here and let its exact residual decide.
                        continue
                    if value not in allowed:
                        rejected = True
                        break
                if rejected:
                    continue
                for field, predicate in predicates.items():
                    present, value = header_value(field)
                    if not present or not bool(predicate(value)):
                        rejected = True
                        break
                if rejected:
                    continue
                selected.extend(self._load_file(group, path, index))
        return tuple(selected)

    def prefilter(
        self,
        *,
        equals: Mapping[str, Any] | None = None,
        one_of: Mapping[str, Sequence[Any]] | None = None,
        predicates: Mapping[str, Callable[[Any], Any]] | None = None,
        missing_value: Callable[[Mapping[str, Any], str], tuple[bool, Any]] | None = None,
    ) -> tuple[RunRecord, ...]:
        """Conservatively screen scalar predicates from config headers.

        Returned records are candidates, not a final query result. Collection-
        valued effective fields are retained so compatibility callers can
        apply their historical literal-list matcher after full parsing.
        ``predicates`` is reserved for compatibility callables explicitly
        marked safe for logged-header evaluation; :meth:`query` deliberately
        remains limited to equality and membership.
        """
        eq = _validate_equals(equals)
        choices = _validate_one_of(one_of)
        header_predicates = _validate_predicates(predicates)
        overlap = sorted(
            (set(eq) & set(choices))
            | (set(eq) & set(header_predicates))
            | (set(choices) & set(header_predicates))
        )
        if overlap:
            raise ValueError(
                "fields cannot appear in multiple prefilter maps: "
                f"{overlap}"
            )
        return self._candidate_records(
            eq,
            choices,
            conservative_collections=True,
            predicates=header_predicates,
            missing_value=missing_value,
        )

    def query(
        self,
        *,
        equals: Mapping[str, Any] | None = None,
        one_of: Mapping[str, Sequence[Any]] | None = None,
    ) -> tuple[RunRecord, ...]:
        """Filter effective logged config by scalar equality and membership.

        The query is deliberately uncached and accepts no callables.  Missing
        fields do not match.  ``group``, ``log_filename``, and ``physical_id``
        are also available as explicit physical fields.
        """
        eq = _validate_equals(equals)
        choices = _validate_one_of(one_of)
        overlap = sorted(set(eq).intersection(choices))
        if overlap:
            raise ValueError(f"fields cannot appear in equals and one_of: {overlap}")

        if not eq and not choices:
            return self.records
        candidates = self._candidate_records(
            eq, choices, conservative_collections=False
        )

        selected: list[RunRecord] = []
        for record in candidates:
            if any(not self._record_value(record, field)[0]
                   or self._record_value(record, field)[1] != expected
                   for field, expected in eq.items()):
                continue
            if any(not self._record_value(record, field)[0]
                   or not any(self._record_value(record, field)[1] == candidate
                              for candidate in candidates)
                   for field, candidates in choices.items()):
                continue
            selected.append(record)
        return tuple(selected)

    def as_legacy_tuples(
        self,
        records: Iterable[RunRecord] | None = None,
    ) -> list[tuple[dict, list[dict]]]:
        chosen = self.records if records is None else tuple(records)
        return [record.as_legacy_tuple() for record in chosen]

    def _drop_adhoc_copies(self, bucket: list[RunRecord]) -> list[RunRecord]:
        """One record per attempt when an ad-hoc log is a copy of another log
        (same attempt_id in two files, e.g. results/x/real.out copied to
        results/x2/). Keeps a native record if there is one, else the copy with
        the most evals; two NATIVE records with one attempt_id stay and fail."""
        by_attempt: dict[Any, list[RunRecord]] = {}
        for record in bucket:
            by_attempt.setdefault(record.raw_config.get("attempt_id"), []).append(record)
        dropped: set[int] = set()
        for records in by_attempt.values():
            if len(records) < 2:
                continue
            native = [r for r in records if self._descriptor(r.group).paths is None]
            if len(native) > 1:
                continue
            keep = native[0] if native else max(
                records, key=lambda r: (len(r.history), -len(r.physical_id), r.physical_id))
            for record in records:
                if record is not keep:
                    dropped.add(id(record))
                    self._record_issue(record.group, RunIssue(
                        code="duplicate_adhoc_copy",
                        message=f"same attempt as {keep.physical_id}; not resolved",
                        source=record.physical_id,
                    ))
        return [record for record in bucket if id(record) not in dropped]

    def resolve_lineages(
        self,
        records: Iterable[RunRecord] | None = None,
    ) -> tuple[Any, ...]:
        """Validate and merge only versioned, explicitly linked attempts.

        Historical records remain independent physical records; this method
        never sends them through filename/step-range resume inference.
        Versioned records are grouped by their declared checkpoint identity,
        not directory or task filename.  When ``records`` is a query subset,
        selecting any segment returns its complete explicitly connected chain.
        """
        from .run_lineage import build_run_lineages

        resolving_whole_catalog = records is None
        chosen = self.records if resolving_whole_catalog else tuple(records)
        legacy = [record for record in chosen
                  if "run_schema_version" not in record.raw_config]
        selected_attempt_ids = {
            record.raw_config.get("attempt_id")
            for record in chosen
            if "run_schema_version" in record.raw_config
        }
        if not selected_attempt_ids:
            return tuple(legacy)

        def checkpoint_identity(config: Mapping[str, Any]) -> Any:
            identity = config.get("checkpoint_identity")
            if identity is not None:
                return identity
            resume = config.get("_resume")
            return (
                resume.get("checkpoint_identity")
                if isinstance(resume, Mapping)
                else None
            )

        selected_checkpoints = {
            checkpoint_identity(record.raw_config)
            for record in chosen
            if "run_schema_version" in record.raw_config
        }
        selected_metadata_valid = (
            all(isinstance(attempt_id, str) and attempt_id
                for attempt_id in selected_attempt_ids)
            and all(
            isinstance(identity, str) and identity
            for identity in selected_checkpoints
            )
        )
        if resolving_whole_catalog:
            all_records = chosen + tuple(
                node
                for group in self.groups
                for index, path in enumerate(self._paths_for_group(group))
                for node in self._lineage_nodes(group, path, index)
            )
        elif selected_metadata_valid:
            # Build an undirected graph of explicit resume edges from startup
            # headers. This identifies the complete connected chain around the
            # selected attempts without parsing unrelated histories, including
            # independent roots that happen to reuse a checkpoint identity.
            header_paths: dict[
                tuple[str, str], list[tuple[str, Path, int]]
            ] = {}
            neighbors: dict[tuple[str, str], set[tuple[str, str]]] = {}
            malformed_versioned_header = False
            for group in self.groups:
                for index, path in enumerate(self._paths_for_group(group)):
                    header = self._header_config(group, path)
                    if header is None or "run_schema_version" not in header:
                        continue
                    checkpoint = checkpoint_identity(header)
                    attempt_id = header.get("attempt_id")
                    resume = header.get("_resume")
                    parent_id = (
                        resume.get("resume_parent_attempt_id")
                        if isinstance(resume, Mapping)
                        else None
                    )
                    if (
                        not isinstance(checkpoint, str)
                        or not checkpoint
                        or not isinstance(attempt_id, str)
                        or not attempt_id
                        or (
                            parent_id is not None
                            and (
                                not isinstance(parent_id, str)
                                or not parent_id
                            )
                        )
                    ):
                        malformed_versioned_header = True
                        break
                    if checkpoint not in selected_checkpoints:
                        continue
                    key = (checkpoint, attempt_id)
                    header_paths.setdefault(key, []).append(
                        (group, path, index)
                    )
                    neighbors.setdefault(key, set())
                    if parent_id is not None:
                        parent_key = (checkpoint, parent_id)
                        neighbors[key].add(parent_key)
                        neighbors.setdefault(parent_key, set()).add(key)
                if malformed_versioned_header:
                    break

            if malformed_versioned_header:
                # Without complete startup identity metadata, header closure
                # cannot prove which files belong to the selected chain.
                all_records = self.records
            else:
                connected = {
                    (checkpoint, attempt_id)
                    for checkpoint in selected_checkpoints
                    for attempt_id in selected_attempt_ids
                }
                frontier = list(connected)
                while frontier:
                    key = frontier.pop()
                    for neighbor in neighbors.get(key, ()):
                        if neighbor in connected:
                            continue
                        connected.add(neighbor)
                        frontier.append(neighbor)

                # Header closure sees each file's FIRST config only. An
                # appended multi-attempt file contributes its later attempts
                # through ``_load_file`` (all segments of every file loaded),
                # and every chosen record's own file is loaded as well.
                files: dict[str, tuple[str, Path, int]] = {}
                for key in sorted(connected):
                    for group, path, index in header_paths.get(key, ()):
                        files.setdefault(str(path), (group, path, index))
                for record in chosen:
                    origin = self._record_origin.get(id(record))
                    if origin is not None:
                        files.setdefault(str(origin[1]), origin)
                lineage_domain: dict[int, RunRecord] = {}
                for group, path, index in files.values():
                    for record in self._load_file(group, path, index,
                                                  lineage_node=True):
                        lineage_domain[id(record)] = record
                for record in chosen:
                    lineage_domain.setdefault(id(record), record)
                all_records = tuple(lineage_domain.values())
        else:
            # Old or malformed versioned records may not expose enough startup
            # metadata to prove closure. Fail safe by materializing the catalog
            # rather than returning a partial lineage.
            all_records = self.records

        buckets: dict[str, list[RunRecord]] = {}
        # Build against the selected checkpoint domain, not only the predicate
        # subset, so selecting any segment still returns its complete chain.
        seen_attempt_ids: dict[str, str] = {}
        for record in all_records:
            if "run_schema_version" not in record.raw_config:
                continue
            attempt_id = record.raw_config.get("attempt_id")
            checkpoint = checkpoint_identity(record.raw_config)
            if isinstance(attempt_id, str) and attempt_id:
                previous = seen_attempt_ids.get(attempt_id)
                if previous is not None and previous != checkpoint:
                    from .run_lineage import LineageStructureError, LineageIssue
                    raise LineageStructureError(LineageIssue(
                        code="duplicate_attempt_id_across_checkpoints",
                        attempt_id=attempt_id,
                        parent_attempt_id=None,
                        details=freeze_value({
                            "checkpoint_identities": (
                                previous, checkpoint,
                            ),
                        }),
                    ))
                seen_attempt_ids[attempt_id] = checkpoint
            bucket = (
                checkpoint
                if isinstance(checkpoint, str)
                else f"<invalid:{record.physical_id}>"
            )
            buckets.setdefault(bucket, []).append(record)

        resolved: list[Any] = list(legacy)
        for key in sorted(buckets):
            bucket = self._drop_adhoc_copies(_prune_dead_launches(buckets[key]))
            # Strict edges stay strict for native disBatch segments
            # (log_N.out.resume_K). Detachable: attempts from ad-hoc logs,
            # later attempts appended to one file (``name@k``), which are what
            # hand launchers write, and attempts launched as declared forks
            # (--resume_branch / --resume_override_lr, whose help text says
            # they "allow the lineage fork", e.g. an lr drain resumed from the
            # trunk's checkpoint with a new lr).
            detachable = frozenset(
                record.raw_config.get("attempt_id") for record in bucket
                if self._descriptor(record.group).paths is not None
                or "@" in (record.log_filename or "")
                or record.effective_config.get("resume_branch")
                or record.effective_config.get("resume_override_lr")
            )
            for lineage in build_run_lineages(bucket, detachable=detachable):
                if not lineage.history:
                    continue  # eval-less lineage nodes only; not a run
                if selected_attempt_ids.intersection(lineage.attempt_ids):
                    resolved.append(lineage)
        return tuple(resolved)

    def resolved_legacy_tuples(
        self,
        records: Iterable[RunRecord] | None = None,
    ) -> list[tuple[dict, list[dict]]]:
        """Plot-compatible copies after explicit-only lineage resolution."""
        from .run_lineage import MergedRunLineage
        from .run_records import thaw_value

        out = []
        for run in self.resolve_lineages(records):
            if isinstance(run, RunRecord):
                out.append(run.as_legacy_tuple())
                continue
            if not isinstance(run, MergedRunLineage):
                raise TypeError(f"unexpected resolved run type: {type(run)!r}")
            cfg = thaw_value(run.cfg)
            cfg.setdefault("run_id", run.terminal_attempt_id)
            out.append((cfg, thaw_value(run.history)))
        return out


def _default_logs_root() -> str:
    """The shared ``logs/`` (``run_registry.canonical_logs_root``): the main
    checkout's, also from a git worktree, or ``$LORA_LOGS_ROOT``. The trainer
    registers ad-hoc logs into the same root."""
    from .run_registry import canonical_logs_root
    return str(canonical_logs_root())


def load_records(
    *,
    equals: dict[str, Any] | None = None,
    one_of: dict[str, Iterable[Any]] | None = None,
    logs_root: str | None = None,
    catalog=None,
    resolve_lineages: bool = True,
):
    """Load immutable run records without importing the legacy loader.

    Predicates are intentionally limited to scalar equality and explicit
    membership. The returned objects are immutable ``RunRecord`` instances or,
    when enabled, validated ``MergedRunLineage`` objects. Historical logs stay
    as independent records; only versioned attempts with an actual recorded
    resume edge are merged.

    ``lora_playground.loader.load_records`` is an exact compatibility re-export
    of this function while tuple-based consumers migrate to records.
    """
    if catalog is not None and logs_root is not None:
        raise ValueError("pass either catalog or logs_root, not both")
    if catalog is None:
        catalog = RunCatalog.discover(logs_root or _default_logs_root())
    elif not isinstance(catalog, RunCatalog):
        raise TypeError("catalog must be a RunCatalog")
    records = catalog.query(equals=equals, one_of=one_of)
    return catalog.resolve_lineages(records) if resolve_lineages else records
