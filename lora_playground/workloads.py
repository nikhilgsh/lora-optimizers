"""Single source of truth for the leaderboard (model, dataset, rank) cells.

Both the doc generator (`scripts/analysis/build_leaderboard_doc.py`) and the
leaderboard notebooks (`notebooks/leaderboard/*.ipynb`) discover their runs from
this registry instead of hand-maintaining log-group lists (which drift and
silently miss whole campaigns).

Discovery is **predicate-based**: a cell is every completed long-horizon run at a
fixed `(model_name, lora_r)` whose resolved dataset matches, minus a deny-pattern
for probe/snapshot/intervention groups. New sweeps join a cell automatically.

Discovery deliberately keys on **cfg fields only**. Scope tags are not used —
`phase_L` is applied inconsistently (the eps_rel=1e-3, r64-epsrel and lrext
campaigns lack it) and some manifests carry string-splatted corrupt scopes.
Each declared workload selects one recorded `data_pipeline_version`; the
horizon floor (`max_steps >= 8000`) separates the 9000-step phase-L /
robustness runs from the 4k/2k regimes within that pipeline.

This module is a leaf: it imports nothing from `lora_playground` at import time
(`load_runs` is imported lazily inside `workload_runs`) to avoid an import cycle
with the loader.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

_REPO_ROOT = Path(__file__).resolve().parents[1]
# The shared logs/ (main checkout's, also from a worktree; $LORA_LOGS_ROOT
# overrides), the same root load_runs and the trainer's registry use.
from .run_registry import canonical_logs_root as _canonical_logs_root
DEFAULT_LOGS_ROOT = str(_canonical_logs_root())
# Leaderboard cells and their run lists read the native sweep groups only
# (logs/<group>, i.e. slurm_scripts/submit.sh / disBatch campaigns). Ad-hoc
# logs (logs/_registry, results/) are probes and branches; load_runs sees them,
# the published leaderboard does not unless this is flipped deliberately.
LEADERBOARD_INCLUDES_ADHOC = False

# ── dataset resolution ───────────────────────────────────────────────────────
# A run's dataset is NOT cfg["dataset_name"] (that stays at the Magicoder
# argparse default for every packed-data-dir run). It is encoded in --data_dir
# inside cfg["command"].
_DATA_DIR_RE = re.compile(r"--data_dir\s+(\S+)")
_DATASET_SUBSTRINGS: tuple[tuple[str, str], ...] = (  # ordered; first match wins
    ("opc_sft_stage2", "opc"),
    ("aya_bengali", "bengali"),
    ("openwebmath", "openwebmath"),  # pretrain corpus; checked before "openmath"
    ("openmath", "openmath"),
    ("tulu3", "tulu3"),
    ("magicoder_seq512", "magicoder"),  # legacy; never a leaderboard cell
)

# Datasets that are NOT leaderboard cells. This is the ONE list that has to be
# maintained per corpus, replacing a hand-typed entry per (model, dataset, rank)
# combination: `discover_cells` below finds the cells from logs/, and a new model
# or a new rank on an existing corpus then needs no edit at all.
_LEGACY_DATASETS = frozenset({"magicoder"})

# The long-horizon floor, in one place. It separates the 9000-step phase-L /
# robustness runs from the 4k/2k regimes, and it is BOTH the `Workload`
# field default and the bound `discover_cells` scans at -- those were the same
# literal 8000 written twice, so a change to one would have silently made the
# declared set and the discovered set answer different questions.
MIN_COMPLETED_STEPS = 8000

# Corpora a declared cell may use, derived from the substring table rather than
# retyped -- adding a corpus to `_DATASET_SUBSTRINGS` admits it automatically.
LEADERBOARD_CORPORA = frozenset(d for _, d in _DATASET_SUBSTRINGS) - _LEGACY_DATASETS


class DatasetProvenanceConflict(ValueError):
    """Legacy semantic and command provenance identify different datasets."""


def _dataset_from_data_dir(data_dir: Any) -> str | None:
    if not isinstance(data_dir, str) or not data_dir:
        return None
    for sub, name in _DATASET_SUBSTRINGS:
        if sub in data_dir:
            return name
    return None


def _command_data_dir(command: Any) -> str | None:
    if not isinstance(command, str):
        return None
    match = _DATA_DIR_RE.search(command)
    return match.group(1) if match else None


def resolve_dataset(cfg: Mapping[str, Any]) -> str | None:
    """Dataset id from a logged ``data_dir`` value or launcher command.

    New schema records expose the executed ``data_dir`` as a semantic field.
    Historical logs may carry it only inside ``command``; that parser fallback
    reads recorded input and never consults current argparse defaults. Returns
    None when neither form is present. Never consults ``dataset_name`` (the
    stale Magicoder default).
    """
    data_dir = cfg.get("data_dir")
    if not isinstance(data_dir, str) or not data_dir:
        data_dir = _command_data_dir(cfg.get("command"))
    return _dataset_from_data_dir(data_dir)


def resolve_record_dataset(run: Any, index: int = 0) -> str | None:
    """Resolve dataset provenance from the appropriate side of a run view.

    Versioned runs make the semantic ``data_dir`` authoritative.  Unversioned
    historical runs may fall back to their recorded launcher command, but a
    disagreement between two present sources fails closed.  ``dataset_name``
    is intentionally never consulted because it is stale in packed-data runs.
    """
    from lora_playground.run_records import run_view

    view = run_view(run, index)
    typed_data_dir = view.semantic_config.get("data_dir")
    typed_present = isinstance(typed_data_dir, str) and bool(typed_data_dir)
    typed_dataset = _dataset_from_data_dir(typed_data_dir)

    if view.is_versioned:
        return typed_dataset

    command_data_dir = _command_data_dir(view.raw_config.get("command"))
    command_present = isinstance(command_data_dir, str) and bool(command_data_dir)
    command_dataset = _dataset_from_data_dir(command_data_dir)
    if typed_present and command_present and typed_dataset != command_dataset:
        raise DatasetProvenanceConflict(
            f"legacy run {view.physical_id!r} records conflicting datasets: "
            f"semantic data_dir={typed_data_dir!r} -> {typed_dataset!r}, "
            f"command data_dir={command_data_dir!r} -> {command_dataset!r}"
        )
    return typed_dataset if typed_present else command_dataset


# ── deny-list: probe / intervention / snapshot / smoke groups ────────────────
# These pass the max_steps>=8000 gate but are not leaderboard material; some
# share a (canonical_label, lr) with a real baseline and would trip the
# label-discrimination guard, so they must be removed before aggregation.
# NOTE: do NOT add a bare "_probe_" here — it would wrongly exclude the legit
# `chord_tight_phase_L_r256_epsrel_ns_probe_blackwell_v2` group (the ε_rel=1e-2
# arm). Diagnostic probes (`h1_pre_probe_*`) are sub-8000-step and already
# dropped by the horizon floor.
EXCLUDE_GROUP_PATTERNS: tuple[str, ...] = (
    r"_snapshot",     # *_snapshot_* one-off diagnostics
    r"_slack_",       # chord_tight_slack_*_lr2_* slack/headroom probes
    r"_smoke",
    r"_verify",
    r"_intervention",
)
_EXCLUDE_RE = re.compile("|".join(EXCLUDE_GROUP_PATTERNS))

# Allow-list overrides the deny patterns. `chord_tight_slack_phase_L_1b_r256_lr2_blackwell`
# matches `_slack_` but its only ≥8000-step opc-r256 runs are the legit
# `chord-tight ns=5 k=1 (abs=1e-6)` low-lr points (lr 3e-3/1e-2) absent from the
# phase_L sweep — without them that arm's lr curve looks pinned at its lowest swept
# lr (3e-2) when the optimum is interior. Scoping (opc, ≥8000 steps) already drops
# this group's cross-dataset/4k collisions, so it adds exactly those 2 cells with
# no label-discrimination trip (verified). The `_slack_` pattern still denies every
# OTHER slack-probe group.
ALLOW_GROUPS: frozenset[str] = frozenset({
    "chord_tight_slack_phase_L_1b_r256_lr2_blackwell",
})


def _denied(group: str | None) -> bool:
    if group in ALLOW_GROUPS:
        return False
    return bool(group) and bool(_EXCLUDE_RE.search(group))


# ── workload declaration ─────────────────────────────────────────────────────
@dataclass(frozen=True)
class Workload:
    model_name: str          # cfg["model_name"] — a load predicate
    dataset: str             # resolve_dataset() output: opc / openmath / tulu3
    rank: int                # cfg["lora_r"] — a load predicate
    model_display: str       # e.g. "OLMo-2-1B"
    dataset_display: str     # e.g. "opc-sft-stage2 (OpenCoder)"
    horizon: int             # speed-to-target horizon (9000; slack absorbs tulu3's 8970)
    sigma_ref: float         # AdamW noise-floor proxy for Δ/σ reporting
    sigma_is_proxy: bool     # True unless a same-cell multiseed σ at this horizon exists
    data_pipeline_version: str  # executed data/measurement pipeline identity
    min_completed_steps: int = MIN_COMPLETED_STEPS  # max_steps discovery floor

    def __post_init__(self) -> None:
        if not isinstance(self.data_pipeline_version, str) or not self.data_pipeline_version:
            raise ValueError("Workload.data_pipeline_version must be non-empty")

    @property
    def label(self) -> str:
        """Compact cross-setting key, e.g. 'OLMo/opc/r64'."""
        return f"{self.model_display.split('-')[0]}/{self.dataset}/r{self.rank}"

    @property
    def title(self) -> str:
        """Per-section doc heading, e.g. 'OLMo-2-1B × opc-sft-stage2 (OpenCoder) × r=256'."""
        return f"{self.model_display} × {self.dataset_display} × r={self.rank}"


_OPC_DISPLAY = "opc-sft-stage2 (OpenCoder)"
_OPENMATH_DISPLAY = "OpenMathInstruct-2"
_OPENWEBMATH_DISPLAY = "OpenWebMath"
_TULU3_DISPLAY = "Tulu-3 SFT mixture"
_BENGALI_DISPLAY = "Aya-Bengali"

# σ is a proxy everywhere: the only measured AdamW multiseed σ (OLMo-opc, ~0.0007
# at r64) is at the 2k horizon, not the 9k leaderboard horizon. 0.0017 mirrors the
# value the notebooks have always used so Δ/σ reporting is unchanged by this refactor.
_SIGMA = 0.0017
_PUBLICATION_PIPELINE = "packed_v1.1"

WORKLOADS: list[Workload] = [
    # ── OLMo-2-1B ────────────────────────────────────────────────────────────
    # OLMo/opc/r64 has six older packed_v1 records but 83 packed_v1.1 records
    # spanning the publication comparison. Pinning the latter keeps one
    # executed objective instead of splicing the older two-variant LR fragment.
    Workload("allenai/OLMo-2-0425-1B", "opc", 64, "OLMo-2-1B", _OPC_DISPLAY, 9000, _SIGMA, True, _PUBLICATION_PIPELINE),
    Workload("allenai/OLMo-2-0425-1B", "opc", 256, "OLMo-2-1B", _OPC_DISPLAY, 9000, _SIGMA, True, _PUBLICATION_PIPELINE),
    Workload("allenai/OLMo-2-0425-1B", "openmath", 64, "OLMo-2-1B", _OPENMATH_DISPLAY, 9000, _SIGMA, True, _PUBLICATION_PIPELINE),
    Workload("allenai/OLMo-2-0425-1B", "openmath", 256, "OLMo-2-1B", _OPENMATH_DISPLAY, 9000, _SIGMA, True, _PUBLICATION_PIPELINE),
    Workload("allenai/OLMo-2-0425-1B", "tulu3", 64, "OLMo-2-1B", _TULU3_DISPLAY, 9000, _SIGMA, True, _PUBLICATION_PIPELINE),
    Workload("allenai/OLMo-2-0425-1B", "tulu3", 256, "OLMo-2-1B", _TULU3_DISPLAY, 9000, _SIGMA, True, _PUBLICATION_PIPELINE),
    # ── Llama-3.2-1B ─────────────────────────────────────────────────────────
    Workload("meta-llama/Llama-3.2-1B", "opc", 64, "Llama-3.2-1B", _OPC_DISPLAY, 9000, _SIGMA, True, _PUBLICATION_PIPELINE),
    Workload("meta-llama/Llama-3.2-1B", "opc", 256, "Llama-3.2-1B", _OPC_DISPLAY, 9000, _SIGMA, True, _PUBLICATION_PIPELINE),
    # r16 completes the rank ladder. It was absent while r32/64/128/256 were all
    # declared, so `find_workload(..., 16)` raised while `paper_plots_lib.CELLS`
    # listed the cell -- the leaderboard and the paper panels disagreed about
    # whether it exists. It is the cell the `precond` ablation is read at.
    Workload("meta-llama/Llama-3.2-1B", "openmath", 16, "Llama-3.2-1B", _OPENMATH_DISPLAY, 9000, _SIGMA, True, _PUBLICATION_PIPELINE),
    Workload("meta-llama/Llama-3.2-1B", "openmath", 32, "Llama-3.2-1B", _OPENMATH_DISPLAY, 9000, _SIGMA, True, _PUBLICATION_PIPELINE),
    Workload("meta-llama/Llama-3.2-1B", "openmath", 64, "Llama-3.2-1B", _OPENMATH_DISPLAY, 9000, _SIGMA, True, _PUBLICATION_PIPELINE),
    Workload("meta-llama/Llama-3.2-1B", "openmath", 128, "Llama-3.2-1B", _OPENMATH_DISPLAY, 9000, _SIGMA, True, _PUBLICATION_PIPELINE),
    Workload("meta-llama/Llama-3.2-1B", "openmath", 256, "Llama-3.2-1B", _OPENMATH_DISPLAY, 9000, _SIGMA, True, _PUBLICATION_PIPELINE),
    # ── Qwen2.5-1.5B ─────────────────────────────────────────────────────────
    Workload("Qwen/Qwen2.5-1.5B", "opc", 256, "Qwen2.5-1.5B", _OPC_DISPLAY, 9000, _SIGMA, True, _PUBLICATION_PIPELINE),
    Workload("Qwen/Qwen2.5-1.5B", "openmath", 256, "Qwen2.5-1.5B", _OPENMATH_DISPLAY, 9000, _SIGMA, True, _PUBLICATION_PIPELINE),
    Workload("Qwen/Qwen2.5-1.5B", "bengali", 256, "Qwen2.5-1.5B", _BENGALI_DISPLAY, 9000, _SIGMA, True, _PUBLICATION_PIPELINE),
    # ── Meta-Llama-3-8B (scale-up; model_display gives label "Meta/..." so it
    #    does not collide with Llama-3.2-1B's "Llama/..." cross-setting key) ────
    Workload("meta-llama/Meta-Llama-3-8B", "opc", 256, "Meta-Llama-3-8B", _OPC_DISPLAY, 9000, _SIGMA, True, _PUBLICATION_PIPELINE),
    Workload("meta-llama/Meta-Llama-3-8B", "openmath", 256, "Meta-Llama-3-8B", _OPENMATH_DISPLAY, 9000, _SIGMA, True, _PUBLICATION_PIPELINE),
    # ── Qwen3-0.6B-Base (continued PRETRAINING on OpenWebMath; tanya-style
    #    polar-family sweep — all-token loss, not instruction tuning) ──────────
    Workload("Qwen/Qwen3-0.6B-Base", "openwebmath", 64, "Qwen3-0.6B", _OPENWEBMATH_DISPLAY, 9000, _SIGMA, True, _PUBLICATION_PIPELINE),
]

# Cells used by live mechanism panels but intentionally absent from the E1
# leaderboard returned by iter_workloads(). They still use the canonical
# Workload predicates and are resolved by find_workload().
ANALYSIS_WORKLOADS: list[Workload] = [
    Workload("Qwen/Qwen2.5-1.5B", "openmath", 16, "Qwen2.5-1.5B", _OPENMATH_DISPLAY, 9000, _SIGMA, True, _PUBLICATION_PIPELINE),
]


def all_workloads() -> tuple[Workload, ...]:
    """Every DECLARED workload, leaderboard and analysis-only alike.

    The distinction the two lists draw is about the E1 leaderboard, not about
    what the codebase knows: `iter_workloads()` answers "which cells does the
    leaderboard publish", and this answers "which cells are declared at all".
    Anything asking the second question -- `find_workload`, and the disk-audit
    that fails on an undeclared cell -- has to see both, or an analysis-only
    cell reads as a finished campaign nobody declared.
    """
    return (*WORKLOADS, *ANALYSIS_WORKLOADS)


def discover_cells(logs_root: str | None = None) -> dict[tuple[str, str, int], int]:
    """``{(model_name, dataset, rank): completed_run_count}`` found in logs/.

    The cell SET, derived from the same predicates `workload_runs` uses for run
    membership -- `resolve_dataset`, `_denied`, and the long-horizon floor. The
    module docstring has always described discovery as predicate-based, but that
    only ever applied to which RUNS join a cell; WHICH CELLS EXIST was a
    hand-typed list, so a completed campaign at a new (model, rank) never
    appeared and nothing said so. Measured when this was added: 24 cells on disk
    against 19 declared, the difference being 29 completed runs.

    Paired with `tests/test_workloads_match_disk.py`, which fails naming the
    exact key to add, so forgetting raises instead of silently omitting. Kept as
    a check rather than as the source of `WORKLOADS` on purpose: making
    `iter_workloads` discover would silently change what
    `scripts/analysis/build_leaderboard_doc.py` publishes the moment a new sweep
    lands, and what goes in the paper's leaderboard is a decision, not a scan.

    Not called at import: it resolves a full physical catalog, seconds not
    milliseconds.

    The post-load filter here is deliberately STRICTER than `workload_runs`', and
    the two must not be merged into one shared predicate. Both apply `_denied`
    and `resolve_dataset`, but this function additionally requires that a run
    actually REACHED `MIN_COMPLETED_STEPS`, whereas `workload_runs` pushes only
    `max_steps` into the load and returns in-flight runs, leaving completion to
    `leaderboard.labeled_completed_runs`. That asymmetry is the point: a cell
    EXISTS once a run has finished there, while a cell's RUN LIST wants the
    in-flight ones too so a panel can draw them.
    """
    from lora_playground.run_catalog import RunCatalog
    from lora_playground.run_records import run_view

    found: dict[tuple[str, str, int], int] = {}
    catalog = RunCatalog.discover(logs_root or DEFAULT_LOGS_ROOT,
                                  include_adhoc=LEADERBOARD_INCLUDES_ADHOC)
    runs = catalog.resolve_lineages()
    for index, record in enumerate(runs):
        view = run_view(record, index)
        cfg = view.semantic_config
        hist = view.history
        max_steps = cfg.get("max_steps")
        if not isinstance(max_steps, int) or max_steps < MIN_COMPLETED_STEPS:
            continue
        if _denied(view.group):
            continue
        dataset = resolve_dataset(cfg)
        if dataset is None or dataset in _LEGACY_DATASETS:
            continue
        if not hist or max(e.get("step", 0) for e in hist) < MIN_COMPLETED_STEPS:
            continue
        key = (cfg.get("model_name"), dataset, cfg.get("lora_r"))
        found[key] = found.get(key, 0) + 1
    return found


def iter_workloads() -> list[Workload]:
    return list(WORKLOADS)


def find_workload(
    model_name: str,
    dataset: str,
    rank: int,
    data_pipeline_version: str | None = None,
) -> Workload:
    """Look up a declared cell. Raises KeyError on miss.

    `model_name` may be the cfg model id (e.g. 'allenai/OLMo-2-0425-1B') or the
    display name (e.g. 'OLMo-2-1B'). When more than one pipeline is declared
    for the same model/dataset/rank, callers must select one explicitly.
    """
    matches = [
        wl
        for wl in all_workloads()
        if (
            model_name in (wl.model_name, wl.model_display)
            and wl.dataset == dataset
            and wl.rank == rank
            and (
                data_pipeline_version is None
                or wl.data_pipeline_version == data_pipeline_version
            )
        )
    ]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise KeyError(
            "multiple workloads match; specify data_pipeline_version: "
            f"{[wl.data_pipeline_version for wl in matches]!r}"
        )
    raise KeyError(
        "no workload for "
        f"(model={model_name!r}, dataset={dataset!r}, rank={rank}, "
        f"data_pipeline_version={data_pipeline_version!r})"
    )


def workload_runs(wl: Workload, *, logs_root: str | None = None) -> list[tuple[dict, list]]:
    """Discover a pipeline-scoped cell's runs, then filter dataset/deny groups.

    Does NOT dedup — callers dedup by canonical (label, lr) via
    `labeled_completed_runs` / `compare_variants_figure`. `logs_root` defaults to
    the repo's logs/ dir (resolved from this file), so callers in any working
    directory — including notebooks in subdirs — get the right data.
    """
    from lora_playground.loader import load_runs  # lazy: avoid import cycle
    from lora_playground.run_catalog import RunCatalog
    runs = load_runs(
        where={
            "model_name": wl.model_name,
            "lora_r": wl.rank,
            "data_pipeline_version": wl.data_pipeline_version,
            "max_steps": lambda s: isinstance(s, int) and s >= wl.min_completed_steps,
        },
        catalog=RunCatalog.discover(logs_root or DEFAULT_LOGS_ROOT,
                                    include_adhoc=LEADERBOARD_INCLUDES_ADHOC),
        warn_cross_commit=False,
        quiet=True,
    )
    return [(c, h) for c, h in runs
            if resolve_dataset(c) == wl.dataset and not _denied(c.get("log_group"))]


def workload_records(
    wl: Workload,
    *,
    logs_root: str | None = None,
    catalog=None,
) -> tuple:
    """Records-native cell discovery with explicit lineage resolution.

    This is the primary input for new comparison/rendering consumers.  The
    tuple-returning :func:`workload_runs` remains the legacy notebook facade
    until label/default parity has been audited cell by cell.
    """
    from lora_playground.run_catalog import RunCatalog, load_records
    from lora_playground.run_records import run_view

    if catalog is None:
        catalog = RunCatalog.discover(logs_root or DEFAULT_LOGS_ROOT,
                                      include_adhoc=LEADERBOARD_INCLUDES_ADHOC)
    records = load_records(
        equals={
            "model_name": wl.model_name,
            "lora_r": wl.rank,
            "data_pipeline_version": wl.data_pipeline_version,
        },
        catalog=catalog,
    )
    selected = []
    for index, record in enumerate(records):
        view = run_view(record, index)
        max_steps = view.semantic_config.get("max_steps")
        if not isinstance(max_steps, int) or max_steps < wl.min_completed_steps:
            continue
        if resolve_record_dataset(view, index) != wl.dataset:
            continue
        if _denied(view.group):
            continue
        selected.append(record)
    return tuple(selected)
