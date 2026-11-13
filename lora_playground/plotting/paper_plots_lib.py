"""Definitions behind ``paper/paper_plots.ipynb``.

Everything the notebook needs -- arm predicates, the per-cell run cache, and the panel
functions -- lives here rather than in notebook cells, for one concrete reason: a
definition in a notebook cell only exists in the kernel that executed THAT cell. Editing
it on disk does nothing until the right cell is re-run, and the definitions used to be
spread across cells 1, 33, 35 and 47, so "which cell do I re-run" had no obvious answer.
That cost real time: a fix to ``NOPRODUCT`` sat on disk while the notebook kept raising
the error it fixed.

Import it as a MODULE and reach through it::

    import lora_playground.plotting.paper_plots_lib as P

    P.precond_panel(256)

Keep one module generation for the kernel lifetime. Restart the kernel after
editing plotting code so cached records and their classes cannot come from
different imports.

Reviewed panels resolve checked-in stable-ID views. Panels whose historical
semantics are not yet sealed retain the existing ``arms.py`` compatibility path;
that path is isolated and does not manufacture publication identities.
"""
from __future__ import annotations

import math
from contextlib import contextmanager
from pathlib import Path

import matplotlib.pyplot as plt

from lora_playground.leaderboard import (
    leaderboard_rows_from_comparison,
    speedup_from_frac,
)
from lora_playground.comparison import VariantSpec, build_comparison
from lora_playground.loader import (
    load_runs,
    logged_field_predicate,
    logs_signature,
)
from lora_playground.plotting.labels import (
    canonical_arm_label,
    canonical_colors,
)
from lora_playground.plotting.paper_style import resolve_paper_styles
from lora_playground.plotting.render import render_comparison
from lora_playground.plotting.style import NOTEBOOK_RCPARAMS
from lora_playground.plotting.traces import (
    Trace,
    TracePanel,
    trace_figure,
    two_key_legend,
)
from lora_playground.publication_paper import (
    publication_view_panel,
    publication_workload_view_panel,
)
from lora_playground.plotting.paper_view_semantics import (
    FACTORWISE_SLOT_PRECONDS,
    project_paper_precond_cohort,
)
from lora_playground.run_catalog import RunCatalog
from lora_playground.run_records import run_view
from lora_playground.run_schema import MEASUREMENT_SEMANTICS_REVISION
from lora_playground.workloads import find_workload, resolve_dataset

# File-relative, matching paper_figs.py:38 (same depth: plotting/ -> lora_playground/
# -> repo root). This used to walk up from Path.cwd() with a bare `next()` and no
# default, so importing from outside the repo raised StopIteration with an EMPTY
# message -- which is how executing a copy of paper_plots.ipynb from /tmp turned into
# 27 cascading NameErrors with nothing naming the cause. ROOT is a property of where
# this file lives, not of where the kernel was started.
ROOT = Path(__file__).resolve().parents[2]

# AdamW noise floor at packed_v1, r=16/r=64 (see the repo CLAUDE.md anchors). Deltas in
# the summary tables are quoted in units of this.
SIGMA = 0.0017

# The canonical run length every paper cell is read at. Named because three places
# ask "did this run finish": _figure's max_steps, the in-flight notice, and _max_step.
HORIZON = 9000

# --------------------------------------------------------------------------------------
# Arm predicates
# --------------------------------------------------------------------------------------
# Arm predicates come from `arms.py`, which derives them from `OptimizerConfig`:
# `arm()` pins EVERY config field to its default and takes overrides only for the
# fields an arm genuinely differs on. The hand-typed dicts that used to live here
# were allowlists of 4-14 fields, so any field they did not mention was
# unconstrained -- which is how the `e2_beta2_nomsign` sweep (5 curvature_beta
# values on kl-diag-lora) joined AVGLOSS and raised LabelCollisionError out of
# derivation_ablation_panel. arms.AVGLOSS pins 76 fields including
# curvature_beta, so a new sweep that sets a new flag falls OUT of the old arm
# and renders empty (loud) instead of merging into it (silent).
#
# This is the consolidation this module's docstring asked for. Names are
# re-exported so every caller and notebook cell keeps working unchanged.
from . import arms as _arms  # noqa: E402
from .arms import (  # noqa: F401,E402
    field_matches, pred_matches, variant_key_fn,
    ADAMW, AVGLOSS, DOUBLE, FLATOUT, HALFPOW, IMUON, LORARITE, MUON, NAIVEMAG,
    NOMAG, NOPRODUCT, NOSHAMPOO, ONESIDED, ONESIDED_DIAG, PROTO, PROTO_DIAG,
)

# The E1 cell set (paper/e1_coverage_fill.md), as an ORDER over the workload
# registry rather than a second list of experiments.
#
# `lora_playground.workloads` calls itself the single source of truth for
# (model, dataset, rank) cells and discovers them by predicate. This list used to
# retype 13 of them, and the two had already drifted in BOTH directions: r16 was
# here but absent from the registry (while r32/64/128/256 were all declared), and
# the registry carried OLMo openmath r64 and Qwen3-0.6B openwebmath r64 that
# never appear in a panel. So the leaderboard and the paper panels disagreed
# about which experiments exist, with no way to tell a deliberate omission from
# an oversight.
#
# Now only the ORDER and the panel captions live here, because `panel_n(i)`
# indexes this list and every notebook cell is written as `P.panel_n(3)` -- a
# reordering would silently repoint every figure. Existence comes from the
# registry: `_cell_from_registry` raises on a key the registry does not declare,
# so adding a panel for an undeclared cell fails loudly instead of rendering a
# figure the leaderboard does not know about. Cells the registry declares but
# that no panel shows are listed in `CELLS_NOT_PANELLED` with a reason.
_CELLS_ORDER = [
    ("OLMo-2-1B",      "opc",      256),
    ("Qwen2.5-1.5B",   "opc",      256),
    ("Llama-3.2-1B",   "opc",      256),
    ("Meta-Llama-3-8B", "opc",     256),
    ("Qwen2.5-1.5B",   "bengali",  256),
    ("OLMo-2-1B",      "openmath", 256),
    ("Qwen2.5-1.5B",   "openmath", 256),
    ("Meta-Llama-3-8B", "openmath", 256),
    ("Llama-3.2-1B",   "openmath",  16),
    ("Llama-3.2-1B",   "openmath",  32),
    ("Llama-3.2-1B",   "openmath",  64),
    ("Llama-3.2-1B",   "openmath", 128),
    ("Llama-3.2-1B",   "openmath", 256),
]

# Registry cells with no panel, and why. A key here that the registry does not
# declare, or a registry cell in neither this dict nor `_CELLS_ORDER`, is a test
# failure -- that is what keeps "not shown" distinguishable from "forgotten".
# Reasons bound once: three cells shared one string and two shared another, so
# editing one copy could silently leave its siblings saying something else.
_ONE_RANK_LADDER = "rank ladder is run on Llama-3.2-1B/openmath only"
_NOT_E1_CORPUS = "tulu3 is not an E1 corpus"
CELLS_NOT_PANELLED = {
    ("OLMo-2-1B", "opc", 64): _ONE_RANK_LADDER,
    ("OLMo-2-1B", "openmath", 64): _ONE_RANK_LADDER,
    ("Llama-3.2-1B", "opc", 64): _ONE_RANK_LADDER,
    ("OLMo-2-1B", "tulu3", 64): _NOT_E1_CORPUS,
    ("OLMo-2-1B", "tulu3", 256): _NOT_E1_CORPUS,
    ("Qwen3-0.6B", "openwebmath", 64):
        "continued pretraining (all-token loss), not instruction tuning",
}


# Panel caption overrides, where the registry's `model_display` is not the name
# the paper uses. The registry spells the 8B model "Meta-Llama-3-8B" so its
# `label` property yields "Meta/..." and does not collide with Llama-3.2-1B's
# "Llama/..." cross-setting key; the manuscript and this project's CLAUDE.md both
# say "Llama-3-8B". Keep the registry's disambiguation and the paper's name.
_CAPTION_MODEL = {"Meta-Llama-3-8B": "Llama-3-8B"}


def _cell_from_registry(model_display, dataset, rank):
    """One `CELLS` entry, with existence checked against the workload registry."""
    wl = find_workload(model_display, dataset, rank)   # raises KeyError on a miss
    name = _CAPTION_MODEL.get(wl.model_display, wl.model_display)
    return (f"{name} {wl.dataset} r{wl.rank}", wl.model_name, wl.dataset, wl.rank)


CELLS = [_cell_from_registry(*key) for key in _CELLS_ORDER]

# --------------------------------------------------------------------------------------
# Per-cell run cache
# --------------------------------------------------------------------------------------
# One narrow load_runs per cell, memoised. A full-tree load_runs costs ~21s; a
# load_runs(where=<one cell>) is far cheaper because the narrow `where` skips parsing the
# runs that cannot match. So a single up-front snapshot is the wrong trade -- it is fixed
# at kernel start and cannot see a sweep that is still running.
_RUNS_CACHE: dict[str, tuple] = {}   # where-fingerprint -> (logs signature, runs)
_CATALOG_SNAPSHOT: tuple[str, RunCatalog] | None = None
_NOTEBOOK_SIGNATURE: str | None = None


def _fingerprint(v):
    """Identify a `where` value for the memo key.

    A callable's qualname alone does NOT identify it: panel()'s data_dir filter is an
    inline ``lambda d, k=key: k in str(d)``, so every panel's lambda has qualname
    '<lambda>' and they all collided -- OLMo-openmath silently reused OLMo-opc's runs and
    drew an empty panel. The bound value lives in __defaults__ (or __closure__ for a
    closed-over variable), so include both.
    """
    if callable(v):
        cache_key = getattr(v, "cache_key", None)
        if cache_key is not None:
            return ("logged-field-predicate", cache_key)
        return ("call", getattr(v, "__qualname__", ""),
                repr(getattr(v, "__defaults__", None)),
                repr(tuple(c.cell_contents for c in (getattr(v, "__closure__", None) or ()))))
    return repr(v)


def cell_runs(where, refresh=False):
    """Runs for one cell, memoised per distinct `where` AND per logs/ signature.

    The memo self-invalidates: `loader.logs_signature` fingerprints every
    manifest and log file's (mtime, size), so a sweep that has advanced since
    the last call produces a different key and the cell re-reads. Nothing has to
    be remembered by the reader.

    This was previously memoised on `where` alone, for the kernel's life. That is
    correct for a finished tree and silently wrong for a live one: a panel run
    while a sweep was at step 8750 kept reporting 8750 after the sweep hit 9000,
    so a completed arm went on being announced as in flight and stayed out of the
    loss-vs-lr panel and the summary table.

    The reason it was not wired this way -- "an unconditional refresh makes every
    panel pay the full query again" -- does not apply to a signature check.
    Measured on this tree: logs_signature 0.21 s warm (0.86 s cold) against
    5.26 s for one cell's load_runs, i.e. 4%. The full query is still paid only
    when the tree has actually moved.

    `refresh=True` forces a re-read regardless; `clear_runs_cache()` drops the
    memo entirely. Neither should now be needed in normal use.
    """
    if not (ROOT / "logs").is_dir():
        raise RuntimeError(
            "paper panels need the live logs/ tree"
        )
    global _CATALOG_SNAPSHOT
    sig = _logs_signature_now()
    key = repr(sorted((k, _fingerprint(v)) for k, v in where.items()))
    cached = _RUNS_CACHE.get(key)
    if cached is not None and cached[0] == sig and not refresh:
        return cached[1]
    catalog = _catalog_for_signature(sig)
    runs = load_runs(
        where=where,
        catalog=catalog,
        warn_cross_commit=False,
        quiet=True,
    )
    _RUNS_CACHE[key] = (sig, runs)
    return runs


def clear_runs_cache():
    """Drop the memo so the next panel re-reads from disk."""
    global _CATALOG_SNAPSHOT, _NOTEBOOK_SIGNATURE
    _RUNS_CACHE.clear()
    _CATALOG_SNAPSHOT = None
    _NOTEBOOK_SIGNATURE = None
    _SIG_HOLD.clear()


def _catalog_for_signature(signature: str) -> RunCatalog:
    """Reuse one parsed catalog while the recorded log tree is unchanged."""
    global _CATALOG_SNAPSHOT
    if _CATALOG_SNAPSHOT is None or _CATALOG_SNAPSHOT[0] != signature:
        _CATALOG_SNAPSHOT = (
            signature, RunCatalog.discover(ROOT / "logs")
        )
    return _CATALOG_SNAPSHOT[1]


# One `logs/` signature per panel, not one per `cell_runs` call.
#
# `cell_runs` stats the whole tree BEFORE its memo lookup, so even a memo HIT
# paid a full scan -- measured 197.8 ms warm over 2497 log files, and ~4x that
# cold. `_figure` calls `cell_runs` 9-11 times (once per arm in `has`, again per
# arm in `_max_step`, plus `prefetched_runs`, `speedup_table` and
# `coverage_report`), so the same unchanged tree was rescanned ten times per
# figure: `precond_panel(256)` measured 2.274 s, of which 0.046 s was the work.
# Across the notebook's 23 `_figure` calls that is seconds of pure stat().
#
# Nine snapshots inside one figure buy no freshness either -- if the tree really
# did move mid-panel, mixing snapshots across arms is WORSE than holding one,
# because the loss-vs-lr panel and the speedup table would then disagree about
# which runs exist. So the hold is a correctness improvement as well as a speed
# one. It lasts exactly one `_figure`; anything outside that scope re-stats.
_SIG_HOLD: dict[str, str] = {}


def _logs_signature_now() -> str:
    if _NOTEBOOK_SIGNATURE is not None:
        return _NOTEBOOK_SIGNATURE
    if "sig" not in _SIG_HOLD:
        return logs_signature(str(ROOT / "logs"))
    return _SIG_HOLD["sig"]


@contextmanager
def _held_logs_signature():
    """Freeze the tree signature for the duration of one panel."""
    if _NOTEBOOK_SIGNATURE is not None:
        yield
        return
    outer = "sig" in _SIG_HOLD
    if not outer:
        _SIG_HOLD["sig"] = logs_signature(str(ROOT / "logs"))
    try:
        yield
    finally:
        if not outer:
            _SIG_HOLD.pop("sig", None)


def begin_notebook_snapshot(*, refresh: bool = False) -> str:
    """Hold one physical log-tree snapshot across all notebook cells.

    A paper render must not mix cells from different moments merely because an
    unrelated sweep appended to ``logs/`` between cells.  Calling this from the
    setup cell also avoids rescanning and rebuilding the entire catalog on each
    such append.  Pass ``refresh=True`` when rerunning the setup cell to pick up
    newly completed runs deliberately.
    """
    global _CATALOG_SNAPSHOT, _NOTEBOOK_SIGNATURE
    if _NOTEBOOK_SIGNATURE is None or refresh:
        signature = logs_signature(str(ROOT / "logs"))
        if signature != _NOTEBOOK_SIGNATURE:
            _RUNS_CACHE.clear()
            if (
                _CATALOG_SNAPSHOT is not None
                and _CATALOG_SNAPSHOT[0] != signature
            ):
                _CATALOG_SNAPSHOT = None
        _NOTEBOOK_SIGNATURE = signature
    return _NOTEBOOK_SIGNATURE


def end_notebook_snapshot() -> None:
    """Return panel calls to per-call live-tree freshness checks."""
    global _NOTEBOOK_SIGNATURE
    _NOTEBOOK_SIGNATURE = None


def _dataset_predicate(key):
    return logged_field_predicate(
        lambda data_dir, dataset=key: (
            resolve_dataset({"data_dir": data_dir}) == dataset
        ),
        cache_key=f"dataset={key}",
    )



def cell(model, data_key, rank):
    """common_where for one (model, corpus, rank) cell."""
    return dict(
        model_name=model,
        lora_r=rank,
        data_dir=_dataset_predicate(data_key),
    )


def _canonical_variant_key(common, arms):
    """Map recorded configs to editorial labels through the canonical labeler.

    Historical logs legitimately omit flags added after they ran.  The old
    arm predicates pin today's full CLI surface and therefore cannot classify
    those records.  Canonical labels already define the repository-wide
    compatibility semantics for absent default-valued fields; derive the
    editorial lookup from the arm declarations once instead of reconstructing
    config data.
    """
    by_canonical = {}
    for editorial_label, predicate in arms.items():
        optimizer = predicate["optimizer"]
        optimizers = (
            optimizer
            if isinstance(optimizer, (list, set, tuple, frozenset))
            else (optimizer,)
        )
        for optimizer_name in optimizers:
            label = canonical_arm_label({**predicate, "optimizer": optimizer_name})
            if label is None:
                continue
            previous = by_canonical.setdefault(label, editorial_label)
            if previous != editorial_label:
                raise ValueError(
                    f"canonical variant {label!r} maps to both "
                    f"{previous!r} and {editorial_label!r}"
                )

    # The canonical label carries no schedule, so a cosine run of an arm's
    # configuration would otherwise join that arm's (constant) series.
    schedules = {p.get("lr_scheduler_type", "constant") for p in arms.values()}

    def variant_key(cfg):
        if not pred_matches(cfg, common):
            return None
        if cfg.get("lr_scheduler_type", "constant") not in schedules:
            return None
        return by_canonical.get(canonical_arm_label(cfg))

    return variant_key


_UNPINNED_MEASUREMENT_REVISION = object()


def _render_panel_comparison(
    comparison,
    *,
    reference_id,
    target_id,
    target_label,
    suptitle,
    horizon,
):
    """Render an already-built comparison without crossing a loader adapter."""
    specs = tuple(comparison.variants)
    style_tokens = {
        spec.id: spec.style_key or spec.label
        for spec in specs
    }
    styles_by_token = resolve_paper_styles(style_tokens.values())
    colors = {
        spec.id: styles_by_token[style_tokens[spec.id]]["color"]
        for spec in specs
    }
    markers = {
        spec.id: styles_by_token[style_tokens[spec.id]]["marker"]
        for spec in specs
    }
    # Standard comparison panels have their own stable visual contract. Import
    # order and long-lived notebook state must not restyle later panels.
    with plt.rc_context(NOTEBOOK_RCPARAMS):
        _fig, _table, summary = render_comparison(
            comparison,
            reference_id=reference_id,
            target_id=target_id,
            colors=colors,
            markers=markers,
            sigma_ref=SIGMA,
            horizon=horizon,
            show_partials=True,
            suptitle=suptitle,
        )
    plt.show()

    if target_id is None:
        print("no speedup table: this panel declares no speed target.")
        return summary

    rows, target = leaderboard_rows_from_comparison(
        comparison,
        horizon=horizon,
        baseline_id=target_id,
    )
    for row in rows:
        row["speedup"] = speedup_from_frac(row["frac_best_lr"])
        row["speedup_lr_avg"] = speedup_from_frac(row["frac_lr_avg"])
    rows.sort(key=lambda row: (
        math.inf if math.isnan(row["speedup"]) else -row["speedup"]
    ))
    print(_speedup_text(rows, target, target_label, horizon))
    return summary


def _archive_figure(view_id, suptitle=None):
    """Render one reviewed stable-ID view from the sealed archive."""
    panel = publication_view_panel(view_id)
    comparison = panel.comparison
    if panel.reference_id is None or panel.horizon is None:
        raise ValueError(f"publication view {view_id!r} has no rendering roles")
    labels_by_id = {spec.id: spec.label for spec in comparison.variants}
    target_label = (
        labels_by_id[panel.target_id] if panel.target_id is not None else None
    )
    summary = _render_panel_comparison(
        comparison,
        reference_id=panel.reference_id,
        target_id=panel.target_id,
        target_label=target_label,
        suptitle=suptitle or panel.title,
        horizon=panel.horizon,
    )
    if comparison.unmatched_run_ids:
        print(
            f"{len(comparison.unmatched_run_ids)} archived runs in this cell "
            "belong to other sealed publication variants."
        )
    return summary


def _sealed_figure(view_id, rank, suptitle, *, sealed_rank=256):
    """Render a sealed view, refusing any rank it was not sealed at.

    A sealed view names the exact reviewed runs, so there is nothing here that
    could widen it to another rank -- the panel has to say no. Four panels each
    wrote that refusal out longhand, with the rank spelled once in the guard and
    again in the message.
    """
    if rank != sealed_rank:
        raise ValueError(f"{view_id} is sealed only for rank {sealed_rank}")
    return _archive_figure(view_id, suptitle)


def _arm_branch(predicate):
    """The `precond` branch an arm selects, or None if it selects no branch.

    Reads the arm's own pin, falling back to the branch the optimizer's spec
    implies (`optim_specs.resolved_precond`). An arm may pin `optimizer` with a
    tuple of equivalent names, so one is sampled -- they resolve to the same
    branch by construction, which `arms.NOPRODUCT`'s comment states.
    """
    from lora_playground.optim_specs import resolved_precond

    pinned = predicate.get("precond")
    if isinstance(pinned, str):
        return pinned
    optimizer = predicate.get("optimizer")
    if isinstance(optimizer, (list, tuple, set, frozenset)):
        optimizer = sorted(optimizer)[0] if optimizer else None
    if not isinstance(optimizer, str):
        return None
    return resolved_precond({
        **{k: v for k, v in predicate.items() if k != "precond"},
        "optimizer": optimizer,
    })


def _default_slot_view(arms):
    """The factorwise-slot cohort view these arms need, or None.

    An arm on the factorwise branch is subject to the slot fix, so its cohort
    must be projected or pre-fix runs supply the arm. Arms that touch no
    factorwise branch need no projection.

    Returns the ORDINARY view. `_records_figure` escalates to the matched view
    when the data requires it, because which view is needed is a fact about the
    runs on disk rather than about the arms: the same three-branch arms dict
    needs `precond` on Llama-3.2-1B/openmath (one revision per arm) and
    `precond_matched` on Qwen2.5-1.5B (product carries pre-fix runs too). An
    author cannot know that in advance, and getting it wrong surfaces as a
    SemanticRevisionConflictError from deep inside `comparison`.
    """
    branches = {_arm_branch(predicate) for predicate in arms.values()}
    return "precond" if branches & FACTORWISE_SLOT_PRECONDS else None


def _arm_revision_spread(records, arms):
    """{arm label: number of distinct semantic revisions} for these records."""
    from collections import defaultdict

    variant_key = _canonical_variant_key({}, arms)
    seen = defaultdict(set)
    for index, record in enumerate(records):
        cfg = run_view(record, index).semantic_config
        label = variant_key(cfg)
        if label is None:
            continue
        seen[label].add((
            cfg.get("optimizer_impl_revision"),
            cfg.get("measurement_semantics_revision"),
            cfg.get("data_pipeline_version"),
        ))
    return {label: len(revisions) for label, revisions in seen.items()}


_DERIVE = object()


def _records_figure(arms, workload, ref_label, suptitle, *,
                    target_label=_DERIVE, semantic_view=_DERIVE,
                    measurement_semantics_revision=_DERIVE):
    """Render one live workload without converting records back to tuples.

    `target_label`, `semantic_view` and the revision pin all DERIVE from the
    arms and the records by default, so declaring a panel is declaring its arms
    and its title. Each was a separate thing an author had to know, and each
    failed deep rather than at the call site: a missing `semantic_view` let
    pre-fix runs supply a factorwise arm, a wrong one raised
    SemanticRevisionConflictError out of `comparison`, and a `target_label`
    naming an arm with no completed run raised UncertifiedBaselineError. Pass a
    value explicitly only to override a derivation (`precond_beta2` is its own
    sealed view and cannot be derived from the branches).
    """
    with _held_logs_signature():
        from lora_playground.workloads import workload_records

        if target_label is _DERIVE:
            # The baseline is the arm named as one, when the panel declares it.
            target_label = "AdamW" if "AdamW" in arms else None
        if semantic_view is _DERIVE:
            semantic_view = _default_slot_view(arms)

        records = workload_records(
            workload,
            catalog=_catalog_for_signature(_logs_signature_now()),
        )
        excluded = ()
        if semantic_view is not None:
            records, excluded = project_paper_precond_cohort(
                records,
                view_id=semantic_view,
            )
            # Escalate when the ordinary view still leaves an arm straddling two
            # revisions. `comparison` refuses that, and the author has no way to
            # predict it: it depends on which runs exist for this workload.
            if semantic_view == "precond" and any(
                n > 1 for n in _arm_revision_spread(records, arms).values()
            ):
                records, excluded = project_paper_precond_cohort(
                    workload_records(
                        workload,
                        catalog=_catalog_for_signature(_logs_signature_now()),
                    ),
                    view_id="precond_matched",
                )
                semantic_view = "precond_matched"
        if measurement_semantics_revision is _DERIVE:
            # The matched view's whole point is one revision across the compared
            # branches, so it pins; the ordinary view does not.
            measurement_semantics_revision = (
                MEASUREMENT_SEMANTICS_REVISION
                if semantic_view == "precond_matched"
                else _UNPINNED_MEASUREMENT_REVISION
            )
        if measurement_semantics_revision is not _UNPINNED_MEASUREMENT_REVISION:
            # The pin keeps the COMPARED branches on one measurement revision.
            # A run with no `precond` branch is not one of them -- it is the
            # scale the branches are read against -- so pinning it buys nothing
            # and only removes it: every AdamW run in the Qwen matched cells
            # predates the field, so the baseline vanished from panels whose
            # question is which branch fills the r x r slots. Exemption is
            # derived from `effective_precond` returning None (outside the
            # CurvatureWhitenLoRA family), not from the optimizer's name.
            from lora_playground.plotting.paper_view_semantics import (
                effective_precond,
            )

            def _revision_ok(record, index):
                cfg = run_view(record, index).semantic_config
                if effective_precond(cfg) is None:
                    return True
                return cfg.get("measurement_semantics_revision") == \
                    measurement_semantics_revision

            records = tuple(
                record for index, record in enumerate(records)
                if _revision_ok(record, index)
            )
        variant_key = _canonical_variant_key({}, arms)
        if semantic_view is None and any(
            n > 1 for n in _arm_revision_spread(records, arms).values()
        ):
            # No slot view applies, yet an arm still straddles two revisions:
            # later probe/rebuttal runs of the protagonist carry
            # CurvatureWhitenLoRA.IMPLEMENTATION_REVISION 2 (a factorwise-slot
            # change) beside the paper's revision-1 grid, and `comparison`
            # refuses the mix. Keep each arm's OLDEST revision -- the cohort the
            # other arms were run against -- and say what was dropped.
            def _rev(record, index):
                cfg = run_view(record, index).semantic_config
                return (cfg.get("optimizer_impl_revision") or 1,
                        cfg.get("measurement_semantics_revision") or 1)

            oldest = {}
            for index, record in enumerate(records):
                label = variant_key(run_view(record, index).semantic_config)
                if label is not None:
                    oldest[label] = min(oldest.get(label, (9, 9)), _rev(record, index))
            kept, dropped = [], {}
            for index, record in enumerate(records):
                label = variant_key(run_view(record, index).semantic_config)
                if label is None or _rev(record, index) == oldest[label]:
                    kept.append(record)
                else:
                    dropped[label] = dropped.get(label, 0) + 1
            records = tuple(kept)
            print("kept each arm's oldest revision; dropped:",
                  ", ".join(f"{n} {label}" for label, n in dropped.items()))
        specs = tuple(
            VariantSpec(
                id=label,
                label=label,
                style_key=label,
                predicate=(
                    lambda cfg, expected=label: variant_key(cfg) == expected
                ),
            )
            for label in arms
        )
        comparison = build_comparison(records, specs, horizon=workload.horizon)
        missing = [
            spec.label for spec in specs
            if comparison.best_completed[spec.id] is None
            and comparison.best_partial[spec.id] is None
        ]
        if missing:
            print("no data yet (omitted):", ", ".join(missing))
        if ref_label in missing:
            raise ValueError(
                f"{workload.label} has no recorded reference arm {ref_label!r}"
            )
        # A speed target only exists if its arm resolved a completed run. The
        # panel used to demand one whenever the arm was DECLARED, so a cell
        # that simply has no baseline on disk raised UncertifiedBaselineError
        # out of `leaderboard_rows_from_comparison` instead of drawing the
        # comparison it does have -- Qwen2.5/openmath/r16 records no AdamW run
        # at any revision. Absence is a note, not an error.
        has_target = (
            target_label in arms
            and target_label not in missing
            and comparison.best_completed.get(target_label) is not None
        )
        if target_label in arms and not has_target:
            print(f"no speed target: {target_label} has no completed run in "
                  f"{workload.label}.")
        summary = _render_panel_comparison(
            comparison,
            reference_id=ref_label,
            target_id=(target_label if has_target else None),
            target_label=target_label,
            suptitle=suptitle,
            horizon=workload.horizon,
        )
        if excluded:
            reasons = sorted({decision.reason for _run, decision in excluded})
            print(
                f"{len(excluded)} run(s) excluded by {semantic_view!r} "
                f"semantic cohort: {'; '.join(reasons)}"
            )
        return summary


def _fmt_x(v):
    return "—" if v is None or math.isnan(v) else f"{v:.2f}x"


def _speedup_text(rows, target, baseline_label, horizon=HORIZON):
    if math.isnan(target):
        return (f"speed target is NaN: no completed {baseline_label} run in this "
                f"cell. Check that the {baseline_label} arm's pinned fields admit "
                f"the runs that exist (`arms.ADAMW` pinning `cw_nesterov=True` "
                f"left 5 of the 13 CELLS with no baseline at all).")
    w = max(len(r["variant"]) for r in rows)
    head = (f"speedup vs {baseline_label} (target {target:.4f}, horizon {horizon})\n"
            f"  {'arm':<{w}}  {'best eta':>9}  {'final':>7}  {'speedup':>8}"
            f"  {'lr-avg':>7}  n_lr")
    body = [f"  {r['variant']:<{w}}  {r['best_lr']:>9g}  {r['final_at_best']:>7.4f}"
            f"  {_fmt_x(r['speedup']):>8}  {_fmt_x(r['speedup_lr_avg']):>7}"
            f"  {r['n_lrs']}" for r in rows]
    return "\n".join([head, *body])


# --------------------------------------------------------------------------------------
# Panels
# --------------------------------------------------------------------------------------
def panel(name, model, key, rank):
    """Archived primary optimizer comparison at one declared workload."""
    workload = find_workload(model, key, rank)
    archived = publication_workload_view_panel(
        "paper.e1_comparison.all_workloads.v1",
        workload,
    )
    return _render_panel_comparison(
        archived.comparison,
        reference_id=archived.reference_id,
        target_id=archived.target_id,
        target_label="AdamW",
        suptitle=name,
        horizon=workload.horizon,
    )


def panel_n(i):
    """Panel for CELLS[i] -- so a notebook cell is one short line."""
    return panel(*CELLS[i])


def rank_lr_panel(
    ranks=(16, 32, 64, 128, 256),
    *,
    model="meta-llama/Llama-3.2-1B",
    data_key="openmath",
    model_label="Llama-3.2-1B",
):
    """Compatibility name for the canonical publication rank figure."""
    if model != "meta-llama/Llama-3.2-1B" or data_key != "openmath":
        raise ValueError("the publication rank figure is defined for Llama/openmath")
    from lora_playground.plotting.paper_figs import fig3
    from lora_playground.plotting.style import apply_notebook_style

    # paper_figs installs manuscript-sized rcParams when imported. Restore the
    # intentional notebook style before drawing, and do not overwrite the
    # manuscript's checked-in figure as a side effect of viewing this panel.
    apply_notebook_style()
    fig = fig3(ranks=tuple(ranks), figsize=(13, 6.0), save=False)
    plt.show()
    return fig


def ablation_panel(rank=256):
    """E2 leave-one-out at one rank: the sealed runs behind the paper's Figure 2.

    The live-records path pooled every later PoLoRA run of the same canonical
    configuration (probe and rebuttal groups at optimizer_impl_revision 2) with
    the paper's revision-1 runs, and `build_comparison` refused the mix."""
    return _sealed_figure(
        "paper.fig2_ablation.v1",
        rank,
        f"Component ablation — Llama-3.2-1B openmath, r={rank}",
    )


def derivation_ablation_panel(rank=256):
    """Which derivation premise carries the method: the matrix sign, or the
    exponent the metric is applied at."""
    workload = find_workload("meta-llama/Llama-3.2-1B", "openmath", rank)
    return _records_figure(
        _arms.DERIVATION_ARMS,
        workload,
        _arms.POLORA_LABEL,
        "Matrix sign and metric exponent — "
        f"Llama-3.2-1B openmath, r={rank}",
    )


def precond_panel(rank=256, model="meta-llama/Llama-3.2-1B",
                  data_key="openmath", model_label="Llama-3.2-1B",
                  trusted_only=False, matched_revision=False):
    """The four `precond` branches: what fills (C_B, C_A). All four share one
    (P, Q), the same p, q updates and the same rho rule.

    Parameterized by cell so the same comparison can be read at another rank
    (C_B and C_A are r x r, so the slot has less to offer as r falls) or on
    another architecture, without a second copy of the figure.

    Cohort membership comes from recorded run semantics. The shared paper-view
    projection excludes pre-fix or unknown factorwise-slot implementations.
    """
    workload = find_workload(model, data_key, rank)
    return _records_figure(
        # AdamW stays in the matched view. It was dropped here on the grounds
        # that its unversioned historical runs should not be mixed into a
        # matched cohort, but the cohort exists to make the three `precond`
        # branches comparable and the factorwise-slot fix cannot touch an
        # optimizer with no such branch -- so dropping it removed the scale the
        # branches are read against and left the panel with no baseline.
        dict(_arms.PRECOND_ARMS),
        workload,
        _arms.PRECOND_PRODUCT_LABEL,
        rf"What fills $C_B$ and $C_A$ — {model_label} {data_key}, $r={rank}$",
        # `matched_revision` now only FORCES the matched cohort; leaving it
        # false derives the ordinary view and escalates if the data needs it.
        semantic_view=("precond_matched" if matched_revision else _DERIVE),
    )


def msign_panel(rank=256):
    """The `msign` axis at both ends of `precond`: can the matrix sign be replaced
    by its diagonal (rownorm / colnorm) with the slot present, and with it gone?"""
    return _sealed_figure(
        "paper.msign.v1", rank,
        "Diagonal matrix sign — Llama-3.2-1B openmath, $r=256$",
    )


def magnitude_rule_panel(rank=256):
    """Naive rho = eta against the PoLoRA rule rho = eta/(smax(A)+smax(B))."""
    return _sealed_figure(
        "paper.magnitude_rule.v1", rank,
        "Magnitude rule — naive vs. PoLoRA — "
        "Llama-3.2-1B openmath, $r=256$",
    )


def beta2_panel(rank=256):
    """Protagonist curvature_beta grid: the EMA horizon of the P, Q metric."""
    return _sealed_figure(
        "paper.polora_beta2.v1", rank,
        "PoLoRA $\\beta_2$ sweep — Llama-3.2-1B openmath, $r=256$",
    )


def precond_beta2_panel(rank=16):
    """Is factorwise's deficit at small r the cost of whitening by a NOISY estimate?

    `factorwise` fills the r x r slot with `P_A`, an EMA of the factor's own
    gradients; `one-sided` fills it with `I_r`. An EMA over
    n_eff = 1/(1-curvature_beta) samples is anisotropic EVEN WHEN THE TRUE
    CURVATURE IS ISOTROPIC, so whitening by it perturbs the update along
    directions the problem does not have. `I_r` has zero estimation variance and
    cannot make that error; it only forgoes whatever real anisotropy exists.

    Anisotropy here means 1 - stable_rank(M)/r, where stable_rank = sum(lambda) /
    max(lambda) of the r x r Gram: 0 is perfectly isotropic. Feeding the EMA
    gradients whose TRUE second moment is exactly I measures the noise floor --
    0.098 / 0.126 / 0.125 at r = 16 / 64 / 256, flat in rank because the EMA
    window does not depend on r -- against the real anisotropy of the factor's
    own Gram, 0.195 / 0.338 / 0.447, which grows. At r=16 there is only 2.0x as
    much real structure as the estimator manufactures from noise, against 3.6x at
    r=256.

    Every compared arm has completed 9000-step records. Older 2000-step
    beta2=0.999 records remain on disk as physical history, but the comparison
    builder classifies them as partial at this workload's 9000-step horizon and
    selects the completed replacements. AdamW is dropped from the
    final-loss-vs-lr panel because its grid runs 1e-4..1e-3 against the polar
    arms' 1e-2..1e-1; including it stretches the log-x axis over three decades
    and squeezes every compared arm's minimum into one corner. It stays on the
    trajectory panel, where it is the scale the others are read against.

    The one-sided arms are the CONTROL, not padding: `curvature_beta` drives four
    EMAs, not one -- P_A/Q_B (factorwise only) at optim.py:2184-2186, 2200-2201,
    and Q/P (BOTH arms) at 2191-2195, 2202-2203. Raising it helps
    everything, so only a gap that shrinks MORE than the one-sided control moves
    isolates the r x r slot.
    """
    workload = find_workload("meta-llama/Llama-3.2-1B", "openmath", rank)
    return _records_figure(
        _arms.PRECOND_BETA2_ARMS,
        workload,
        r"Identity, $\beta_2=0.99$",
        rf"Estimation noise in $C_B$, $C_A$ — "
        rf"$\beta_2$ by what fills them — Llama-3.2-1B openmath, $r={rank}$",
        # Explicit: `precond_beta2` is its own sealed view and is not one of
        # the branch-derived names.
        semantic_view="precond_beta2",
    )


def adamw_beta2_panel(rank=256):
    """AdamW beta2 control -- the negative control for the protagonist beta2 grid."""
    return _sealed_figure(
        "paper.adamw_beta2.v1", rank,
        "AdamW $\\beta_2$ control — Llama-3.2-1B openmath, $r=256$",
    )


# --------------------------------------------------------------------------------------
# Per-step factor-rescaling diagnostics
# --------------------------------------------------------------------------------------
# These read `optim_step` rows, which the leaderboard path deliberately skips
# (`run_catalog.py:337` parses with include_optim_steps=False), so they go
# through `loading.load_optim_step_diagnostics` rather than `cell_runs`. Runs are
# selected by PREDICATE; the notebook cells these replaced listed group names and
# re-implemented log discovery and JSON decoding by hand.

# The protagonist cell these diagnostics were recorded in.
_RESCALE_CELL = dict(
    model_name="meta-llama/Llama-3.2-1B",
    optimizer="kl-diag-polar-lora",
    data_dir=_dataset_predicate("openmath"),
)

_LIVE_CONTROLS = dict(cw_no_diag_curv=lambda v: not v,
                      cw_unpinned=lambda v: not v)


def _diagnostic_fields(panels):
    """Every recorded column ``panels`` reads, plus the step axis.

    Only banded traces ask for ``_min``/``_max``. The loader keeps a step only
    if EVERY requested column is present on it (`loading.py:395`), and a step
    whose per-pair values were all NaN records ``_median`` alone
    (`optim.py:961`) -- so requesting a band nobody draws would silently drop
    those steps from the whole trace.
    """
    return ["step"] + [
        f"{trace.field}_{suffix}"
        for panel in panels for trace in panel.traces
        for suffix in (("median", "min", "max") if trace.band else ("median",))
    ]


def _longest_diagnostic_run(where, panels):
    """The longest per-step diagnostic trace matching `where`, or None."""
    from lora_playground.plotting.loading import load_optim_step_diagnostics

    found = load_optim_step_diagnostics(where, _diagnostic_fields(panels))
    if not found:
        return None
    return max(found.values(), key=lambda arrays: len(arrays["step"]))


def _diagnostic_series(arms, panels, **common):
    """Resolve one diagnostic trace per arm, naming the arms that have none.

    Each arm contributes the fields that distinguish it; ``common`` carries the
    fields every arm shares, so the arms dict never repeats the cell.
    """
    series = {}
    setting = ", ".join(f"{k}={v!r}" for k, v in common.items()
                        if not callable(v))
    for label, where in arms.items():
        arrays = _longest_diagnostic_run(
            {**_RESCALE_CELL, **common, **where}, panels)
        if arrays is None:
            print(f"no per-step diagnostics recorded for {label} ({setting})")
            continue
        series[label] = arrays
    return series


# sigma_ratio is sigma_max(A)/sigma_max(B) aggregated ACROSS LoRA pairs by the
# optimizer (`optim_diagnostics.py:86`). Plotting it rather than dividing the two
# medians matters: the comment at the definition says so in as many words --
# ratio-of-medians is not median-of-ratios -- and this panel used to divide them,
# and in the other orientation, so the two rescaling figures disagreed by a
# reciprocal.
_BY_RANK_PANELS = (
    # Linear, unlike the banded version: the medians span 1.0--2.2, and a log
    # axis under one decade prints "2.2 x 10^0" ticks for no gain.
    TracePanel(r"median $\|A\|_2/\|B\|_2$",
               (Trace("sigma_ratio", band=False),), ref=1.0),
    TracePanel("median balance residual",
               (Trace("balance_resid", band=False),), ylim=(0, 1.05)),
)


def factor_rescaling_by_rank_panel(ranks=(16, 256), lr=0.01):
    """Does the factors' operator-norm balance weaken at small rank?

    Left: the median per-pair ratio sigma_max(A)/sigma_max(B) per step, against
    1. Right: the median BaLoRA balance residual. One curve per rank at a
    matched learning rate, so rank is the only thing that varies.
    """
    series = _diagnostic_series(
        {rf"$r={rank}$": {"lora_r": rank} for rank in ranks},
        _BY_RANK_PANELS, lr=lr, **_LIVE_CONTROLS,
    )
    if not series:
        return
    return trace_figure(
        series, _BY_RANK_PANELS, legend_title=r"LoRA rank $r$",
        suptitle=rf"Factor rescaling by rank — Llama-3.2-1B openmath, "
                 rf"$\eta={lr:g}$",
    )


# The two arms these diagnostics contrast, by the fields that define them
# rather than by sweep name: PoLoRA against the arm with both the curvature
# metric and the magnitude rule removed (`arms.DOUBLE`).
_RESCALE_ARMS = {
    "PoLoRA": _LIVE_CONTROLS,
    r"Neither: $P=Q=I$, $\Delta A=-\eta W_A$": dict(
        cw_no_diag_curv=True, cw_unpinned=True),
}

_RESCALE_PANELS = (
    TracePanel(r"$\|A\|_2/\|B\|_2$ per pair", (Trace("sigma_ratio"),),
               ref=1.0, yscale="log"),
    TracePanel(r"$\|A\|_2$ solid, $\|B\|_2$ dashed",
               (Trace("sigma_max_A"), Trace("sigma_max_B", ls="--"))),
    TracePanel("balance residual", (Trace("balance_resid"),), ref=0.0,
               ylim=(0, 1.05)),
    TracePanel(r"$\|A\|_F$ solid, $\|B\|_F$ dashed",
               (Trace("norm_A", band=False),
                Trace("norm_B", ls="--", band=False))),
)


def factor_rescaling_panel(rank=256):
    """How the two factors' scales evolve, with and without the two controls.

    Four panels, all per-pair medians with min-max bands over the LoRA pairs:
    the operator-norm ratio against 1, the two operator norms, the BaLoRA
    balance residual, and the Frobenius norms. Exploratory -- these fields
    describe the factors' scale, not the loss, so they characterize the
    mechanism rather than testing it.
    """
    series = _diagnostic_series(_RESCALE_ARMS, _RESCALE_PANELS, lora_r=rank)
    if not series:
        return
    return trace_figure(
        series, _RESCALE_PANELS,
        suptitle=rf"Factor scale over training — Llama-3.2-1B openmath, "
                 rf"$r={rank}$",
    )


def magnitude_rule_tracking_panel(rank=256):
    """The solved magnitude rule against the bounded one, per learning rate.

    Colour encodes the learning rate and linestyle the rule, legended as two
    separate keys rather than the cross-product. Both arms are selected on
    `cw_solved_rho`, the field that distinguishes them, so a renamed or added
    sweep is picked up; the notebook cell this replaces named three log groups
    and re-implemented log discovery and JSON decoding, and its bound arm was
    missing four of the seven learning rates that exist.
    """
    cell = {**_RESCALE_CELL, "lora_r": rank}
    rules = (
        ("Solved", {**cell, "cw_solved_rho": True}, "-"),
        ("Bounded", {**cell, "cw_solved_rho": lambda v: v in (None, False)}, "--"),
    )
    traces = {}
    for name, where, linestyle in rules:
        by_lr = {}
        for cfg, history in cell_runs(where):
            lr = cfg.get("lr")
            points = [(event["step"], event["eval_loss"]) for event in history
                      if event.get("eval_loss") is not None]
            if lr is None or not points:
                continue
            if lr not in by_lr or len(points) > len(by_lr[lr]):
                by_lr[lr] = points
        traces[name] = (by_lr, linestyle)

    learning_rates = sorted({lr for by_lr, _ in traces.values() for lr in by_lr})
    if not learning_rates:
        print("no runs recorded for either magnitude rule; nothing to draw.")
        return
    colours = canonical_colors([f"eta={lr:g}" for lr in learning_rates])

    with plt.rc_context(NOTEBOOK_RCPARAMS):
        fig, ax = plt.subplots(figsize=(13, 6.2), constrained_layout=True)
        for name, (by_lr, linestyle) in traces.items():
            for lr, points in sorted(by_lr.items()):
                ax.plot([s for s, _ in points], [v for _, v in points],
                        ls=linestyle, color=colours[f"eta={lr:g}"])
        two_key_legend(
            ax,
            colors={rf"$\eta={lr:g}$": colours[f"eta={lr:g}"]
                    for lr in learning_rates},
            color_title=r"Learning rate $\eta$",
            styles={name: linestyle
                    for name, (_by_lr, linestyle) in traces.items()},
            style_title="Magnitude rule",
        )
        ax.set_xlabel("Training step")
        ax.set_ylabel("Evaluation loss")
        fig.suptitle(
            "Solved vs. bounded magnitude rule — "
            rf"Llama-3.2-1B openmath, $r={rank}$"
        )
    plt.show()

    for name, (by_lr, _linestyle) in traces.items():
        if not by_lr:
            print(f"{name}: no runs recorded.")
            continue
        best_lr, points = min(by_lr.items(), key=lambda kv: kv[1][-1][1])
        print(f"{name}: best eta={best_lr:g} final={points[-1][1]:.4f} "
              f"({len(by_lr)} learning rates)")


# The freeze is read against the branches it is an ablation OF, not only against
# its own control: if frozen factorwise lands on identity, the r x r estimate is
# contributing nothing beyond the slot's shape, and that is only visible with
# identity on the same axes. AdamW is the scale for all four.
FREEZE_ARMS = {
    "AdamW": _arms.ADAMW,
    _arms.PRECOND_PRODUCT_LABEL: _arms.PROTO,
    r"Identity: $C_B=C_A=I$": _arms.ONESIDED,
    r"Factorwise, slots live": _arms.NOPRODUCT,
    r"Factorwise, slots frozen at step 2000": _arms.NOPRODUCT_FROZEN,
}


def factorwise_freeze_panel(rank=256, model="Qwen/Qwen2.5-1.5B",
                            model_label="Qwen2.5-1.5B"):
    """Does the r x r factorwise ESTIMATE earn its place, or only its shape?

    The frozen arm forks its own dynamic control at step 2000 and continues to
    the horizon with the ``P_A``/``Q_B`` EMA writes stopped, so the two arms
    share identical history up to the fork and differ only in whether those two
    matrices keep updating. Shared history makes this a paired comparison --
    noise up to step 2000 cancels -- but it is one seed per learning rate.
    """
    workload = find_workload(model, "openmath", rank)
    return _records_figure(
        FREEZE_ARMS,
        workload,
        r"Factorwise, slots live",
        rf"Freezing the $r\times r$ slots — {model_label} openmath, $r={rank}$",
    )


SCHEDULE_DIMUON_GROUP = "e1_dimuon_llama32_openmath_r256_h100"


def schedule_panel(rank=256):
    """Adam, Dimuon and PoLoRA under the paper's constant schedule, under cosine, and under
    warmup-stable-decay (no warmup, constant to H/2, linear to 0 at H), Llama-3.2-1B openmath. Constant Adam/PoLoRA come from the paper's pinned view
    (`paper.adamw_polora.all_workloads.v1`); constant Dimuon from its e1 group. Cosine
    runs are every `lr_scheduler_type == "cosine"` run of each arm in the workload; WSD runs
    every `lr_scheduler_type == "warmup_stable_decay"` run with decay fraction 0.5, linear.
    The speedup (horizon / PoLoRA steps to Adam's best-lr final loss) is annotated
    per panel; the legend carries each arm's best lr and speedup."""
    from lora_playground.leaderboard import labeled_completed_runs, leaderboard_rows, speedup_from_frac
    from lora_playground.plotting import arms as _A
    from lora_playground.plotting.paper_figs import (
        STYLE, _adam_polora_comparison, _annotate_speedup, _hist_xy, _place_speedup_boxes,
    )
    from lora_playground.plotting.style import apply_notebook_style
    from lora_playground.workloads import workload_runs

    apply_notebook_style()  # paper_figs installs manuscript rcParams on import
    wl = find_workload("meta-llama/Llama-3.2-1B", "openmath", rank)
    H = wl.horizon
    runs = list(workload_runs(wl))
    sched = lambda a, s: {**a, "lr_scheduler_type": s}

    _, lab_const = _adam_polora_comparison(wl)
    lab_const = dict(lab_const)
    dim = [(c, h) for c, h in runs if c.get("log_group") == SCHEDULE_DIMUON_GROUP]
    lab_const.update(labeled_completed_runs(
        dim, _A.variant_key_fn({}, {"Dimuon": sched(_A.DIMUON, "constant")}), horizon=H))

    cos = [(c, h) for c, h in runs if c.get("lr_scheduler_type") == "cosine"]
    lab_cos = labeled_completed_runs(cos, _A.variant_key_fn({}, {
        "Adam": sched(_A.ADAMW, "cosine"),
        "PoLoRA": sched(_A.PROTO, "cosine"),
        "Dimuon": sched(_A.DIMUON, "cosine"),
    }), horizon=H)

    wsd = dict(lr_scheduler_type="warmup_stable_decay", lr_decay_frac=0.5, lr_decay_type="linear")
    runs_wsd = [(c, h) for c, h in runs if c.get("lr_scheduler_type") == "warmup_stable_decay"]
    lab_wsd = labeled_completed_runs(runs_wsd, _A.variant_key_fn({}, {
        "Adam": {**_A.ADAMW, **wsd}, "PoLoRA": {**_A.PROTO, **wsd}, "Dimuon": {**_A.DIMUON, **wsd},
    }), horizon=H)

    order = ("Adam", "Dimuon", "PoLoRA")
    dimuon_style = {"color": "#2a9d8f", "ls": "-"}
    panels = (("constant", lab_const), ("cosine", lab_cos), ("WSD, 50% linear decay", lab_wsd))
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.6), sharey=True)
    summary = {}
    for ax, (name, lab) in zip(axes, panels):
        lab = {v: lab[v] for v in order if v in lab}
        rows, target = leaderboard_rows(lab, horizon=H, baseline_label="Adam")
        rows = {r["variant"]: r for r in rows}
        for v in order:
            if v not in rows:
                print(f"{name}: no completed {v} run (omitted)")
                continue
            lr = rows[v]["best_lr"]
            xs, ys = _hist_xy(lab[v][lr][1])
            st = STYLE.get(v, dimuon_style)
            sp = None if v == "Adam" else speedup_from_frac(rows[v]["frac_best_lr"])
            ax.plot(xs, ys, color=st["color"], ls=st["ls"], lw=st.get("lw", 1.6),
                    label=f"{v} (lr {lr:g})" + (f", {sp:.2f}×" if sp else ""))
            summary[(name, v)] = dict(lr=lr, final=ys[-1], speedup=sp)
        frac = rows["PoLoRA"]["frac_best_lr"]
        _annotate_speedup(ax, frac * H, H, target, speedup_from_frac(frac),
                          STYLE["PoLoRA"]["color"])
        ax.set_title(f"{name} lr schedule")
        ax.set_xlabel("Training Step")
        ax.set_xlim(0, H * 1.035)
        ax.legend(frameon=False, loc="upper right")
    axes[0].set_ylabel("Eval Loss")
    axes[0].set_ylim(0.33, 0.48)
    fig.tight_layout()
    _place_speedup_boxes(fig)
    plt.show()
    return summary
