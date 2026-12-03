"""Explicit continuation validation: never infer resume from step ranges."""
from __future__ import annotations

from dataclasses import dataclass

import pytest

from lora_playground.run_lineage import (
    LineageMismatchError,
    build_run_lineages,
)
from lora_playground.run_records import RunRecord


@dataclass
class _RunRecord:
    cfg: dict
    history: list[dict]


def _run(
    attempt_id: str,
    steps: list[int],
    *,
    parent: str | None = None,
    checkpoint: str = "task-7-checkpoints",
    semantic_config: dict | None = None,
    semantic_revisions: dict | None = None,
    provenance: dict | None = None,
):
    cfg = {
        "attempt_id": attempt_id,
        "resume_parent_attempt_id": parent,
        "checkpoint_identity": checkpoint,
        "semantic_config": semantic_config if semantic_config is not None else {
            "optimizer": "adamw",
            "lr": 1e-3,
            "model": "tiny",
        },
        "semantic_revisions": (
            semantic_revisions if semantic_revisions is not None else {
                "optimizer_impl": 1,
                "data_pipeline": "packed_v1",
                "measurement": 1,
            }
        ),
        "provenance": provenance if provenance is not None else {},
    }
    history = [{"step": step, "eval_loss": 1.0 - step / 1000}
               for step in steps]
    return cfg, history


def test_true_resume_merges_by_explicit_parent_and_replaces_replayed_tail():
    root_cfg, root_history = _run("attempt-a", [100, 200, 300])
    child_cfg, child_history = _run(
        "attempt-b", [300, 400], parent="attempt-a",
    )
    child_history[0]["eval_loss"] = 0.61

    # Exercise both accepted shapes: RunRecord-like object and legacy tuple.
    lineages = build_run_lineages([
        _RunRecord(root_cfg, root_history),
        (child_cfg, child_history),
    ])

    assert len(lineages) == 1
    lineage = lineages[0]
    assert lineage.attempt_ids == ("attempt-a", "attempt-b")
    assert [event["step"] for event in lineage.history] == [100, 200, 300, 400]
    assert lineage.history[2]["eval_loss"] == pytest.approx(0.61)
    assert lineage.event_attempt_ids == (
        "attempt-a", "attempt-a", "attempt-b", "attempt-b",
    )


def test_unrelated_disjoint_runs_remain_independent():
    # Matching config/checkpoint and adjacent steps are not lineage evidence.
    lineages = build_run_lineages([
        _run("attempt-a", [100, 200]),
        _run("attempt-b", [300, 400]),
    ])

    assert len(lineages) == 2
    assert [lineage.attempt_ids for lineage in lineages] == [
        ("attempt-a",), ("attempt-b",),
    ]


def test_resume_semantic_config_mismatch_is_structured_error():
    root = _run("attempt-a", [100])
    child = _run(
        "attempt-b", [200], parent="attempt-a",
        semantic_config={"optimizer": "adamw", "lr": 3e-3, "model": "tiny"},
    )

    with pytest.raises(LineageMismatchError) as exc_info:
        build_run_lineages([root, child])

    issue = exc_info.value.issue
    assert issue.code == "semantic_config_mismatch"
    assert issue.attempt_id == "attempt-b"
    assert issue.parent_attempt_id == "attempt-a"
    assert issue.details["differences"]["lr"] == {
        "parent": 1e-3, "child": 3e-3,
    }


def test_resume_semantic_revision_mismatch_is_structured_error():
    root = _run("attempt-a", [100])
    child = _run(
        "attempt-b", [200], parent="attempt-a",
        semantic_revisions={
            "optimizer_impl": 2,
            "data_pipeline": "packed_v1",
            "measurement": 1,
        },
    )

    with pytest.raises(LineageMismatchError) as exc_info:
        build_run_lineages([root, child])

    issue = exc_info.value.issue
    assert issue.code == "semantic_revision_mismatch"
    assert issue.details["differences"]["optimizer_impl"] == {
        "parent": 1, "child": 2,
    }


def test_resume_checkpoint_mismatch_is_structured_error():
    root = _run("attempt-a", [100], checkpoint="task-7-checkpoints")
    child = _run(
        "attempt-b", [200], parent="attempt-a",
        checkpoint="task-8-checkpoints",
    )

    with pytest.raises(LineageMismatchError) as exc_info:
        build_run_lineages([root, child])

    issue = exc_info.value.issue
    assert issue.code == "checkpoint_identity_mismatch"
    assert issue.details == {
        "parent_value": "task-7-checkpoints",
        "child_value": "task-8-checkpoints",
    }


def test_segment_provenance_is_preserved_without_collapsing_to_terminal_cfg():
    root = _run(
        "attempt-a", [100, 200],
        provenance={"git_commit": "aaa", "host": "worker-1", "job_id": "10"},
    )
    child = _run(
        "attempt-b", [300], parent="attempt-a",
        provenance={"git_commit": "bbb", "host": "worker-2", "job_id": "11"},
    )

    lineage = build_run_lineages([root, child])[0]

    assert lineage.cfg["provenance"]["git_commit"] == "bbb"
    assert lineage.segments[0].cfg["provenance"] == {
        "git_commit": "aaa", "host": "worker-1", "job_id": "10",
    }
    assert lineage.segments[1].cfg["provenance"] == {
        "git_commit": "bbb", "host": "worker-2", "job_id": "11",
    }
    assert lineage.segments[0].history == tuple(root[1])
    assert lineage.segments[1].history == tuple(child[1])
    assert lineage.event_attempt_ids == (
        "attempt-a", "attempt-a", "attempt-b",
    )


def test_lineage_accepts_the_catalog_run_record_contract():
    cfg, history = _run("attempt-a", [100, 200])
    cfg["_log_filename"] = "log_0.out"
    record = RunRecord.from_parsed(
        cfg,
        history,
        group="group-a",
        manifest=None,
    )

    lineage = build_run_lineages([record])[0]

    assert lineage.attempt_ids == ("attempt-a",)
    assert [event["step"] for event in lineage.history] == [100, 200]


def test_versioned_catalog_records_use_actual_resume_not_launcher_intent():
    shared = {
        "run_schema_version": 2,
        "checkpoint_identity": "group/task-0",
        "semantic_revisions": {
            "optimizer_impl": 1,
            "data_pipeline": "packed_v1",
            "measurement": 1,
        },
        "optimizer": "adamw",
        "lr": 1e-3,
    }
    root = RunRecord.from_parsed(
        {**shared, "attempt_id": "attempt-a",
         # A launcher may provide this candidate even when no checkpoint exists.
         "resume_parent_attempt_id": "not-actual"},
        [{"step": 100, "eval_loss": 0.8}],
        group="group-a",
        manifest=None,
    )
    child = RunRecord.from_parsed(
        {**shared, "attempt_id": "attempt-b",
         "resume_parent_attempt_id": "wrong-launcher-candidate",
         "_resume": {
             "resume_parent_attempt_id": "attempt-a",
             "checkpoint_identity": "group/task-0",
         }},
        [{"step": 200, "eval_loss": 0.7}],
        group="group-a",
        manifest=None,
    )

    lineages = build_run_lineages([root, child])

    assert len(lineages) == 1
    assert lineages[0].attempt_ids == ("attempt-a", "attempt-b")
    assert "attempt_id" not in lineages[0].semantic_config
    assert "semantic_revisions" not in lineages[0].semantic_config


def test_resume_may_recompose_the_same_global_batch():
    base = {"optimizer": "adamw", "lr": 1e-3, "model": "tiny", "global_batch_size": 16}
    root = _run("attempt-a", [100], semantic_config={
        **base, "batch_size": 4, "per_rank_batch_size": 4, "grad_accum_steps": 4})
    child = _run("attempt-b", [200], parent="attempt-a", semantic_config={
        **base, "batch_size": 1, "per_rank_batch_size": 1, "grad_accum_steps": 16})
    (lineage,) = build_run_lineages([root, child])
    assert lineage.attempt_ids == ("attempt-a", "attempt-b")

    # a different global batch is still a mismatch
    other = _run("attempt-c", [200], parent="attempt-a", semantic_config={
        **base, "global_batch_size": 8, "batch_size": 1, "per_rank_batch_size": 1,
        "grad_accum_steps": 8})
    with pytest.raises(LineageMismatchError):
        build_run_lineages([root, other])


def test_resume_may_extend_max_steps_under_a_constant_schedule():
    base = {"optimizer": "adamw", "lr": 1e-3, "model": "tiny", "lr_scheduler_type": "constant"}
    root = _run("attempt-a", [100], semantic_config={**base, "max_steps": 2000})
    child = _run("attempt-b", [200], parent="attempt-a", semantic_config={**base, "max_steps": 9000})
    (lineage,) = build_run_lineages([root, child])
    assert lineage.attempt_ids == ("attempt-a", "attempt-b")
    # a cosine schedule depends on max_steps: still a mismatch
    cos = {**base, "lr_scheduler_type": "cosine"}
    with pytest.raises(LineageMismatchError):
        build_run_lineages([_run("attempt-a", [100], semantic_config={**cos, "max_steps": 2000}),
                            _run("attempt-c", [200], parent="attempt-a", semantic_config={**cos, "max_steps": 9000})])
    # shrinking is not an extension
    with pytest.raises(LineageMismatchError):
        build_run_lineages([root, _run("attempt-d", [200], parent="attempt-a",
                                       semantic_config={**base, "max_steps": 1000})])


def test_resume_treats_a_later_added_flag_at_its_default_as_equal():
    base = {"optimizer": "adamw", "lr": 1e-3, "model": "tiny"}
    root = _run("attempt-a", [100], semantic_config=base)
    child = _run("attempt-b", [200], parent="attempt-a",
                 semantic_config={**base, "basis_split_k": 0, "basis_share": None})
    (lineage,) = build_run_lineages([root, child])
    assert lineage.attempt_ids == ("attempt-a", "attempt-b")
    # a non-default value of the new flag is a real difference
    with pytest.raises(LineageMismatchError):
        build_run_lineages([root, _run("attempt-c", [200], parent="attempt-a",
                                       semantic_config={**base, "basis_split_k": 256})])


def test_resume_accepts_a_changed_default_at_its_earlier_value():
    # a segment from before lowrank_* existed, resumed by one that recorded the defaults of
    # that time (64, 50) after OptimizerConfig's defaults changed to (None, 200)
    base = {"optimizer": "kl-rotdiag-polar-lora", "lr": 1e-2, "model": "tiny"}
    root = _run("attempt-a", [100], semantic_config=base)
    child = _run("attempt-b", [200], parent="attempt-a",
                 semantic_config={**base, "lowrank_rank": 64, "lowrank_refresh_every": 50})
    (lineage,) = build_run_lineages([root, child])
    assert lineage.attempt_ids == ("attempt-a", "attempt-b")
    with pytest.raises(LineageMismatchError):
        build_run_lineages([root, _run("attempt-c", [200], parent="attempt-a",
                                       semantic_config={**base, "lowrank_rank": 128})])


def _steps(lineages):
    return sorted((lin.root_attempt_id, [e["step"] for e in lin.history])
                  for lin in lineages)


def test_detachable_child_with_mismatched_config_becomes_its_own_root():
    """An ad-hoc probe resumed from a trunk checkpoint with a different config
    is cut loose instead of failing the whole resolution; the same edge from a
    non-detachable attempt still fails."""
    trunk = _run("trunk", [100, 200])
    probe = _run("probe", [210], parent="trunk",
                 semantic_config={"optimizer": "adamw", "lr": 1e-3, "model": "tiny",
                                  "max_steps": 210})
    with pytest.raises(LineageMismatchError):
        build_run_lineages([trunk, probe])
    lineages = build_run_lineages([trunk, probe], detachable=frozenset({"probe"}))
    assert _steps(lineages) == [("probe", [210]), ("trunk", [100, 200])]


def test_detachable_sibling_is_cut_from_a_branch_and_missing_parent_detaches():
    trunk = _run("trunk", [100])
    cont = _run("cont", [200], parent="trunk")
    probe = _run("probe", [150], parent="trunk")
    orphan = _run("orphan", [50], parent="not-on-disk")
    lineages = build_run_lineages([trunk, cont, probe, orphan],
                                  detachable=frozenset({"probe", "orphan"}))
    assert _steps(lineages) == [
        ("orphan", [50]), ("probe", [150]), ("trunk", [100, 200])]
