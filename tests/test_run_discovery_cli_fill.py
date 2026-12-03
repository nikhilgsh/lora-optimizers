"""Every run is discoverable and every trainer flag is queryable.

Guarantees under test:
  * a flag added to ``train.make_parser`` is a ``load_runs`` field of every
    run with no loader edit (``test_every_parser_flag_*`` iterate the parser);
  * the trainer registers a log written anywhere (``logs/_registry``), and
    ``results/<dir>/*.out`` logs from before registration are scanned.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

from lora_playground import cli_fields
from lora_playground.loader import load_runs
from lora_playground.run_registry import (
    REGISTRY_DIRNAME, is_native_log, register_run_log, registered_logs,
)

REPO = Path(__file__).resolve().parents[1]


def _write(path: Path, events: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(e, sort_keys=True) + "\n" for e in events))
    return path


def _config(**fields) -> dict:
    return {"event": "config", **fields}


def _evals(*steps: int) -> list[dict]:
    return [{"event": "eval", "step": s, "eval_loss": 1.0 / s, "lr": 1e-3} for s in steps]


def _load(logs: Path, where: dict | None = None, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return load_runs(where=where, logs_root=str(logs), warn_cross_commit=False, **kw)


# ─── flags: every parser dest round-trips (fails when a new flag doesn't) ─────

@pytest.fixture(scope="module")
def parser() -> argparse.ArgumentParser:
    from lora_playground.train import make_parser
    return make_parser()


def _flag_actions(parser):
    return [a for a in parser._actions
            if a.dest not in (None, "help") and not isinstance(a, argparse._HelpAction)]


def _parses(parser, argv):
    try:
        return parser.parse_args(argv)
    except SystemExit:
        return None


def _non_default_argv(parser, action) -> list[str]:
    """argv for ``action`` that the real parser accepts with a non-default value."""
    opt = next(o for o in action.option_strings if o.startswith("--") and not o.startswith("--no-"))
    if isinstance(action, argparse.BooleanOptionalAction):
        return [("--no-" + opt[2:]) if action.default else opt]
    if action.nargs == 0:
        return [opt]
    if action.choices:
        tokens = [str(c) for c in action.choices if c != action.default]
    else:
        tokens = []
        if action.type is int:
            tokens.append(str((action.default or 0) + 3))
        tokens += ["0.375", "3", "zz_probe", "q_proj", "none", "true", "false"]
    for tok in tokens:
        ns = _parses(parser, [opt, tok])
        if ns is not None and getattr(ns, action.dest) != action.default:
            return [opt, tok]
    raise AssertionError(f"no non-default value found for {opt}; extend _non_default_argv")


def test_every_parser_flag_round_trips_from_the_command_line(parser, tmp_path):
    """A run that logged no ``_cli_args`` and passed EVERY flag: each dest's
    loader value equals what the trainer's own parser makes of that argv."""
    argv: list[str] = []
    for action in _flag_actions(parser):
        argv += _non_default_argv(parser, action)
    truth = parser.parse_args(argv)
    command = "python train_lora.py " + " ".join(map(_shquote, argv))
    _write(tmp_path / "logs" / "g" / "run_info" / "logs" / "log_0.out",
           [_config(command=command), *_evals(10)])

    (cfg, _), = _load(tmp_path / "logs")
    missing, wrong = [], []
    for action in _flag_actions(parser):
        if action.dest not in cfg:
            missing.append(action.dest)
        elif cfg[action.dest] != getattr(truth, action.dest):
            wrong.append((action.dest, cfg[action.dest], getattr(truth, action.dest)))
        elif cfg["_cli_provenance"][action.dest] != "command":
            wrong.append((action.dest, "provenance", cfg["_cli_provenance"][action.dest]))
    assert not missing, f"flags not queryable: {missing}"
    assert not wrong, f"flags parsed wrong: {wrong}"


def _shquote(token: str) -> str:
    import shlex
    return shlex.quote(token)


def test_every_parser_flag_absent_from_a_run_gets_the_current_default(parser, tmp_path):
    """A run whose stored ``_cli_args`` predate every flag and whose command
    passed none: each dest is filled with the parser default (or the
    documented pre-flag value), provenance named."""
    _write(tmp_path / "logs" / "g" / "run_info" / "logs" / "log_0.out",
           [_config(optimizer="adamw", lr=1e-3, _cli_args={"optimizer": "adamw", "lr": 1e-3},
                    command="python train_lora.py --optimizer adamw --lr 1e-3"),
            *_evals(10)])
    (cfg, _), = _load(tmp_path / "logs")
    spec = cli_fields.parser_spec()
    for action in _flag_actions(parser):
        dest = action.dest
        if dest in ("optimizer", "lr"):
            assert dest not in cfg["_cli_provenance"]  # logged, untouched
            continue
        expected = cli_fields.PRE_FLAG_VALUES.get(dest, spec.defaults[dest])
        assert cfg[dest] == expected, dest
        assert spec.defaults[dest] == cli_fields._jsonable(action.default), dest
        assert cfg["_cli_provenance"][dest] == (
            "pre_flag" if dest in cli_fields.PRE_FLAG_VALUES else "default")


def test_flag_in_command_but_not_in_stored_args_is_populated(tmp_path):
    _write(tmp_path / "logs" / "g" / "run_info" / "logs" / "log_0.out",
           [_config(optimizer="kl-lowrank-polar-lora", lr=0.12,
                    _cli_args={"optimizer": "kl-lowrank-polar-lora", "lr": 0.12},
                    command=("python -u train_lora.py --optimizer kl-lowrank-polar-lora "
                             "--lr 0.12 --lowrank_track oi --damped_placement raw "
                             "--damped_theta_value=3e-3 --no-lowrank_refresh_warmup")),
            *_evals(10)])
    runs = _load(tmp_path / "logs", {"lowrank_track": "oi", "damped_placement": "raw"})
    assert len(runs) == 1
    cfg = runs[0][0]
    assert cfg["damped_theta_value"] == 3e-3
    assert cfg["lowrank_refresh_warmup"] is False
    assert {cfg["_cli_provenance"][k] for k in
            ("lowrank_track", "damped_placement", "damped_theta_value")} == {"command"}
    # The default fill is visible to the header pre-screen too.
    assert len(_load(tmp_path / "logs", {"optimizer": "kl-lowrank-polar-lora",
                                         "schedule_free": "off"})) == 1
    assert _load(tmp_path / "logs", {"lowrank_track": "oi"}, fill_cli=False) == []


def test_logged_values_are_never_replaced(tmp_path):
    _write(tmp_path / "logs" / "g" / "run_info" / "logs" / "log_0.out",
           [_config(optimizer="adamw", lr=1e-3, lowrank_track="logged-top-level",
                    _cli_args={"optimizer": "adamw", "lr": 1e-3},
                    command="python train_lora.py --optimizer adamw --lr 5e-1 --lowrank_track oi"),
            *_evals(10)])
    (cfg, _), = _load(tmp_path / "logs")
    assert cfg["lr"] == 1e-3 and cfg["lowrank_track"] == "logged-top-level"
    assert "lr" not in cfg["_cli_provenance"] and "lowrank_track" not in cfg["_cli_provenance"]


# ─── discovery: results/ fallback scan and trainer registration ───────────────

def test_results_subdir_log_is_found(tmp_path):
    _write(tmp_path / "logs" / "native" / "run_info" / "logs" / "log_0.out",
           [_config(optimizer="adamw", lr=1e-3, _cli_args={}), *_evals(10)])
    log = _write(tmp_path / "results" / "new_study" / "cell_a.out",
                 [_config(optimizer="muon", lr=2e-3, _cli_args={},
                          command="python train_lora.py --optimizer muon"),
                  *_evals(10, 20)])
    log.write_text("# packed_v1.1: launcher preamble\n" + log.read_text())
    # non-trainer outputs next to it are ignored
    (tmp_path / "results" / "new_study" / "analysis.out").write_text("plain text\n")
    _write(tmp_path / "results" / "new_study" / "cell_a.out.gpu", [{"util": 3}])

    runs = _load(tmp_path / "logs")
    assert sorted((c["log_group"], c["_log_filename"]) for c, _ in runs) == [
        ("native", "log_0.out"), ("results/new_study", "cell_a.out")]
    assert _load(tmp_path / "logs", {"optimizer": "muon"})[0][1][-1]["step"] == 20


def test_native_only_catalog_excludes_adhoc_logs(tmp_path):
    """The leaderboard path (workloads.LEADERBOARD_INCLUDES_ADHOC=False) reads
    native groups only."""
    from lora_playground.run_catalog import RunCatalog
    _write(tmp_path / "logs" / "native" / "run_info" / "logs" / "log_0.out",
           [_config(optimizer="adamw", lr=1e-3), *_evals(10)])
    _write(tmp_path / "results" / "probe" / "p.out",
           [_config(optimizer="adamw", lr=1e-3, _cli_args={}), *_evals(10)])
    assert RunCatalog(tmp_path / "logs").groups == ("native", "results/probe")
    assert RunCatalog(tmp_path / "logs", include_adhoc=False).groups == ("native",)


def test_appended_attempts_in_one_results_log_merge_into_one_run(tmp_path):
    """run_cell.sh-style ``>>`` resume: two configs, the second resuming the first."""
    ident = {"run_schema_version": 2, "checkpoint_identity": "study/cell",
             "semantic_revisions": {}, "optimizer": "adamw", "lr": 1e-3, "_cli_args": {}}
    _write(tmp_path / "results" / "study" / "cell.out", [
        _config(attempt_id="a0", resume_parent_attempt_id=None, **ident), *_evals(10, 20),
        _config(attempt_id="a1", resume_parent_attempt_id=None, **ident),
        {"event": "resume", "attempt_id": "a1", "resume_parent_attempt_id": "a0",
         "checkpoint_identity": "study/cell", "resumed_from_step": 20},
        *_evals(30, 40),
    ])
    (tmp_path / "logs").mkdir()
    runs = _load(tmp_path / "logs", {"optimizer": "adamw"})
    assert len(runs) == 1
    assert [e["step"] for e in runs[0][1]] == [10, 20, 30, 40]


def test_copied_results_log_resolves_once(tmp_path):
    """The same attempt copied into two results dirs is one run, not a
    duplicate-attempt failure of the whole query."""
    ident = {"run_schema_version": 2, "checkpoint_identity": "smoke/real",
             "semantic_revisions": {}, "optimizer": "adamw", "lr": 1e-3,
             "_cli_args": {}, "attempt_id": "same"}
    for sub in ("smoke", "smoke2"):
        _write(tmp_path / "results" / sub / "real.out", [_config(**ident), *_evals(10)])
    (tmp_path / "logs").mkdir()
    runs = _load(tmp_path / "logs", {"optimizer": "adamw"})
    assert len(runs) == 1


def test_trainer_registration_makes_an_arbitrary_output_path_discoverable(tmp_path):
    """A process whose stdout is redirected to an arbitrary file registers it
    exactly as train.py does at its config event; load_runs then finds it."""
    logs = tmp_path / "logs"
    out = tmp_path / "scratch" / "deep" / "my_run.out"
    out.parent.mkdir(parents=True)
    script = (
        "import json\n"
        "from lora_playground.run_registry import register_run_log\n"
        f"print(json.dumps({_config(optimizer='adamw', lr=1e-3, _cli_args={})!r}), flush=True)\n"
        "register_run_log()\n"
        f"print(json.dumps({_evals(10)[0]!r}), flush=True)\n"
    )
    env = {**os.environ, "LORA_LOGS_ROOT": str(logs), "PYTHONPATH": str(REPO)}
    env.pop("LORA_RUN_LOG", None)
    with out.open("w") as handle:
        subprocess.run([sys.executable, "-c", script], stdout=handle, env=env,
                       cwd=str(tmp_path), check=True)

    assert registered_logs(logs) == (out.resolve(),)
    from lora_playground.run_catalog import RunCatalog
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        runs = load_runs(catalog=RunCatalog.discover(logs, scan_roots=()),
                         warn_cross_commit=False)
    assert [(c["log_group"], c["_log_filename"]) for c, _ in runs] == [
        ("scratch/deep", "my_run.out")]


def test_registration_skips_native_logs_and_dead_links(tmp_path):
    logs = tmp_path / "logs"
    native = _write(logs / "g" / "run_info" / "logs" / "log_3.out",
                    [_config(optimizer="adamw", lr=1e-3), *_evals(10)])
    assert is_native_log(native, logs)
    assert register_run_log(native, logs) is None
    gone = _write(tmp_path / "elsewhere" / "gone.out", [_config(optimizer="adamw")])
    link = register_run_log(gone, logs)
    assert link is not None and link.parent == logs / REGISTRY_DIRNAME
    assert register_run_log(gone, logs) == link  # idempotent
    gone.unlink()
    assert registered_logs(logs) == ()
    assert [c["log_group"] for c, _ in _load(logs)] == ["g"]


def test_train_registers_its_log_right_after_the_config_event():
    """Static guard on the call site the registration guarantee rests on."""
    src = (REPO / "lora_playground" / "train.py").read_text()
    m = re.search(r"log_event\(build_config_event\((?:.|\n)*?\)\)\n((?:.|\n){0,400})", src)
    assert m is not None, "config event emission not found"
    assert "register_run_log()" in m.group(1)
