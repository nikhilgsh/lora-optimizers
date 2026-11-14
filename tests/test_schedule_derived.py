"""`_derived.schedule`: canonical lr-schedule id derived from the resolved cfg."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lora_playground.loader import derive_schedule, load_runs, schedule_inventory


def _c(**kw):
    return {"max_steps": 9000, "warmup_steps": 0, **kw}


@pytest.mark.parametrize("cfg, expected", [
    (_c(lr_scheduler_type="constant"), "const"),
    # HF `constant` ignores num_warmup_steps, so warmup is not part of the id
    (_c(lr_scheduler_type="constant", warmup_steps=100), "const"),
    (_c(lr_scheduler_type="constant_with_warmup", warmup_steps=100), "const/w100"),
    (_c(lr_scheduler_type="cosine", lr_decay_type="linear", lr_decay_frac=0.0), "cos/T9000"),
    (_c(lr_scheduler_type="linear"), "lin0/T9000"),
    (_c(lr_scheduler_type="linear", warmup_steps=450), "lin0/w450/T9000"),
    # wsd over the whole run with no warmup is the same function as HF linear
    (_c(lr_scheduler_type="warmup_stable_decay", lr_decay_type="linear",
        lr_decay_frac=1.0), "lin0/T9000"),
    (_c(lr_scheduler_type="warmup_stable_decay", lr_decay_type="linear",
        lr_decay_frac=0.2), "wsd_lin_f0.2/T9000"),
    (_c(lr_scheduler_type="warmup_stable_decay", lr_decay_type="1-sqrt",
        lr_decay_frac=0.5, warmup_steps=50), "wsd_1sqrt_f0.5/w50/T9000"),
    # unresolved CLI shorthand is parsed the way train.resolve_lr_schedule does
    (_c(lr_scheduler_type="wsd_linear_0.5"), "wsd_lin_f0.5/T9000"),
    (_c(lr_scheduler_type="wsd_linear_1.0"), "lin0/T9000"),
    (_c(lr_scheduler_type="constant",
        cw_step_schedule="results/x/schedules/const_S0.036.json"), "S:const_S0.036.json"),
    (_c(lr_scheduler_type="cosine", max_steps=6000, cw_step_schedule="a/b/piece.json"),
     "cos/T6000+S:piece.json"),
    # legacy config event without scheduler fields: unknown, never reconstructed
    ({"max_steps": 2000, "command": "train_lora.py --lr_scheduler_type cosine"}, None),
])
def test_derive_schedule(cfg, expected):
    assert derive_schedule(cfg) == expected


def test_load_runs_queries_derived_schedule(tmp_path: Path):
    log_dir = tmp_path / "logs" / "g" / "run_info" / "logs"
    log_dir.mkdir(parents=True)
    (tmp_path / "logs" / "g" / "run_info" / "meta.json").write_text(
        json.dumps({"group": "g", "scope": ["ext_compare"],
                    "submitted_at": "2026-04-30T00:00:00-04:00"}))
    cfgs = [
        {"lr_scheduler_type": "constant", "lr": 1e-2},
        {"lr_scheduler_type": "linear", "warmup_steps": 450, "lr": 2e-2},
        {"lr_scheduler_type": "warmup_stable_decay", "lr_decay_type": "linear",
         "lr_decay_frac": 1.0, "lr": 3e-2},
    ]
    for i, extra in enumerate(cfgs):
        cfg = {"event": "config", "optimizer": "kl-diag-polar-lora", "lora_r": 16,
               "seed": 0, "max_steps": 9000, "warmup_steps": 0,
               "model_name": "m", "data_dir": "data/openmath", "command": "x", **extra}
        ev = {"event": "eval", "step": 9000, "eval_loss": 0.5, "lr": 0.0}
        (log_dir / f"log_{i}.out").write_text(json.dumps(cfg) + "\n" + json.dumps(ev) + "\n")

    runs = load_runs(where={"_derived.schedule": "lin0/T9000"}, logs_root=str(tmp_path / "logs"))
    assert sorted(c["lr"] for c, _ in runs) == [3e-2]
    runs = load_runs(where={"_derived.schedule": lambda s: s.startswith("lin0")},
                     logs_root=str(tmp_path / "logs"))
    assert sorted(c["lr"] for c, _ in runs) == [2e-2, 3e-2]

    df = schedule_inventory(logs_root=str(tmp_path / "logs"))
    assert dict(zip(df["schedule"], df["lrs"])) == {
        "const": [1e-2], "lin0/T9000": [3e-2], "lin0/w450/T9000": [2e-2]}
    assert set(df["data"]) == {"openmath"}
