"""The recipe and DiMuon sweep wrappers turn the compiled optimizer step on by default
(--step_compile --step_compile_mode reduce-overhead) and STEP_COMPILE_MODE=off turns it off.
Runs each wrapper with a stub `python` on PATH that records its argv, so the test reads the
command line the wrapper would actually launch."""
import os
import stat
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PROTAGONIST = ROOT / "scripts/sweep/sweep_protagonist_lowrank_9k_preempt.sh"
DIMUON = ROOT / "scripts/sweep/sweep_dimuon_generic.sh"


def _argv(tmp_path, script, args, env_extra):
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    out = tmp_path / "argv.txt"
    stub = bindir / "python"
    stub.write_text(f'#!/bin/bash\nprintf "%s\\n" "$@" >> "{out}"\n')
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
    env = {k: v for k, v in os.environ.items() if k not in ("STEP_COMPILE_MODE", "CHECKPOINT_DIR")}
    env.update({"PATH": f"{bindir}:{env['PATH']}", "TORCHINDUCTOR_CACHE_DIR": str(tmp_path / "ic")})
    env.update(env_extra)
    subprocess.run(["bash", str(script), *args], cwd=ROOT, env=env, check=True,
                   stdout=subprocess.DEVNULL)
    return out.read_text().split("\n")


def _mode(argv):
    if "--step_compile" not in argv:
        return None
    return argv[argv.index("--step_compile_mode") + 1]


@pytest.mark.parametrize("env,expected", [
    ({}, "reduce-overhead"),
    ({"STEP_COMPILE_MODE": "off"}, None),
    ({"STEP_COMPILE_MODE": "eager"}, None),
    ({"STEP_COMPILE_MODE": "default"}, "default"),
])
def test_protagonist_step_compile(tmp_path, env, expected):
    argv = _argv(tmp_path, PROTAGONIST, ["0.2", "kl-lowrank-polar-lora"], env)
    assert _mode(argv) == expected


@pytest.mark.parametrize("optimizer,env,expected", [
    ("dimuon-lora", {}, "reduce-overhead"),
    ("dimuon-lora", {"STEP_COMPILE_MODE": "off"}, None),
    ("dimuon-split-lora", {}, None),  # no compiled path for DimuonSplit
])
def test_dimuon_step_compile(tmp_path, optimizer, env, expected):
    argv = _argv(tmp_path, DIMUON, ["0.03", optimizer], env)
    assert _mode(argv) == expected
