"""Per-side raw-T spectra (tau_j, n_j, s2_j, ...), side_stats and per-rule gains y_j on a POLON checkpoint, in the
format of the cand arm's fx_s*_cand.pt (worktree agent-aa1141f5a2cd097b3, results/metric_score_full/).

Runs that worktree's `scripts/diag/score_metric.py full` unchanged, with three adapters for a polon state:
  1. run_config: polon's run uses --lr_scheduler_type linear (warmup 0) = hold_power with hold_frac 0, decay_power 1;
     asserted equal to 1 - t/T at the checkpoint step.
  2. applied_metric.side(.., "cand"): polon's applied d-side metric from its own compact state, exactly as
     optim.py `_lowrank_group` (non-tracking branch) applies it: Dinv = _rdinv(q) (variant A, the run's
     --precond_delta), U = int8-dequantized lrUq/lrUs (results/theta0_gate/p1_gate.py dq8), λ = lrK (level 1, so l = 1).
     Rule "cand" in this file IS polon's own metric; "polon" is the same rule under its own name.
  3. extra rules: "polon_d8" = polon's U, K with Dinv at δ = 1e-8 (the δ-removal counterfactual), "I" = identity.

usage (GPU): LORA_SHARP_BSEQ=61.6 python results/polon_spectra/extract_polon.py <ckpt> <out.pt> [score_metric full args]
"""
import importlib.util
import math
import os
import shlex
import sys

import torch

WT = "/mnt/home/nghosh/lora/.claude/worktrees/agent-aa1141f5a2cd097b3"
assert os.environ.get("PYTHONPATH", "").split(":")[0] == WT, "run with PYTHONPATH=<worktree> (its lora_playground)"
b_seq = os.environ.get("LORA_SHARP_BSEQ")
if not b_seq or not float(b_seq) > 0:
    raise SystemExit("LORA_SHARP_BSEQ (documents per optimizer step) is required; the cand convention is 61.6")

from lora_playground import applied_metric as am            # noqa: E402
from lora_playground import metric_score as ms              # noqa: E402
from lora_playground import metric_score_full as msf        # noqa: E402
from lora_playground.train import hold_power_lambda         # noqa: E402

spec = importlib.util.spec_from_file_location("score_metric", f"{WT}/scripts/diag/score_metric.py")
sm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sm)


def dq8(qt, sc, d):
    k = qt.shape[-1]
    return (qt.reshape(-1, 64, k).float() * sc.float()[:, None, :]).reshape(-1, k)[:d]


def polon_run_config(meta):
    toks = shlex.split(meta["cfg_snapshot"]["command"])

    def last(flag, default=None, typ=float):
        v = [toks[i + 1] for i, t in enumerate(toks[:-1]) if t == flag]
        return typ(v[-1]) if v else default
    assert last("--optimizer", typ=str) == "kl-lowrank-polar-lora" and last("--precond", typ=str) == "one-sided"
    assert last("--lr_scheduler_type", typ=str) == "linear" and last("--warmup_steps", 0, int) == 0
    assert last("--lora_alpha", typ=int) == last("--lora_r", typ=int) and "--cw_merged_fro" in toks
    assert last("--lora_plus_multiplier", 1.0) == 1.0
    T, step = last("--max_steps", typ=int), int(meta["step"])
    cfg = {"lr": last("--lr"), "max_steps": T, "sched": "hold_power", "hold_frac": 0.0, "decay_power": 1.0,
           "warmup_steps": 0, "lora_r": last("--lora_r", typ=int), "lora_alpha": last("--lora_alpha", typ=int),
           "lora_plus": 1.0, "cw_merged_fro": True, "sched_raw": "linear"}
    eta = hold_power_lambda(step, max_steps=T, hold_frac=0.0, decay_power=1.0)
    assert abs(eta - (1.0 - step / T)) < 1e-12, (eta, step, T)
    return cfg


_side_orig = am.side


def polon_side(ck, idx, s, rule, dev="cpu", dtype=torch.float64):
    st = ck.ps[idx]
    if rule != "cand" or "lrUq_A" not in st:
        return _side_orig(ck, idx, s, rule, dev=dev, dtype=dtype)
    q = st["Q" if s == "A" else "P"].to(dev, dtype)
    Dinv = am.rdinv(q, ck.delta)
    U = dq8(st[f"lrUq_{s}"], st[f"lrUs_{s}"], q.shape[0]).to(dev, dtype)
    K = st[f"lrK_{s}"].to(dev, dtype)
    l = torch.ones((), dtype=dtype, device=dev)
    return {"Dinv": Dinv, "D": Dinv.pow(-2), "U": U, "K": K, "l": l, "lam": K / l, "rule": "polon"}


def rule_polon_d8(state, idx, s):
    f = polon_side(state.ck, idx, s, "cand", dev=state.dev, dtype=state.dtype)
    q = state.ck.ps[idx]["Q" if s == "A" else "P"].to(state.dev, state.dtype)
    return ms.Metric(am.rdinv(q, 1e-8), f["U"], f["lam"], info={"l": 1.0, "delta": 1e-8})


am.side = polon_side
ms.side = polon_side
sm.run_config = polon_run_config
ms.RULES["polon"] = ms.rule_cand
ms.RULES["polon_d8"] = rule_polon_d8

ckpt, out = sys.argv[1], sys.argv[2]
ck = am.Checkpoint(ckpt)
assert "lrUq_A" in ck.ps[0] and not ck.has_shadow and ck.delta == 1e-4, (list(ck.ps[0])[:12], ck.delta)
toks = shlex.split(ck.meta["cfg_snapshot"]["command"])
nest = [t for t in toks if t in ("--cw_nesterov", "--no-cw_nesterov")][-1]
beta1 = float([toks[i + 1] for i, t in enumerate(toks[:-1]) if t == "--beta1"][-1])
nu_run = (1 - beta1) ** 2 / (1 - beta1 ** 2) if nest == "--no-cw_nesterov" else msf.NU
# orthonormality of the dequantized U on side (0, A): sanity that dq8 matches the storage layout
U0 = polon_side(ck, 0, "A", "cand")["U"]
uorth = float((U0.T @ U0 - torch.eye(U0.shape[1], dtype=U0.dtype)).abs().max())
print(f"polon ckpt step {ck.step} delta {ck.delta} {nest} beta1 {beta1} nu_run {nu_run:.4f} (pipeline NU {msf.NU:.4f}); "
      f"max|UᵀU - I| side (0,A) = {uorth:.3e}", flush=True)
assert uorth < 0.05, uorth
del ck

# the provenance block lands in meta["polon"] through the save() closure: wrap torch.save once
_save = torch.save
PROV = {"ckpt": ckpt, "optimizer": "kl-lowrank-polar-lora (polon)", "lr": float(
    [toks[i + 1] for i, t in enumerate(toks[:-1]) if t == "--lr"][-1]), "nesterov": nest == "--cw_nesterov",
    "nu_run": nu_run, "nu_pipeline": msf.NU, "edge_z_2_over_nu": 2.0 / nu_run,
    "lora_sharp_bseq": float(b_seq), "own_rule_aliases": ["cand", "polon"],
    "caveat": "lr 1.9e-1 and --no-cw_nesterov (nu = (1-b1)^2/(1-b1^2)); the cand arm is lr 0.12 with Nesterov "
              "(nu 0.0706). tau/n/s2/y/cbar do not depend on nu; R1p theta, z_R1 and the nl pi/N use the "
              "pipeline's Nesterov nu and window filter, not this run's.",
    "worktree": WT, "max_uorth_dev_0A": uorth}


def save_with_prov(obj, path, *args, **kw):
    if isinstance(obj, dict) and isinstance(obj.get("meta"), dict) and str(path).startswith(out):
        obj["meta"]["polon"] = PROV
    return _save(obj, path, *args, **kw)


torch.save = save_with_prov
if os.environ.get("POLON_DRYRUN"):
    print("dry run: adapters OK", polon_run_config(am.Checkpoint(ckpt).meta), flush=True)
    sys.exit(0)
sys.argv = [sys.argv[0], "full", "--ckpt", ckpt, "--out", out] + sys.argv[3:]
sm.main()
