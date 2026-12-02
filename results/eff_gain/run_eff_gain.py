"""Effective step gain of the merged-Frobenius rule at polon_seed1 checkpoints, own and swapped precond_delta.

Per unit (arm, ckpt step N, δ): train.main() with the arm's recorded command line, --resume_from ckpt_stepN,
--halt_after_step N+1 (one optimizer step at the full run's lr schedule), eager (no --compile), --resume_branch (so a
δ different from the parent's is allowed), a scratch --checkpoint_dir (nothing saved: N+1 is not a save step).
lora_playground.optim.merged_fro_step is wrapped to record per pair and side:
  u_A = ‖W_A‖_F, u_B = ‖W_B‖_F   the pre-magnitude directions (before the merged-Frobenius normalization)
  d_A = ‖ΔA‖_F,  d_B = ‖ΔB‖_F    the applied step (= s, since dA = W_A/‖W_A‖)
  s, floor hit, lr(t), ‖B ΔA + ΔB A‖_F (pre-step factors)
ε_A = d_A / u_A, ε_B = d_B / u_B.
Usage: python results/eff_gain/run_eff_gain.py --units polon:2000:own,polon:8500:own,...
"""
import argparse
import gc
import json
import os
import shlex
import shutil
import sys
import time

import torch

import lora_playground.optim as optim
import lora_playground.train as train
from lora_playground.utils import collect_lora_pairs_named

CKPT = "/mnt/ceph/users/nghosh/lora_ckpt/polon_seed1"
OUT = "/mnt/home/nghosh/lora/results/eff_gain/raw"
CMDS = {"polon": "/mnt/home/nghosh/lora/results/polon_seed1/ref.out",
        "d8": "/mnt/home/nghosh/lora/results/polon_seed1/d8.out"}
OWN = {"polon": 1e-4, "d8": 1e-8}
OTHER = {"polon": 1e-8, "d8": 1e-4}

REC = {"calls": [], "names": None, "pairs": None}
_orig_mfs = optim.merged_fro_step
_orig_build = train.build_optimizer_from_args


def _rec_mfs(A, B, WA, WB, lr, *a, **k):
    f = sys._getframe(1)
    idxs = list(f.f_locals["idxs"])
    dA, dB, s, hit = _orig_mfs(A, B, WA, WB, lr, *a, **k)
    with torch.no_grad():
        Af, Bf = A.float(), B.float()
        merged = torch.linalg.vector_norm(Bf @ dA.float() + dB.float() @ Af, dim=(-2, -1))
        REC["calls"].append({
            "idxs": idxs,
            "uA": torch.linalg.vector_norm(WA.float(), dim=(-2, -1)).tolist(),
            "uB": torch.linalg.vector_norm(WB.float(), dim=(-2, -1)).tolist(),
            "dA": torch.linalg.vector_norm(dA.float(), dim=(-2, -1)).tolist(),
            "dB": torch.linalg.vector_norm(dB.float(), dim=(-2, -1)).tolist(),
            "s": s.float().tolist(), "hit": hit.tolist(), "merged": merged.tolist(),
            "lr": lr.item() if torch.is_tensor(lr) else float(lr),
            "delta": f.f_locals["self"].delta,
            "step": int(f.f_locals["self"].pair_state[idxs[0]]["step"]),
        })
    return dA, dB, s, hit


def _rec_build(args, bare_model, *a, **k):
    out = _orig_build(args, bare_model, *a, **k)
    opt = out[0] if isinstance(out, tuple) else out
    named = collect_lora_pairs_named(bare_model)
    ptr = {A.data_ptr(): n for A, B, n in named}
    REC["names"] = [ptr.get(p[0].data_ptr(), f"pair_{i}") for i, p in enumerate(opt.pairs)]
    return out


optim.merged_fro_step = _rec_mfs
train.build_optimizer_from_args = _rec_build


def argv_for(arm, step, delta, scratch):
    with open(CMDS[arm]) as fh:
        for line in fh:
            if '"event": "config"' in line:
                cmd = json.loads(line)["command"]
                break
    toks = shlex.split(cmd)
    assert toks[0] == "train_lora.py"
    toks = [t for t in toks[1:] if t != "--compile"]
    toks += ["--resume_from", f"{CKPT}/{arm}/ckpt_step{step}", "--checkpoint_dir", scratch,
             "--halt_after_step", str(step + 1), "--precond_delta", repr(delta), "--resume_branch"]
    return ["train_lora.py"] + toks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", required=True, help="arm:step:own|other,...")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    for u in a.units.split(","):
        arm, step, which = u.split(":")
        step = int(step)
        delta = OWN[arm] if which == "own" else OTHER[arm]
        path = f"{OUT}/{arm}_step{step}_delta{delta:g}.json"
        if os.path.exists(path):
            print(f"[eff_gain] skip {path}", flush=True)
            continue
        scratch = f"/tmp/eff_gain_ckpt/{arm}_{step}_{which}"
        shutil.rmtree(scratch, ignore_errors=True)
        REC["calls"], REC["names"] = [], None
        sys.argv = argv_for(arm, step, delta, scratch)
        t0 = time.time()
        try:
            train.main()
        except SystemExit as e:
            print(f"[eff_gain] SystemExit {e.code}", flush=True)
        dt = time.time() - t0
        calls = REC["calls"]
        assert calls, "merged_fro_step never called"
        steps = {c["step"] for c in calls}
        deltas = {c["delta"] for c in calls}
        assert steps == {step + 1}, steps
        assert deltas == {delta}, deltas
        n_pairs = sum(len(c["idxs"]) for c in calls)
        assert n_pairs == len(REC["names"]), (n_pairs, len(REC["names"]))
        with open(path, "w") as fh:
            json.dump({"arm": arm, "ckpt_step": step, "delta": delta, "which": which, "argv": sys.argv,
                       "names": REC["names"], "calls": calls, "wall_s": dt}, fh)
        print(f"[eff_gain] wrote {path} ({n_pairs} pairs, {dt:.0f}s)", flush=True)
        shutil.rmtree(scratch, ignore_errors=True)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
