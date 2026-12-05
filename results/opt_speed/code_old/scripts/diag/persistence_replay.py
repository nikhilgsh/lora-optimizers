"""Multi-step persistence of LoRA factor steps under three conditioners replayed from ONE checkpoint state.

Question: does whitening pay where step energy goes to persistent directions and cost where it moves energy into
directions whose steps cancel? (docs/notes/lora_effective_schedule.md §8, persistence; the windowed definitions mirror
scripts/diag/llm_persist.py and lora_playground/persist_probe.py.)

ARMS (same start state θ_t, optimizer state, and the same sequence of B128 batches; run clip, wd and lr schedule;
low-rank U, K refresh frozen in every arm so the d-side metric stays fixed over the replay):
  recipe   precond one-sided (identity r side), Nyström d side (diag + rank-k)
  rwhite   precond product   (r side whitened by C_B^-1/2, C_A^-1/2), Nyström d side
  diag     precond one-sided, d side diagonal only (low-rank K := 1, so R = I + U(K-I)Uᵀ = I)

FIXED BASES at θ_t (shared by all arms; from metric_vs_truth.used_state: Q̂ = D_A^½ R_A D_A^½, P̂ = D_B^½ R_B D_B^½):
  r side (every pair): e_j = eigvecs of C_B = Bᵀ P̂ B (A side), of C_A = A Q̂ Aᵀ (B side); c_j their eigenvalues.
  d side (--dside_layers): v_j = eigvecs of Q̂ (A side, d_in) and P̂ (B side, d_out); q_j their eigenvalues.
Per step t and direction j: r side A: ||e_jᵀ ΔA_t||², B: ||ΔB_t e_j||²; d side A: ||ΔA_t v_j||², B: ||v_jᵀ ΔB_t||².
Snapshots of (A, B) every --win steps give the net displacement over any aligned window.

Output per arm: npz with, per (pair, side, basis), step energies e[t, j] and window displacements
N[w, j] = ||proj(X_{(w+1)W} − X_{wW})||² for the base windows of W = --win steps (longer windows are formed in the
summary from the snapshots' sums: N over a union needs X at its ends, so the npz also stores, per pair, the projected
snapshot differences for every boundary pair (s, e) on the window grid).

    python scripts/diag/persistence_replay.py --ckpt <ckpt_stepN> --arm recipe --steps 32 --out <npz>
"""
import argparse
import copy
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers

ARMS = {"recipe": "one-sided", "rwhite": "product", "diag": "one-sided"}


def log(**kw):
    print(json.dumps(kw), flush=True)


def eig_desc(M):
    lam, U = torch.linalg.eigh(0.5 * (M + M.T))
    return lam.flip(-1), U.flip(-1)


def dense_metric(D, U, K):
    """D^½ (I + U (K − 1) Uᵀ) D^½ (fp64); U None -> diag(D)."""
    M = torch.diag(D)
    if U is not None:
        sq = D.sqrt()
        Us = sq.unsqueeze(1) * U
        M = M + (Us * (K - 1.0)) @ Us.T
    return M


def r_grams(A, B, stA, stB):
    """C_B = Bᵀ P̂ B (r x r, A side) and C_A = A Q̂ Aᵀ (B side) without forming the d x d metrics."""
    def quad(F, st):                               # F: d x r ; returns Fᵀ M F
        D, U, K = st
        Fs = D.sqrt().unsqueeze(1) * F
        C = Fs.T @ Fs
        if U is not None:
            W = U.T @ Fs                            # k x r
            C = C + W.T @ ((K - 1.0).unsqueeze(1) * W)
        return C
    return quad(B, stB), quad(A.T, stA)


def proj_energy(dA, dB, b):
    """Per-direction energies of one step under the bases b = dict(rA, rB, dA?, dB?) (all fp64 on GPU)."""
    out = {"rA": (b["rA"].T @ dA).pow(2).sum(1), "rB": (dB @ b["rB"]).pow(2).sum(0)}
    if "dA" in b:
        out["dA"] = (dA @ b["dA"]).pow(2).sum(0)
        out["dB"] = (b["dB"].T @ dB).pow(2).sum(1)
    return out


def _git():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return None


def run(a):
    from amuse_rdom import _NoStep, setup_env
    from metric_vs_truth import run_args, used_state
    from lora_playground.checkpoint import apply_checkpoint, read_checkpoint
    from lora_playground.train import build_optimizer_from_args, hold_power_lambda, resolve_effective_optimizer
    from lora_playground.training_kernel import run_one_train_step

    env = setup_env([f"x={a.ckpt}"], 1)
    dev, peft, bare, model, pairs, plist = env.dev, env.peft, env.bare, env.model, env.pairs, env.plist
    env.restore_dtypes()
    ra, cmd = run_args(a.ckpt)
    ck = read_checkpoint(a.ckpt)
    step0 = int(ck["meta"]["step"])
    eff, _ = resolve_effective_optimizer(ra)
    names = [n.replace("base_model.model.model.", "").replace(".lora_A.default.weight", "")
             for n in env.lora_names[0::2]]
    ra2 = copy.copy(ra)
    ra2.precond = ARMS[a.arm]
    opt, _ = build_optimizer_from_args(ra2, bare, eff, peft.dense_targets, env.svd_rank)
    assert opt.precond == ARMS[a.arm], opt.precond
    apply_checkpoint(ck, bare_model=bare, optimizer=opt)
    assert all(x is y for xs, ys in zip(opt.pairs, pairs) for x, y in zip(xs, ys)), "adapter load replaced params"
    assert all(float(B.abs().max()) > 0 for _, B in pairs), "B = 0: checkpoint not applied"
    assert opt.lowrank_rank > 0, "run has no low-rank part"
    opt.lowrank_refresh_every = 10 ** 9            # freeze U, K over the replay (every arm)
    opt.lowrank_refresh_warmup = False

    # ---- fixed bases from the start state (before any arm-specific modification)
    st = used_state(opt, range(len(pairs)))
    dsel = [i for i, n in enumerate(names) if int(n.split("layers.")[1].split(".")[0]) in a.dside_layers]
    bases, lams = [], []
    with torch.no_grad():
        for i, (A, B) in enumerate(pairs):
            g = lambda s: tuple(None if x is None else x.double().to(dev) for x in st[(i, s)][:3])
            sA, sB = g("A"), g("B")
            CB, CA = r_grams(A.detach().double(), B.detach().double(), sA, sB)
            cb, Eb = eig_desc(CB)
            ca, Ea = eig_desc(CA)
            b, l = {"rA": Eb, "rB": Ea}, {"rA": cb.cpu().numpy(), "rB": ca.cpu().numpy()}
            if i in dsel:
                qa, Va = eig_desc(dense_metric(*sA))
                pb, Vb = eig_desc(dense_metric(*sB))
                b.update(dA=Va.float().double(), dB=Vb.float().double())
                l.update(dA=qa.cpu().numpy(), dB=pb.cpu().numpy())
            bases.append(b)
            lams.append(l)
    del st
    log(event="bases", n_pairs=len(pairs), dside=[names[i] for i in dsel], sec=round(time.time() - env.t0, 1))

    if a.arm == "diag":                            # K := 1 -> rank-k correction off, d side = D only
        for s in opt._lr_store.values():
            s["K"].fill_(1.0)
        opt._lr_cache = {}

    rows = a.rows
    ds_len = len(__import__("datasets").load_from_disk(os.path.join(ra.data_dir, "train")))
    lo = ds_len - a.steps * rows - a.row_offset    # train tail, unseen by the 1125 x 128-row runs; same rows in every arm
    log(event="setup", arm=a.arm, step0=step0, rows_lo=lo, precond=opt.precond, lr_base=ra.lr)

    snaps = [[(A.detach().float().cpu(), B.detach().float().cpu()) for A, B in pairs]]
    E = {k: [] for k in ("rA", "rB", "dA", "dB")}
    losses, lrs, clips = [], [], []
    t_steps = time.time()
    for t in range(a.steps):
        model.train()
        dl = env.loader(lo + t * rows, rows, ra.batch_size)
        it = iter(dl)
        loss, ntok, _, _ = run_one_train_step(model, _NoStep(model), it, dl, grad_accum_steps=rows // ra.batch_size,
                                              max_grad_norm=None, device=dev)
        clip = float(torch.nn.utils.clip_grad_norm_(plist, ra.max_grad_norm)) if ra.max_grad_norm > 0 else None
        lr = ra.lr * hold_power_lambda(step0 + t, max_steps=ra.max_steps, hold_frac=ra.hold_frac,
                                       decay_power=ra.decay_power) if ra.lr_scheduler_type == "hold_power" else ra.lr
        for gr in opt.param_groups:
            gr["lr"] = lr
        prev = [(A.detach().double(), B.detach().double()) for A, B in pairs]
        opt.step()
        model.zero_grad(set_to_none=True)
        with torch.no_grad():
            per = {k: [] for k in E}
            for i, (A, B) in enumerate(pairs):
                e = proj_energy(A.detach().double() - prev[i][0], B.detach().double() - prev[i][1], bases[i])
                for k, v in e.items():
                    per[k].append(v.cpu().numpy())
            for k in E:
                E[k].append(per[k])
        del prev
        losses.append(loss / ntok)
        lrs.append(lr)
        clips.append(clip)
        if (t + 1) % a.win == 0:
            snaps.append([(A.detach().float().cpu(), B.detach().float().cpu()) for A, B in pairs])
        if t < 2 or (t + 1) % 8 == 0:
            log(event="step", t=t, loss=loss / ntok, lr=lr, clip=clip,
                sec_per_step=round((time.time() - t_steps) / (t + 1), 2))

    # ---- projected displacements between every pair of snapshot boundaries (s < e)
    nb = len(snaps)
    out = {"names": np.array(names), "dsel": np.array(dsel), "losses": np.array(losses), "lrs": np.array(lrs)}
    with torch.no_grad():
        for i in range(len(pairs)):
            for s in range(nb):
                for e in range(s + 1, nb):
                    dA = (snaps[e][i][0] - snaps[s][i][0]).double().to(dev)
                    dB = (snaps[e][i][1] - snaps[s][i][1]).double().to(dev)
                    for k, v in proj_energy(dA, dB, bases[i]).items():
                        out[f"N_{k}_{i}_{s}_{e}"] = v.cpu().numpy()
            for k, v in lams[i].items():
                out[f"lam_{k}_{i}"] = v
    for k in ("rA", "rB"):
        out[f"E_{k}"] = np.array(E[k])                         # steps x pairs x r
    for k in ("dA", "dB"):
        for jj, i in enumerate(dsel):
            out[f"E_{k}_{i}"] = np.array([E[k][t][jj] for t in range(a.steps)])   # steps x d
    meta = dict(ckpt=a.ckpt, arm=a.arm, precond=ARMS[a.arm], step0=step0, steps=a.steps, win=a.win, rows=rows,
                rows_lo=lo, lr_base=ra.lr, run_command=cmd, script_argv=sys.argv, git_commit=_git(),
                sec=round(time.time() - env.t0, 1), sec_per_step=round((time.time() - t_steps) / a.steps, 2),
                peak_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez_compressed(a.out, **out)
    json.dump(meta, open(a.out.replace(".npz", ".json"), "w"), indent=1)
    log(event="done", out=a.out, **{k: meta[k] for k in ("sec", "sec_per_step", "peak_gb")})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--arm", choices=sorted(ARMS), required=True)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--win", type=int, default=8, help="snapshot spacing (base window length)")
    ap.add_argument("--rows", type=int, default=128)
    ap.add_argument("--row_offset", type=int, default=0)
    ap.add_argument("--dside_layers", type=lambda s: [int(x) for x in s.split(",")], default=[3, 11])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    assert a.steps % a.win == 0
    run(a)


if __name__ == "__main__":
    main()
