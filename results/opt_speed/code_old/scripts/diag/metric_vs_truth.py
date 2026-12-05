"""How far is the metric kl-lowrank-polar-lora USES at step T from the TRUE metric
at the step-T parameters?

Estimator (LowRankCurvatureWhitenLoRA, optim.py: the kl_coupled diag_metric branch of
CurvatureWhitenLoRA._cw_apply_grouped feeding _lowrank_observe). Per step, per pair, the
observation is

    H_A = g_Aᵀ C_B⁻¹ g_A / r   (d_in x d_in),   H_B = g_B C_A⁻¹ g_Bᵀ / r   (d_out x d_out),

g = the clipped, accum-averaged factor gradient of one optimizer step, C_B⁻¹ / C_A⁻¹ the
r x r inverses the step builds from the optimizer state (Gram NS of Bᵀ P̂ B, A Q̂ Aᵀ). The
diagonal Q (P) is the EMA of diag(H_A) (diag(H_B)); the Nyström sketch tracks the EMA of
H in Dw-whitened coordinates.

TRUTH at step T: parameters and optimizer state frozen at the checkpoint, C⁻¹ captured
from one real optimizer step on that state (params restored afterwards), then N fresh
minibatch gradients at the run's batch size (rows disjoint from each other) and
T = mean_n H(g_n). N is grown until the two halves (even / odd draws) agree.

USED at step T: the metric step T+1 applies, from the checkpoint's optimizer state:
    Q̂ = D^1/2 (I + U (K - I) Uᵀ) D^1/2,  D = _rdinv(Q)^-2 (the relative-damped diagonal)
(diag-only: D alone).

Score per pair/side (scripts/diag/head_tail.kl_best_scale, structure_kl.damp):
    closed(S) = 1 - KL(T̃‖S) / KL(T̃‖diag T̃),   T̃ = damp(T, δ),
KL at the best overall scale of S (the method normalizes the metric's scale away).
Decision proxy: cos between the preconditioned momenta M S⁻¹ and M T̃⁻¹ (A side;
S⁻¹ M on B), the stored momentum M at step T.

Gates reported: split-half closed(T̃_odd ‖ T̃_even), the scores of other checkpoints'
USED and of the step-0 metric (identity) against this truth, and closed of T̃ with its
top-m eigenvectors rotated by angle θ into its bottom-m eigenvectors (must fall
monotonically in θ).
"""
import argparse
import json
import math
import os
import re
import shlex
import subprocess
import sys
import time

import torch
from datasets import load_from_disk
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from structure_kl import damp, logdet  # noqa: E402
from head_tail import kl_best_scale  # noqa: E402

MODS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


# ── pure scoring (CPU-testable) ────────────────────────────────────────────────

def used_dense(D, U=None, K=None):
    """D^1/2 (I + U (K - I) Uᵀ) D^1/2 as a dense d x d matrix (U: d x k, K: k)."""
    s = D.sqrt()
    R = torch.eye(D.shape[0], dtype=D.dtype, device=D.device)
    if U is not None:
        R = R + (U * (K - 1.0)) @ U.T
    return s.unsqueeze(1) * R * s.unsqueeze(0)


def closed(Tt, S, ldT=None, kd=None):
    """1 - KL(Tt‖S)/KL(Tt‖diag Tt), KL at the best scale of S. Tt already damped."""
    ldT = logdet(Tt) if ldT is None else ldT
    kd = kl_best_scale(Tt, torch.diag(Tt.diagonal()), ldT) if kd is None else kd
    return 1.0 - kl_best_scale(Tt, S, ldT) / kd


def rotate_top(Tt, m, theta):
    """Tt with its top-m eigenvectors rotated by theta (radians) into its bottom-m ones."""
    ev, V = torch.linalg.eigh(Tt)
    d = V.shape[1]
    m = min(m, d // 2)
    top, bot = V[:, d - m:].clone(), V[:, :m].clone()
    V2 = V.clone()
    V2[:, d - m:] = math.cos(theta) * top + math.sin(theta) * bot
    V2[:, :m] = -math.sin(theta) * top + math.cos(theta) * bot
    S = (V2 * ev) @ V2.T
    return 0.5 * (S + S.T)


def pre_cos(M, S, Tt, side):
    """cos(M S⁻¹, M Tt⁻¹) (A: M r x d) or cos(S⁻¹ M, Tt⁻¹ M) (B: M d x r)."""
    X = M.T if side == "A" else M
    a = torch.cholesky_solve(X, torch.linalg.cholesky(0.5 * (S + S.T)))
    b = torch.cholesky_solve(X, torch.linalg.cholesky(Tt))
    return (a * b).sum().item() / (a.norm() * b.norm()).clamp_min(1e-30).item()


# ── model / optimizer plumbing ─────────────────────────────────────────────────

def run_args(ckpt):
    from lora_playground.train import make_parser
    cmd = json.load(open(os.path.join(ckpt, "meta.json")))["cfg_snapshot"]["command"]
    a = make_parser().parse_args(shlex.split(cmd)[1:])
    a.compile = False
    a.checkpoint_dir = a.resume_from = None
    return a, cmd


def applied_form(U, K):
    """(U', K') with orthonormal U' such that I + U'(K'-1)U'ᵀ = X^-2, X = I + U(K^-1/2 - 1)Uᵀ the operator the step
    applies (LowRankCurvatureWhitenLoRA._lowrank_isqrt). The stored U is int8-compressed (UᵀU = I to ~2e-3), so
    used_dense's I + U(K-1)Uᵀ is not PD once K falls below that error (K clamps at 1e-8 on Qwen2.5-1.5B's k/v output
    sides); X^-2 is the metric the step actually realizes and equals used_dense to O(‖UᵀU - I‖) otherwise."""
    U, K = U.double(), K.double()
    Q, Rr = torch.linalg.qr(U)
    s, V = torch.linalg.eigh(Rr @ torch.diag(K.rsqrt() - 1.0) @ Rr.T)
    lam = 1.0 + s
    assert lam.min() > 0, lam.min().item()
    return Q @ V, lam.pow(-2)        # float64: in float32, UᵀU - I ~ 1e-7 swamps K' at the 1e-8 clamp


def used_state(opt, idx):
    """{(i, side): (D, U|None, K|None, nref, M)} on CPU for pairs idx, read from opt."""
    out = {}
    S = opt.pair_state
    for i in idx:
        Q, P = S[i]["Q"].float(), S[i]["P"].float()
        D = {"A": opt._rdinv(Q, partner_trace=P.sum(-1, keepdim=True)).square().reciprocal(),
             "B": opt._rdinv(P, partner_trace=Q.sum(-1, keepdim=True)).square().reciprocal()}
        lr = None
        for idxs, _ in opt._lr_groups.items():
            if i in idxs:
                j = idxs.index(i)
                lr = (opt._lowrank_group(list(idxs)), j, idxs)
        for side in ("A", "B"):
            U = K = None
            nref = 0
            if lr is not None and lr[0] is not None:
                g, j, idxs = lr
                U = g[side][0]
                st = opt._store(list(idxs), side)
                # K straight from the store: km1 + 1 (km1 = K - 1 in fp32) rounds K < ~6e-8 to 0, and the refresh
                # clamps K at 1e-8 (seen on Qwen2.5-1.5B's 256-wide k/v output sides), which made M singular
                U, K = U[j].float().cpu(), st["K"][j].float().cpu()
                nref = int(st["nref"][j])
                if getattr(opt, "_lf_on", False):   # lowrank_floor_ref="lambda_max": the floored D, U', K'
                    D[side], U, K = opt.applied_dside_factors(i, side)
            out[(i, side)] = (D[side].cpu(), U, K, nref, S[i][f"m_{side}"].float().cpu())
    opt._lr_cache = {}
    return out


class _NoStep:
    def __init__(self, params):
        self.params = params

    def zero_grad(self, set_to_none=True):
        for p in self.params:
            p.grad = None

    def step(self):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="ckpt_step<N> dir (truth parameters + USED state)")
    ap.add_argument("--other_ckpts", default="", help="comma list: their USED scored against THIS truth")
    ap.add_argument("--layers", default="1,8,15")
    ap.add_argument("--n_draws", type=int, default=32, help="initial N")
    ap.add_argument("--n_max", type=int, default=128)
    ap.add_argument("--split_target", type=float, default=0.98,
                    help="grow N (x2) until the MEDIAN split-half closed >= target")
    ap.add_argument("--data_offset", type=int, default=300_000)
    ap.add_argument("--rot_m", type=int, default=32)
    ap.add_argument("--rot_deg", default="0,2,5,10,20,45,90")
    ap.add_argument("--no_rot", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from lora_playground.checkpoint import apply_checkpoint, read_checkpoint
    from lora_playground.data import PackingCollator
    from lora_playground.train import build_model, build_optimizer_from_args, resolve_effective_optimizer
    from lora_playground.training_kernel import run_one_train_step
    from lora_playground.utils import collect_lora_pairs_named

    t0 = time.time()
    dev = torch.device("cuda")
    ra, cmd = run_args(a.ckpt)
    delta = ra.precond_delta
    peft, _, svd_rank = build_model(ra, device=dev, dtype=torch.bfloat16, world_size=1, local_rank=0)
    bare, model = peft.bare_model, peft.train_model
    eff, _ = resolve_effective_optimizer(ra)
    opt, _ = build_optimizer_from_args(ra, bare, eff, peft.dense_targets, svd_rank)
    assert type(opt).__name__ == "LowRankCurvatureWhitenLoRA", type(opt)
    named = collect_lora_pairs_named(bare, "default")
    assert all(n[0] is p[0] for n, p in zip(named, opt.pairs)) and len(named) == len(opt.pairs)
    layers = [int(x) for x in a.layers.split(",")]
    idx, names = [], {}
    for i, (_, _, name) in enumerate(named):
        m = re.search(r"layers\.(\d+)\..*?(\w+_proj)", name)
        if m and int(m.group(1)) in layers:
            idx.append(i); names[i] = (int(m.group(1)), m.group(2))
    assert len(idx) == 7 * len(layers), len(idx)

    # USED of the other checkpoints (positive controls), then this checkpoint's.
    others = {}
    for oc in [x for x in a.other_ckpts.split(",") if x]:
        apply_checkpoint(read_checkpoint(oc), bare_model=bare, optimizer=opt)
        others[oc] = used_state(opt, idx)
    meta = apply_checkpoint(read_checkpoint(a.ckpt), bare_model=bare, optimizer=opt)
    step_T = int(opt.pair_state[0]["step"])
    used = used_state(opt, idx)
    print(json.dumps({"event": "loaded", "ckpt": a.ckpt, "step": step_T, "meta_step": meta.get("step"),
                      "nref": {f"{i}{s}": used[(i, s)][3] for i in idx[:2] for s in "AB"}}), flush=True)

    # data: contiguous block of packed rows, one minibatch = batch_size * accum rows
    accum = ra.grad_accum_steps
    rows_per = ra.batch_size * accum
    ds = load_from_disk(os.path.join(ra.data_dir, "train"))
    n_rows = (1 + a.n_max) * rows_per
    start = min(a.data_offset, len(ds) - n_rows)
    ds = ds.select(range(start, start + n_rows))
    dl = DataLoader(ds, batch_size=ra.batch_size, shuffle=False, num_workers=2, drop_last=True,
                    collate_fn=PackingCollator(seq_length=ra.max_seq_length, mask_dtype=torch.bfloat16))
    it = iter(dl)
    model.train()

    # capture C_B⁻¹, C_A⁻¹ from one real step on the checkpoint state; restore params after
    cap = {}
    orig = opt._lowrank_observe

    def observe(idxs, gA, PAinv, gB, QBinv, cb):
        for j, i in enumerate(idxs):
            if i in names:
                cap[i] = dict(CBinv=PAinv[j].float().clone(), CAinv=QBinv[j].float().clone(),
                              gA=gA[j].float().clone(), gB=gB[j].float().clone())
        return orig(idxs, gA, PAinv, gB, QBinv, cb)
    opt._lowrank_observe = observe
    lora = [p for A, B in opt.pairs for p in (A, B)]
    saved = [p.detach().clone() for p in lora]
    _, _, it, _ = run_one_train_step(model, opt, it, dl, grad_accum_steps=accum,
                                     max_grad_norm=ra.max_grad_norm, device=dev)
    gcheck = max(((opt.pairs[i][0].grad.float() - cap[i]["gA"]).norm()
                  / cap[i]["gA"].norm().clamp_min(1e-30)).item() for i in idx)
    with torch.no_grad():
        for p, s in zip(lora, saved):
            p.copy_(s)
    del saved
    opt._lowrank_observe = orig
    assert set(cap) == set(idx), "observation not captured for every selected pair (small-side path?)"
    whit = {}
    for i in idx:
        r = cap[i]["gA"].shape[0]
        KA = torch.linalg.cholesky(0.5 * (cap[i]["CBinv"] + cap[i]["CBinv"].T))
        KB = torch.linalg.cholesky(0.5 * (cap[i]["CAinv"] + cap[i]["CAinv"].T))
        whit[i] = (KA, KB, r)
    del cap
    torch.cuda.empty_cache()

    # draws
    nostep = _NoStep(lora)
    acc = {(i, s, h): None for i in idx for s in "AB" for h in (0, 1)}
    n_done = 0

    def draw(n):
        nonlocal it, n_done
        for _ in range(n):
            _, _, it, _ = run_one_train_step(model, nostep, it, dl, grad_accum_steps=accum,
                                             max_grad_norm=ra.max_grad_norm, device=dev)
            h = n_done % 2
            with torch.no_grad():
                for i in idx:
                    KA, KB, r = whit[i]
                    A, B = opt.pairs[i]
                    X = {"A": KA.T @ A.grad.float() / r ** 0.5,
                         "B": KB.T @ B.grad.float().T / r ** 0.5}
                    for s in "AB":
                        H = X[s].T @ X[s]
                        k = (i, s, h)
                        acc[k] = H if acc[k] is None else acc[k].add_(H)
            n_done += 1

    def split_scores():
        out = {}
        for i in idx:
            for s in "AB":
                T0 = damp(acc[(i, s, 0)] / (n_done // 2), delta)
                T1 = damp(acc[(i, s, 1)] / (n_done - n_done // 2), delta)
                out[(i, s)] = 0.5 * (closed(T0, T1) + closed(T1, T0))
        return out

    n_target = a.n_draws
    while True:
        draw(n_target - n_done)
        sp = split_scores()
        med = sorted(sp.values())[len(sp) // 2]
        print(json.dumps({"event": "split", "N": n_done, "median": med, "min": min(sp.values()),
                          "sec": time.time() - t0}), flush=True)
        if med >= a.split_target or n_done >= a.n_max:
            break
        n_target = min(2 * n_done, a.n_max)

    rows = []
    rot_deg = [float(x) for x in a.rot_deg.split(",")]
    for i in idx:
        for s in "AB":
            T = (acc[(i, s, 0)] + acc[(i, s, 1)]) / n_done
            Tt = damp(T, delta)
            ldT = logdet(Tt)
            kd = kl_best_scale(Tt, torch.diag(Tt.diagonal()), ldT)
            D, U, K, nref, M = used[(i, s)]
            Dg = D.to(dev)
            S_used = used_dense(Dg, U.to(dev) if U is not None else None, K.to(dev) if K is not None else None)
            S_diag = torch.diag(Dg)
            Mg = M.to(dev)
            row = dict(pair=i, layer=names[i][0], module=names[i][1], side=s, d=T.shape[0], step=step_T,
                       N=n_done, batch_rows=rows_per, nref=nref, kl_diag_truth=kd,
                       split_closed=sp[(i, s)],
                       closed_used=closed(Tt, S_used, ldT, kd), closed_diag=closed(Tt, S_diag, ldT, kd),
                       closed_identity=closed(Tt, torch.eye(Tt.shape[0], device=dev), ldT, kd),
                       cos_used=pre_cos(Mg, S_used, Tt, s), cos_diag=pre_cos(Mg, S_diag, Tt, s),
                       cos_identity=pre_cos(Mg, torch.eye(Tt.shape[0], device=dev), Tt, s),
                       cos_truthdiag=pre_cos(Mg, torch.diag(Tt.diagonal()), Tt, s))
            for oc, ou in others.items():
                tag = os.path.basename(oc.rstrip("/"))
                D2, U2, K2, _, _ = ou[(i, s)]
                S2 = used_dense(D2.to(dev), U2.to(dev) if U2 is not None else None,
                                K2.to(dev) if K2 is not None else None)
                row[f"closed_used@{tag}"] = closed(Tt, S2, ldT, kd)
                row[f"closed_diag@{tag}"] = closed(Tt, torch.diag(D2.to(dev)), ldT, kd)
            if not a.no_rot:
                row["rot"] = {f"{dg:g}": closed(Tt, rotate_top(Tt, a.rot_m, math.radians(dg)), ldT, kd)
                              for dg in rot_deg}
            rows.append(row)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}),
                  flush=True)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(args=vars(a), command=cmd, step=step_T, N=n_done, grad_capture_relerr=gcheck,
                   git_commit=commit, seconds=time.time() - t0, rows=rows), open(a.out, "w"), indent=1)
    print(json.dumps({"event": "done", "out": a.out, "sec": time.time() - t0, "gcheck": gcheck}), flush=True)


if __name__ == "__main__":
    main()
