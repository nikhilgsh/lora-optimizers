"""How close is --lowrank_dside_power 0.5's metric N to the intended Q̂^1/2, on real one-sided Nystrom checkpoints?

Per pair-side (A: d = d_in, B: d = d_out), from the checkpoint's optimizer state (metric_vs_truth.used_state, then
metric_vs_truth.applied_form so U' is orthonormal and R̂ is exactly the power-1 step's realized metric):
    D  = _rdinv(Q)^-2 (the relative-damped diagonal),   R̂ = I + U'(K' - I)U'ᵀ,
    Q̂  = D^1/2 R̂ D^1/2                    (the power-1 metric: S Sᵀ = Q̂⁻¹),
    S½ = D^-1/4 R̂^-1/4,  S½ S½ᵀ = N⁻¹,  N = D^1/4 R̂^1/2 D^1/4    (what p = 0.5 applies),
    T  = Q̂^-1/4 (dense fp64 eigh)         (the intended operator: T Tᵀ = Q̂^-1/2).
Metric level: μ = eig(N^-1/2 Q̂^1/2 N^-1/2) = eig(S½ᵀ Q̂^1/2 S½). κ_μ = μ_max/μ_min; KL(Q̂^1/2 ‖ N) at the best scale
of N, per dimension, = ½[log mean μ − mean log μ]. Calibrators on the same side: KL(Q̂^1/2 ‖ diag Q̂^1/2) (the diag-only
stand-in) and the reference KL_ε = ½ log((1+ε + 1/(1+ε))/2) of a metric whose eigenvalues are off by a factor (1+ε)^±1
on half the directions each.
Why: ν_U = ‖[½ ln D, P_U]‖_F / √(2k), P_U = U'U'ᵀ (zero iff D^1/2 commutes with R̂ for generic K'; the RMS
log-D spread that leaks across span U), and the K'-weighted within-column spread of ½ ln D.
Step level (stored momenta m_A, m_B; exact msign = fp64 eigh of the r x r Gram, the same for every variant):
    exact   W_A = msign(M_A T_A) T_Aᵀ,        W_B = T_B msign(T_Bᵀ M_B)
    approx  W_A = msign(M_A S½_A) S½_Aᵀ,      W_B = S½_B msign(S½_Bᵀ M_B)       (idealized orthonormal U')
    prod    as approx with the operator the optimizer applies (stored int8 U: X½ = I + U(K^-1/4 - 1)Uᵀ)
then merged_fro_step per pair. Per pair: cos and ‖dX_v − dX_exact‖/‖dX_exact‖ per factor, merged-update cos. Near-null
share of each step in Q̂ (pinv_probe.py's definition, cut c·λ_max(Q̂)).
Checks: dense Q̂ vs opt.realized_dside_metric (one side per shape); 'prod' vs the optimizer's own step() at
lowrank_dside_power=0.5 from the stored state with zero gradient (differs only by PolarExpress vs exact msign).

Usage: python scripts/diag/dside_power_approx.py --ckpt <ckpt_stepN> --out results/dside_power_approx/s<N>.json
"""
import argparse
import json
import math
import os
import re
import sys
import time
from collections import defaultdict

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from metric_vs_truth import applied_form, run_args, used_state  # noqa: E402
from rside_msign_vs_gram import merged_inner  # noqa: E402

from lora_playground.checkpoint import apply_checkpoint, read_checkpoint  # noqa: E402
from lora_playground.optim import MERGED_FRO_FLOOR_FRAC, merged_fro_step  # noqa: E402
from lora_playground.utils import collect_lora_pairs_named  # noqa: E402

T0 = time.time()
NULL_CUTS = (1e-6, 1e-5, 1e-4, 1e-3)
EPS_REF = (0.01, 0.05, 0.1, 0.25, 0.5)
VARIANTS = ("approx", "prod")


def log(**d):
    d["sec"] = round(time.time() - T0, 1)
    print(json.dumps(d), flush=True)


def msign_rows(Z):
    """(r, d) -> (Z Zᵀ)^-1/2 Z, fp64."""
    lam, V = torch.linalg.eigh(Z @ Z.T)
    lam = lam.clamp_min(lam[-1] * 1e-14)
    return (V * lam.rsqrt()) @ V.T @ Z


def kl_ref(eps):
    a = 1.0 + eps
    return 0.5 * math.log((a + 1.0 / a) / 2.0)


def side_ops(D, U, K, Uraw, Kraw, dev):
    """Dense fp64 operators for one side (all d x d, row form: the A side applies them on the right)."""
    D = D.to(dev).double()
    d = D.shape[0]
    I = torch.eye(d, dtype=torch.float64, device=dev)
    if U is None:
        Rh = Rq = I
        nu = spread = 0.0
        k = 0
    else:
        U, K = U.to(dev).double(), K.to(dev).double()
        k = U.shape[1]
        Rh = I + (U * (K - 1.0)) @ U.T                         # R̂
        Rq = I + (U * (K.pow(-0.25) - 1.0)) @ U.T              # R̂^-1/4
        hl = 0.5 * D.log()
        PU = U @ U.T
        C = hl.unsqueeze(1) * PU - PU * hl.unsqueeze(0)
        nu = (C.norm() / math.sqrt(2 * k)).item()
        w = U.square()                                          # column j's weights on coordinates (sum 1)
        mean = (w * hl.unsqueeze(1)).sum(0)
        var = (w * (hl.unsqueeze(1) - mean).square()).sum(0)
        lk = K.log().square()
        spread = ((lk * var).sum() / lk.sum().clamp_min(1e-300)).sqrt().item()
    s2 = D.sqrt()
    Qh = s2.unsqueeze(1) * Rh * s2.unsqueeze(0)
    Qh = 0.5 * (Qh + Qh.T)
    lam, V = torch.linalg.eigh(Qh)
    lam_c = lam.clamp_min(lam[-1] * 1e-15)
    Qh_half = (V * lam_c.sqrt()) @ V.T
    T = (V * lam_c.pow(-0.25)) @ V.T                          # Q̂^-1/4
    Dm4 = D.pow(-0.25)
    Shalf = Dm4.unsqueeze(1) * Rq                              # S½ = D^-1/4 R̂^-1/4
    Z = Shalf.T @ Qh_half @ Shalf
    mu = torch.linalg.eigvalsh(0.5 * (Z + Z.T))
    del Z
    dg = Qh_half.diagonal()
    Zd = Qh_half / dg.sqrt().unsqueeze(1) / dg.sqrt().unsqueeze(0)
    mud = torch.linalg.eigvalsh(0.5 * (Zd + Zd.T))
    del Zd

    def kl(m):
        m = m.clamp_min(1e-300)
        return (0.5 * (m.mean().log() - m.log().mean())).item()

    if Uraw is None:
        Sprod = Dm4.unsqueeze(1) * I
    else:
        Ur, Kr = Uraw.to(dev).double(), Kraw.to(dev).double()
        Sprod = Dm4.unsqueeze(1) * (I + (Ur * (Kr.pow(-0.25) - 1.0)) @ Ur.T)
    met = dict(d=d, k=k, mu_min=mu[0].item(), mu_max=mu[-1].item(), kappa_mu=(mu[-1] / mu[0]).item(),
               log_mu_std=mu.log().std().item(), kl_N=kl(mu), kl_diag=kl(mud),
               lnD_std=(0.5 * D.log()).std().item(), nu_U=nu, colspread=spread,
               logdet_ratio=(mu.log().mean()).item())
    return dict(T=T, S=Shalf, Sprod=Sprod, lam=lam, V=V, met=met, Qh=Qh)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no_check", action="store_true")
    ap.add_argument("--pairs", default="all", help="'all' or comma list of pair indices (smoke)")
    a = ap.parse_args()
    from lora_playground.train import build_model, build_optimizer_from_args, resolve_effective_optimizer
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    ra, cmd = run_args(a.ckpt)
    ra.lowrank_dside_power = 0.5            # optimizer under test; the state is power-independent
    peft, _, svd_rank = build_model(ra, device=dev, dtype=torch.bfloat16, world_size=1, local_rank=0)
    bare = peft.bare_model
    eff, _ = resolve_effective_optimizer(ra)
    opt, _ = build_optimizer_from_args(ra, bare, eff, peft.dense_targets, svd_rank)
    ck = read_checkpoint(a.ckpt, adapter_in_memory=True)
    apply_checkpoint(ck, bare_model=bare, optimizer=opt)
    del ck
    assert opt.precond == "one-sided" and opt.cw_merged_fro and opt.lowrank_rank > 0
    assert opt._dside_half and not opt._lf_on and opt.msign == "full"
    trip = collect_lora_pairs_named(bare, "default")
    n = len(trip)
    assert [id(A) for A, _ in opt.pairs] == [id(A) for A, _, _ in trip]
    lay = []
    for _, _, nm in trip:
        mm = re.search(r"layers\.(\d+)\..*?(\w+_proj)", nm)
        lay.append((int(mm.group(1)), mm.group(2)))
    step = int(opt.pair_state[0]["step"])
    log(event="loaded", ckpt=a.ckpt, step=step, pairs=n, optimizer=eff)

    sides, pairs = [], []
    checked_shapes = set()
    with torch.no_grad():
        todo = range(n) if a.pairs == "all" else [int(x) for x in a.pairs.split(",")]
        for i in todo:
            st = used_state(opt, [i])
            ops = {}
            for sd in ("A", "B"):
                D, U, K, nref, M = st[(i, sd)]
                Ua = Ka = None
                if U is not None:
                    Ua, Ka = applied_form(U, K)
                ops[sd] = side_ops(D, Ua, Ka, U, K, dev)
                met = dict(pair=i, layer=lay[i][0], module=lay[i][1], side=sd, nref=nref, **ops[sd]["met"])
                d = ops[sd]["met"]["d"]
                if (sd, d) not in checked_shapes:       # dense Q̂ here vs the optimizer's realized metric
                    checked_shapes.add((sd, d))
                    Rm = opt.realized_dside_metric(i, sd).to(dev)
                    met["chk_Qh_vs_realized"] = ((ops[sd]["Qh"] - Rm).norm() / Rm.norm()).item()
                    del Rm
                sides.append(met)
                ops[sd]["M"] = M.to(dev).double()
            # steps
            MA, MB = ops["A"]["M"], ops["B"]["M"]
            W = {}
            for v, key in (("exact", "T"), ("approx", "S"), ("prod", "Sprod")):
                SA, SB = ops["A"][key], ops["B"][key]
                WA = msign_rows(MA @ SA) @ SA.T
                WB = SB @ msign_rows((SB.T @ MB).T).T
                W[v] = (WA, WB)
            Aw = opt.pairs[i][0].detach().double().unsqueeze(0)
            Bw = opt.pairs[i][1].detach().double().unsqueeze(0)
            Dl = {}
            for v, (WA, WB) in W.items():
                dA, dB, _, _ = merged_fro_step(Aw, Bw, WA.unsqueeze(0), WB.unsqueeze(0), 1.0,
                                               opt.cw_merged_lora_scale, opt.lora_plus_multiplier,
                                               MERGED_FRO_FLOOR_FRAC)
                Dl[v] = (-dA.double(), -dB.double())
            row = dict(pair=i, layer=lay[i][0], module=lay[i][1])
            mE = merged_inner(Aw, Bw, *Dl["exact"], *Dl["exact"])
            for v in VARIANTS:
                mV = merged_inner(Aw, Bw, *Dl[v], *Dl[v])
                mX = merged_inner(Aw, Bw, *Dl[v], *Dl["exact"])
                row[f"{v}_merged_cos"] = (mX / (mV * mE).sqrt()).item()
                for si, sd in ((0, "A"), (1, "B")):
                    X, Y = Dl[v][si][0], Dl["exact"][si][0]
                    row[f"{v}_cos_{sd}"] = ((X * Y).sum() / (X.norm() * Y.norm())).item()
                    row[f"{v}_rel_{sd}"] = ((X - Y).norm() / Y.norm()).item()
            for si, sd in ((0, "A"), (1, "B")):
                lam, V = ops[sd]["lam"], ops[sd]["V"]
                for c in NULL_CUTS:
                    Vs = V[:, lam >= c * lam[-1]]
                    for v in ("exact",) + VARIANTS:
                        X = Dl[v][si][0]
                        X = X if sd == "A" else X.T
                        row[f"null_{sd}_{v}_{c:g}"] = (1 - (X @ Vs).square().sum() / X.square().sum()).item()
            pairs.append(row)
            del ops, W, Dl
            if i % 14 == 0:
                log(event="pair", i=i, **{k: round(v, 5) for k, v in row.items() if "merged_cos" in k})
        torch.cuda.empty_cache()

    chk = None
    if not a.no_check:      # 'prod' vs the optimizer's own p = 0.5 step (PolarExpress msign) from the stored state
        params = [p for A, B, _ in trip for p in (A, B)]
        S = opt.pair_state
        with torch.no_grad():
            P0 = [p.detach().clone() for p in params]
            for p in params:
                p.grad = torch.zeros_like(p)
            opt.step()
            cos_list = []
            for i in range(n):
                st = used_state(opt, [i])          # post-step state: m <- b1 m (zero grad); D, U, K unchanged
                Ss = {}
                for sd in ("A", "B"):
                    D, U, K, _, M = st[(i, sd)]
                    Dm4 = D.to(dev).double().pow(-0.25)
                    I = torch.eye(D.shape[0], dtype=torch.float64, device=dev)
                    X = I if U is None else I + (U.to(dev).double() * (K.to(dev).double().pow(-0.25) - 1.0)) @ U.to(dev).double().T
                    Ss[sd] = (Dm4.unsqueeze(1) * X, M.to(dev).double())
                (SA, MA), (SB, MB) = Ss["A"], Ss["B"]
                WA = msign_rows(MA @ SA) @ SA.T
                WB = SB @ msign_rows((SB.T @ MB).T).T
                Aw, Bw = P0[2 * i].double().unsqueeze(0), P0[2 * i + 1].double().unsqueeze(0)
                dA, dB, _, _ = merged_fro_step(Aw, Bw, WA.unsqueeze(0), WB.unsqueeze(0), 1.0,
                                               opt.cw_merged_lora_scale, opt.lora_plus_multiplier,
                                               MERGED_FRO_FLOOR_FRAC)
                for si, X in ((0, -dA[0]), (1, -dB[0])):
                    Y = P0[2 * i + si].double() - params[2 * i + si].detach().double()
                    cos_list.append(((X * Y).sum() / (X.norm() * Y.norm()).clamp_min(1e-30)).item())
        cs = sorted(cos_list)
        chk = dict(min_cos=cs[0], p10_cos=cs[len(cs) // 10], median_cos=cs[len(cs) // 2])
        log(event="check", **chk)

    res = dict(ckpt=a.ckpt, step=step, command=cmd, args=vars(a), kl_ref={f"{e:g}": kl_ref(e) for e in EPS_REF},
               sides=sides, pairs=pairs, check=chk, git=os.popen("git rev-parse HEAD").read().strip())
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    log(event="done", out=a.out)


if __name__ == "__main__":
    main()
