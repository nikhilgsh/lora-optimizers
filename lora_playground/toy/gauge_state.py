"""Gauge-drift staleness of optimizer state: CPU toy with a positive control (lora_playground.gauge_transport).

Instance: the linear teacher-student population of lora_playground.toy.population (y = D* x + noise, adapter B A,
A: r x d, B: d x r, B0 = 0), minibatch factor gradients G_A = Bᵀ G, G_B = G Aᵀ with G = (B A - D*) X Xᵀ/b - s E Xᵀ/b.
Optimizer: the vendored DiMuon (lora_playground.third_party.dimuon.Dimuon, run unmodified; fp64 Polar Express,
fp64 state so its momentum equals the raw tracker exactly). The trajectory is batched over a grid of injected drift
sizes eps (leading dim L, same data draws for every eps).

Injected gauge drift, applied after every optimizer step (exact, leaves B A unchanged):
    scale: (A, B) -> ((1 + c_t eps) A, B / (1 + c_t eps)), c_t = +-1 flipping every --half_period steps (bounded)
    rot  : (A, B) -> (Q A, B Qᵀ), Q = expm(eps Z), Z a fixed skew matrix with ||Z||_F / sqrt(r) = 1
Per step the gauge component X_t of the whole displacement (optimizer + injection) is measured by least squares and
used to transport the 'tr' trackers (momentum beta1 = 0.9, diagonal second moment beta2 = 0.99); the 'raw' trackers
are never transported; an r x r Gram tracker (EMA[G_A G_Aᵀ]/d_in, EMA[G_Bᵀ G_B]/d_out, beta2; PoLoRA-like) is kept
raw and transported too (score D_C, gauge_transport.gram_score). At frozen checkpoints K fresh gradients score both (gauge_transport.mean_score,
second_moment_score). Drift normalisation: delta_b = ||D_b||_F / sqrt(r), D_b <- b (D_b + X_t) (GaugeDriftLog).
"""
import argparse
import json
import math

import torch

from lora_playground import gauge_transport as gt
from lora_playground.third_party.dimuon import Dimuon
from lora_playground.toy.population import linear_instance


def add_args(p):
    p.add_argument("--kind", choices=["scale", "rot"], default="rot")
    p.add_argument("--eps", default="0,1e-4,3e-4,1e-3,3e-3,1e-2")
    p.add_argument("--d", type=int, default=64); p.add_argument("--r", type=int, default=8)
    p.add_argument("--batch", type=int, default=32); p.add_argument("--noise_std", type=float, default=1.0)
    p.add_argument("--alpha", type=float, default=0.5); p.add_argument("--xalpha", type=float, default=1.0)
    p.add_argument("--dnorm", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=3e-3); p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--beta1", type=float, default=0.9); p.add_argument("--beta2", type=float, default=0.99)
    p.add_argument("--half_period", type=int, default=200)
    p.add_argument("--ckpt_from", type=int, default=600)
    p.add_argument("--K", type=int, default=512, help="fresh gradient draws per checkpoint")
    p.add_argument("--B0", type=float, default=0.0,
                   help="init scale of B (0 = PEFT zero init); with --lr 0 the state moves only by the injected gauge, "
                        "which isolates the scorer: E[D_m] must then equal the raw momentum's frame error")
    p.add_argument("--gram_ridge", type=float, default=1e-3,
                   help="ridge delta * tr(C)/r * I on both Gram trackers before scoring (gauge_transport.ridge_gram)")
    p.add_argument("--replicas", type=int, default=32, help="independent trajectories per eps (scores averaged)")
    p.add_argument("--seed", type=int, default=0); p.add_argument("--out", default=None)
    return p


def parse(argv=None):
    return add_args(argparse.ArgumentParser()).parse_args(argv)


def run(a):
    torch.set_default_dtype(torch.float64)
    g = torch.Generator().manual_seed(a.seed)
    rn = lambda *s: torch.randn(*s, generator=g)
    inst = linear_instance(a, rn, "cpu")
    Dst, Lx, Sig = inst.Dst.double(), inst.Lx.double(), inst.Sig.double()
    eps_grid = torch.tensor([float(x) for x in a.eps.split(",")])
    E, Rr, d, r = len(eps_grid), a.replicas, a.d, a.r
    L = Rr * E                                      # batch index = replica * E + eps index
    eps = eps_grid.repeat(Rr)
    A = torch.nn.Parameter((rn(r, d) / math.sqrt(d)).expand(L, r, d).clone())
    B = torch.nn.Parameter((a.B0 * rn(d, r) / math.sqrt(r)).expand(L, d, r).clone())
    opt = Dimuon([A, B], lr=a.lr, beta1=a.beta1, precision="fp64", state_dtype=torch.float64, momentum_dtype=None)
    Z = rn(r, r); Z = Z - Z.T; Z = Z / (Z.norm() / math.sqrt(r))
    Q = torch.linalg.matrix_exp(eps.view(L, 1, 1) * Z)                  # rot injection, fixed per eps
    I = torch.eye(r).expand(L, r, r)

    def grads(A, B, n):
        """n minibatch factor-gradient draws at (A, B): (n, L, r, d), (n, L, d, r)."""
        # independent data per replica, common across the eps grid (common random numbers)
        z = lambda: rn(n, Rr, 1, d, a.batch).expand(n, Rr, E, d, a.batch).reshape(n, L, d, a.batch)
        X = Lx @ z()
        R = (B @ A - Dst) @ X - a.noise_std * z()
        G = R @ X.mT / a.batch
        return B.mT @ G, G @ A.mT

    def pop_loss(A, B):
        E = B @ A - Dst
        return 0.5 * ((E @ Sig) * E).sum((1, 2))

    tr = gt.GaugeTrackers(A.data, B.data, a.beta1, a.beta2)
    drift = gt.GaugeDriftLog(L, r, "cpu", dtype=torch.float64, betas=(a.beta1, a.beta2), short=10, blocks=10)
    ckpts, xf_sum, share_sum, n_late = [], torch.zeros(L), torch.zeros(L), 0
    for t in range(1, a.steps + 1):
        gA, gB = grads(A.data, B.data, 1)
        gA, gB = gA[0], gB[0]
        tr.update(gA, gB)
        A.grad, B.grad = gA.clone(), gB.clone()
        A0, B0 = A.data.clone(), B.data.clone()
        opt.step()
        with torch.no_grad():
            if a.kind == "scale":
                c = 1.0 if ((t - 1) // a.half_period) % 2 == 0 else -1.0
                Xi = (c * eps).view(L, 1, 1) * I
            else:
                Xi = Q - I
            A1, B1 = gt.apply_gauge(A.data, B.data, Xi)
            A.data.copy_(A1); B.data.copy_(B1)
            dA, dB = A.data - A0, B.data - B0
            X = gt.gauge_component(A0, B0, dA, dB)
            tr.transport(X)
            drift.update(X)
        if t > a.ckpt_from:
            xf_sum += drift.rms(X); share_sum += gt.gauge_share(A0, B0, dA, dB, X); n_late += 1
        assert torch.allclose(opt.state[A]["momentum"], tr.mA_raw, atol=1e-12)   # DiMuon's momentum IS the raw tracker
        if t >= a.ckpt_from and t % a.half_period == a.half_period - 1:
            with torch.no_grad():
                gsA, gsB = grads(A.data, B.data, a.K)
                Dm = gt.mean_score(gsA, tr.mA_raw, tr.mA_tr) + gt.mean_score(gsB, tr.mB_raw, tr.mB_tr)
                err_tr = ((gsA - tr.mA_tr).square().sum((-2, -1)) + (gsB - tr.mB_tr).square().sum((-2, -1))).mean(0)
                msq = tr.mA_tr.square().sum((-2, -1)) + tr.mB_tr.square().sum((-2, -1))
                DV = gt.second_moment_score(gsA, tr.vA_raw, tr.vA_tr) + gt.second_moment_score(gsB, tr.vB_raw, tr.vB_tr)
                n_ent = A[0].numel() + B[0].numel()
                damp = lambda C: gt.ridge_gram(C, a.gram_ridge)
                DC = ((gt.gram_score(damp(tr.GA_raw), gsA, "A") - gt.gram_score(damp(tr.GA_tr), gsA, "A"))
                      + (gt.gram_score(damp(tr.GB_raw), gsB, "B") - gt.gram_score(damp(tr.GB_tr), gsB, "B"))).mean(0)
                w100 = drift.window(True)
                # frame errors of the raw trackers (no fresh-gradient noise): what the scores should approach when the
                # transported tracker is the calibrated one
                fe_m = ((tr.mA_raw - tr.mA_tr).square().sum((-2, -1)) + (tr.mB_raw - tr.mB_tr).square().sum((-2, -1))) / msq
                lv = torch.cat([(tr.vA_raw / tr.vA_tr).log().flatten(1), (tr.vB_raw / tr.vB_tr).log().flatten(1)], 1)
                ckpts.append({
                    "step": t, "pop_loss": pop_loss(A.data, B.data).tolist(),
                    "D_m": Dm.tolist(), "D_m_rel_msq": (Dm / msq).tolist(), "D_m_rel_err": (Dm / err_tr).tolist(),
                    "D_V_per_entry": (DV / n_ent).tolist(), "D_C_per_entry": (DC / n_ent).tolist(),
                    "frame_err_m": fe_m.tolist(), "frame_err_v": (0.5 * lv.square().mean(1)).tolist(),
                    "delta_b1": drift.rms(drift.ema[a.beta1]).tolist(), "delta_b2": drift.rms(drift.ema[a.beta2]).tolist(),
                    "win10": drift.rms(drift.window()).tolist(),
                    "win100": drift.rms(w100).tolist() if w100 is not None else None,
                })
    keys = ["D_m", "D_m_rel_msq", "D_m_rel_err", "D_V_per_entry", "D_C_per_entry", "frame_err_m", "frame_err_v",
            "delta_b1", "delta_b2", "win10"]
    per = lambda v: torch.as_tensor(v).reshape(-1, Rr, E).flatten(0, 1)      # (ckpt * replica, E)
    summ, sem = {}, {}
    for k in keys:
        v = per([c[k] for c in ckpts])
        summ[k], sem[k] = v.mean(0).tolist(), (v.std(0) / math.sqrt(v.shape[0])).tolist()
    # eps=0-subtracted mean score (paired on the same replica and checkpoint)
    v = per([c["D_m_rel_msq"] for c in ckpts]); v = v - v[:, :1]
    summ["D_m_rel_msq_minus0"], sem["D_m_rel_msq_minus0"] = v.mean(0).tolist(), (v.std(0) / math.sqrt(v.shape[0])).tolist()
    summ["pop_loss_final"] = per(pop_loss(A.data, B.data)).mean(0).tolist()
    summ["xF_rms_mean_late"] = per(xf_sum / n_late).mean(0).tolist()
    summ["gauge_share_mean_late"] = per(share_sum / n_late).mean(0).tolist()
    summ["sem"] = sem
    # calibration fits (eps > 0 only): log gain = log coef + slope * log delta
    fits = {}
    pos = [i for i, e in enumerate(eps_grid.tolist()) if e > 0]
    for name, dkey in (("D_m_rel_msq", "delta_b1"), ("D_m_rel_msq_minus0", "delta_b1"), ("D_V_per_entry", "delta_b2"),
                       ("D_C_per_entry", "delta_b2"), ("frame_err_m", "delta_b1"), ("frame_err_v", "delta_b2")):
        x = torch.tensor([summ[dkey][i] for i in pos]).log()
        y = torch.tensor([summ[name][i] for i in pos])
        ok = y > 0
        if ok.sum() >= 2:
            xs, ys = x[ok], y[ok].log()
            p = ((xs - xs.mean()) * (ys - ys.mean())).sum() / (xs - xs.mean()).square().sum()
            c = ys.mean() - p * xs.mean()
            fits[name] = {"vs": dkey, "slope": p.item(), "coef": math.exp(c.item()),
                          "coef_at_slope2": math.exp((ys - 2 * xs).mean().item())}
    return {"args": vars(a), "eps": eps_grid.tolist(), "summary": summ, "fits": fits, "checkpoints": ckpts}


def main(argv=None):
    a = parse(argv)
    out = run(a)
    s = out["summary"]
    print(f"kind={a.kind}  fits={json.dumps(out['fits'])}")
    print("eps      delta_b1  delta_b2  win10    D_m/|m|^2 (sem)       minus eps0 (sem)      D_V/entry (sem)       D_C/entry  fe_m      fe_v      share   loss")
    for i, e in enumerate(out["eps"]):
        se = s["sem"]
        print(f"{e:<8.0e} {s['delta_b1'][i]:.2e}  {s['delta_b2'][i]:.2e}  {s['win10'][i]:.2e} "
              f"{s['D_m_rel_msq'][i]:+.2e} ({se['D_m_rel_msq'][i]:.1e})  "
              f"{s['D_m_rel_msq_minus0'][i]:+.2e} ({se['D_m_rel_msq_minus0'][i]:.1e})  "
              f"{s['D_V_per_entry'][i]:+.2e} ({se['D_V_per_entry'][i]:.1e})  {s['D_C_per_entry'][i]:+.2e}  {s['frame_err_m'][i]:.2e}  {s['frame_err_v'][i]:.2e}  "
              f"{s['gauge_share_mean_late'][i]:.3f}  "
              f"{s['pop_loss_final'][i]:.4f}")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
