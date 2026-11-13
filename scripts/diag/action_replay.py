"""Replay online trackers for Z_t = Q̃_t^-1 M_tᵀ on a --dump_stream_dir recording.

The stream holds, per step and pair, the exact inputs of the dense-EMA update
(g_A, C_B^-1 for the Q side; g_B, C_A^-1 for the P side), the factors, and the
post-step momenta; the first step also holds the dense statistics. Offline the
dense metric is rebuilt exactly,
    Q_t = b Q_{t-1} + (1-b) H_t,   H_t = g_Aᵀ C_B^-1 g_A / r   (P side: g_B C_A^-1 g_Bᵀ / r),
damped as the optimizer damps it, Q̃_t = Q_t / lam_t + delta I (lam_t = lambda_max(Q_t)),
and the truth is Z_t = Q̃_t^-1 M_tᵀ.

A tracker sees ONE fresh curvature sample per step, never Q_t. In damped units
the sample is S_t = H_t / lam_t + delta I (E[S] ≈ Q̃ at stationarity). Trackers:
  precond_only      Z = P^-1 Mᵀ (no tracking; the static diag + rank-k metric)
  richardson        Z <- Z + a P^-1 (Mᵀ - S_t Z)
  richardson_vr     same with the variance-reduced matvec  P Z + (S_t - Π(S_t)) Z
  heavyball_vr      + m (Z - Z_prev)
  heavyball_vr_pred + RHS predictor Z <- Z + P^-1 (M_t - M_{t-1})ᵀ first
  scg_vr            one warm-started block-CG step per optimizer step on the
                    variance-reduced operator, direction carried across steps
P = diag + rank-k (KL-sense, structure_kl.lowrank) fitted to Q̃ at the first step
and refit every --refresh steps from the rebuilt Q̃ (an oracle head, like the
stale-basis arm). Π(S) is the part of S that P's structure represents: its
diagonal plus, in the D-whitened coordinates of P's rank-k head V (D = diag Q̃),
the head block of its off-diagonal part:
    Π(S) X = diag(S) X + D^1/2 V [Vᵀ (S̄ - diag S̄) V] Vᵀ D^1/2 X,   S̄ = D^-1/2 S D^-1/2.
Reported per step: cos(PoLoRA step from Z_track, step from Z_true) and ||Z err|| / ||Z||.
"""
import argparse
import glob
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from action_rank import cos, damp_rr, step_from_inverse  # noqa: E402
from structure_kl import lowrank  # noqa: E402
from lora_playground.spectral import lambda_max_power_iter_psd_batched  # noqa: E402

NAMES = ("precond_only", "richardson", "richardson_vr", "heavyball_vr", "heavyball_vr_pred", "scg_vr")


def head_V(Qt, k):
    D = Qt.diagonal()
    s = D.rsqrt()
    lam, V = torch.linalg.eigh(s.unsqueeze(1) * Qt * s.unsqueeze(0))
    lam = lam.clamp_min(1e-12); ln = lam / lam.log().mean().exp()
    idx = torch.argsort(ln - 1 - ln.log(), descending=True)[:k]
    return V[:, idx], D


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream_dir", required=True)
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--refresh", type=int, default=100)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--momentum", type=float, default=0.5)
    ap.add_argument("--delta", type=float, default=1e-4)
    ap.add_argument("--pairs", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max_files", type=int, default=None)
    ap.add_argument("--sides", default="A,B")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device(a.device)
    files = sorted(glob.glob(os.path.join(a.stream_dir, "step_*.pt")))[: a.max_files]
    first = torch.load(files[0], map_location="cpu")
    beta, delta = first["curvature_beta"], a.delta
    pairs = [int(x) for x in a.pairs.split(",")] if a.pairs else sorted(first["pairs"])
    # One pass over the step files; every (pair, side) keeps its own state.
    keys = [(i, side) for i in pairs for side in a.sides.split(",")]
    spec = {"A": ("gA", "CBinv", "Cd_A_before"), "B": ("gB", "CAinv", "Cd_B_before")}
    state = {}
    for key in keys:
        i, side = key
        Q = first["pairs"][i][spec[side][2]].to(dev).float()
        state[key] = dict(Q=Q, eye=torch.eye(Q.shape[0], device=dev), st={}, Mprev=None,
                          curves={n: [] for n in NAMES}, tr_ratio=[])
    for t, f in enumerate(files):
        recs = torch.load(f, map_location="cpu")["pairs"]
        for key in keys:
            i, side = key
            gk, ck, _ = spec[side]
            S_ = state[key]
            rec = recs[i]
            g = rec[gk].to(dev).float(); Ci = rec[ck].to(dev).float(); r = Ci.shape[0]
            if side == "A":
                H = g.T @ Ci @ g / r
                M = rec["M_A"].to(dev).float()
            else:
                H = g @ Ci @ g.T / r
                M = rec["M_B"].to(dev).float().T
            eye = S_["eye"]
            S_["Q"] = beta * S_["Q"] + (1 - beta) * H
            Q = S_["Q"]
            lam, _ = lambda_max_power_iter_psd_batched(Q.unsqueeze(0), n_iters=30)
            lam = lam.squeeze().clamp_min(1e-30)
            Qt = 0.5 * (Q + Q.T) / lam + delta * eye
            Zt = torch.linalg.solve(Qt, M.T)
            if t % a.refresh == 0:
                Ph = lowrank(Qt, a.k)
                V, D = head_V(Qt, a.k)
                S_.update(Ph=Ph, Lc=torch.linalg.cholesky(0.5 * (Ph + Ph.T)), V=V, sD=D.sqrt())
            Ph, Lc, V, sD = S_["Ph"], S_["Lc"], S_["V"], S_["sD"]
            Pinv = lambda Y, Lc=Lc: torch.cholesky_solve(Y, Lc)
            S = H / lam + delta * eye                                   # this step's sample, damped units
            S_["tr_ratio"].append((S.diagonal().sum() / Qt.diagonal().sum()).item())
            W = torch.linalg.solve_triangular(Lc, torch.linalg.solve_triangular(Lc, S, upper=False).T, upper=False)
            S_.setdefault("rho", []).append(torch.linalg.eigvalsh(0.5 * (W + W.T)).max().item())
            Sbar = S / sD.unsqueeze(1) / sD.unsqueeze(0)
            Sh = V.T @ (Sbar - torch.diag(Sbar.diagonal())) @ V
            def Pi(X, S=S, Sh=Sh, V=V, sD=sD):
                return S.diagonal().unsqueeze(1) * X + sD.unsqueeze(1) * (V @ (Sh @ (V.T @ (sD.unsqueeze(1) * X))))
            ops = {"raw": lambda X, S=S: S @ X,
                   "vr": lambda X, S=S, Ph=Ph, Pi=Pi: Ph @ X + S @ X - Pi(X)}
            st = S_["st"]
            if not st:
                Z0 = Pinv(M.T)
                st.update({n: {"Z": Z0.clone(), "Zp": Z0.clone(), "P": None, "rz": None} for n in NAMES})
            for n, s in st.items():
                if not torch.isfinite(s["Z"]).all():
                    continue
                if n == "precond_only":
                    s["Z"] = Pinv(M.T); continue
                if n.endswith("_pred") and S_["Mprev"] is not None:
                    s["Z"] = s["Z"] + Pinv((M - S_["Mprev"]).T)
                op = ops["raw"] if n == "richardson" else ops["vr"]
                Rres = M.T - op(s["Z"])
                if n.startswith("scg"):
                    Zr = Pinv(Rres); rz = Zr.T @ Rres
                    Pd = Zr if s["P"] is None else Zr + s["P"] @ torch.linalg.lstsq(s["rz"], rz).solution
                    al = torch.linalg.lstsq(Pd.T @ op(Pd), rz).solution
                    s["Z"] = s["Z"] + Pd @ al; s["P"] = Pd; s["rz"] = rz
                    continue
                upd = a.alpha * Pinv(Rres)
                if n.startswith("heavyball"):
                    Znew = s["Z"] + upd + a.momentum * (s["Z"] - s["Zp"])
                    s["Zp"] = s["Z"]; s["Z"] = Znew
                else:
                    s["Z"] = s["Z"] + upd
            S_["Mprev"] = M
            Af, Bf = rec["A"].to(dev).float(), rec["B"].to(dev).float()
            Cslot = damp_rr(Bf.T @ Bf if side == "A" else Af @ Af.T, delta)
            Dtrue, _ = step_from_inverse(M, Cslot, Zt.T)
            for n, s in st.items():
                # A diverged tracker is a result, not an error: record NaN and go on.
                if not torch.isfinite(s["Z"]).all():
                    S_["curves"][n].append((float("nan"), float("nan"))); continue
                try:
                    Dn, _ = step_from_inverse(M, Cslot, s["Z"].T)
                    S_["curves"][n].append((cos(Dn, Dtrue), ((s["Z"] - Zt).norm() / Zt.norm()).item()))
                except torch._C._LinAlgError:
                    S_["curves"][n].append((float("nan"), float("nan")))
        if t % 50 == 0:
            print(json.dumps({"event": "progress", "file": t, "of": len(files)}), flush=True)
    results = {}
    half = lambda v: v[len(v) // 2:]
    for (i, side), S_ in state.items():
        results[f"{i}_{side}"] = S_["curves"]
        tr = sorted(S_["tr_ratio"])
        summ = {n: round(sum(c for c, _ in half(v)) / len(half(v)), 3) for n, v in S_["curves"].items()}  # NaN = diverged
        rho = sorted(S_["rho"])
        print(json.dumps({"pair": i, "side": side, "sample_trace_ratio_median": round(tr[len(tr) // 2], 3),
                          "rho_PinvS_median": round(rho[len(rho) // 2], 2), "rho_PinvS_max": round(rho[-1], 2),
                          "mean_cos_second_half": summ}), flush=True)
    json.dump(dict(args=vars(a), files=len(files), results=results), open(a.out, "w"))


if __name__ == "__main__":
    main()
