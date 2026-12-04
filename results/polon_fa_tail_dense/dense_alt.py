"""Dense-exact FA-tail alternation (polon --lowrank_fa_tail, optim.py block comment above `_fa_init`) on captured T.

Per side: x = diag T / τ, T_r = T / τ (τ = max diag T), θ = c · mean x, Σ* = T_r + θ I.
One alternation: S = Ψ_o^-½ Σ* Ψ_o^-½ (exact eigh), head = the k pairs of largest κ − 1 − log κ (signed κ),
g = Σ_K U² (κ − 1), h = Ψ_o g, r = x + θ − h, Ψ = max(r, θ), next Ψ_o = Ψ. Ψ_o = x + θ at alternation 1.
m = min r / θ, f = mean [r ≤ θ].

Arms (README.md, PREDICTION):
  exact    T projected on the PSD cone, fixed T                    (P1)
  raw      T as captured (may be indefinite), fixed T              (P3)
  drift    PSD T of step 281 → 562 → 844 → 844 ..., Ψ_o carried    (P2)
  span     head = Ritz pairs of P(Ψ_o^-½ T_r Ψ_o^-½ + θ Ψ_o⁻¹)P, P = exact top-(k+64) eigenspace of
           Ψ_o^-½ T_r Ψ_o^-½ (production's θ projection, noiseless sketch)                        (P4, H2a)
  split    head matrix from half-1 T, x (and θ) from half-2 T                                   (P5, H2b)

usage: python dense_alt.py <d> <out.json> [--alts 6] [--k 256] [--c 0.1] [--arms exact,raw,drift,span,split]
       python dense_alt.py selftest
"""
import json
import math
import os
import sys
import time

import torch

TD = "/mnt/ceph/users/nghosh/estimator_fa_T"
FIXED = "step562_n512"
DRIFT = ("step281_n256", "step562_n512", "step844")
OVERSAMPLE = 64
DEV = "cuda"


def t_at_batch(S, m, n, ratio=8):
    """Mirror of results/estimator_fa/estimator_fa.py `t_at_batch` (B128 second moment from n B16 batches)."""
    Mh = (m.T @ m - S) / (n * (n - 1))
    T = S / (ratio * n) + (1.0 - 1.0 / ratio) * Mh
    return 0.5 * (T + T.T)


def load_halves(path):
    """(T1, T2) in float64 on DEV, as estimator_fa.load_side's T1, T2."""
    z = torch.load(path, map_location="cpu", weights_only=False)
    n = z["n"]
    out = []
    for h in ("0", "1"):
        S = z["S" + h].to(DEV, torch.float64)
        m = z["m" + h].to(DEV, torch.float64)
        out.append(t_at_batch(S, m, n))
        del S, m
    return out


def sides_of_width(d, step):
    names = sorted(f[:-3] for f in os.listdir(f"{TD}/{step}") if f.startswith("model.") and f.endswith(".pt"))
    return names  # filtered by width after loading the small header


def psd(T):
    """PSD projection (eigh in float32: float64 eigh at d = 8192 is minutes per matrix on the A6000)."""
    lam, V = torch.linalg.eigh(T.float())
    return (V * lam.clamp_min(0).unsqueeze(-2)) @ V.transpose(-2, -1), lam[..., 0] / lam[..., -1]


def normalize(T):
    """(T_r, x, θ-free): T / max diag, x = diag / max diag."""
    dg = torch.diagonal(T, dim1=-2, dim2=-1)
    tau = dg.amax(-1, keepdim=True)
    return T / tau.unsqueeze(-1), dg / tau


def kl_topk(kap, k):
    kl = kap - 1.0 - torch.log(kap.clamp_min(1e-30))
    kl = torch.where(kap > 0, kl, torch.full_like(kl, float("inf")))   # κ ≤ 0 (raw T only): always kept
    return kl.topk(k, dim=-1).indices


def head_exact(Sig, psi_o, k):
    w = psi_o.rsqrt()
    S = w.unsqueeze(-1) * Sig * w.unsqueeze(-2)
    kap, V = torch.linalg.eigh(0.5 * (S + S.transpose(-2, -1)))
    idx = kl_topk(kap, k)
    U = torch.gather(V, -1, idx.unsqueeze(-2).expand(-1, V.shape[-2], -1))
    return U, torch.gather(kap, -1, idx), S, kap, V, idx


def head_span(Tr, th, psi_o, k):
    w = psi_o.rsqrt()
    R = w.unsqueeze(-1) * Tr * w.unsqueeze(-2)
    lam, V = torch.linalg.eigh(0.5 * (R + R.transpose(-2, -1)))
    Qg = V[..., -(k + OVERSAMPLE):]
    core = Qg.transpose(-2, -1) @ R @ Qg + Qg.transpose(-2, -1) @ ((th / psi_o).unsqueeze(-1) * Qg)
    kap, Wc = torch.linalg.eigh(0.5 * (core + core.transpose(-2, -1)))
    idx = kl_topk(kap, k)
    U = Qg @ torch.gather(Wc, -1, idx.unsqueeze(-2).expand(-1, Wc.shape[-2], -1))
    return U, torch.gather(kap, -1, idx)


def tail(U, kap, psi_o, x, th):
    g = (U.square() * (kap - 1.0).unsqueeze(-2)).sum(-1)
    r = x + th - psi_o * g
    return r, g


def stats(r, th, extra=None):
    m = (r / th).amin(-1)
    f = (r <= th).double().mean(-1)
    out = {"m": m.tolist(), "f": f.tolist()}
    out.update(extra or {})
    return out


def run_arm(arm, Ts, Thalves, d, k, c, alts):
    """Ts: list over alternations of (n, d, d) float32 normalized-source T (raw scale); returns per-alt stats."""
    rows = []
    psi_o = None
    for t in range(alts):
        T = Ts[min(t, len(Ts) - 1)]
        Tr, x = normalize(T)
        if arm == "split":
            T1, T2 = Thalves
            tau2 = torch.diagonal(T2, dim1=-2, dim2=-1).amax(-1, keepdim=True)
            Tr_head = T1 / tau2.unsqueeze(-1)
            x = torch.diagonal(T2, dim1=-2, dim2=-1) / tau2
        else:
            Tr_head = Tr
        th = c * x.mean(-1, keepdim=True)
        if psi_o is None:
            psi_o = x + th
        eye = torch.eye(d, device=DEV, dtype=Tr.dtype)
        if arm == "span":
            U, kap = head_span(Tr_head, th, psi_o, k)
            extra = {}
        else:
            U, kap, S, kall, V, idx = head_exact(Tr_head + th.unsqueeze(-1) * eye, psi_o, k)
            # H1 direct: at the worst coordinate, diag(S − I) (all d pairs) vs g (kept) and the dropped part
            extra = {"kappa_min": kall[..., 0].tolist(), "n_kept_below1": (kap < 1).sum(-1).tolist()}
            del S, V
        r, g = tail(U, kap, psi_o, x, th)
        i = r.argmin(-1, keepdim=True)
        Sii = (x + th) / psi_o                      # diag S under the live x (split: differs from head matrix)
        wK = U.square().sum(-1)                     # Σ_K U_ij²
        extra.update({
            "worst_diag_S_minus_1": torch.gather(Sii - 1.0, -1, i).squeeze(-1).tolist(),
            "worst_g_kept": torch.gather(g, -1, i).squeeze(-1).tolist(),
            "worst_dropped": torch.gather(Sii - 1.0 - g, -1, i).squeeze(-1).tolist(),
            "worst_headweight": torch.gather(wK, -1, i).squeeze(-1).tolist(),
            "worst_psi_over_theta": torch.gather(psi_o / th, -1, i).squeeze(-1).tolist(),
            "bound_min": ((r - psi_o * wK) / th).amin(-1).tolist(),   # P1 bound: ≥ 0 (up to fp32) when it holds
            # H1 over all coordinates: r_i < 0 iff g_i > S_ii; the dropped part Σ_{j∉K} U²(κ−1) = S_ii − 1 − g_i
            "max_g_over_Sii": (g / Sii).amax(-1).tolist(),
            "min_dropped": (Sii - 1.0 - g).amin(-1).tolist(),
            "theta": th.squeeze(-1).tolist(),
        })
        rows.append(stats(r, th, extra))
        psi_o = torch.maximum(r, th)
    return rows


def main(d, out, alts=6, k=256, c=0.1, arms=("exact", "raw", "drift", "span", "split")):
    t0 = time.time()
    names, Tfix, Tfix_raw, halves, drift, lamratio = [], [], [], ([], []), [[] for _ in DRIFT], []
    for nm in sorted(f[:-3] for f in os.listdir(f"{TD}/{FIXED}") if f.startswith("model.") and f.endswith(".pt")):
        z = torch.load(f"{TD}/{FIXED}/{nm}.pt", map_location="cpu", weights_only=False, mmap=True)
        if z["S0"].shape[0] != d:
            continue
        names.append(nm)
        T1, T2 = load_halves(f"{TD}/{FIXED}/{nm}.pt")
        Traw = 0.5 * (T1 + T2)
        Tp, lr = psd(Traw)
        lamratio.append(lr.item())
        Tfix.append(Tp.float()); Tfix_raw.append(Traw.float())
        if "split" in arms:
            halves[0].append(psd(T1)[0].float()); halves[1].append(psd(T2)[0].float())
        del T1, T2, Traw, Tp
        if "drift" in arms:
            for j, st in enumerate(DRIFT):
                a, b = load_halves(f"{TD}/{st}/{nm}.pt")
                drift[j].append(psd(0.5 * (a + b))[0].float())
                del a, b
    print(f"d={d}: {len(names)} members loaded in {time.time() - t0:.1f}s; λmin/λmax(raw T) "
          f"min {min(lamratio):.2e}", flush=True)
    Tfix = torch.stack(Tfix); Tfix_raw = torch.stack(Tfix_raw)
    res = {"d": d, "k": k, "c": c, "alts": alts, "members": names, "fixed_step": FIXED, "drift_steps": DRIFT,
           "raw_lam_ratio": lamratio, "arms": {}}
    for arm in arms:
        t1 = time.time()
        if arm in ("exact", "span"):
            Ts, Th = [Tfix], None
        elif arm == "raw":
            Ts, Th = [Tfix_raw], None
        elif arm == "drift":
            Ts, Th = [torch.stack(v) for v in drift], None
        elif arm == "split":
            Ts, Th = [Tfix], (torch.stack(halves[0]), torch.stack(halves[1]))
        rows = run_arm(arm, Ts, Th, d, k, c, alts)
        torch.cuda.synchronize()
        res["arms"][arm] = rows
        for t, rw in enumerate(rows):
            m = torch.tensor(rw["m"]); f = torch.tensor(rw["f"])
            print(f"d={d} {arm:6s} alt{t + 1}: m median {m.median().item():+.3f} min {m.min().item():+.3f} | "
                  f"f median {f.median().item():.3f} max {f.max().item():.3f} | bound_min "
                  f"{min(rw['bound_min']):+.2e}", flush=True)
        print(f"  [{arm} {time.time() - t1:.1f}s]", flush=True)
    with open(out, "w") as fh:
        json.dump(res, fh)


def selftest():
    """Known answer (float64): T = Ψ0 + LLᵀ, rank L = k → the alternation's tail approaches Ψ0/τ + θ."""
    global DEV
    torch.manual_seed(0)
    d, k, c = 256, 16, 0.1
    Psi0 = 0.05 + torch.rand(d, dtype=torch.float64, device=DEV) ** 2
    L = torch.randn(d, k, dtype=torch.float64, device=DEV) * 0.3
    T = (torch.diag(Psi0) + L @ L.T).unsqueeze(0)
    Tr, x = normalize(T)
    tau = torch.diagonal(T, dim1=-2, dim2=-1).amax()
    th = c * x.mean(-1, keepdim=True)
    psi_o = x + th
    for _ in range(300):
        U, kap, *_ = head_exact(Tr + th.unsqueeze(-1) * torch.eye(d, device=DEV, dtype=T.dtype), psi_o, k)
        r, _ = tail(U, kap, psi_o, x, th)
        psi_o = torch.maximum(r, th)
    err = ((psi_o - (Psi0 / tau + th)).abs().max() / (Psi0 / tau + th).min()).item()
    print(f"selftest: max rel tail error after 300 alternations {err:.2e} (expect ≪ 1e-2)")
    assert err < 1e-2, err


if __name__ == "__main__":
    if sys.argv[1] == "selftest":
        selftest()
        sys.exit(0)
    a = sys.argv[1:]
    kw = {}
    for flag, key, typ in (("--alts", "alts", int), ("--k", "k", int), ("--c", "c", float)):
        if flag in a:
            j = a.index(flag); kw[key] = typ(a[j + 1]); del a[j:j + 2]
    if "--arms" in a:
        j = a.index("--arms"); kw["arms"] = tuple(a[j + 1].split(",")); del a[j:j + 2]
    main(int(a[0]), a[1], **kw)
