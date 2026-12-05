"""Which cheap structure for the d x d metric Q closes the most of the diagonal's gap?

Truth: the dense factor-gradient statistic Cd_A (Q side, d_in) / Cd_B (P side,
d_out) that kl-rotdiag-polar-lora keeps in its checkpoints, damped the way the
optimizer damps it (X / lambda_max + delta I). For each structure S fitted to
it, the Gaussian KL at the best overall scale,

    KL(Q || cS) = 1/2 [ d log(tr(S^-1 Q)/d) + log det S - log det Q ],

and the fraction of the diagonal's KL each structure removes,
    closed(S) = 1 - KL(Q || S) / KL(Q || diag(Q)).
No gradients are sampled and no forward pass is run.

Structures (numbers stored per side in brackets):
  diag                      [d]
  lowrank{k}                diag + rank-k correction, KL-sense truncation [d + dk]
  kron                      Q1 (x) Q2 fit by flip-flop MLE, d = d1*d2 [d1^2 + d2^2]
  kronbasis                 eigenbasis of Q1 (x) Q2 with the diagonal refit in it [d1^2 + d2^2 + d]
  kron_lowrank{k}           kronbasis + rank-k correction on top [.. + dk]
  stale                     (with --ckpt_basis) eigenbasis of the earlier Cd, diagonal
                            refit on this one [d^2, calibration: its training outcome is known]

The index split d = d1*d2 reshapes coordinates row-major; d1 is the divisor of d
closest to sqrt(d).
"""
import argparse
import json
import math
import os

import torch

from lora_playground.spectral import lambda_max_power_iter_psd_batched


def damp(X, delta):
    lam, _ = lambda_max_power_iter_psd_batched(X.unsqueeze(0), n_iters=30)
    X = 0.5 * (X + X.T) / lam.clamp_min(1e-30)
    return X + delta * torch.eye(X.shape[0], device=X.device, dtype=X.dtype)


def logdet(X):
    return 2 * torch.linalg.cholesky(X).diagonal().log().sum()


def kl(Q, S, logdet_Q):
    d = Q.shape[0]
    L = torch.linalg.cholesky(S)
    tr = torch.cholesky_solve(Q, L).diagonal().sum()
    return 0.5 * (d * torch.log(tr / d) + 2 * L.diagonal().log().sum() - logdet_Q).item()


def lowrank(Q, k, base=None):
    """Base + rank-k KL-sense correction. Default base = diag(Q); with base = (B^1/2, B^-1/2) (symmetric, e.g. a
    block-diagonal part of Q) the correction is fit in B-whitened coordinates: B^1/2 g(I + V(ln-1)Vᵀ) B^1/2."""
    if base is not None:
        Bh, Bih = base
        W = Bih @ Q @ Bih
        lam, V = torch.linalg.eigh(0.5 * (W + W.T))
        lam = lam.clamp_min(1e-12)
        g = lam.log().mean().exp()
        ln = lam / g
        idx = torch.argsort(ln - 1 - ln.log(), descending=True)[:k]
        Vk = V[:, idx]
        M = torch.eye(Q.shape[0], device=Q.device, dtype=Q.dtype) + (Vk * (ln[idx] - 1)) @ Vk.T
        return g * Bh @ M @ Bh
    dvec = Q.diagonal()
    s = dvec.rsqrt()
    lam, V = torch.linalg.eigh(s.unsqueeze(1) * Q * s.unsqueeze(0))
    lam = lam.clamp_min(1e-12)
    g = lam.log().mean().exp()
    ln = lam / g
    idx = torch.argsort(ln - 1 - ln.log(), descending=True)[:k]
    Vk = V[:, idx]
    M = torch.eye(Q.shape[0], device=Q.device, dtype=Q.dtype) + (Vk * (ln[idx] - 1)) @ Vk.T
    h = dvec.sqrt()
    return g * h.unsqueeze(1) * M * h.unsqueeze(0)


def gamma(Q, S):
    """Worst-case underestimation at the KL-optimal scale c* = tr(S^-1 Q)/d:
    lambda_max(S^-1/2 Q S^-1/2) / c*  (1 = no direction underestimated)."""
    L = torch.linalg.cholesky(S)
    Y = torch.linalg.solve_triangular(L, Q, upper=False)
    W = torch.linalg.solve_triangular(L, Y.T, upper=False)
    W = 0.5 * (W + W.T)
    lam, _ = lambda_max_power_iter_psd_batched(W.unsqueeze(0), n_iters=60)
    return (lam.squeeze() / (W.diagonal().sum() / Q.shape[0])).item()


def split(d):
    d1 = max(x for x in range(1, int(math.isqrt(d)) + 1) if d % x == 0)
    return d1, d // d1


def kron_fit(Q, d1, d2, iters=10):
    """MLE of Q ≈ Q1 ⊗ Q2 for Q the covariance of vec(X), X in R^{d1 x d2} (row-major)."""
    T = Q.reshape(d1, d2, d1, d2)
    Q1 = torch.eye(d1, device=Q.device, dtype=Q.dtype)
    Q2 = torch.eye(d2, device=Q.device, dtype=Q.dtype)
    for _ in range(iters):
        Q1 = torch.einsum("iajb,ba->ij", T, torch.linalg.inv(Q2)) / d2
        Q2 = torch.einsum("aibj,ba->ij", T, torch.linalg.inv(Q1)) / d1
    Q1, Q2 = 0.5 * (Q1 + Q1.T), 0.5 * (Q2 + Q2.T)
    return Q1, Q2


def basis_refit(Q, U):
    """Diagonal refit of Q in the orthonormal basis U: U diag(Uᵀ Q U) Uᵀ."""
    q = (U * (Q @ U)).sum(0).clamp_min(1e-30)
    return (U * q) @ U.T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ckpt_basis", default=None, help="earlier checkpoint for the stale-basis calibration")
    ap.add_argument("--ks", default="16,64,256")
    ap.add_argument("--delta", type=float, default=1e-4)
    ap.add_argument("--max_pairs", type=int, default=None)
    ap.add_argument("--pairs", default=None, help="comma list of pair indices (default: all)")
    ap.add_argument("--no_kron", action="store_true", help="skip the Kronecker fits")
    ap.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device("cuda")
    ks = [int(x) for x in a.ks.split(",")]
    # mmap: read only the tensors actually used, not the whole ~30 GB file.
    load = lambda c: torch.load(os.path.join(c, "optimizer.pt"), map_location="cpu",
                                weights_only=False, mmap=True)["pair_state"]
    ps = load(a.ckpt)
    pb = load(a.ckpt_basis) if a.ckpt_basis else None
    rows = []
    dt = getattr(torch, a.dtype)
    sel = [int(x) for x in a.pairs.split(",")] if a.pairs else sorted(ps)[: a.max_pairs] if a.max_pairs else sorted(ps)
    for i in sel:
        row = {"pair": i}
        for side in ("A", "B"):
            key = f"Cd_{side}"
            if key not in ps[i]:
                continue
            Q = damp(ps[i][key].to(dev).to(dt), a.delta)
            d = Q.shape[0]
            ldQ = logdet(Q)
            fits = {"diag": torch.diag(Q.diagonal())}
            for k in ks:
                fits[f"lowrank{k}"] = lowrank(Q, k)
            d1, d2 = split(d)
            g = torch.Generator().manual_seed(i)
            for tag, (a1, a2, perm) in ({} if a.no_kron else {"kron": (d1, d2, None), "kron_swap": (d2, d1, None),
                                        "kron_perm": (d1, d2, torch.randperm(d, generator=g).to(dev))}).items():
                Qp = Q if perm is None else Q[perm][:, perm]
                Q1, Q2 = kron_fit(Qp, a1, a2)
                inv = None if perm is None else torch.argsort(perm)
                K = torch.kron(Q1, Q2)
                fits[tag] = K if inv is None else K[inv][:, inv]
                if tag == "kron":
                    U = torch.kron(torch.linalg.eigh(Q1)[1], torch.linalg.eigh(Q2)[1])
                    fits["kronbasis"] = basis_refit(Q, U)
                    fits["kron_lowrank64"] = _kb_lowrank(Q, U, 64)
            if pb is not None:
                Qo = damp(pb[i][key].to(dev).to(dt), a.delta)
                fits["stale"] = basis_refit(Q, torch.linalg.eigh(Qo)[1])
            # Spectrum of the diagonal-whitened metric R = D^-1/2 Q D^-1/2 (diagonal
            # PoLoRA sets it to I), at unit geometric mean; KL mass per direction
            # f = lam - 1 - log lam, and the k holding 50% / 90% of it.
            sq = Q.diagonal().rsqrt()
            lam, V = torch.linalg.eigh(sq.unsqueeze(1) * Q * sq.unsqueeze(0))
            lam = lam.clamp_min(1e-12); lam = lam / lam.log().mean().exp()
            f = lam - 1 - lam.log(); order = torch.argsort(f, descending=True)
            cf = torch.cumsum(f[order], 0) / f.sum()
            row[f"{side}_R_lam_max"] = lam.max().item()
            row[f"{side}_R_lam_min"] = lam.min().item()
            row[f"{side}_R_k50"] = int((cf < 0.5).sum()) + 1
            row[f"{side}_R_k90"] = int((cf < 0.9).sum()) + 1
            row[f"{side}_R_frac_above1"] = float((f[lam > 1].sum() / f.sum()).item())
            if pb is not None:
                sqo = Qo.diagonal().rsqrt()
                lo, Vo = torch.linalg.eigh(sqo.unsqueeze(1) * Qo * sqo.unsqueeze(0))
                lo = lo.clamp_min(1e-12); lo = lo / lo.log().mean().exp()
                oo = torch.argsort(lo - 1 - lo.log(), descending=True)
                for kk in (16, 64):
                    U7, U6 = V[:, order[:kk]], Vo[:, oo[:kk]]
                    row[f"{side}_R_overlap_top{kk}"] = ((U6.T @ U7).square().sum() / kk).item()
            res = {name: kl(Q, S, ldQ) for name, S in fits.items()}
            kd = res["diag"]
            for name in ("diag", "lowrank64", "lowrank256", "kron", "stale"):
                if name in fits:
                    row[f"{side}_gamma_{name}"] = gamma(Q, fits[name])
            row[f"{side}_d"] = d
            row[f"{side}_split"] = [d1, d2]
            for name, v in res.items():
                row[f"{side}_kl_{name}"] = v
                row[f"{side}_closed_{name}"] = 1 - v / kd
        rows.append(row)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
    json.dump(dict(args=vars(a), rows=rows), open(a.out, "w"), indent=1)


def _kb_lowrank(Q, U, k):
    """Kronecker basis + diagonal refit, plus a rank-k correction: in the rotated
    coordinates Qr = Uᵀ Q U the model is diag(Qr) + rank k (KL-sense), mapped back."""
    Qr = U.T @ Q @ U
    return U @ lowrank(0.5 * (Qr + Qr.T), k) @ U.T


if __name__ == "__main__":
    main()
