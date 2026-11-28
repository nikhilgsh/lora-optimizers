"""Build the fixed basis for --grad_proj_dump from the step-400 sampled-target Fisher accumulators of results/t_vs_gn.

Per side (module, A|B), the Fisher F (d x d) is the n_half-weighted mean of the `fish_h0` / `fish_h1` halves over the
T_share dirs (results/t_vs_gn/t_vs_gn.py; same pooling as results/t_vs_gn/snr_modes.py:tfish). With --cf_dirs the
CF_share `fbar_h*` halves (Fisher at the iterate mean of steps 401..440, results/t_vs_gn/cf.py) are pooled in too.
Basis Q = [top-m eigenvectors of F | optional n_rand random orthonormal columns of the complement of that span]
(the complement columns sample the low-curvature bins). Saved per side, keyed "<module>:<side>":
    bases    Q (d x m') fp32, orthonormal
    rayleigh q_jᵀ F q_j for every column (the eigenvalue on the top-m columns), fp64
    eigvals  the full spectrum of F, descending, fp64 (for curvature binning)
    n_top    number of eigenvector columns
usage: python scripts/diag/make_grad_proj_basis.py --out <basis.pt> [--t_dirs D1,D2,..] [--cf_dirs ..]
       [--m 512] [--n_rand 256] [--seed 0] [--device cpu|cuda]
"""
import argparse
import glob
import os

import torch

CK = "/mnt/ceph/users/nghosh/lora_ckpt/t_vs_gn"


def pooled_fisher(dirs, stem, kind, device):
    """n_half-weighted mean of <kind>_h0 / <kind>_h1 over dirs (float64). Returns (F, module name, side, n batches)."""
    tot, n, name, side = 0, 0, None, None
    for dd in dirs:
        o = torch.load(os.path.join(dd, stem + ".pt"), weights_only=False, map_location="cpu")
        for h in (0, 1):
            tot = tot + o[f"{kind}_h{h}"].to(device=device, dtype=torch.float64) * o["n_half"][h]
        n += sum(o["n_half"])
        name, side = o["name"], o["side"]
        del o
    return tot / n, name, side, n


def basis_from_fisher(F, m, n_rand, gen):
    """(Q fp32 d x m', rayleigh fp64, eigvals fp64 descending, n_top) for a symmetric PSD F."""
    d = F.shape[0]
    F = 0.5 * (F + F.T)
    lam, U = torch.linalg.eigh(F)
    lam, U = lam.flip(0), U.flip(1)
    k = min(m, d)
    cols = [U[:, :k]]
    r_ = min(n_rand, d - k)
    if r_ > 0:
        # Haar-random orthonormal r_-frame of span(U[:, k:])
        Z = torch.randn(d - k, r_, generator=gen, dtype=torch.float64).to(U.device)
        Qz, R = torch.linalg.qr(Z)
        Qz = Qz * torch.sign(torch.diagonal(R))
        cols.append(U[:, k:] @ Qz)
    Q = torch.cat(cols, dim=1)
    ray = ((Q.T @ F) * Q.T).sum(dim=1)
    return Q.float().cpu().contiguous(), ray.cpu(), lam.cpu(), k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--t_dirs", default=",".join(sorted(d for d in glob.glob(f"{CK}/T_share[0-9]") if os.path.isdir(d))),
                    help="comma list of T_share dirs (default: every T_share<digit> under the t_vs_gn checkpoint dir; "
                         "the *_10merged dirs are excluded)")
    ap.add_argument("--cf_dirs", default="", help="optional comma list of CF_share dirs (pooled kind fbar)")
    ap.add_argument("--m", type=int, default=512)
    ap.add_argument("--n_rand", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    tdirs = [d for d in a.t_dirs.split(",") if d]
    cdirs = [d for d in a.cf_dirs.split(",") if d]
    if not tdirs:
        raise SystemExit("no T_share dirs")
    stems = sorted(os.path.basename(f)[:-3] for f in glob.glob(os.path.join(tdirs[0], "L*.pt")))
    gen = torch.Generator().manual_seed(a.seed)
    out = {"bases": {}, "rayleigh": {}, "eigvals": {}, "n_top": {},
           "meta": {"t_dirs": tdirs, "cf_dirs": cdirs, "m": a.m, "n_rand": a.n_rand, "seed": a.seed}}
    for stem in stems:
        F, name, side, nt = pooled_fisher(tdirs, stem, "fish", a.device)
        if cdirs:
            Fc, _, _, nc = pooled_fisher(cdirs, stem, "fbar", a.device)
            F = (F * nt + Fc * nc) / (nt + nc)
        Q, ray, lam, k = basis_from_fisher(F, a.m, a.n_rand, gen)
        key = f"{name}:{side}"
        out["bases"][key], out["rayleigh"][key], out["eigvals"][key], out["n_top"][key] = Q, ray, lam, k
        ortho = (Q.double().T @ Q.double() - torch.eye(Q.shape[1], dtype=torch.float64)).abs().max().item()
        print(f"{key}: d {Q.shape[0]} m' {Q.shape[1]} (top {k}) lam_max {lam[0].item():.3e} "
              f"lam_k {lam[k - 1].item():.3e} top-k trace share {(lam[:k].sum() / lam.sum()).item():.3f} "
              f"|QtQ-I|max {ortho:.1e}", flush=True)
        del F
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save(out, a.out)
    print("BASIS_OK", a.out, len(out["bases"]), "sides", flush=True)


if __name__ == "__main__":
    main()
