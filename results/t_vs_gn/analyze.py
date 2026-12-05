"""Per-direction comparison of T_emp (true targets) and T_fish (targets sampled from p), from t_vs_gn.py's halves.

All in float64 on the GPU. Per side, with T = average of the two halves (h0 = even batches, h1 = odd batches):
 (1) trace ratio tr T_emp / tr T_fish.
 (2) principal-angle cosines between the top-k eigenspaces of T_emp and T_fish (k = 16, 256):
     c = svdvals(U_emp[:, :k]^T U_fish[:, :k]); reported mean c^2 (fraction of one span inside the other), min c.
 (3) λ_i(T_emp) / λ_i(T_fish), i = 1..50 (eigenvalues sorted descending): median, min, max;
     and per direction u_i of T_fish (i <= 256): ρ_i = u_i^T T_emp u_i / λ_i(T_fish), median and 10/90% quantiles.
 (4) a = eig(T_fish^-1/2 T_emp T_fish^-1/2), its non-isotropy V = Var(a) / E[a^2] (0 when T_emp ∝ T_fish); and the
     reverse (T_fish in T_emp's geometry). Inverse roots by eigh with eigenvalues floored at 1e-12 λ_max.
 (5) flatness F = Var(a) / E[a^2] of a = eig(Y^1/2 T Y^1/2) for Y_Φ and Y_cand, T in {T_emp, T_fish}.
     Y = D^-1/2 R D^-1/2, R = N^-1, N = ℓ (I - U Uᵀ) + U K Uᵀ, the tracker's (U, K, ℓ) at the checkpoint;
     Y_Φ: D = oiD (the Φ rule's own diagonal), Y_cand: D = oim (raw running diagonal), the convention of
     results/flatness_offline/flatness.py (same U, K, ℓ for both).
Split-half noise floors: every statistic of (1)-(4) also computed between h0 and h1 of the SAME target kind
 (emp vs emp, fish vs fish): what the statistic reads when the two matrices differ by sampling noise alone.
usage: python analyze.py --tdir <dir> --ckpt <ckpt dir> --out <json>
"""
import argparse
import glob
import json
import os
import re
import time

import torch

from lora_playground.checkpoint import read_checkpoint

ORDER = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]   # named_modules order per layer


def eigh_desc(M):
    e, V = torch.linalg.eigh(0.5 * (M + M.T))
    return e.flip(0), V.flip(1)


def inv_sqrt(e, V):
    ef = e.clamp_min(e.max() * 1e-12)
    return (V * ef.rsqrt()) @ V.T


def nonisotropy(a):
    return (a.var(unbiased=False) / a.square().mean()).item()


def compare(Te, Tf, ee=None, ef=None):
    """Statistics (1)-(4) for the pair (Te, Tf); returns dict and the eigendecompositions."""
    ee = ee or eigh_desc(Te); ef = ef or eigh_desc(Tf)
    (le, Ue), (lf, Uf) = ee, ef
    out = {"tr_ratio": (Te.trace() / Tf.trace()).item()}
    for k in (16, 256):
        c = torch.linalg.svdvals(Ue[:, :k].T @ Uf[:, :k])
        out[f"cos2_mean_k{k}"] = c.square().mean().item(); out[f"cos_min_k{k}"] = c.min().item()
    rt = (le[:50] / lf[:50])
    out.update(top50_ratio_median=rt.median().item(), top50_ratio_min=rt.min().item(), top50_ratio_max=rt.max().item())
    rho = torch.einsum("di,de,ei->i", Uf[:, :256], Te, Uf[:, :256]) / lf[:256]
    q = torch.quantile(rho, torch.tensor([0.1, 0.5, 0.9], dtype=rho.dtype, device=rho.device))
    out.update(rayleigh_q10=q[0].item(), rayleigh_median=q[1].item(), rayleigh_q90=q[2].item())
    Wf, We = inv_sqrt(*ef), inv_sqrt(*ee)
    a = torch.linalg.eigvalsh(Wf @ Te @ Wf)
    b = torch.linalg.eigvalsh(We @ Tf @ We)
    out.update(V_emp_in_fish=nonisotropy(a), V_fish_in_emp=nonisotropy(b),
               a_max=a.max().item(), a_median=a.median().item())
    return out, ee, ef


def tracker_Y(ps, D):
    U = torch.linalg.qr(ps["U"])[0]
    K, l = ps["K"], ps["l"]
    Nis = l.rsqrt() * torch.eye(U.shape[0], dtype=U.dtype, device=U.device) + (U * (K.rsqrt() - l.rsqrt())) @ U.T
    S = D.rsqrt()[:, None] * Nis            # S = D^-1/2 N^-1/2, Y = S Sᵀ;  eig(Y^1/2 T Y^1/2) = eig(Sᵀ T S)
    return S


def flat(S, T):
    a = torch.linalg.eigvalsh(S.T @ T @ S)
    return {"F": nonisotropy(a), "mean_a": a.mean().item(), "max_over_mean": (a.max() / a.mean()).item()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tdir", required=True, help="comma list of accumulation dirs (independent data seeds); with "
                    "P > 1 parts the split halves are parts[:P/2] vs parts[P/2:], else the file's own even/odd halves")
    ap.add_argument("--only", default="", help="comma list of file stems (e.g. L3_q_proj_A) to analyze")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device("cuda"); t0 = time.time()
    pstate = None
    if a.ckpt:
        ck = read_checkpoint(a.ckpt)
        pstate = ck["payload"]["pair_state"]
        tstep = ck["meta"]["step"]
    res = []
    tdirs = a.tdir.split(",")
    stems = sorted(os.path.basename(p)[:-3] for p in glob.glob(os.path.join(tdirs[0], "L*.pt")))
    stems.sort(key=lambda t: ("down_proj" in t or "up_proj" in t, t))      # attention sides first
    if a.only:
        stems = [t for t in stems if t in a.only.split(",")]
    for stem in stems:
        parts = [torch.load(os.path.join(td, stem + ".pt"), weights_only=False, map_location=dev) for td in tdirs]
        o = parts[0]
        n, s = o["name"], o["side"]
        if len(parts) == 1:
            nh = o["n_half"]
            H = {k: o[k].to(dev, torch.float64) for k in ("emp_h0", "emp_h1", "fish_h0", "fish_h1")}
        else:
            P = len(parts); grp = [parts[:P // 2], parts[P // 2:]]; nh = [sum(sum(q["n_half"]) for q in g) for g in grp]
            H = {}
            for kind in ("emp", "fish"):
                for h_, g in enumerate(grp):
                    H[f"{kind}_h{h_}"] = sum(q[f"{kind}_h0"].to(dev, torch.float64) * q["n_half"][0]
                                             + q[f"{kind}_h1"].to(dev, torch.float64) * q["n_half"][1] for q in g) / nh[h_]
        zsum = {k: sum(q[f"zsum_{k}"].to(dev, torch.float64) for q in parts) for k in ("emp", "fish")}
        del parts, o
        Te = (H["emp_h0"] * nh[0] + H["emp_h1"] * nh[1]) / sum(nh)
        Tf = (H["fish_h0"] * nh[0] + H["fish_h1"] * nh[1]) / sum(nh)
        d = Te.shape[0]
        row = {"name": n, "side": s, "d": d, "n_batches": sum(nh)}
        row["emp_vs_fish"], ee, ef = compare(Te, Tf)
        nb = sum(nh)
        Zb = zsum["emp"] / nb
        Mmean = Zb.T @ Zb                                   # mean-gradient part of T_emp
        Tc = (Te - Mmean) * (nb / (nb - 1))                 # centred T_emp: the noise covariance (unbiased)
        row["mean_share_emp"] = (Mmean.trace() / Te.trace()).item()
        Zf = zsum["fish"] / nb
        row["mean_share_fish"] = ((Zf.T @ Zf).trace() / Tf.trace()).item()
        row["centred_emp_vs_fish"] = compare(Tc, Tf, ef=ef)[0]
        del Mmean
        row["floor_emp_h0_vs_h1"] = compare(H["emp_h0"], H["emp_h1"])[0]
        row["floor_fish_h0_vs_h1"] = compare(H["fish_h0"], H["fish_h1"])[0]
        row["cross_emp_h0_vs_fish_h1"] = compare(H["emp_h0"], H["fish_h1"])[0]
        if pstate is not None:
            L = int(re.search(r"layers\.(\d+)", n).group(1)); i = 7 * L + ORDER.index(n.split(".")[-1])
            st = pstate[i]
            U = st[f"lroiU_{s}"].to(dev, torch.float64)
            assert U.shape[0] == d, (n, s, tuple(U.shape), d)
            ps = {"U": U, "K": st[f"lroiK_{s}"].to(dev, torch.float64), "l": st[f"lroil_{s}"].to(dev, torch.float64)}
            assert bool(st[f"lroion_{s}"] > 0), (n, s, "tracker not on")
            Ds = {"phi": st[f"lroiD_{s}"].to(dev, torch.float64), "cand": st[f"lroim_{s}"].to(dev, torch.float64)}
            row["tracker_step"] = tstep
            row["flat"] = {}
            for rule, D in Ds.items():
                assert torch.isfinite(D).all() and (D > 0).all(), (n, s, rule)
                S = tracker_Y(ps, D)
                row["flat"][rule] = {"emp": flat(S, Te), "fish": flat(S, Tf), "emp_centred": flat(S, Tc),
                                     "emp_h0": flat(S, H["emp_h0"]), "emp_h1": flat(S, H["emp_h1"])}
        res.append(row)
        e = row["emp_vs_fish"]
        print(f"== L{n.split('layers.')[1]} {s} d={d} tr {e['tr_ratio']:.3f} cos2 k16 {e['cos2_mean_k16']:.3f} "
              f"k256 {e['cos2_mean_k256']:.3f} top50 med {e['top50_ratio_median']:.3f} V {e['V_emp_in_fish']:.3f} "
              f"| floor cos2 k256 {row['floor_emp_h0_vs_h1']['cos2_mean_k256']:.3f} V {row['floor_emp_h0_vs_h1']['V_emp_in_fish']:.3f} "
              f"{time.time() - t0:.0f}s", flush=True)
        if "flat" in row:
            print("   F " + " ".join(f"{r}:{k}={v[k]['F']:.4f}" for r, v in row["flat"].items() for k in ("emp", "fish")),
                  flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
        del H, Te, Tf, Tc, ee, ef
        torch.cuda.empty_cache()
    print("ANALYZE_OK", len(res), f"wall {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
