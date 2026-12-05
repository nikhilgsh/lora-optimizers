"""Direct test of Lemma 4 of docs/notes/msign_det_equiv.md on the real sides (own level).

Decomposes the exact per-draw gain g = <P, DF(N)[P]> (mc.gains: g = t0 + t1 + t2, Daleckii-Krein) into
  first term of (1):  t0 + t1 = (2/pi) int <P, s^2 Q P Q~> ds
  second term of (1): t2 = (â∘v̂)ᵀ Γ (â∘v̂) = -(2/pi) int (aᵀ Q N b)^2 ds   (<= 0)
and compares
  E[t0 + t1] against the DE weight  sum_i a_i^2 W_ij     (Lemma 4, first term)
  E[t2]      against -pred2,  pred2 = (2/pi) int sum_i a_i^2 s^4 t_j c_i / ((s^2 + a c_i)^2 (s^2 + b t_j)^2) ds
             (this audit's Stein evaluation of the second term at leading order; the note only bounds it as O(1/d)).
Also scans h(a) of de.solve_ab on a 4000-point grid at 9 values of s per side for extra sign changes (uniqueness).
Spectra and probe vector a_col are read from results/msign_audit/audit.json (reconstructed by audit.py).

run: OMP_NUM_THREADS=4 timeout 900 python results/msign_audit/audit_t2.py > results/msign_audit/audit_t2.log 2>&1
"""
import json
import math
import os
import sys

import numpy as np
import torch

ROOT = "/mnt/home/nghosh/lora"
OUT = os.path.join(ROOT, "results/msign_audit")
sys.path.insert(0, os.path.join(ROOT, "results/msign_de"))  # results dir, not a package (bootstrap)
import de  # noqa: E402

NU = (1 - 0.9) / (1 + 0.9)
dev = torch.device("cuda")
f64 = torch.float64
DRAWS, CHUNK = 1024, 32


def terms(N, A, B):
    lam, Q = torch.linalg.eigh(N @ N.mT)
    lam = lam.clamp_min(lam.amax(-1, keepdim=True) * 1e-14)
    sl = lam.sqrt()
    Gam = -1.0 / (sl.unsqueeze(-1) * sl.unsqueeze(-2) * (sl.unsqueeze(-1) + sl.unsqueeze(-2)))
    Ah = Q.mT @ A
    Vh = Q.mT @ (N @ B)
    t0 = (Ah ** 2 / sl.unsqueeze(-1)).sum(-2)
    t1 = ((Ah ** 2) * (Gam @ (Vh ** 2))).sum(-2)
    av = Ah * Vh
    t2 = (av * (Gam @ av)).sum(-2)
    return t0 + t1, t2


def de_terms(c, t, A2, js, n_nodes=256):
    """W-term and pred2 for probes with row weights A2 (r x P) and columns js (P,)."""
    s, w = de.s_nodes(np.sqrt(t.sum() * c.mean()), n_nodes)
    first = np.zeros(len(js)); second = np.zeros(len(js))
    tj = t[js]
    for sk, wk in zip(s, w):
        a, b = de.solve_ab(sk, c, t)
        s2 = sk * sk
        rowW = 1 / (s2 + a * c)                       # r
        colW = 1 / (s2 + b * tj)                      # P
        first += wk * s2 * (A2 * rowW[:, None]).sum(0) * colW
        second += wk * s2 * s2 * tj * (A2 * (c * rowW ** 2)[:, None]).sum(0) * colW ** 2
    return 2 / np.pi * first, 2 / np.pi * second


def uniq_scan(c, t):
    out = []
    sc = np.sqrt(t.sum() * c.mean())
    for f in np.logspace(-2, 2, 9):
        s2 = (f * sc) ** 2
        ag = np.linspace(1e-9, 1, 4000) * t.sum()
        bg = s2 * (c[None, :] / (s2 + ag[:, None] * c[None, :])).sum(1)
        h = s2 * (t[None, :] / (s2 + bg[:, None] * t[None, :])).sum(1) - ag
        out.append(int((np.diff(np.sign(h)) != 0).sum()))
    return out


def main():
    torch.set_num_threads(4)
    R = json.load(open(os.path.join(OUT, "audit.json")))
    res = {}
    for stem, lv in R.items():
        sp = lv["own"]["spectra"]
        c, psi, a = np.array(sp["c"]), np.array(sp["psi"]), np.array(sp["a_col"])
        r, d = len(c), len(psi)
        t = NU * psi
        cols = [x["idx"] for x in lv["own"]["rows"] if x["kind"] == "col"]
        kq = [0, r // 4, r // 2, 3 * r // 4, r - 1]
        probes = [("col", a, j) for j in cols] + [("e_k", np.eye(r)[k], 0) for k in kq] + [("e_k", np.eye(r)[k], d // 2) for k in kq]
        A = torch.tensor(np.stack([p[1] for p in probes], 1), dtype=f64, device=dev)
        Bm = torch.zeros(d, len(probes), dtype=f64, device=dev)
        for i, p in enumerate(probes):
            Bm[p[2], i] = 1
        cs = torch.tensor(np.sqrt(c), dtype=f64, device=dev); ps = torch.tensor(np.sqrt(psi), dtype=f64, device=dev)
        gen = torch.Generator(device=dev).manual_seed(7)
        S = {k: torch.zeros(len(probes), dtype=f64, device=dev) for k in ("f", "f2", "t", "t2")}
        for _ in range(DRAWS // CHUNK):
            N = math.sqrt(NU) * cs[:, None] * torch.randn(CHUNK, r, d, generator=gen, device=dev, dtype=f64) * ps[None, :]
            f1, t2 = terms(N, A, Bm)
            S["f"] += f1.sum(0); S["f2"] += (f1 ** 2).sum(0); S["t"] += t2.sum(0); S["t2"] += (t2 ** 2).sum(0)
            del N
        n = DRAWS
        mf, mt = S["f"] / n, S["t"] / n
        sef = ((S["f2"] / n - mf ** 2) / (n - 1)).sqrt(); set_ = ((S["t2"] / n - mt ** 2) / (n - 1)).sqrt()
        A2 = (A ** 2).cpu().numpy(); js = np.array([p[2] for p in probes])
        first, second = de_terms(c, t, A2, js)
        rows = []
        print(f"== {stem} r={r} d={d} uniqueness sign-changes per s: {uniq_scan(c, t)}", flush=True)
        for i, p in enumerate(probes):
            k = int(np.argmax(p[1])) if p[0] == "e_k" else -1
            row = {"kind": p[0], "k": k, "j": int(p[2]), "psi_over_mean": psi[p[2]] / psi.mean(),
                   "c_over_mean": (c[k] / c.mean()) if k >= 0 else None,
                   "E_first_mc": mf[i].item(), "se_first": sef[i].item(), "first_de": first[i],
                   "E_t2_mc": mt[i].item(), "se_t2": set_[i].item(), "t2_pred": -second[i],
                   "t2_rel_mc": mt[i].item() / (mf[i] + mt[i]).item(), "t2_rel_pred": -second[i] / first[i]}
            rows.append(row)
            print(f"   {p[0]:3s} k={k:4d} j={p[2]:5d} ψ/m {row['psi_over_mean']:8.3g} "
                  f"first mc {row['E_first_mc']:.5g}±{row['se_first']:.2g} de {first[i]:.5g} ({first[i] / row['E_first_mc'] - 1:+.4f}) | "
                  f"t2/g mc {row['t2_rel_mc']:+.5f}±{row['se_t2'] / abs(row['E_first_mc']):.5f} pred {row['t2_rel_pred']:+.5f}", flush=True)
        res[stem] = rows
        json.dump(res, open(os.path.join(OUT, "audit_t2.json"), "w"), indent=1)
    print("T2_OK", len(res))


if __name__ == "__main__":
    main()
