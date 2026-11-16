"""Is the per-direction d-side SNR estimable from the cached noise draws?

From the shared inputs of dimuon_cond_onestep.py (draws.pt = draws 1-16, draws2.pt = draws 17-32, kfac/ eigs of S̃_in,
S̃_out), per module side (A: d_in, B: d_out) and basis (eig: S̃'s eigenbasis; coord: coordinates), with
s = cond_decomp.snr_per_coord:
  rel_16v16  Spearman(s(draws 1-16), s(draws 17-32)) over all directions; logcorr_16v16 Pearson of log s on directions
             with s > 0 in both;  rel_8v8 / logcorr_8v8 the same for draws 1-8 vs 9-16
  var_log_s  variance of log s(all 32) over directions with s > 0 in both 16-draw halves; top10_over_median of s(all 32)
  corr_s_lam Spearman(s(all 32), λ) (λ = eigenvalues of S̃, or diag S̃ in the coord basis)
  frac_zero  share of directions with s(all 32) = 0
Reported per (module type, side, basis) as the median over the 16 layers.
Usage: python scripts/diag/snr_reliability.py <shared_dir> <names_json (any dimuon_cond result with per_pair names)> <out>
"""
import json
import os
import re
import statistics
import sys
import time

import torch

from lora_playground.cond_decomp import snr_per_coord

IN_GROUP = {"q_proj": "attn", "k_proj": "attn", "v_proj": "attn", "o_proj": "o", "gate_proj": "mlp", "up_proj": "mlp",
            "down_proj": "down"}


def rank(x):
    r = torch.empty_like(x)
    r[torch.argsort(x)] = torch.arange(x.numel(), device=x.device, dtype=x.dtype)
    return r


def pearson(x, y):
    x, y = x - x.mean(), y - y.mean()
    return ((x * y).sum() / (x.norm() * y.norm()).clamp_min(1e-30)).item()


def spearman(x, y):
    return pearson(rank(x.double()), rank(y.double()))


def main(shared, names_json, out):
    t0 = time.time()
    dev = torch.device("cuda")
    names = [r["name"] for r in json.load(open(names_json))["per_pair"]["muon"]]
    d1 = torch.load(os.path.join(shared, "draws.pt"))["draws"]
    d2 = torch.load(os.path.join(shared, "draws2.pt"))["draws"]
    print(json.dumps({"event": "loaded", "K1": len(d1), "K2": len(d2), "sec": time.time() - t0}), flush=True)
    rows = []
    for i, nm in enumerate(names):
        m = re.search(r"layers\.(\d+)\..*?(\w+_proj)\[", nm)
        L, typ = int(m.group(1)), m.group(2)
        for side, fn in (("A", f"in_{L}_{IN_GROUP[typ]}.pt"), ("B", f"out_{i}.pt")):
            e = torch.load(os.path.join(shared, "kfac", fn))
            lam, V, dg = e["lam"].to(dev), e["V"].to(dev), e["diag"].to(dev)
            j = 0 if side == "A" else 1
            G1 = torch.stack([d[j][i] for d in d1]).to(dev)
            G2 = torch.stack([d[j][i] for d in d2]).to(dev)
            for basis in ("eig", "coord"):
                Vb = V if basis == "eig" else None
                lb = lam if basis == "eig" else dg
                s1, s2 = snr_per_coord(G1, side, Vb), snr_per_coord(G2, side, Vb)
                sa, sb = snr_per_coord(G1[:8], side, Vb), snr_per_coord(G1[8:], side, Vb)
                sall = snr_per_coord(torch.cat([G1, G2]), side, Vb)
                both = (s1 > 0) & (s2 > 0)
                both8 = (sa > 0) & (sb > 0)
                pos = sall > 0
                row = dict(name=nm, type=typ, side=side, basis=basis, d=int(lam.numel()),
                           rel_16v16=spearman(s1, s2), rel_8v8=spearman(sa, sb),
                           logcorr_16v16=pearson(s1[both].log(), s2[both].log()) if both.sum() > 2 else None,
                           logcorr_8v8=pearson(sa[both8].log(), sb[both8].log()) if both8.sum() > 2 else None,
                           var_log_s=sall[both & pos].log().var().item() if (both & pos).sum() > 2 else None,
                           top10_over_median=(torch.quantile(sall, 0.9) / sall.median().clamp_min(1e-30)).item()
                           if sall.median() > 0 else None,
                           corr_s_lam=spearman(sall, lb), frac_zero=(~pos).float().mean().item(),
                           s_median=sall.median().item(), frac_both_pos=both.float().mean().item())
                rows.append(row)
            del G1, G2, V
        if i % 16 == 0:
            print(json.dumps({"event": "pair", "i": i, "sec": time.time() - t0}), flush=True)
    summ = {}
    for typ in IN_GROUP:
        for side in "AB":
            for basis in ("eig", "coord"):
                sel = [r for r in rows if r["type"] == typ and r["side"] == side and r["basis"] == basis]
                med = {}
                for k in ("rel_16v16", "rel_8v8", "logcorr_16v16", "logcorr_8v8", "var_log_s", "top10_over_median",
                          "corr_s_lam", "frac_zero", "s_median", "frac_both_pos"):
                    xs = [r[k] for r in sel if r[k] is not None]
                    med[k] = statistics.median(xs) if xs else None
                summ[f"{typ}/{side}/{basis}"] = dict(d=sel[0]["d"], **med)
    json.dump(dict(shared=shared, summary=summ, rows=rows), open(out, "w"), indent=1)
    print(json.dumps({"event": "done", "sec": time.time() - t0}), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
