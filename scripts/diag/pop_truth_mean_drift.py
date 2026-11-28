"""How fast does the population mean gradient μ(θ) move along the trajectory, inside its own top-m directions at θ_t?

For each captured training step u near a checkpoint t (rows G_u = the gradient at θ_{u-1}), with V the top-m right
singular vectors of the truth's mean rows μ̂(θ_t) D_t^-1/2 (all truth blocks):
    cos_u = <G_u D_t^-1/2 V, μ̂ D_t^-1/2 V>_F / (‖G_u D_t^-1/2 V‖ ‖μ̂ D_t^-1/2 V‖)       (signed alignment with μ(θ_t))
    share_u = ‖G_u D_t^-1/2 V‖² / ‖G_u D_t^-1/2‖²
u = t + 1 is a single batch at exactly θ_t (the reference for "one noisy batch at the same weights"; the estimator
test's batches at θ_t give its spread: zl). A sign-alternating cos_u means the mean part oscillates step to step
(it cancels in a momentum average but not in a second-moment average).

    python scripts/diag/pop_truth_mean_drift.py --side 3.up_proj.B --step 200 --out results/pop_truth_early/drift_3.up_proj.B.json
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
import pop_truth_early as P  # noqa: E402
from pop_truth_fast import mean_rows, top_dirs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sides", default="3.up_proj.B,3.gate_proj.B,3.v_proj.B,3.q_proj.A")
    ap.add_argument("--step", type=int, default=200)
    ap.add_argument("--rows", default=P.ROWS)
    ap.add_argument("--truth", default=P.TRUTH)
    ap.add_argument("--est", default="/mnt/ceph/users/nghosh/dside_kl_fit/early_est_b16")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device("cuda")
    t = a.step
    res = {}
    Gz = torch.load(os.path.join(a.est, f"step{t}", "batch_rows.pt"), map_location="cpu", weights_only=False, mmap=True)
    for spec in a.sides.split(","):
        layer, mod, side = spec.split(".")
        f = torch.load(os.path.join(a.rows, f"rows_{spec}.pt"), map_location="cpu", weights_only=False, mmap=True)
        raw = f["raw"][t - 1].to(dev)
        delta = f["delta"] if f.get("rdinv_delta") is None else f["rdinv_delta"]
        isq = (raw / raw.max() + delta).to(P.DT).rsqrt()
        n = f["rows"].shape[0]
        mu, _ = mean_rows(a.truth, t, int(layer), mod, side, dev)
        muw = mu["all"] * isq
        rec = {}
        for m in (4, 16):
            V = top_dirs(muw, m)[0]
            mv = muw @ V

            def stat(G):
                Gw = G.to(dev, P.DT) * isq
                gv = Gw @ V
                return ((gv * mv).sum() / gv.norm() / mv.norm()).item(), (gv.square().sum() / Gw.square().sum()).item()
            us = [u for u in range(t - 23, t + 9) if 1 <= u <= n]
            tr = {u: stat(f["rows"][u - 1].float()) for u in us}
            zl = torch.tensor([stat(Gz[spec][j]) for j in range(32)])
            rec[f"m{m}"] = dict(steps=us, cos=[tr[u][0] for u in us], share=[tr[u][1] for u in us],
                                zl_cos_mean=zl[:, 0].mean().item(), zl_cos_sd=zl[:, 0].std().item(),
                                zl_share_mean=zl[:, 1].mean().item())
            print(f"## {spec} step {t} m={m}: zero-lag single batch cos {zl[:, 0].mean():.3f} ± {zl[:, 0].std():.3f}, "
                  f"share {zl[:, 1].mean():.4f}")
            print("   u-t : " + " ".join(f"{u - t:6d}" for u in us))
            print("   cos : " + " ".join(f"{tr[u][0]:6.2f}" for u in us))
            print("   shr : " + " ".join(f"{tr[u][1]:6.3f}" for u in us), flush=True)
        res[spec] = rec
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(step=t, sides=res), open(a.out, "w"), indent=1)
    print("DRIFT_OK", a.out)


if __name__ == "__main__":
    main()
