"""Extract, per module side of the damping toy, what the noise deterministic equivalent needs: the eigenvalues of the
merged truth T, the reference damping (ca, cb) with T_ref = ca T + cb I (fitted exactly as scripts/diag/damping_toy.py
fits it), and the window momenta rotated into T's eigenbasis (for a real-momentum vs Gaussian-momentum Monte Carlo).

    python scripts/diag/noise_deteq_toy_spectra.py --moms m.pt --acc a.pt,b.pt --sides 3.k_proj.B,... --out <npz>
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from dside_kl_fit import merge  # noqa: E402
from head_block_score import truth  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--moms", required=True)
    ap.add_argument("--acc", required=True)
    ap.add_argument("--sides", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    dev = torch.device("cpu")
    mm = torch.load(a.moms, map_location="cpu", weights_only=False)
    moms, fixed, names = mm["moms"], mm["fixed"], mm["names"]
    pay = merge([torch.load(p, map_location="cpu", weights_only=False, mmap=True) for p in a.acc.split(",")])
    win = sorted({o for o, _, _ in moms})[1:]          # the window offsets damping_toy.py scores on
    want = a.sides.split(",")
    out = dict(moms=a.moms, acc=a.acc, sides=np.array(want))
    for i, (L, mod) in sorted(names.items()):
        for side in "AB":
            key = f"{L}.{mod}.{side}"
            if key not in want:
                continue
            f = fixed[(i, side)]
            D, q = f["D"].double(), f["q"].double()
            A_ = torch.stack([q, torch.ones_like(q)], 1)
            ca, cb = torch.linalg.lstsq(A_, D.unsqueeze(1)).solution.squeeze(1).tolist()
            T = truth(pay, i, side, dev)[0].double()
            T = 0.5 * (T + T.T)
            lam, V = torch.linalg.eigh(T)
            Ms = torch.stack([moms[(o, i, side)] for o in win]).double()
            out[f"{key}|lam"] = lam.numpy()
            out[f"{key}|cacb"] = np.array([ca, cb])
            out[f"{key}|r"] = np.array(Ms.shape[-2])                 # momentum rows = the LoRA rank
            out[f"{key}|moms_eig"] = (Ms @ V).float().numpy()      # (L, r, d) momenta in T's eigenbasis
            print(f"{key} d {lam.numel()} ca {ca:.4e} cb {cb:.4e} lam [{lam[0]:.3e}, {lam[-1]:.3e}]", flush=True)
    np.savez(a.out, **out)
    print("TOY_SPECTRA_OK", len(want), flush=True)


if __name__ == "__main__":
    main()
