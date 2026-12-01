"""Part 2: spectral quantities of the tracked gradient second moment T per side across peak lr (lin_cand, linear decay
to 0 over 9000 steps, hold 0; peak lr 0.08 / 0.12 / 0.19), at matched schedule fraction (same step).

T per side is reconstructed from the candidate tracker state (lowrank_track="oi", floor + rebase; optim.py:7210ff):
model in polon's whitened coordinates N = l P + U K U^T (P = I - U U^T), whitening W = lroiW (= D^-1/2, debias included,
Z~ = Z W), so the raw second moment is T = W^-1 N W^-1. Eigenvalues by eigh on the GPU (fp64 for d <= 2048, fp32 above).
Validation: the same reconstruction at lin_cand_lr0.12 step 2000 against the measured raw-T spectrum of
fx_s2000_cand.pt (48-batch gradient sampling, same checkpoint).
Per side: tr T, d, fitted exponent p (ln tau on 3 <= j <= d/4), tau at trace positions, and the implied quantities of
two theta forms calibrated per side at lr 0.12 step 2000 on the derived myopic theta (fx R1p theta_raw):
  (A) theta_A = G_A sqrt(tr T)/eps, eps = lr at the step  -> implied trace fraction f_A
  (S) theta_S = tau at fixed trace fraction f0             -> implied amplitude a_S = theta_S eps / sqrt(tr T)
usage: python lr_spectra.py <lr> <steps comma> -> lrspec_lr<lr>.pt"""
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/mnt/home/nghosh/lora")   # bootstrap: run as a script from results/
from lora_playground.checkpoint import load_optimizer_payload  # noqa: E402

OUT = "/mnt/home/nghosh/lora/results/theta_realcheck"
B = "/mnt/ceph/users/nghosh/lora_ckpt/long_pair"
lr = sys.argv[1]
steps = [int(s) for s in sys.argv[2].split(",")]
dev = "cuda"


def spectrum(st, side):
    W = st[f"lroiW_{side}"].double()
    U = st[f"lroiU_{side}"].double()
    K = st[f"lroiK_{side}"].double()
    ell = float(st[f"lroil_{side}"])
    d = W.numel()
    Dh = 1.0 / W                                    # D^1/2
    tr = float(ell * (Dh ** 2).sum() + ((K - ell)[None] * (Dh[:, None] * U) ** 2).sum())
    dt = torch.float64 if d <= 2048 else torch.float32
    Ug = (Dh[:, None] * U).to(dev, dt)
    C = ell * torch.diag((Dh ** 2).to(dev, dt)) + (Ug * (K - ell).to(dev, dt)[None]) @ Ug.T
    ev = torch.linalg.eigvalsh(C).double().flip(0).clamp_min(0).cpu().numpy()
    return dict(d=d, tr=tr, tau=ev.astype(np.float32), ell=ell, Kmax_over_l=float(K.max() / ell),
                Kmin_over_l=float(K.min() / ell))


res = {}
for s in steps:
    t0 = time.time()
    p = load_optimizer_payload(f"{B}/lin_cand_lr{lr}/ckpt_step{s}")
    eps = float(p["pytorch_state"]["param_groups"][0]["lr"])
    out = {}
    for i, st in p["pair_state"].items():
        for side in ("A", "B"):
            if f"lroiW_{side}" not in st:
                continue
            out[(int(i), side)] = spectrum(st, side)
    res[s] = {"eps": eps, "sides": out}
    print(f"lr {lr} step {s}: eps {eps:.5f}, {len(out)} sides, {time.time() - t0:.0f}s", flush=True)
    del p
torch.save(res, f"{OUT}/lrspec_lr{lr}.pt")
print("LRSPEC_OK", lr, len(res), "steps")
