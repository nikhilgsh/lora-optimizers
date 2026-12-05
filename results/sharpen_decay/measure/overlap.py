"""[sharpen_decay/measure/overlap.py] Gram matrix of every saved top-20 Ritz-vector set (both arms, all steps, sets A
and B): G[(u,i),(v,j)] = y_{u,i}ᵀ y_{v,j}, accumulated in fp64 over column chunks (each file is (20, d) float16 of
sqrt(d) y_i, written by run.py). One pass over all files. Writes results/sharpen_decay/measure/overlap.json:
labels (arm_step_kind), G, and the norms of each y.
usage: python overlap.py [--device cuda|cpu]"""
import argparse
import glob
import json
import os
import re
import time

import numpy as np
import torch

CEPH = "/mnt/ceph/users/nghosh/lora_ckpt/sharpen_decay/measure"
OUT = "/mnt/home/nghosh/lora/results/sharpen_decay/measure/overlap.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--chunk", type=int, default=1 << 24)
    a = ap.parse_args()
    files = sorted(glob.glob(f"{CEPH}/*/ritzvec_*.npy"))
    files = [f for f in files if not f.endswith(".tmp.npy")]
    labels = []
    for f in files:
        arm = os.path.basename(os.path.dirname(f))
        s, kind = re.search(r"ritzvec_(\d+)_(\w+)\.npy$", f).groups()
        labels.append(f"{arm}_{s}_{kind}")
    Ys = [np.load(f, mmap_mode="r") for f in files]
    k, d = Ys[0].shape
    assert all(y.shape == (k, d) for y in Ys)
    n = len(Ys) * k
    G = torch.zeros(n, n, dtype=torch.float64, device=a.device)
    t = time.time()
    for c0 in range(0, d, a.chunk):
        c1 = min(d, c0 + a.chunk)
        X = torch.cat([torch.from_numpy(np.ascontiguousarray(y[:, c0:c1])).to(a.device).float() for y in Ys])
        G += (X @ X.T).double()
        if (c0 // a.chunk) % 8 == 0:
            print(f"[{time.strftime('%H:%M:%S')}] cols {c1}/{d} ({time.time() - t:.0f} s)", flush=True)
    G = (G / d).cpu().numpy()
    json.dump(dict(labels=labels, k=k, d=d, files=files, G=G.tolist(), norms=np.sqrt(np.diag(G)).tolist()),
              open(OUT, "w"))
    print(f"wrote {OUT}: {len(files)} sets, {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
