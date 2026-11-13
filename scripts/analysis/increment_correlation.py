"""Is the sqrt(T) growth of the adapter a random walk or a drift? (docs/notes/sstar_rank_invariance.md §9.)

From adapters saved every K steps along one run (PEFT adapter_model.safetensors per step), with M_s = B A per adapted
matrix at step s, increments d_k = M_{s_{k+1}} - M_{s_k} (concatenated over matrices):
  cos(d_k, d_{k+1})   near 0 for a random walk whose steps decorrelate within K steps, clearly positive for a drift;
  ||d_k||             constant for a random walk at constant step size, falling for a drift that slows down.
With --vecs <file> (top-4 singular vectors (U, V^T) of the mean gradient per matrix, from gbar_spectrum.py), each M is
split into its projection U_k U_k^T M V_k V_k^T on the top-k signal directions (k = 1, 4) and the rest, and the same
statistics are reported for each part.
With --ref <adapter.safetensors> the signal directions are instead the top-k (k = 1, 4, 16) singular directions of an
independent run's adapter: run-to-run noise is independent, so only learned directions are shared.
Usage: python scripts/analysis/increment_correlation.py [--vecs <vecs.pt> | --ref <adapter>] <dir with step<N>/adapter_model.safetensors> [...]
"""
import glob
import math
import os
import re
import sys

import torch
from safetensors.torch import load_file


def norm_name(n):
    return n.replace("[default]", "").replace("base_model.model.", "", 1)


def merged(path):
    sd = load_file(path)
    out = {}
    for k, v in sd.items():
        m = re.match(r"(.*)\.lora_A(?:\.default)?\.weight$", k)
        if m:
            b = sd[k.replace("lora_A", "lora_B")]
            out[norm_name(m.group(1))] = (b.double() @ v.double())
    assert out, f"no lora_A/lora_B pairs in {path}"
    return out


def report(label, steps, V):
    cos = lambda x, y: (x @ y / (x.norm() * y.norm() + 1e-30)).item()
    inc = [(steps[i], steps[i + 1], V[steps[i + 1]] - V[steps[i]]) for i in range(len(steps) - 1)]
    print(f"  [{label}] norm:", " ".join(f"{s}:{V[s].norm():.2f}" for s in steps),
          "| increment norm:", " ".join(f"{b}:{x.norm():.2f}" for a, b, x in inc))
    print(f"  [{label}] cos(successive increments):", " ".join(f"{inc[i][1]}:{cos(inc[i][2], inc[i + 1][2]):+.3f}" for i in range(len(inc) - 1)),
          "| cos(increment, displacement at its start):", " ".join(f"{a}:{cos(x, V[a]):+.3f}" for a, b, x in inc))


def main():
    args = sys.argv[1:]
    vecs = None
    if args and args[0] == "--vecs":
        vecs = {norm_name(k): (u.double(), vh.double()) for k, (u, vh) in torch.load(args[1]).items()}
        args = args[2:]
    elif args and args[0] == "--ref":   # signal directions = top singular directions of an independent run's adapter
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # sibling script: reuse its reader
        from projected_snr import load_factors
        vecs = {}
        for n, (B, A) in load_factors(args[1], "cpu").items():
            Qb, Rb = torch.linalg.qr(B.double()); Qa, Ra = torch.linalg.qr(A.T.double())
            U, S, Vh = torch.linalg.svd(Rb @ Ra.T)
            vecs[norm_name(n)] = ((Qb @ U)[:, :16], (Qa @ Vh.T).T[:16])
        args = args[2:]
    for d in args:
        steps = sorted(int(re.search(r"step(\d+)$", p).group(1)) for p in glob.glob(os.path.join(d, "step*")))
        Ms = {s: merged(os.path.join(d, f"step{s}", "adapter_model.safetensors")) for s in steps}
        names = sorted(Ms[steps[0]])
        print(f"{d}: steps {steps}")
        report("all", steps, {s: torch.cat([Ms[s][n].flatten() for n in names]) for s in steps})
        if vecs:
            missing = [n for n in names if n not in vecs]
            assert not missing, missing[:3]
            for k in (1, 4, 16) if vecs[names[0]][0].shape[1] >= 16 else (1, 4):
                proj = lambda M, n: vecs[n][0][:, :k] @ (vecs[n][0][:, :k].T @ M @ vecs[n][1][:k].T) @ vecs[n][1][:k]
                sig = {s: torch.cat([proj(Ms[s][n], n).flatten() for n in names]) for s in steps}
                rest = {s: torch.cat([(Ms[s][n] - proj(Ms[s][n], n)).flatten() for n in names]) for s in steps}
                report(f"top-{k} signal", steps, sig)
                report(f"rest (k={k})", steps, rest)


if __name__ == "__main__":
    main()
