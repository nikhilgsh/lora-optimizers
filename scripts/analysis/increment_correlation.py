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


def factors(path):
    """{matrix: (B, A)} from a PEFT adapter file, float64 on CPU."""
    sd = load_file(path)
    out = {}
    for k, v in sd.items():
        m = re.match(r"(.*)\.lora_A(?:\.default)?\.weight$", k)
        if m:
            out[norm_name(m.group(1))] = (sd[k.replace("lora_A", "lora_B")].double(), v.double())
    assert out, f"no lora_A/lora_B pairs in {path}"
    return out


def report(label, steps, G):
    """Statistics from the Gram matrix G[i, j] = <V_i, V_j> of the displacements at the saved steps."""
    n = len(steps)
    e = lambda i: torch.eye(n, dtype=G.dtype)[i]
    inc = [e(i + 1) - e(i) for i in range(n - 1)]
    ip = lambda x, y: (x @ G @ y).item()
    nrm = lambda x: max(ip(x, x), 0.0) ** 0.5
    cos = lambda x, y: ip(x, y) / (nrm(x) * nrm(y) + 1e-30)
    print(f"  [{label}] norm:", " ".join(f"{s}:{nrm(e(i)):.2f}" for i, s in enumerate(steps)),
          "| increment norm:", " ".join(f"{steps[i + 1]}:{nrm(x):.2f}" for i, x in enumerate(inc)))
    print(f"  [{label}] cos(successive increments):", " ".join(f"{steps[i + 1]}:{cos(inc[i], inc[i + 1]):+.3f}" for i in range(n - 2)),
          "| cos(increment, displacement at its start):", " ".join(f"{steps[i]}:{cos(x, e(i)):+.3f}" for i, x in enumerate(inc)))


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
        F = [factors(os.path.join(d, f"step{s}", "adapter_model.safetensors")) for s in steps]
        names = sorted(F[0])
        ks = ((1, 4, 16) if vecs[names[0]][0].shape[1] >= 16 else (1, 4)) if vecs else ()
        n = len(steps)
        Gall = torch.zeros(n, n, dtype=torch.float64); Gsig = {k: torch.zeros(n, n, dtype=torch.float64) for k in ks}
        if vecs:
            missing = [m for m in names if m not in vecs]
            assert not missing, missing[:3]
        for m in names:   # <B_i A_i, B_j A_j> = tr((B_i^T B_j)(A_j A_i^T)), never forming B A
            Bs = [f[m][0] for f in F]; As = [f[m][1] for f in F]
            for i in range(n):
                for j in range(i, n):
                    v = ((Bs[i].T @ Bs[j]) * (As[i] @ As[j].T)).sum().item()
                    Gall[i, j] = Gall[j, i] = Gall[i, j] + v
            for k in ks:   # projection U_k^T (B A) V_k^T = (U_k^T B)(A V_k^T), a k x k matrix
                U, Vh = vecs[m][0][:, :k], vecs[m][1][:k]
                P = [(U.T @ Bs[i]) @ (As[i] @ Vh.T) for i in range(n)]
                for i in range(n):
                    for j in range(i, n):
                        v = (P[i] * P[j]).sum().item()
                        Gsig[k][i, j] = Gsig[k][j, i] = Gsig[k][i, j] + v
        print(f"{d}: steps {steps}")
        report("all", steps, Gall)
        for k in ks:
            report(f"top-{k} signal", steps, Gsig[k])
            report(f"rest (k={k})", steps, Gall - Gsig[k])


if __name__ == "__main__":
    main()
