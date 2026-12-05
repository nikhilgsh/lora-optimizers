"""Rank-k truncations of a saved LoRA adapter at fixed Frobenius norm (docs/notes/sstar_rank_invariance.md, the
curvature response h): per matrix, BA -> top-k singular part, rescaled to the original ||BA||_F, saved as factors
B' = U_k S_k^{1/2} c, A' = c S_k^{1/2} V_k^T (c^2 = ||BA||_F / ||S_k||_F) under the same keys, so fisher_check.py and
projected_snr.load_factors read it unchanged. The SVD of BA uses QR of B and A^T (r x r core), never the full matrix.
Usage: python scripts/analysis/truncate_adapter.py <in.safetensors> <out_prefix> k1,k2,...
"""
import sys

import torch
from safetensors.torch import load_file, save_file


def main():
    src, prefix, ks = sys.argv[1], sys.argv[2], [int(k) for k in sys.argv[3].split(",")]
    sd = load_file(src)
    pairs = [k[:-2] for k in sd if k.endswith(".A")]
    svd = {}
    for p in pairs:
        B, A = sd[p + ".B"].double(), sd[p + ".A"].double()
        Qb, Rb = torch.linalg.qr(B)
        Qa, Ra = torch.linalg.qr(A.T)
        U, S, Vh = torch.linalg.svd(Rb @ Ra.T)
        svd[p] = (Qb @ U, S, (Qa @ Vh.T).T, B.dtype, sd[p + ".B"].dtype)
    for k in ks:
        out = {}
        for p, (U, S, Vh, _, dt) in svd.items():
            kk = min(k, S.numel())
            c2 = S.norm() / S[:kk].norm()
            s = (S[:kk] * c2).sqrt()
            out[p + ".B"] = (U[:, :kk] * s).to(dt).contiguous()
            out[p + ".A"] = (s[:, None] * Vh[:kk]).to(dt).contiguous()
            assert abs((out[p + ".B"].double() @ out[p + ".A"].double()).norm() / S.norm() - 1) < 1e-3
        for key in sd:   # carry any non-factor tensors
            if not (key.endswith(".A") or key.endswith(".B")):
                out[key] = sd[key]
        save_file(out, f"{prefix}_k{k}.safetensors")
        print("saved", f"{prefix}_k{k}.safetensors", flush=True)


if __name__ == "__main__":
    main()
