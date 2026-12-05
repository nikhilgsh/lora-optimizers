"""How many global directions reproduce the dense-(P, Q) PoLoRA step?

On the A side, with M = M_A (r x d_in), C = C_B, the step is
    D_A = C^-1/2 msign(C^-1/2 M Q^-1/2) Q^-1/2
        = C^-1/2 (C^-1/2 M Q^-1 Mᵀ C^-1/2)^-1/2 C^-1/2 M Q^-1,
so Q enters only through M Q^-1. With D = diag of the same (damped) Q and
Delta = Q^-1 - D^-1, the correction
    E = P_M Delta + Delta P_M - P_M Delta P_M      (P_M: projector on rowspace(M))
has rank <= 2r and M E = M Delta, so D^-1 + E reproduces the dense step exactly.
This script truncates E to its top-k eigenpairs (by |eigenvalue|) and measures
how close the resulting step is to the dense one, per LoRA pair, from a
kl-rotdiag-polar-lora checkpoint (no forward passes). B side is symmetric with
Mᵀ, P, C_A.

(i)  truncation: cosine(D_k, D_dense) and cosine(D_diag, D_dense) for k in --ks.
(ii) persistence (with --ckpt_later): E's top-k eigenvectors from --ckpt, used as
     a fixed subspace V at the later checkpoint: the correction there is
     V Vᵀ Delta' V Vᵀ (Delta' from the later Q), i.e. the later dense inverse
     restricted to the stored subspace, applied to the later M.

The dense metric is the one the arm actually used: Q = R diag(q) Rᵀ, damped as
the optimizer damps it (q / max q + delta). Step magnitudes are ignored
(cosines only). M is the stored momentum (no Nesterov look-ahead with a fresh
gradient). The r x r slots C_B = Bᵀ P B, C_A = A Q Aᵀ use the dense metrics
and the optimizer's relative damping.
"""
import argparse
import json
import os
import re

import torch

from lora_playground.spectral import lambda_max_power_iter_psd_batched


def damp_rr(C, delta):
    lam, _ = lambda_max_power_iter_psd_batched(C.unsqueeze(0), n_iters=16)
    return 0.5 * (C + C.T) + delta * lam.clamp_min(1e-30) * torch.eye(C.shape[0], device=C.device)


def isqrt_psd(X):
    lam, V = torch.linalg.eigh(0.5 * (X + X.T))
    return (V * lam.clamp_min(1e-30).rsqrt()) @ V.T


def step_from_inverse(M, C, Qinv_action):
    """D = C^-1/2 (C^-1/2 M Qinv Mᵀ C^-1/2)^-1/2 C^-1/2 M Qinv, given MQinv = M @ Qinv."""
    Ch = isqrt_psd(C)
    MQ = Qinv_action
    S = Ch @ MQ @ M.T @ Ch
    return Ch @ isqrt_psd(S) @ Ch @ MQ, S


def cos(a, b):
    return ((a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-30)).item()


def side_metric(R, q, delta):
    qt = q / q.max().clamp_min(1e-30) + delta
    Q = (R * qt) @ R.T
    return Q, qt


def action_correction(M, Qinv, Dinv_vec):
    Delta = Qinv - torch.diag(Dinv_vec)
    Qm, _ = torch.linalg.qr(M.T)            # d x r, orthonormal basis of rowspace(M)
    PD = Qm @ (Qm.T @ Delta)
    E = PD + PD.T - Qm @ (Qm.T @ Delta @ Qm) @ Qm.T
    return 0.5 * (E + E.T), Delta


MODULE_ORDER = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def aro_rotation(M, Dt):
    """One ARO Procrustes step from identity: R maximizing tr(Rᵀ K), K = Mᵀ Dt
    (d x d, rank <= r), chosen as identity outside S = span(U, V) (dim <= 2r),
    where K = U Σ Vᵀ is the compact SVD (from two d x r QRs and an r x r SVD).
    On S: V -> U, and the complement of V in S -> the complement of U in S by the
    Procrustes-closest orthogonal map. Returned dense for offline evaluation."""
    Q1, R1 = torch.linalg.qr(M.T)
    Q2, R2 = torch.linalg.qr(Dt.T)
    u, _, vh = torch.linalg.svd(R1 @ R2.T)
    U, V = Q1 @ u, Q2 @ vh.T
    W, _ = torch.linalg.qr(torch.cat([U, V], 1))                   # basis of S
    d, m, r = U.shape[0], W.shape[1], U.shape[1]
    def compl(X):                                                   # complement of X in S
        Pc = W - X @ (X.T @ W)
        q, s_, _ = torch.linalg.svd(Pc, full_matrices=False)
        return q[:, : m - r]
    Uc, Vc = compl(U), compl(V)
    a, _, bh = torch.linalg.svd(Uc.T @ Vc)
    O = a @ bh
    R = U @ V.T + Uc @ O @ Vc.T + torch.eye(d, device=M.device) - W @ W.T
    return R


def load(ckpt):
    """pair_state plus (A, B) per pair index. Pair i is the i-th LoRA module in
    model order (collect_lora_pairs walks named_modules: layer, then attention
    q/k/v/o, then MLP gate/up/down); shapes are asserted against pair_state."""
    ps = torch.load(os.path.join(ckpt, "optimizer.pt"), map_location="cpu", weights_only=False)["pair_state"]
    from safetensors.torch import load_file
    ad = load_file(os.path.join(ckpt, "adapter", "adapter_model.safetensors"))
    mods = {re.sub(r"\.lora_[AB](\.default)?\.weight$", "", k) for k in ad}
    def key(n):
        m = re.search(r"layers\.(\d+)\..*?(\w+_proj)$", n)
        return (int(m.group(1)), MODULE_ORDER.index(m.group(2)))
    names = sorted(mods, key=key)
    AB = {}
    for i, n in enumerate(names):
        A = next(v for k, v in ad.items() if k.startswith(n + ".lora_A"))
        B = next(v for k, v in ad.items() if k.startswith(n + ".lora_B"))
        assert ps[i]["m_A"].shape == A.shape and ps[i]["m_B"].shape == B.shape, (i, n)
        AB[i] = (A.float(), B.float(), n)
    return ps, AB


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ckpt_later", default=None)
    ap.add_argument("--ks", default="4,8,16,32,64,128,256,512")
    ap.add_argument("--delta", type=float, default=1e-4)
    ap.add_argument("--max_pairs", type=int, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device("cuda")
    ks = [int(x) for x in a.ks.split(",")]
    ps, AB = load(a.ckpt)
    ps2, AB2 = load(a.ckpt_later) if a.ckpt_later else (None, None)
    meta = json.load(open(os.path.join(a.ckpt, "meta.json")))
    rows = []
    idxs = sorted(ps)[: a.max_pairs] if a.max_pairs else sorted(ps)
    for i in idxs:
        st = ps[i]
        if "R_A" not in st or "R_B" not in st:
            continue
        A_, B_, name = AB[i]
        A_, B_ = A_.to(dev), B_.to(dev)
        row = {"pair": i, "module": name.split("model.layers.")[-1]}
        QA, _ = side_metric(st["R_A"].to(dev).float(), st["Q"].to(dev).float(), a.delta)
        PB, _ = side_metric(st["R_B"].to(dev).float(), st["P"].to(dev).float(), a.delta)
        for side in ("A", "B"):
            R = st[f"R_{side}"].to(dev).float()
            qd = st["Q" if side == "A" else "P"].to(dev).float()
            Rp = st[f"R_{'B' if side == 'A' else 'A'}"].to(dev).float()
            qp = st["P" if side == "A" else "Q"].to(dev).float()
            m = st[f"m_{side}"].to(dev).float()
            # Momentum is stored in the rotated basis (m̄_A = m_A R_A, m̄_B = R_Bᵀ m_B).
            M = m @ R.T if side == "A" else (R @ m).T          # r x d, both sides as rows
            Q, _ = side_metric(R, qd, a.delta)
            Qinv = torch.linalg.inv(Q)
            Dinv = 1.0 / Q.diagonal()
            # r x r slot from the OTHER side's dense metric: C_B = Bᵀ P B for the
            # A step, C_A = A Q Aᵀ for the B step (both as in the dense arm).
            C = damp_rr(B_.T @ PB @ B_ if side == "A" else A_ @ QA @ A_.T, a.delta)
            D_dense, _ = step_from_inverse(M, C, M @ Qinv)
            D_diag, _ = step_from_inverse(M, C, M * Dinv)
            E, _ = action_correction(M, Qinv, Dinv)
            ev, V = torch.linalg.eigh(E)
            order = torch.argsort(ev.abs(), descending=True)
            row[f"{side}_d"] = M.shape[1]
            row[f"{side}_cos_diag"] = cos(D_diag, D_dense)
            # (a) the step needs only M N: truncate the r x d correction M Delta.
            MDelta = M @ Qinv - M * Dinv
            uu, ss, vv = torch.linalg.svd(MDelta, full_matrices=False)
            for k in [x for x in ks if x <= M.shape[0]]:
                Tk = (uu[:, :k] * ss[:k]) @ vv[:k]
                Dk, S = step_from_inverse(M, C, M * Dinv + Tk)
                row[f"{side}_cosMD_k{k}"] = cos(Dk, D_dense)
                row[f"{side}_pdMD_k{k}"] = bool(torch.linalg.eigvalsh(0.5 * (S + S.T)).min() > 0)
            # (b) one ARO Procrustes rotation from identity, q refit in its basis
            #     (oracle: the dense metric's diagonal in that basis).
            Rr = aro_rotation(M, D_diag)
            qR = (Rr * (Q @ Rr)).sum(0)                                 # diag(Rᵀ Q R)
            QR = (Rr * qR) @ Rr.T
            D_aro, _ = step_from_inverse(M, C, M @ torch.linalg.inv(QR))
            row[f"{side}_cos_aro"] = cos(D_aro, D_dense)
            row[f"{side}_aro_orth_err"] = (Rr.T @ Rr - torch.eye(Rr.shape[0], device=dev)).abs().max().item()
            for k in ks:
                sel = order[:k]
                Ek = (V[:, sel] * ev[sel]) @ V[:, sel].T
                Dk, S = step_from_inverse(M, C, M * Dinv + M @ Ek)
                row[f"{side}_cos_k{k}"] = cos(Dk, D_dense)
                row[f"{side}_pd_k{k}"] = bool(torch.linalg.eigvalsh(0.5 * (S + S.T)).min() > 0)
            if ps2 is not None:
                st2 = ps2[i]
                A2, B2, _ = AB2[i]; A2, B2 = A2.to(dev), B2.to(dev)
                QA2, _ = side_metric(st2["R_A"].to(dev).float(), st2["Q"].to(dev).float(), a.delta)
                PB2, _ = side_metric(st2["R_B"].to(dev).float(), st2["P"].to(dev).float(), a.delta)
                C2 = damp_rr(B2.T @ PB2 @ B2 if side == "A" else A2 @ QA2 @ A2.T, a.delta)
                R2 = st2[f"R_{side}"].to(dev).float()
                q2 = st2["Q" if side == "A" else "P"].to(dev).float()
                m2 = st2[f"m_{side}"].to(dev).float()
                M2 = m2 @ R2.T if side == "A" else (R2 @ m2).T
                Q2, _ = side_metric(R2, q2, a.delta)
                Q2inv = torch.linalg.inv(Q2)
                D2inv = 1.0 / Q2.diagonal()
                D2_dense, _ = step_from_inverse(M2, C2, M2 @ Q2inv)
                D2_diag, _ = step_from_inverse(M2, C2, M2 * D2inv)
                Delta2 = Q2inv - torch.diag(D2inv)
                row[f"{side}_later_cos_diag"] = cos(D2_diag, D2_dense)
                for k in ks:
                    Vk = V[:, order[:k]]
                    Ek = Vk @ (Vk.T @ Delta2 @ Vk) @ Vk.T
                    Dk, _ = step_from_inverse(M2, C2, M2 * D2inv + M2 @ Ek)
                    row[f"{side}_later_cos_k{k}"] = cos(Dk, D2_dense)
        # self-check: k = 2r (the full rank of E) must give cosine ~ 1
        rows.append(row)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
    json.dump(dict(args=vars(a), step=meta.get("step"), rows=rows), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
