"""Does a persistent, online-trained auxiliary projection C shrink the CARE-LoRA
gradient error for A?

CARE-LoRA caches H = XAᵀ (PEFT orientation: A is r×d) instead of X and
reconstructs the A-gradient as Qᵀ P_H X, where Q = dL/d(XAᵀ) (T×r) and P_H the
projector onto col(H). The proposal widens the cache to H = [XAᵀ, XC] with a
persistent C (d×s) learned from past minibatches. Measured per step, on the
CURRENT batch with C built only from PAST batches:

    rel_err = ‖Xᵀ(I − P_H)Q‖_F / ‖XᵀQ‖_F

Variants for C:
  care        no C (H = XAᵀ)
  rand_s      fixed Gaussian, s columns
  pca_s       top-s eigvecs of the EMA activation covariance (refresh every 10)
  rls         EMA ridge regression of Q on X: C = (S_xx + λI)⁻¹ S_xq (s = r)
  rls_k64     same, S_xq from 64 sampled tokens/step (S_xx from the full batch)
  rls_resid   regression target (I − P_Z)Q
  dion        C = orth(EMA of the CARE missing gradient Xᵀ(I − P_Z)Q)
  rls+pca48   rls (16) plus pca (48): s = 64

The adapter keeps training with AdamW while measuring, so C must track drift.
"""
import argparse
import json
import os
import re
import time

import torch
from datasets import load_from_disk
from torch.utils.data import DataLoader

from lora_playground.data import PackingCollator
from lora_playground.training_kernel import build_peft_model


def proj_resid(H, Q):
    """(I − P_H)Q via a float64 QR of the column-normalized H (a ridge scaled to
    the mean diagonal swamps small-scale columns such as XC ≈ Q)."""
    H64, Q64 = H.double(), Q.double()
    U = torch.linalg.qr(H64 / H64.norm(dim=0).clamp_min(1e-300))[0]
    return (Q64 - U @ (U.T @ Q64)).float()


def ridge(Sxx, Sxq, lam=1e-6):
    """(S_xx + λ·mean(diag)·I)⁻¹ S_xq in float64 (Llama activations make S_xx ill-conditioned)."""
    S = Sxx.double()
    S = S + lam * S.diagonal().mean() * torch.eye(S.shape[0], device=S.device, dtype=S.dtype)
    return torch.linalg.solve(S, Sxq.double()).float()


def orth(M):
    return torch.linalg.qr(M)[0]


class ModState:
    def __init__(self, d, r, dev, rho, gen):
        self.rho = rho
        self.Sxx = torch.zeros(d, d, device=dev)
        self.Sxq = torch.zeros(d, r, device=dev)
        self.Sxq_k = torch.zeros(d, r, device=dev)
        self.Sxq_res = torch.zeros(d, r, device=dev)
        self.R = torch.zeros(d, r, device=dev)
        self.rand16 = torch.randn(d, 16, device=dev, generator=gen)
        self.rand64 = torch.randn(d, 64, device=dev, generator=gen)
        self.pca = None
        self.n = 0

    def Cs(self):
        if self.n == 0:
            return {}
        out = {"rand_16": self.rand16, "rand_64": self.rand64,
               "pca_16": self.pca[:, :16], "pca_64": self.pca[:, :64],
               "rls": ridge(self.Sxx, self.Sxq), "rls_k64": ridge(self.Sxx, self.Sxq_k),
               "rls_resid": ridge(self.Sxx, self.Sxq_res), "dion": orth(self.R)}
        out["rls+pca48"] = torch.cat([out["rls"], self.pca[:, :48]], 1)
        return out

    def update(self, X, Z, Q, resid_care, step, k, gen):
        rho = self.rho
        T = X.shape[0]
        self.Sxx.mul_(rho).add_(X.T @ X)
        self.Sxq.mul_(rho).add_(X.T @ Q)
        idx = torch.randint(0, T, (k,), device=X.device, generator=gen)
        self.Sxq_k.mul_(rho).add_((T / k) * X[idx].T @ Q[idx])
        self.Sxq_res.mul_(rho).add_(X.T @ resid_care)
        self.R.mul_(rho).add_(X.T @ resid_care)
        if self.pca is None or step % 10 == 0:
            _, V = torch.linalg.eigh(self.Sxx)
            self.pca = V.flip(1)[:, :64].contiguous()
        self.n += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", default="meta-llama/Llama-3.2-1B")
    ap.add_argument("--data_dir", default="data/openmath_instruct_2_2m_packed_seq2048_llama32")
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--warm_steps", type=int, default=300)
    ap.add_argument("--measure_steps", type=int, default=60)
    ap.add_argument("--micro_batch", type=int, default=2)
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--layers", default="4,12")
    ap.add_argument("--modules", default="q_proj,o_proj,gate_proj")
    ap.add_argument("--rho", type=float, default=0.9)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device("cuda")
    torch.manual_seed(0)
    gen = torch.Generator(device=dev).manual_seed(0)

    peft = build_peft_model(
        model_name=a.model_name, training_mode="lora", target_modules="all-linear",
        lora_r=a.lora_r, lora_alpha=a.lora_r, lora_dropout=0.0,
        dtype=torch.bfloat16, attn_implementation="sdpa", use_liger=False,
        liger_flce=False, gradient_checkpointing=False, compile_mode=None,
        device=dev, world_size=1, local_rank=0)
    bare, model = peft.bare_model, peft.train_model
    model.train()
    params = [p for p in bare.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)

    layers = {int(x) for x in a.layers.split(",")}
    mods = set(a.modules.split(","))
    cap, states = {}, {}
    measuring = [False]

    def make_hook(name):
        def fwd(m, inp, out):
            if not measuring[0]:
                return
            cap[name] = {"X": inp[0].detach().reshape(-1, inp[0].shape[-1]),
                         "Z": out.detach().reshape(-1, out.shape[-1])}
            out.register_hook(lambda g: cap[name].__setitem__("Q", g.detach().reshape(-1, g.shape[-1])))
        return fwd

    for name, mod in bare.named_modules():
        m = re.search(r"layers\.(\d+)\..*?(\w+_proj)$", name)
        if m and int(m.group(1)) in layers and m.group(2) in mods and hasattr(mod, "lora_A"):
            mod.lora_A["default"].register_forward_hook(make_hook(f"L{m.group(1)}.{m.group(2)}"))
    assert len(layers) * len(mods) > 0

    ds = load_from_disk(os.path.join(a.data_dir, "train"))
    ds = ds.select(range((a.warm_steps + a.measure_steps) * a.micro_batch))
    dl = iter(DataLoader(ds, batch_size=a.micro_batch, shuffle=False, num_workers=2,
                         collate_fn=PackingCollator(seq_length=a.seq, mask_dtype=torch.bfloat16)))
    rows = []
    t0 = time.time()
    for step in range(a.warm_steps + a.measure_steps):
        measuring[0] = step >= a.warm_steps
        batch = {k: v.to(dev, non_blocking=True) for k, v in next(dl).items()}
        loss = model(**batch).loss
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % 50 == 0:
            print(json.dumps({"event": "train", "step": step, "loss": loss.item(),
                              "t": round(time.time() - t0)}), flush=True)
        if not measuring[0]:
            continue
        for name, c in cap.items():
            X, Z, Q = c["X"].float(), c["Z"].float(), c["Q"].float()
            st = states.get(name) or states.setdefault(
                name, ModState(X.shape[1], Q.shape[1], dev, a.rho, gen))
            gnorm = (X.T @ Q).norm()
            resid_care = proj_resid(Z, Q)
            row = {"step": step, "mod": name, "care": ((X.T @ resid_care).norm() / gnorm).item()}
            Cs = st.Cs()
            if st.n == 0:  # sanity: Q inside col(H) must give zero error
                row["sanity_HQ"] = ((X.T @ proj_resid(torch.cat([Z, Q], 1), Q)).norm() / gnorm).item()
            for k, C in Cs.items():
                row[k] = ((X.T @ proj_resid(torch.cat([Z, X @ C], 1), Q)).norm() / gnorm).item()
            st.update(X, Z, Q, resid_care, step, 64, gen)
            rows.append(row)
        cap.clear()
        if step % 10 == 0:
            print(json.dumps(rows[-1]), flush=True)

    keys = [k for k in rows[-1] if k not in ("step", "mod", "sanity_HQ")]
    summary = {}
    for name in sorted({r["mod"] for r in rows}):
        rs = [r for r in rows if r["mod"] == name and r["step"] >= a.warm_steps + 20]
        summary[name] = {k: sum(r[k] for r in rs) / len(rs) for k in keys}
    json.dump({"args": vars(a), "rows": rows, "summary": summary}, open(a.out, "w"))
    print(json.dumps({"event": "summary", **summary}, indent=1))


if __name__ == "__main__":
    main()
