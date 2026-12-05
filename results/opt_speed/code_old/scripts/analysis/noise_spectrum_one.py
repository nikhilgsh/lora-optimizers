"""Resumable, single-matrix version of noise_spectrum.py: accumulate the exact split-half output-side noise covariance
of ONE target weight over many sequences, in time-boxed chunks that save the accumulators, and emit the same spectrum
row (spectrum_rows) at the end of every chunk.

Sequence order is fixed and replicates DataLoader(shuffle=True, generator=seed) (base-seed draw, then randperm), so the first 1024 sequences are those of noise_spectrum.py --n_seq 1024 --seed 0. Sequence s goes
to half s % 2. Each call processes sequences [state.s, min(n_seq, state.s + chunk)) or until --max_wall seconds.
Usage: python scripts/analysis/noise_spectrum_one.py --name model.layers.1.mlp.down_proj --n_seq 8192 \
           --state <dir>/acc.pt --out results/noise_spectrum/<file>.json [--max_wall 780]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from datasets import load_from_disk
from transformers import AutoModelForCausalLM

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # sibling scripts, not a package: reuse their row builder
from noise_spectrum import spectrum_rows  # noqa: E402

from lora_playground.data import PackingCollator  # noqa: E402


class TokenDiag:
    """Per-token decomposition of the per-sequence weight gradient G = sum_t delta_t x_t^T of mlp.down_proj in the
    given layers (delta_t = dL/d out_t, x_t = down_proj input), via forward/grad hooks within the same forward/backward.
    For token subsets A in {row0 (row position 0), docstart (position_ids == 0, every packed document's first token),
    top1pct (top ceil(1%) tokens by ||delta_t|| ||x_t||)}: noise-energy share = trCov_s(G_A) / trCov_s(G), centred over
    sequences (shares are not additive: cross terms between subsets are not attributed). Also max |h| of the residual
    stream entering (hidden_states[L]) / leaving (hidden_states[L+1]) layer L and of x, at docstart tokens vs the rest."""
    SUBSETS = ("row0", "docstart", "top1pct")

    def __init__(self, model, layers, dev):
        self.layers, self.cur, self.acc = layers, {}, {}
        self.W = {}
        for L in layers:
            mod = model.model.layers[L].mlp.down_proj
            self.W[L] = mod.weight
            mod.register_forward_hook(self._fwd(L))
            sh = mod.weight.shape
            self.acc[L] = {k: dict(sum=torch.zeros(*sh, device=dev), sq=0.0) for k in ("full",) + self.SUBSETS}
            self.acc[L]["act"] = {k: [] for k in ("in_ds", "in_rest", "out_ds", "out_rest", "x_ds", "x_rest")}
            self.acc[L]["gcheck"] = 0.0
        self.n = 0

    def _fwd(self, L):
        def hook(mod, inp, out):
            self.cur[L] = {"x": inp[0].detach()[0].float()}
            out.register_hook(lambda g: self.cur[L].__setitem__("d", g.detach()[0].float()))
        return hook

    def update(self, hs, pos_ids, grads):
        ds = pos_ids[0] == 0
        for L in self.layers:
            x, d, a = self.cur[L]["x"], self.cur[L]["d"], self.acc[L]
            G = d.T @ x
            a["gcheck"] = max(a["gcheck"], ((G - grads[L].float()).norm() / grads[L].float().norm()).item())
            tn = d.norm(dim=1) * x.norm(dim=1)
            k = max(1, -(-x.shape[0] // 100))
            top = torch.zeros_like(ds); top[tn.topk(k).indices] = True
            row0 = torch.zeros_like(ds); row0[0] = True
            for key, msk in (("full", None), ("row0", row0), ("docstart", ds), ("top1pct", top)):
                GA = G if msk is None else d[msk].T @ x[msk]
                a[key]["sum"].add_(GA); a[key]["sq"] += GA.square().sum().item()
            for tag, h in (("in", hs[L][0]), ("out", hs[L + 1][0]), ("x", x)):
                h = h.float().abs().amax(dim=1)
                a["act"][tag + "_ds"].append(h[ds].max().item()); a["act"][tag + "_rest"].append(h[~ds].max().item())
        self.n += 1

    def result(self):
        out = {"n_seq": self.n}
        n = self.n
        for L in self.layers:
            a = self.acc[L]
            tr = {k: (a[k]["sq"] - a[k]["sum"].square().sum().item() / n) / (n - 1) for k in ("full",) + self.SUBSETS}
            out[f"model.layers.{L}.mlp.down_proj"] = dict(
                trCov_full=tr["full"], grad_reconstruction_relerr_max=a["gcheck"],
                share={k: tr[k] / tr["full"] for k in self.SUBSETS},
                max_abs={k: dict(mean_over_seq=float(np.mean(v)), max=float(np.max(v))) for k, v in a["act"].items()})
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--state", required=True, help="accumulator checkpoint (created if absent)")
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    ap.add_argument("--data_dir", default="data/openmath_instruct_2_2m_packed_seq2048_llama32")
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--n_seq", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_wall", type=float, default=780.0, help="stop accumulating after this many seconds")
    ap.add_argument("--diag_layers", default="", help="comma list of layers for the TokenDiag (run during this call only)")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = torch.device("cuda"); t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, attn_implementation="sdpa").to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    W = dict(model.named_modules())[a.name].weight.requires_grad_(True)
    diag = None
    if a.diag_layers:
        diag = TokenDiag(model, [int(x) for x in a.diag_layers.split(",")], dev)
        for w_ in diag.W.values():
            w_.requires_grad_(True)
    extra = [] if diag is None else [w_ for w_ in diag.W.values() if w_ is not W]
    if os.path.exists(a.state):
        st = torch.load(a.state, map_location=dev)
        assert st["name"] == a.name and st["seed"] == a.seed, "state belongs to a different matrix/seed"
    else:
        z = lambda *s: torch.zeros(*s, device=dev)  # noqa: E731
        st = dict(name=a.name, seed=a.seed, s=0, counts=[0, 0], loss_sum=0.0,
                  C=[z(W.shape[0], W.shape[0]) for _ in range(2)], g=[z(*W.shape) for _ in range(2)])
    ds = load_from_disk(os.path.join(a.data_dir, "train"))
    gen = torch.Generator().manual_seed(a.seed)
    torch.empty((), dtype=torch.int64).random_(generator=gen)   # DataLoader's iterator draws its base seed first
    perm = torch.randperm(len(ds), generator=gen)
    coll = PackingCollator(seq_length=a.seq, mask_dtype=torch.float32)
    s0 = st["s"]
    while st["s"] < a.n_seq and time.time() - t0 < a.max_wall:
        c = {k: v.to(dev) for k, v in coll([ds[int(perm[st["s"]])]]).items()}
        labels = c.pop("labels")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            mo = model.model(**c, output_hidden_states=diag is not None)
            h = mo.last_hidden_state[:, :-1]
            lb = labels[:, 1:]; m = lb != -100
            l = torch.nn.functional.cross_entropy(model.lm_head(h[m]).float(), lb[m])
        g, *ge = torch.autograd.grad(l, [W] + extra)
        if diag is not None:
            gmap = {L: (g if w_ is W else ge[[id(e) for e in extra].index(id(w_))]) for L, w_ in diag.W.items()}
            diag.update(mo.hidden_states, c["position_ids"], gmap)
        g = g.float(); half = st["s"] % 2
        st["C"][half].addmm_(g, g.T); st["g"][half].add_(g)
        st["counts"][half] += 1; st["loss_sum"] += l.item(); st["s"] += 1
        if st["s"] % 256 == 0:
            print(f"seq {st['s']} {time.time() - t0:.0f}s", flush=True)
    if diag is not None:
        st.setdefault("diag", []).append(dict(seq_range=[s0, st["s"]], **diag.result()))
    torch.save(st, a.state + ".tmp"); os.replace(a.state + ".tmp", a.state)
    row = spectrum_rows(a.name, st["C"][0].clone(), st["C"][1].clone(), st["g"][0], st["g"][1], *st["counts"])
    ei, cv = np.asarray(row["eig_in"]), np.asarray(row["eig_cv"])
    ok = np.cumsum(cv) / np.cumsum(ei) >= 0.9
    row["n_resolved90"] = int(np.argmin(ok)) if not ok.all() else len(ok)
    json.dump({"args": vars(a), "n_seq": st["s"], "halves": st["counts"], "mean_loss": st["loss_sum"] / st["s"],
               "rows": [row], "diag": st.get("diag", [])}, open(a.out, "w"))
    print(f"{a.name} n_seq {st['s']} (+{st['s'] - s0}) D {row['D']:.1f} resolved90 {row['n_resolved90']} "
          f"ratio@110 {np.cumsum(cv)[109] / np.cumsum(ei)[109]:.3f}", flush=True)
    print("NOISE_SPECTRUM_ONE_OK", a.out, f"wall {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
