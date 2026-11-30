"""[jfun_accum.py, from t_vs_gn.py: true targets only, plus the row Gram sum rr = Σ_b Z_b Z_bᵀ (r x r) per side,
for the functional J of docs/notes/polar_step_flow.md; fish entries are absent]
Is the d-side block second moment T of the oi tracker the Gauss-Newton / Fisher one, direction by direction?

At the adapter of one checkpoint (llama32 openmath r256 B16, full-Phi recipe), for the 10 sides of results/snr_dir
(layers 3, 11: q_proj A/B, v_proj B, down_proj A, up_proj B):
  g     = the factor's gradient of one B16 step's training loss (4 microbatches x 4 sequences, each microbatch's
          token-mean CE / 4, as lora_playground/training_kernel.py:381), at the merged weights W0 + B A (alpha/r = 1);
  Z     = g / sqrt(r) as rows (A side: gA, r x d_in; B side: gB^T, r x d_out), as optim.py:11028 (precond one-sided);
  T_emp = mean_batches Z^T Z with the true targets,
  T_fish= the same with every target drawn once from the model's p (fixed seed), from the SAME forward pass.
Batches alternate between two halves (even / odd batch index) so every statistic also has a split-half noise floor.
The gradient is formed from module hooks (fisher_check.py's machinery: input a, output grad delta):
  gA = (delta B)^T a,   gB = delta^T (a A^T).
Saves the float64 halves to --tdir and runs the analysis (analyze.py) afterwards.
usage: python t_vs_gn.py --ckpt <ckpt dir> --tdir <dir> [--n_batches 200] [--check]
"""
import argparse
import json
import os
import re
import sys
import time

import torch
from datasets import load_from_disk
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM

from lora_playground.checkpoint import read_checkpoint
from lora_playground.data import PackingCollator

SIDES = [(L, m, s) for L in (3, 11) for m, s in (("q_proj", "A"), ("q_proj", "B"), ("v_proj", "B"),
                                                 ("down_proj", "A"), ("up_proj", "B"))]
FISH = os.environ.get("JF_FISH") == "1"
if os.environ.get("TGN_ALL_Q"):     # also every layer's q_proj A and B (one module type across depth)
    SIDES += [(L, "q_proj", s) for L in range(16) for s in ("A", "B") if (L, "q_proj", s) not in SIDES]
if os.environ.get("JF_ALL"):        # every adapted factor of the network: 16 layers x 7 modules x {A, B} = 224 sides
    SIDES = [(L, m, s) for L in range(16) for m in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj",
                                                    "down_proj") for s in ("A", "B")]
if os.environ.get("JF_MODS"):       # every layer's listed modules, both factors (e.g. "q_proj,k_proj,v_proj,o_proj")
    SIDES = [(L, m, s) for L in range(16) for m in os.environ["JF_MODS"].split(",") for s in ("A", "B")]
GRAD_ONLY = os.environ.get("JF_GRAD_ONLY") == "1"   # keep only the mean-gradient sums (no d x d second moments)


def mod_name(L, m):
    return f"model.layers.{L}.{'mlp' if m in ('down_proj', 'up_proj', 'gate_proj') else 'self_attn'}.{m}"


def adapter_factors(adapter, names=None):
    """{module name: (B, A)} from a PEFT adapter state dict (keys ...<module>.lora_A.weight); every module if names
    is None."""
    out = {}
    for k, v in adapter.items():
        mm = re.search(r"(model\.layers\.\d+\.\w+\.\w+_proj)\.lora_A\.weight$", k)
        if mm and (names is None or mm.group(1) in names):
            kb = k.replace("lora_A", "lora_B")
            out[mm.group(1)] = (adapter[kb].float(), v.float())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tdir", required=True)
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    ap.add_argument("--data_dir", default="data/openmath_instruct_2_2m_packed_seq2048_llama32")
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--n_batches", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--iter_dir", default=None, help="evaluate at w̄ = the factor-space mean of the adapter_step*.safetensors "
                    "iterates in this dir instead of at the checkpoint's adapter")
    ap.add_argument("--check", action="store_true", help="compare the hook gradient with autograd on one module")
    a = ap.parse_args()
    dev = torch.device("cuda"); t0 = time.time()
    os.makedirs(a.tdir, exist_ok=True)
    ck = read_checkpoint(a.ckpt, adapter_in_memory=True)
    step = ck["meta"]["step"]
    cfg_cmd = ck["meta"]["cfg_snapshot"]["command"]
    r = int(re.search(r"--lora_r (\d+)", cfg_cmd).group(1)); alpha = int(re.search(r"--lora_alpha (\d+)", cfg_cmd).group(1))
    assert alpha == r, (alpha, r)      # scale alpha / r = 1: the merged weight is W0 + B A
    print(f"ckpt {ck['ckpt_dir']} step {step} r {r}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, attn_implementation="sdpa").to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    mods = dict(model.named_modules())
    names = sorted({mod_name(L, m) for L, m, _ in SIDES})
    fac_all = adapter_factors(ck["adapter"])        # EVERY adapted module is merged: the network at the checkpoint
    if a.iter_dir:                                   # ... or at the averaged iterate w̄
        import glob
        sys.path.insert(0, "/mnt/home/nghosh/lora/scripts/analysis")   # sibling analysis script, not a package
        from projected_snr import load_factors
        ips = sorted(glob.glob(os.path.join(a.iter_dir, "adapter_step*.safetensors")))
        assert len(ips) == 40, len(ips)
        tot = None
        for p in ips:
            f = load_factors(p, "cpu")
            tot = {n: [f[n][0].clone(), f[n][1].clone()] for n in f} if tot is None else \
                {n: [tot[n][0].add_(f[n][0]), tot[n][1].add_(f[n][1])] for n in tot}
        assert set(tot) == set(fac_all)
        fac_all = {n: (B / len(ips), A / len(ips)) for n, (B, A) in tot.items()}
        print(f"evaluating at w̄: mean of {len(ips)} iterates", flush=True)
    if os.environ.get("JF_AT"):                      # ... or at ONE saved iterate (adapter_step*.safetensors path)
        sys.path.insert(0, "/mnt/home/nghosh/lora/scripts/analysis")   # sibling analysis script, not a package
        from projected_snr import load_factors
        f = load_factors(os.environ["JF_AT"], "cpu")
        assert set(f) == set(fac_all)
        fac_all = {n: (f[n][0].clone(), f[n][1].clone()) for n in f}
        print(f"evaluating at the iterate {os.environ['JF_AT']}", flush=True)
    assert len(fac_all) == 112 and set(names) <= set(fac_all), (len(fac_all), sorted(set(names) - set(fac_all)))
    for n, (B, A) in fac_all.items():
        assert B.shape[1] == r and A.shape[0] == r
        mods[n].weight.data.add_(B.to(dev) @ A.to(dev))
    fac = {n: (fac_all[n][0].to(dev), fac_all[n][1].to(dev)) for n in names}
    del fac_all
    print(f"merged 112 adapters", flush=True)
    sides_of = {n: [s for L, m, s in SIDES if mod_name(L, m) == n] for n in names}

    cache = {}
    cur = {"kind": None, "scale": None}
    gbuf = {}      # (name, side, kind) -> r x d fp32, this batch's gradient

    def fwd_hook(name):
        def h(mod, inp, out):
            cache[name] = inp[0].detach()

            def bh(gout):
                d_ = gout.detach().float().reshape(-1, gout.shape[-1])
                a_ = cache[name].float().reshape(-1, cache[name].shape[-1])
                B, A = fac[name]
                for s in sides_of[name]:
                    g = (d_ @ B).T @ a_ if s == "A" else ((a_ @ A.T).T @ d_)     # A: r x d_in;  B: (gB)^T, r x d_out
                    key = (name, s, cur["kind"])
                    if key in gbuf:
                        gbuf[key].add_(g)
                    else:
                        gbuf[key] = g
            out.register_hook(bh)
        return h

    handles = [mods[n].register_forward_hook(fwd_hook(n)) for n in names]
    ds = load_from_disk(os.path.join(a.data_dir, "train"))
    dl = DataLoader(ds, batch_size=a.batch, shuffle=True, generator=torch.Generator().manual_seed(a.seed),
                    drop_last=True, collate_fn=PackingCollator(seq_length=a.seq, mask_dtype=torch.float32))
    it = iter(dl)
    gen = torch.Generator(device=dev).manual_seed(a.seed + 7)
    acc = {}       # (name, side, kind, half) -> d x d fp64
    tr = {(n, s, k): [] for n in names for s in sides_of[n] for k in ("emp", "fish")}
    tok = dict(e2=0.0, unc=0.0, loss=0.0, n=0)
    rrsum = {}     # (name, side) -> Σ_b Z_b Z_bᵀ (r x r fp64)
    zsum = {}      # (name, side, kind) -> sum over batches of Z (r x d fp64): the mean gradient, for a centred T
    if a.check:    # one module's merged weight as a leaf for the first microbatch only
        n0 = names[0]; Wl = mods[n0].weight; Wl.requires_grad_(True)
    for bi in range(a.n_batches):
        gbuf.clear()
        for _ in range(a.accum):
            c = {k: v.to(dev) for k, v in next(it).items()}
            labels = c.pop("labels")
            emb = model.get_input_embeddings()(c["input_ids"]).detach().requires_grad_(True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = model.model(inputs_embeds=emb, attention_mask=c.get("attention_mask"),
                                **{k: v for k, v in c.items() if k not in ("input_ids", "attention_mask")}
                                ).last_hidden_state[:, :-1]
            lb = labels[:, 1:]; m = lb != -100
            logits = model.lm_head(h[m].float()).float()
            nt = int(m.sum())
            with torch.no_grad():
                pr = logits.softmax(-1); y = lb[m]
                py = pr.gather(1, y[:, None])[:, 0]; p2 = pr.square().sum(1)
                tok["e2"] += (p2 - 2 * py + 1).sum().item(); tok["unc"] += (1 - p2).sum().item()
                tok["loss"] += -py.clamp_min(1e-30).log().sum().item(); tok["n"] += nt
                ys = torch.multinomial(pr, 1, generator=gen)[:, 0]
            kinds_ = (("emp", y),) + ((("fish", ys),) if FISH else ())    # JF_FISH=1: also targets drawn from p
            for j, (kind, yy) in enumerate(kinds_):
                cur["kind"] = kind
                g = pr.clone(); g.scatter_add_(1, yy[:, None], -torch.ones_like(g[:, :1]))      # p - onehot(y)
                g.mul_(1.0 / (nt * a.accum))                                                    # token mean / G
                logits.backward(gradient=g, retain_graph=j < len(kinds_) - 1)
                if a.check and bi == 0 and kind == "emp":
                    Wg = Wl.grad.clone(); Wl.grad = None; Wl.requires_grad_(False)
                    B, A = fac[n0]
                    ref = {"A": B.T @ Wg, "B": (Wg @ A.T).T}
                    for s in sides_of[n0]:
                        got = gbuf[(n0, s, "emp")]
                        print(f"CHECK {n0} {s}: rel err hook vs autograd (this microbatch) "
                              f"{((got - ref[s]).norm() / ref[s].norm()).item():.2e}", flush=True)
                if a.check and kind == "fish":
                    Wl.grad = None; Wl.requires_grad_(False); a.check = False
                del g
            del logits, pr, h, emb
        half = bi % 2
        for (n, s, kind), g in gbuf.items():
            Z = (g / r ** 0.5).double()
            key = (n, s, kind, half)
            if not GRAD_ONLY:
                M = Z.T @ Z
                if key in acc:
                    acc[key].add_(M)
                else:
                    acc[key] = M
            tr[(n, s, kind)].append(Z.square().sum().item())
            zs = zsum.get((n, s, kind)); zsum[(n, s, kind)] = Z.clone() if zs is None else zs.add_(Z)
            if GRAD_ONLY:       # per-half sums too, for split-half (unbiased) products
                zh = zsum.get((n, s, kind, "h", half)); zsum[(n, s, kind, "h", half)] = Z.clone() if zh is None else zh.add_(Z)
            if kind == "emp" and not GRAD_ONLY:
                Rr = Z @ Z.T
                rs = rrsum.get((n, s)); rrsum[(n, s)] = Rr if rs is None else rs.add_(Rr)
        if bi % 10 == 0 or bi == a.n_batches - 1:
            print(f"batch {bi} {time.time() - t0:.0f}s", flush=True)
    for hd in handles:
        hd.remove()
    nh = [(a.n_batches + 1) // 2, a.n_batches // 2]
    for n in names:
        for s in sides_of[n]:
            L = int(re.search(r"layers\.(\d+)", n).group(1)); m = n.split(".")[-1]
            if GRAD_ONLY:
                obj = {f"zsum_emp_h{h_}": zsum[(n, s, "emp", "h", h_)].cpu() for h_ in (0, 1)}
                obj["zsum_emp"] = zsum[(n, s, "emp")].cpu()
            else:
                obj = {f"emp_h{h_}": (acc[(n, s, "emp", h_)] / nh[h_]).cpu() for h_ in (0, 1)}
                obj["zsum_emp"] = zsum[(n, s, "emp")].cpu(); obj["rrsum_emp"] = rrsum[(n, s)].cpu()
            if FISH:
                obj.update({f"fish_h{h_}": (acc[(n, s, "fish", h_)] / nh[h_]).cpu() for h_ in (0, 1)})
                obj["zsum_fish"] = zsum[(n, s, "fish")].cpu()
            obj.update(name=n, side=s, step=step, n_half=nh, tr_emp=tr[(n, s, "emp")], tr_fish=None)
            torch.save(obj, os.path.join(a.tdir, f"L{L}_{m}_{s}.pt"))
    meta = {"args": vars(a), "ckpt": str(ck["ckpt_dir"]), "step": step, "r": r,
            "tokens": {"E_e2": tok["e2"] / tok["n"], "E_uncertainty": tok["unc"] / tok["n"], "loss": tok["loss"] / tok["n"],
                       "n": tok["n"]}, "wall_s": time.time() - t0}
    json.dump(meta, open(os.path.join(a.tdir, "accum_meta.json"), "w"), indent=1)
    print("ACCUM_OK", json.dumps(meta["tokens"]), f"wall {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
