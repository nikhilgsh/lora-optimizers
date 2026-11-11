"""Mean-gradient energy and gradient-noise energy seen through the LoRA factors of several ranks, at one common
weight point.

At a centre W_c (the base model, or the base model plus one adapter's B A) the gradient G_s of the training loss
with respect to every target weight is computed for n_steps optimizer-step minibatches (accum x batch sequences
each). For each adapter j (factors A_j, B_j, any rank) the factor gradient of sample s is the linear image

    g_s^(j) = (B_j^T G_s, G_s A_j^T)                     (all layers stacked),

so every rank sees the same G_s. From the Gram matrix K_st = <g_s, g_t> over samples:

    signal2 = mean_{s != t} K_st                         unbiased ||E g||^2
    sigma2  = mean_s K_ss - signal2                      tr Cov(g)
    rho2    = signal2 / sigma2

The conjecture under test: rho2 is the same for every adapter j at a given centre.

Usage: python scripts/analysis/projected_snr.py --centers base,r16,r256 --adapters r16:<path>,r32:<path>,... --out <json>
"""
import argparse
import json
import os
import re
import statistics as st
import time

import torch
from datasets import load_from_disk
from safetensors.torch import load_file
from torch.func import functional_call
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM

from lora_playground.data import PackingCollator


def load_factors(path, dev):
    """{module name: (B, A)} in fp32 from a --save_final_adapter file (same reader as tangent_noise_spectrum.py)."""
    sd = load_file(path)
    out = {}
    for k in sd:
        if k.endswith(".A"):
            name = re.sub(r"^.*?base_model\.model\.", "", k[:-2]).replace("[default]", "")
            out[name] = (sd[k[:-2] + ".B"].to(dev, torch.float32), sd[k].to(dev, torch.float32))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapters", required=True, help="comma list of name:path (safetensors with lora_A / lora_B)")
    ap.add_argument("--centers", required=True, help="comma list; 'base' or an adapter name from --adapters")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--data_dir", default="data/openmath_instruct_2_2m_packed_seq2048_qwen25")
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--n_steps", type=int, default=32)
    ap.add_argument("--chunk", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--profile", default=None,
                    help="adapter name: per singular direction u_k of its B (output side) and v_k of its A (input side), "
                         "ordered by singular value within each layer, the mean-gradient energy ||u_k^T Gbar||^2 and the "
                         "noise energy E||u_k^T xi||^2, summed over layers at equal k; plus the same for a random "
                         "direction (||Gbar||^2 / d and tr C / d) and the subspace overlap of every other adapter with "
                         "the leading directions")
    ap.add_argument("--kappa", action="store_true",
                    help="per adapter and layer, also record the energies of the merged update P[G] = B B^T G + G A^T A "
                         "(mean part and noise part) and of G itself, from which kappa = tr(PC) / sqrt(tr C tr(P^2 C))")
    ap.add_argument("--center_only", default="",
                    help="comma list of adapter names used only as weight points (--centers), not projected through")
    ap.add_argument("--mean_grad_dirs", type=int, default=0,
                    help="if K > 0: take the top K left and right singular vectors of the mean weight gradient of the "
                         "first half of the steps, and measure on the second half the mean-gradient and noise energy "
                         "along each of them (and the layer totals), per layer")
    ap.add_argument("--profile_units", action="store_true",
                    help="with --profile: use the adapter's own units (normalised columns of B, normalised rows of A) "
                         "instead of singular directions, and save the energies of every unit of every layer")
    ap.add_argument("--random_twins", action="store_true",
                    help="for every adapter also project through Gaussian factors of the same shapes and per-layer "
                         "Frobenius norms (name suffix _rand): separates what training put into the factors from "
                         "what any factors of that rank and size would see")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device("cuda")
    t0 = time.time()

    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, attn_implementation="sdpa").to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    mods = dict(model.named_modules())
    body = model.model
    fac = {}
    for spec in a.adapters.split(","):
        nm, path = spec.split(":", 1)
        fac[nm] = load_factors(path, dev)
    centre_fac = dict(fac)                       # every adapter may serve as a weight point
    for nm in [x for x in a.center_only.split(",") if x]:
        del fac[nm]                              # ... but these are not projected through
    if a.random_twins:
        gen = torch.Generator(device=dev).manual_seed(a.seed + 7)
        for nm in list(fac):
            tw = {}
            for n, (B, A) in fac[nm].items():
                Br = torch.randn(B.shape, device=dev, generator=gen); Ar = torch.randn(A.shape, device=dev, generator=gen)
                tw[n] = (Br * (B.norm() / Br.norm()), Ar * (A.norm() / Ar.norm()))
            fac[nm + "_rand"] = tw
    names = sorted(next(iter(fac.values())))
    assert all(sorted(f) == names for f in fac.values()) and all(n.startswith("model.") for n in names)
    W0 = {n: mods[n].weight.data for n in names}
    prof = None
    if a.profile:
        prof = {}
        for n in names:
            B, A = fac[a.profile][n]
            U, sb, _ = torch.linalg.svd(B, full_matrices=False)          # B = U diag(sb) W^T, U: d_out x k
            _, sa, Vh = torch.linalg.svd(A, full_matrices=False)         # A = W diag(sa) V^T, V: d_in x k
            if a.profile_units:
                U = B / B.norm(dim=0, keepdim=True).clamp_min(1e-30); sb = B.norm(dim=0)
                V = (A / A.norm(dim=1, keepdim=True).clamp_min(1e-30)).T.contiguous(); sa = A.norm(dim=1)
                prof[n] = dict(U=U, V=V, sb=sb, sa=sa)
            else:
                prof[n] = dict(U=U, V=Vh.T.contiguous(), sb=sb, sa=sa)
        KP = max(p_["U"].shape[1] for p_ in prof.values())
        nest = {}
        for nm, f in fac.items():                                        # share of each adapter's column / row space
            if nm == a.profile or nm.endswith("_rand"):                  # inside the leading r_nm directions, and inside all
                continue
            ob, oa, obf, oaf = [], [], [], []
            for n in names:
                B, A = f[n]
                Qb = torch.linalg.qr(B)[0]; Qa = torch.linalg.qr(A.T)[0]
                r_ = Qb.shape[1]
                ob.append((Qb.T @ prof[n]["U"][:, :r_]).square().sum().item() / r_)
                obf.append((Qb.T @ prof[n]["U"]).square().sum().item() / r_)
                oa.append((Qa.T @ prof[n]["V"][:, :Qa.shape[1]]).square().sum().item() / Qa.shape[1])
                oaf.append((Qa.T @ prof[n]["V"]).square().sum().item() / Qa.shape[1])
            nest[nm] = dict(B_top=st.mean(ob), B_all=st.mean(obf), A_top=st.mean(oa), A_all=st.mean(oaf))
            print(f"nesting {nm} in {a.profile}: B top-r {st.mean(ob):.3f} all {st.mean(obf):.3f}  "
                  f"A top-r {st.mean(oa):.3f} all {st.mean(oaf):.3f}", flush=True)

    ds = load_from_disk(os.path.join(a.data_dir, "train"))
    dl = DataLoader(ds, batch_size=a.batch, shuffle=True, generator=torch.Generator().manual_seed(a.seed),
                    drop_last=True, collate_fn=PackingCollator(seq_length=a.seq, mask_dtype=torch.float32))
    it = iter(dl)
    step_batches = [[next(it) for _ in range(a.accum)] for _ in range(a.n_steps)]     # same data for every centre

    def step_grad(Wc, step_batches_cur):
        """Gradient of the mean token loss over one step's microbatches with respect to every target weight."""
        leaves = {n: Wc[n].clone().requires_grad_(True) for n in names}
        params = {n[len("model."):] + ".weight": leaves[n] for n in names}
        tot, loss = None, 0.0
        for b in step_batches_cur:
            n_tok = int((b["labels"][:, 1:] != -100).sum())
            for i in range(0, b["input_ids"].shape[0], a.chunk):
                c = {k: v[i:i + a.chunk].to(dev) for k, v in b.items()}
                labels = c.pop("labels")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    h = functional_call(body, params, args=(), kwargs=c).last_hidden_state[:, :-1]
                    lb = labels[:, 1:]
                    m = lb != -100
                    l = torch.nn.functional.cross_entropy(model.lm_head(h[m]).float(), lb[m], reduction="sum")
                gs = torch.autograd.grad(l, [leaves[n] for n in names])
                gs = [g.float() / (n_tok * len(step_batches_cur)) for g in gs]
                tot = gs if tot is None else [x + y for x, y in zip(tot, gs)]
                loss += l.item() / (n_tok * len(step_batches_cur))
        return tot, loss

    res = dict(args=vars(a), centers={})
    for cname in a.centers.split(","):
        Wc = W0 if cname == "base" else {n: W0[n] + centre_fac[cname][n][0] @ centre_fac[cname][n][1] for n in names}
        samples = {nm: [] for nm in fac}
        kap = {nm: [dict(sa=0, sb=0, sza=0, szb=0, d1=0.0, d2=0.0) for _ in names] for nm in fac}
        kG = [dict(s=0, d=0.0) for _ in names]
        split = {}                              # per adapter: length of the gradient-with-respect-to-A block          # per adapter: n_steps factor-gradient vectors, kept on the host
        losses = []
        mg = None
        if a.mean_grad_dirs:
            half = a.n_steps // 2
            mg = dict(sum1=[0.0] * len(names), dirs=None, acc=None)
        acc = None
        if prof:
            acc = {n: dict(sB=0, qB=0, sA=0, qA=0, sG=0, qG=0.0) for n in names}
        for s in range(a.n_steps):
            G, ls = step_grad(Wc, step_batches[s])
            losses.append(ls)
            if mg is not None:
                if s < half:
                    mg["sum1"] = [x + g for x, g in zip(mg["sum1"], G)]
                    if s == half - 1:
                        mg["dirs"] = []
                        for x in mg["sum1"]:
                            Um, Sm, Vhm = torch.linalg.svd(x / half, full_matrices=False)
                            mg["dirs"].append((Um[:, :a.mean_grad_dirs].contiguous(), Vhm[:a.mean_grad_dirs].T.contiguous(),
                                               Sm[:a.mean_grad_dirs].square().tolist(), Sm.square().sum().item()))
                        mg["sum1"] = None
                        mg["acc"] = [dict(sB=0, qB=0, sA=0, qA=0, sG=0, qG=0.0) for _ in names]
                else:
                    for c, g, (Um, Vm, _, _) in zip(mg["acc"], G, mg["dirs"]):
                        xB = Um.T @ g; xA = g @ Vm
                        c["sB"] = c["sB"] + xB; c["qB"] = c["qB"] + xB.square().sum(1)
                        c["sA"] = c["sA"] + xA; c["qA"] = c["qA"] + xA.square().sum(0)
                        c["sG"] = c["sG"] + g; c["qG"] += g.square().sum().item()
            if prof:
                for n, g in zip(names, G):
                    xB = prof[n]["U"].T @ g; xA = g @ prof[n]["V"]
                    c = acc[n]
                    c["sB"] = c["sB"] + xB; c["qB"] = c["qB"] + xB.square().sum(1)
                    c["sA"] = c["sA"] + xA; c["qA"] = c["qA"] + xA.square().sum(0)
                    c["sG"] = c["sG"] + g; c["qG"] += g.square().sum().item()
            if a.kappa:
                for li, g in enumerate(G):
                    kG[li]["s"] = kG[li]["s"] + g; kG[li]["d"] += g.square().sum().item()
            for nm, f in fac.items():
                pA, pB = [], []                    # gradient with respect to A (B^T G), then with respect to B (G A^T)
                for li, (n, g) in enumerate(zip(names, G)):
                    B, A = f[n]
                    ga = B.T @ g; gb = g @ A.T
                    pA.append(ga.flatten()); pB.append(gb.flatten())
                    if a.kappa:                    # <g_s, P g_t> = <x_s, x_t>;  <P g_s, P g_t> = <x_s, z_t>
                        za = (B.T @ B) @ ga + (B.T @ gb) @ A
                        zb = B @ (ga @ A.T) + gb @ (A @ A.T)
                        k = kap[nm][li]
                        k["sa"] = k["sa"] + ga; k["sb"] = k["sb"] + gb; k["sza"] = k["sza"] + za; k["szb"] = k["szb"] + zb
                        k["d1"] += (ga.square().sum() + gb.square().sum()).item()
                        k["d2"] += ((ga * za).sum() + (gb * zb).sum()).item()
                split[nm] = sum(x.numel() for x in pA)
                samples[nm].append(torch.cat(pA + pB).cpu())
            del G
            if s == 0:
                print(f"{cname}: first step {time.time() - t0:.0f}s since start, loss {ls:.4f}", flush=True)
        out = {}
        for nm, v in samples.items():
            X = torch.stack(v)
            v.clear()                              # the list and the stack would otherwise both be held

            def energies(Xp):
                K = (Xp @ Xp.T).to(torch.float64)  # fp32 products of fp32 samples; sums below in fp64
                n = K.shape[0]
                off = (K.sum() - K.diag().sum()).item() / (n * (n - 1))
                diag = K.diag().mean().item()
                jk = []                            # leave-one-out values of signal2, for its standard error
                for o in range(n):
                    keep = [i for i in range(n) if i != o]
                    Ko = K[keep][:, keep]
                    jk.append((Ko.sum() - Ko.diag().sum()).item() / ((n - 1) * (n - 2)))
                se = ((n - 1) / n * sum((x - st.mean(jk)) ** 2 for x in jk)) ** 0.5
                return dict(signal2=off, sigma2=diag - off, rho2=off / (diag - off), signal2_se=se, dim=Xp.shape[1])

            out[nm] = energies(X)
            out[nm]["grad_A"] = energies(X[:, :split[nm]])      # B^T G: the gradient with respect to A
            out[nm]["grad_B"] = energies(X[:, split[nm]:])      # G A^T: the gradient with respect to B
            off, diag, se = out[nm]["signal2"], out[nm]["signal2"] + out[nm]["sigma2"], out[nm]["signal2_se"]
            print(f"{cname} / {nm}: signal2 {off:.4e} (se {se:.1e})  sigma2 {diag - off:.4e}  rho2 {off / (diag - off):.4e}",
                  flush=True)
            del X
        if a.kappa:
            n_ = a.n_steps

            def un(tot, diag):                     # unbiased (mean part, noise part) from the sum form and the diagonal
                sig = (tot - diag) / (n_ * (n_ - 1))
                return sig, diag / n_ - sig

            full = [un(k["s"].square().sum().item(), k["d"]) for k in kG]
            for nm in fac:
                rows = []
                for li, k in enumerate(kap[nm]):
                    g1, c1 = un((k["sa"].square().sum() + k["sb"].square().sum()).item(), k["d1"])
                    g2, c2 = un(((k["sa"] * k["sza"]).sum() + (k["sb"] * k["szb"]).sum()).item(), k["d2"])
                    rows.append(dict(name=names[li], G2=full[li][0], trC=full[li][1], GPG=g1, trPC=c1, PG2=g2, trP2C=c2))
                out[nm]["kappa_layers"] = rows
                tC = sum(x["trC"] for x in rows); tPC = sum(x["trPC"] for x in rows); tP2C = sum(x["trP2C"] for x in rows)
                out[nm]["kappa"] = tPC / (tC * tP2C) ** 0.5
                print(f"{cname} / {nm}: kappa {out[nm]['kappa']:.4f}", flush=True)
            del kap, kG
        res["centers"][cname] = dict(train_loss=sum(losses) / len(losses), adapters=out)
        if mg is not None:
            n2 = a.n_steps - half
            layers = []
            for n, c, (Um, Vm, s2, s2tot) in zip(names, mg["acc"], mg["dirs"]):
                d_out, d_in = c["sG"].shape
                sigB = (c["sB"].square().sum(1) - c["qB"]) / (n2 * (n2 - 1)); noiB = c["qB"] / n2 - sigB
                sigA = (c["sA"].square().sum(0) - c["qA"]) / (n2 * (n2 - 1)); noiA = c["qA"] / n2 - sigA
                g2 = (c["sG"].square().sum().item() - c["qG"]) / (n2 * (n2 - 1)); c2 = c["qG"] / n2 - g2
                layers.append(dict(name=n, d_out=d_out, d_in=d_in, g2=g2, c2=c2, sv2_first_half=s2, sv2_total_first_half=s2tot,
                                   sigB=sigB.tolist(), noiB=noiB.tolist(), sigA=sigA.tolist(), noiA=noiA.tolist()))
            res["centers"][cname]["mean_grad_dirs"] = layers
            mg = None
        if prof:
            n_ = a.n_steps
            P = {k: [0.0] * KP for k in ("sigB", "noiB", "sigA", "noiA", "pB", "pA", "cnt")}
            base = dict(sigB=0.0, noiB=0.0, sigA=0.0, noiA=0.0)       # a random unit direction, summed over layers
            units = []                                                # per layer: every unit's energies and the layer's random-direction values
            for n in names:
                c = acc[n]; U = prof[n]["U"]
                d_out, d_in = c["sG"].shape
                sig = (c["sB"].square().sum(1) - c["qB"]) / (n_ * (n_ - 1)); noi = c["qB"] / n_ - sig
                sigA = (c["sA"].square().sum(0) - c["qA"]) / (n_ * (n_ - 1)); noiA = c["qA"] / n_ - sigA
                g2 = (c["sG"].square().sum().item() - c["qG"]) / (n_ * (n_ - 1)); c2 = c["qG"] / n_ - g2
                base["sigB"] += g2 / d_out; base["noiB"] += c2 / d_out; base["sigA"] += g2 / d_in; base["noiA"] += c2 / d_in
                if a.profile_units:
                    units.append(dict(sigB=sig.tolist(), noiB=noi.tolist(), sigA=sigA.tolist(), noiA=noiA.tolist(),
                                      normB=prof[n]["sb"].tolist(), normA=prof[n]["sa"].tolist(),
                                      g2=g2, c2=c2, d_out=d_out, d_in=d_in, name=n))
                for k in range(U.shape[1]):
                    P["sigB"][k] += sig[k].item(); P["noiB"][k] += noi[k].item()
                    P["sigA"][k] += sigA[k].item(); P["noiA"][k] += noiA[k].item()
                    P["pB"][k] += prof[n]["sb"][k].item() ** 2; P["pA"][k] += prof[n]["sa"][k].item() ** 2
                    P["cnt"][k] += 1
            res["centers"][cname]["profile"] = dict(adapter=a.profile, by_k=P, random_direction=base)
            if a.profile_units:
                res["centers"][cname]["profile"]["units"] = units
            res["nesting"] = nest
            del acc
        json.dump(res, open(a.out, "w"), indent=1)
    print(f"PROJECTED_SNR_OK {a.out} wall {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
