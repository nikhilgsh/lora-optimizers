"""Sign-flip test: is the second-order term along a real step cross-pair curvature?

Setting (as results/step_decomp/decomp.py): lin_cand_lr0.12 resumed at ckpt250 for 40 steps, continuations iter250
(plain) and iter250_l1 (--lowrank_track_level_one). w = all 112 LoRA pairs p (16 layers x 7 modules), each pair holding
(B_p, A_p), merged weight W0 + B_p A_p (alpha/r = 1). L, g: decomp.py's 50-batch B16 training loss (seed 1) and its
factor-space gradient (g_B = G_W A^T, g_A = B^T G_W at the evaluated factors).

Per unit (continuation, t), Delta_t = w_{t+1} - w_t = sum_p Delta_p, Delta_p = (dB_p, dA_p):
  Delta_sigma = sum_p sigma_p Delta_p, sigma in {+-1}^112, i.e. pair p moves to (B_p + sigma_p dB_p, A_p + sigma_p dA_p)
  q_sigma     = <g(w_t + Delta_sigma) - g(w_t), Delta_sigma>  (= Delta_sigma^T H Delta_sigma + O(|Delta|^3))
  q_full      = q_sigma at sigma = +1 = e_t - b_t of decomp.py
  b_t         = <g(w_t), Delta_t>, the first-order term
E_sigma[q_sigma] = sum_p Delta_p^T H_pp Delta_p over iid uniform per-pair signs: cross-pair terms cancel in expectation,
within-pair terms (including the dB dA bilinear term) are sign-invariant. Per-layer draws use one sign per layer (shared
by its 7 pairs), keeping within-layer cross terms.
Draws per unit: 2 per-pair, 2 per-layer, seeded by (continuation, t, draw). Each pass stores the per-pair products
v[p] = <g_p(point), Delta_p>, so q_sigma = sum_p sigma_p (v_sigma[p] - v_0[p]) and b_t = sum_p v_0[p].
--repro_t adds one sigma = +1 pass at that t to check q_full against results/step_decomp/<cont>.pt.

run (one process per GPU, two units each):
  F=/mnt/ceph/users/nghosh/lora_ckpt/t_vs_gn/redo/lin_cand_lr0.12
  CUDA_VISIBLE_DEVICES=0 python -u results/signflip/flip.py --ckpt $F/ckpt250 --iter_dir $F/iter250 --ts 0,10 --repro_t 0 --out results/signflip/iter250_a.pt
  CUDA_VISIBLE_DEVICES=1 python -u results/signflip/flip.py --ckpt $F/ckpt250 --iter_dir $F/iter250 --ts 20,30 --out results/signflip/iter250_b.pt
  (same with iter250_l1 on GPUs 2, 3)
  python results/signflip/flip.py --analyze results/signflip     # tables, writes results/signflip/summary.json
"""
import argparse
import glob
import json
import os
import re
import sys
import time
import zlib

import numpy as np
import torch
import torch.nn.functional as Fn

STEP_DECOMP = "/mnt/home/nghosh/lora/results/step_decomp"
N_PAIR_DRAWS, N_LAYER_DRAWS = 2, 2


def load_factors(path):
    """decomp.load_iterates' reader (one sequential read; mmap is ~8 MB/s on Ceph). Nested there, so copied."""
    from safetensors.torch import load as st_load
    with open(path, "rb") as fh:
        sd = st_load(fh.read())
    return {re.sub(r"^.*?base_model\.model\.", "", k[:-2]).replace("[default]", ""):
            (sd[k[:-2] + ".B"].float(), sd[k].float()) for k in sd if k.endswith(".A")}


def load_points(ckpt, iter_dir, idxs):
    """{k: factors of w_k} for k in idxs; w_0 = the checkpoint's adapter, w_k = adapter_step{st+k}."""
    from lora_playground.checkpoint import read_checkpoint
    sys.path.insert(0, "/mnt/home/nghosh/lora/results/t_vs_gn")         # sibling result script, not a package
    from jfun_accum import adapter_factors
    ck = read_checkpoint(ckpt, adapter_in_memory=True)
    cmd = ck["meta"]["cfg_snapshot"]["command"]
    r = int(re.search(r"--lora_r (\d+)", cmd).group(1)); alpha = int(re.search(r"--lora_alpha (\d+)", cmd).group(1))
    assert alpha == r, (alpha, r)
    st = ck["meta"]["step"]
    pts = {}
    for k in sorted(set(idxs)):
        pts[k] = adapter_factors(ck["adapter"]) if k == 0 else \
            load_factors(os.path.join(iter_dir, f"adapter_step{st + k}.safetensors"))
    names = sorted(pts[min(pts)])
    assert len(names) == 112 and all(sorted(p) == names for p in pts.values())
    return st, names, pts


def layer_of(n):
    return int(re.search(r"layers\.(\d+)\.", n).group(1))


def draws(cont, t, names):
    """[(kind, sigma)]: N_PAIR_DRAWS per-pair, N_LAYER_DRAWS per-layer sign vectors over the 112 pairs."""
    g = torch.Generator().manual_seed(zlib.crc32(f"{cont}/{t}".encode()))
    lay = torch.tensor([layer_of(n) for n in names])
    out = []
    for _ in range(N_PAIR_DRAWS):
        out.append(("pair", (torch.randint(0, 2, (len(names),), generator=g) * 2 - 1).float()))
    for _ in range(N_LAYER_DRAWS):
        s = (torch.randint(0, 2, (int(lay.max()) + 1,), generator=g) * 2 - 1).float()
        out.append(("layer", s[lay]))
    return out


def run(a):
    from datasets import load_from_disk
    from torch.utils.data import DataLoader
    from transformers import AutoModelForCausalLM
    from lora_playground.data import PackingCollator
    dev = torch.device("cuda"); t0 = time.time()
    cont = os.path.basename(a.iter_dir.rstrip("/"))
    ts = [int(x) for x in a.ts.split(",")]
    st, names, pts = load_points(a.ckpt, a.iter_dir, ts + [t + 1 for t in ts])
    print(f"{cont} step {st}: points {sorted(pts)} loaded {time.time() - t0:.0f}s", flush=True)

    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, attn_implementation="sdpa").to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    mods = dict(model.named_modules())
    W0 = {n: mods[n].weight.data.clone() for n in names}
    for n in names:
        mods[n].weight.requires_grad_(True)
    ds = load_from_disk(os.path.join(a.data_dir, "train"))
    dl = DataLoader(ds, batch_size=a.batch, shuffle=True, generator=torch.Generator().manual_seed(a.seed),
                    drop_last=True, collate_fn=PackingCollator(seq_length=a.seq, mask_dtype=torch.float32))
    it = iter(dl)
    micro = [next(it) for _ in range(a.n_batches * a.accum)]         # decomp.py's microbatches
    print(f"model + data loaded {time.time() - t0:.0f}s", flush=True)

    def gpass(base, dfac, sigma):
        """L and per-pair <g_p, Delta_p> at base + sigma * Delta (factorwise)."""
        fac = {}
        with torch.no_grad():
            for i, n in enumerate(names):
                s = float(sigma[i])
                B = base[n][0].to(dev) + s * dfac[n][0]; A = base[n][1].to(dev) + s * dfac[n][1]
                fac[n] = (B, A)
                mods[n].weight.data.copy_(W0[n] + B @ A)
                mods[n].weight.grad = None
        Lsum = 0.0
        for c in micro:                                              # decomp.run's loss, verbatim
            c = {k: v.to(dev) for k, v in c.items()}
            labels = c.pop("labels")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = model.model(input_ids=c["input_ids"], attention_mask=c.get("attention_mask"),
                                **{k: v for k, v in c.items() if k not in ("input_ids", "attention_mask")}
                                ).last_hidden_state[:, :-1]
            lb = labels[:, 1:]; m = lb != -100
            logits = model.lm_head(h[m].float()).float()
            ce = Fn.cross_entropy(logits, lb[m], reduction="sum")
            loss = ce / (int(m.sum()) * a.accum * a.n_batches)
            loss.backward()
            Lsum += loss.item()
            del logits, h, ce, loss
        with torch.no_grad():
            v = torch.zeros(len(names), dtype=torch.float64)
            for i, n in enumerate(names):
                G = mods[n].weight.grad; B, A = fac[n]; dB, dA = dfac[n]
                v[i] = ((G @ A.T) * dB).sum().double() + ((B.T @ G) * dA).sum().double()
        return Lsum, v

    res = torch.load(a.out) if os.path.exists(a.out) else dict(step=st, cont=cont, names=names, units={})
    for t in ts:
        u = res["units"].setdefault(t, dict(passes={}))
        dfac = {n: tuple((pts[t + 1][n][j] - pts[t][n][j]).to(dev) for j in (0, 1)) for n in names}
        plan = [("base", torch.zeros(len(names)))] + [(f"{k}{i}", s) for i, (k, s) in enumerate(draws(cont, t, names))]
        if a.repro_t is not None and t == a.repro_t:
            plan.append(("full", torch.ones(len(names))))
        for key, sigma in plan:
            if key in u["passes"]:
                continue
            tp = time.time()
            L, v = gpass(pts[t], dfac, sigma)
            u["passes"][key] = dict(sigma=sigma, L=L, v=v)
            torch.save(res, a.out + ".tmp"); os.replace(a.out + ".tmp", a.out)
            msg = f"PASS {cont} t={t} {key}: L {L:.7f} sum_p v {v.sum().item():+.4e}"
            if key != "base":
                v0 = u["passes"]["base"]["v"]
                msg += f"  q {(sigma.double() * (v - v0)).sum().item():+.4e}  b {v0.sum().item():+.4e}"
            print(msg + f"  wall {time.time() - tp:.0f}s total {time.time() - t0:.0f}s", flush=True)
        del dfac
    print("FLIP_PASSES_OK", sum(len(u["passes"]) for u in res["units"].values()), flush=True)


def analyze(d):
    out = {}
    for cont in ("iter250", "iter250_l1"):
        ref = torch.load(os.path.join(STEP_DECOMP, f"{cont}.pt"))
        key = {(k, i): j for j, (k, i) in enumerate(zip(ref["kind"], ref["idx"]))}
        M = lambda s, t: ref["gD"][key[("w", s)]][t].item()
        units = {}
        for f in sorted(glob.glob(os.path.join(d, f"{cont}_[ab].pt"))):
            units.update(torch.load(f)["units"])
        rows = {}
        for t in sorted(units):
            P = units[t]["passes"]; v0 = P["base"]["v"]
            q = lambda k: (P[k]["sigma"].double() * (P[k]["v"] - v0)).sum().item()
            qp = [q(k) for k in P if k.startswith("pair")]; ql = [q(k) for k in P if k.startswith("layer")]
            row = dict(b=v0.sum().item(), b_ref=M(t, t), q_full=M(t + 1, t) - M(t, t), q_pair=qp, q_layer=ql,
                       mq_pair=float(np.mean(qp)), mq_layer=float(np.mean(ql)))
            if "full" in P:
                row["q_full_own"] = q("full")
            row["r_pair"] = row["q_full"] / row["mq_pair"]; row["r_layer"] = row["q_full"] / row["mq_layer"]
            rows[t] = row
        qp = [x for r in rows.values() for x in r["q_pair"]]; ql = [x for r in rows.values() for x in r["q_layer"]]
        qf = float(np.mean([r["q_full"] for r in rows.values()]))
        pooled = dict(b=float(np.mean([r["b"] for r in rows.values()])), q_full=qf,
                      mq_pair=float(np.mean(qp)), sd_pair=float(np.std(qp, ddof=1)),
                      mq_layer=float(np.mean(ql)), sd_layer=float(np.std(ql, ddof=1)),
                      r_pair=qf / float(np.mean(qp)), r_layer=qf / float(np.mean(ql)))
        out[cont] = dict(units=rows, pooled=pooled)
        print(f"\n{cont}")
        print(f"{'t':>3s} {'b':>10s} {'q_full':>10s} {'q_pair draws':>24s} {'q_layer draws':>24s} {'r_pair':>7s} {'r_layer':>7s}")
        for t, r in rows.items():
            print(f"{t:3d} {r['b']:+10.3e} {r['q_full']:+10.3e} {r['q_pair'][0]:+11.3e} {r['q_pair'][1]:+11.3e}  "
                  f"{r['q_layer'][0]:+11.3e} {r['q_layer'][1]:+11.3e}  {r['r_pair']:7.2f} {r['r_layer']:7.2f}"
                  + (f"  (b_ref {r['b_ref']:+.4e}" + (f", own q_full {r['q_full_own']:+.4e})" if 'q_full_own' in r else ")")))
        p = pooled
        print(f"pooled: b {p['b']:+.3e} q_full {p['q_full']:+.3e} q_pair {p['mq_pair']:+.3e}±{p['sd_pair']:.1e} "
              f"q_layer {p['mq_layer']:+.3e}±{p['sd_layer']:.1e} r_pair {p['r_pair']:.2f} r_layer {p['r_layer']:.2f}")
    json.dump(out, open(os.path.join(d, "summary.json"), "w"), indent=1, default=float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt"); ap.add_argument("--iter_dir"); ap.add_argument("--out")
    ap.add_argument("--ts", default="0,10")
    ap.add_argument("--repro_t", type=int, default=None, help="t with an extra sigma = +1 pass (q_full check)")
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    ap.add_argument("--data_dir", default="data/openmath_instruct_2_2m_packed_seq2048_llama32")
    ap.add_argument("--seq", type=int, default=2048); ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4); ap.add_argument("--n_batches", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--analyze", default=None, help="directory of finished .pt files")
    a = ap.parse_args()
    if a.analyze:
        analyze(a.analyze)
        return
    run(a)


if __name__ == "__main__":
    main()
