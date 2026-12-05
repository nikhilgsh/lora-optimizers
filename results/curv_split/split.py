"""Where is the curvature the steps feel? Split of the measured second-order term of each continuation step into the
bilinear factor term X and the merged-weight term M, per LoRA pair, plus the d-side Gauss-Newton model's c2.

Setting (as results/step_decomp/decomp.py, whose loaders, batches and pass structure this reuses): the candidate's run
lin_cand_lr0.12 resumed at ckpt250 for 40 steps, plain (iter250) and with --lowrank_track_level_one (iter250_l1).
w_0 = checkpoint adapter, w_k = adapter_step{250+k}; Delta_t = w_{t+1} - w_t (t = 0..39). L = the B16 loss averaged over
decomp.py's 50 seed-1 batches; g = its factor gradient; G_W = the merged weight's gradient (per pair). Per pair
W = W0 + s B A with s = lora_alpha / r (asserted = 1).

Per pair p and step t (dB, dA = the pair's factor increments of Delta_t):
  P_p(w, t)  = <g_p(w), Delta_t,p>                         per-pair first-order product
  X_p(w, t)  = 2 s <G_W,p(w), dB dA>                       the bilinear term (dL/d eps of eps * s * dB dA added to W)
  q_p,t      = P_p(w_{t+1}, t) - P_p(w_t, t)                ~ Delta_tᵀ H Delta_t restricted to the pair's rows
  X_p,t      = (X_p(w_t, t) + X_p(w_{t+1}, t)) / 2          trapezoid average
  M_p,t      = q_p,t - X_p,t                                ~ dW1ᵀ H_W dW1, dW1 = s(dB A + B dA)
From the exact expansion W(A+dA, B+dB) = W + dW1 + s dB dA:  Delta^T H Delta = 2 s <G_W, dB dA> + dW1ᵀ H_W dW1.
X is computed from G_W directly (2 s tr(dBᵀ G_W dAᵀ)), identical to the eps-derivative route without extra hooks.
Every pass stores P and X for all 40 t (112 x 40 each), so the trapezoid uses t in {s-1, s}.

Model term (no model pass; computed by shard 0 from the saved shares): for each side with shares in --share_dirs,
H_d = N_tok * (T_fish - z̄ᵀz̄) * nb / (nb - 1)  (cf_edge.py's centred form; T_fish = n_half-weighted mean of
fish_h0/fish_h1 pooled over the share dirs, z̄ = zsum_fish / nb), and also the uncentred N_tok * T_fish.
N_tok = tokens of one B16 batch, recomputed from this script's 50 batches. c2_side,t = tr(Delta_side H_d Delta_sideᵀ),
Delta_side = dA (r x d_in) on the A side, dBᵀ (r x d_out) on the B side; a pair's model c2 = c2_A + c2_B.

usage (4 processes, one per GPU; unit u in {iter250, iter250_l1}, shard k in {0, 1} = iterates s with s % 2 == k):
  F=/mnt/ceph/users/nghosh/lora_ckpt/t_vs_gn/redo/lin_cand_lr0.12
  CUDA_VISIBLE_DEVICES=0 python -u results/curv_split/split.py --ckpt $F/ckpt250 --iter_dir $F/iter250 \
      --shard 0 --out results/curv_split/iter250_k0.pt --share_dirs $F/bar250_s1,$F/bar250_s2
  ... (iter250 k1; iter250_l1 k0 with --share_dirs $F/bar250_s1,$F/bar250_s2 --share_dirs2 $F/l1bar250_s1; iter250_l1 k1)
  python results/curv_split/split.py --analyze results/curv_split      # tables -> results/curv_split/split.json
"""
import argparse
import glob
import json
import os
import re
import sys
import time

import numpy as np
import torch
import torch.nn.functional as Fn

ROOT = "/mnt/home/nghosh/lora"
sys.path.insert(0, os.path.join(ROOT, "results/step_decomp"))     # sibling result script (not a package): loaders


def model_term(pts, names, share_dirs, N_tok, dev):
    """c2_side,t for every side with shares in all of share_dirs (centred and uncentred H_d)."""
    stems = sorted(os.path.basename(p)[:-3] for p in glob.glob(os.path.join(share_dirs[0], "L*.pt")))
    out = {}
    for stem in stems:
        parts = [torch.load(os.path.join(d, stem + ".pt"), weights_only=False, map_location=dev) for d in share_dirs]
        n, side = parts[0]["name"], parts[0]["side"]
        nb = sum(sum(q["n_half"]) for q in parts)
        Tf = sum(q["fish_h0"].to(dev, torch.float64) * q["n_half"][0] + q["fish_h1"].to(dev, torch.float64) * q["n_half"][1]
                 for q in parts) / nb
        zf = sum(q["zsum_fish"].to(dev, torch.float64) for q in parts) / nb
        del parts
        Hc = N_tok * (Tf - zf.T @ zf) * (nb / (nb - 1))
        Hu = N_tok * Tf
        X = [pts[k][n][1] if side == "A" else pts[k][n][0].T for k in range(41)]       # rows r x d
        c2c, c2u = [], []
        for t in range(40):
            Dt = (X[t + 1] - X[t]).to(dev, torch.float64)
            c2c.append(((Dt @ Hc) * Dt).sum().item()); c2u.append(((Dt @ Hu) * Dt).sum().item())
        out[(n, side)] = {"c2_centred": c2c, "c2_uncentred": c2u, "nb": nb, "tr_Hd": Hc.trace().item()}
        print(f"model {stem}: sum c2 centred {sum(c2c):.4e} uncentred {sum(c2u):.4e}", flush=True)
    return out


def run(a):
    from datasets import load_from_disk
    from torch.utils.data import DataLoader
    from transformers import AutoModelForCausalLM
    from lora_playground.data import PackingCollator
    from decomp import load_iterates
    dev = torch.device("cuda"); t0 = time.time()
    from lora_playground.checkpoint import read_checkpoint
    cmd = read_checkpoint(a.ckpt)["meta"]["cfg_snapshot"]["command"]
    r = int(re.search(r"--lora_r (\d+)", cmd).group(1)); alpha = int(re.search(r"--lora_alpha (\d+)", cmd).group(1))
    s = alpha / r
    assert s == 1.0, (alpha, r)
    st, names, pts = load_iterates(a.ckpt, a.iter_dir)          # pts[k][name] = (B, A) fp32 cpu
    mine = [k for k in range(41) if k % a.nshard == a.shard]
    if a.iterates:                       # resharding: an explicit priority-ordered list, claimed one at a time
        mine = [int(x) for x in a.iterates.split(",")]
    dA = {n: torch.stack([pts[t + 1][n][1] - pts[t][n][1] for t in range(40)]).to(dev) for n in names}   # 40 x r x d_in
    dB = {n: torch.stack([pts[t + 1][n][0] - pts[t][n][0] for t in range(40)]).to(dev) for n in names}   # 40 x d_out x r
    print(f"step {st} s={s} r={r}: loaded {len(names)} pairs, my iterates {mine} ({time.time() - t0:.0f}s)", flush=True)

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
    micro = [next(it) for _ in range(a.n_batches * a.accum)]
    ntok_all = sum(int((m["labels"][:, 1:] != -100).sum()) for m in micro)
    N_tok = ntok_all / a.n_batches
    print(f"model + data loaded {time.time() - t0:.0f}s; N_tok per B16 batch {N_tok:.1f}", flush=True)

    if a.shard == 0:                       # model term and step-norm split, once per unit
        with torch.no_grad():
            extra = {"N_tok": N_tok, "names": names}
            for key, sd in (("model", a.share_dirs), ("model2", a.share_dirs2)):
                if sd and not all("fish_h0" in torch.load(glob.glob(os.path.join(d, "L*.pt"))[0], weights_only=False)
                                  for d in sd.split(",")):
                    print(f"skip {key}: no fish_h0 in {sd} (shares made without JF_FISH)", flush=True)
                elif sd:
                    mt = model_term(pts, names, sd.split(","), N_tok, dev)
                    extra[key] = {f"{n}|{side}": v for (n, side), v in mt.items()}
                    extra[key + "_dirs"] = sd
            # per pair, per step: ||s(dB A + B dA)||_F^2 (what the step rule normalizes) and ||s dB dA||_F^2
            nw1 = torch.zeros(len(names), 40, dtype=torch.float64); nbl = torch.zeros_like(nw1)
            for i, n in enumerate(names):
                for t in range(40):
                    B, A = pts[t][n][0].to(dev), pts[t][n][1].to(dev)
                    nw1[i, t] = (s * (dB[n][t] @ A + B @ dA[n][t])).square().sum().item()
                    nbl[i, t] = (s * dB[n][t] @ dA[n][t]).square().sum().item()
            extra["dW1_sq"] = nw1; extra["dBdA_sq"] = nbl
            torch.save(extra, a.out.replace(".pt", "_extra.pt"))
        print(f"extra saved {time.time() - t0:.0f}s", flush=True)
    fac = {k: pts[k] for k in mine}
    del pts

    res = dict(step=st, s=s, names=names, N_tok=N_tok, kind=[], idx=[], L=[], P=[], X=[], gnorm=[])
    if os.path.exists(a.out) and not a.max_points:
        res = torch.load(a.out)
    done = set(res["idx"])
    todo = [k for k in mine if k not in done][: a.max_points or None]
    unit = os.path.basename(os.path.normpath(a.iter_dir))

    def taken(k):
        """With --claim_dir: skip k if another worker saved it (any <unit>_k*.pt next to --out) or claimed it."""
        if not a.claim_dir:
            return False
        for f in glob.glob(os.path.join(os.path.dirname(a.out), f"{unit}_k*.pt")):
            if f.endswith("_extra.pt") or os.path.abspath(f) == os.path.abspath(a.out):
                continue
            try:
                if k in torch.load(f, weights_only=False)["idx"]:
                    return True
            except Exception:
                pass
        os.makedirs(a.claim_dir, exist_ok=True)
        try:
            os.close(os.open(os.path.join(a.claim_dir, f"{unit}_w{k}"), os.O_CREAT | os.O_EXCL))
            return False
        except FileExistsError:
            return True
    for k in todo:
        if taken(k):
            print(f"SKIP w {k} (saved or claimed elsewhere)", flush=True)
            continue
        tp = time.time()
        with torch.no_grad():
            for n in names:
                B, A = fac[k][n]
                mods[n].weight.data.copy_(W0[n] + s * (B.to(dev) @ A.to(dev)))
                mods[n].weight.grad = None
        Lsum = 0.0
        for c in micro:
            c = {kk: v.to(dev) for kk, v in c.items()}
            labels = c.pop("labels")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = model.model(input_ids=c["input_ids"], attention_mask=c.get("attention_mask"),
                                **{kk: v for kk, v in c.items() if kk not in ("input_ids", "attention_mask")}
                                ).last_hidden_state[:, :-1]
            lb = labels[:, 1:]; m = lb != -100
            logits = model.lm_head(h[m].float()).float()
            ce = Fn.cross_entropy(logits, lb[m], reduction="sum")
            loss = ce / (int(m.sum()) * a.accum * a.n_batches)
            loss.backward()
            Lsum += loss.item()
            del logits, h, ce, loss
        P = torch.zeros(len(names), 40, dtype=torch.float64); X = torch.zeros_like(P); gn = torch.zeros(len(names))
        with torch.no_grad():
            for i, n in enumerate(names):
                G = mods[n].weight.grad
                B, A = fac[k][n][0].to(dev), fac[k][n][1].to(dev)
                gA = s * (B.T @ G); gB = s * (G @ A.T)                                 # factor gradients
                P[i] = ((dA[n] * gA).sum((1, 2)) + (dB[n] * gB).sum((1, 2))).double().cpu()
                X[i] = (2 * s * (torch.matmul(dB[n].transpose(1, 2), G) * dA[n]).sum((1, 2))).double().cpu()
                gn[i] = (gA.square().sum() + gB.square().sum()).sqrt().item()
        res["kind"].append("w"); res["idx"].append(k); res["L"].append(Lsum)
        res["P"].append(P); res["X"].append(X); res["gnorm"].append(gn)
        torch.save(res, a.out + ".tmp"); os.replace(a.out + ".tmp", a.out)
        print(f"PASS w {k}: L {Lsum:.7f} sumP[t=k] {P[:, min(k, 39)].sum().item():.4e} sumX[t=k] "
              f"{X[:, min(k, 39)].sum().item():.4e} wall {time.time() - tp:.0f}s total {time.time() - t0:.0f}s", flush=True)
    print("SPLIT_PASSES_OK", len(res["idx"]), flush=True)


# ---------------------------------------------------------------------------------------------------- analysis
def load_unit(d, unit):
    P, X, L = {}, {}, {}
    names = None
    for f in sorted(glob.glob(os.path.join(d, f"{unit}_k*.pt"))):
        if f.endswith("_extra.pt"):
            continue
        res = torch.load(f, weights_only=False)
        names = res["names"] if names is None else names
        assert res["names"] == names
        for k, p, x, l in zip(res["idx"], res["P"], res["X"], res["L"]):
            P[k], X[k], L[k] = p.numpy(), x.numpy(), l
    assert sorted(P) == list(range(41)), (unit, sorted(P))
    extra = torch.load(os.path.join(d, f"{unit}_k0_extra.pt"), weights_only=False)
    return names, P, X, L, extra


def corr(x, y):
    return float(np.corrcoef(x, y)[0, 1])


def analyze(d, units=("iter250", "iter250_l1")):
    out = {}
    for unit in units:
        names, P, X, L, ex = load_unit(d, unit)
        T = range(40)
        q = np.stack([P[t + 1][:, t] - P[t][:, t] for t in T], 1)                  # 112 x 40
        b = np.stack([P[t][:, t] for t in T], 1)
        Xt = np.stack([(X[t][:, t] + X[t + 1][:, t]) / 2 for t in T], 1)
        Xb, Xe = np.stack([X[t][:, t] for t in T], 1), np.stack([X[t + 1][:, t] for t in T], 1)
        Mt = q - Xt
        dL = np.diff([L[k] for k in range(41)])
        # check against decomp's whole-adapter products
        ref = torch.load(os.path.join(ROOT, f"results/step_decomp/{unit}.pt"), weights_only=False)
        key = {(kk, i): j for j, (kk, i) in enumerate(zip(ref["kind"], ref["idx"]))}
        Mref = np.stack([ref["gD"][key[("w", k)]].double().numpy() for k in range(41)])
        q_ref = np.array([Mref[t + 1, t] - Mref[t, t] for t in T]); b_ref = np.array([Mref[t, t] for t in T])
        Lref = np.array([ref["L"][key[("w", k)]] for k in range(41)])
        qw, Xw, Mw = q.sum(0), Xt.sum(0), Mt.sum(0)
        u = {"check": {"sum_q_pairs": qw.sum(), "sum_q_decomp": q_ref.sum(),
                       "max_abs_step_diff_q": np.abs(qw - q_ref).max(), "rms_q_decomp": np.sqrt(np.mean(q_ref ** 2)),
                       "sum_b_pairs": b.sum(), "sum_b_decomp": b_ref.sum(),
                       "max_abs_L_diff": float(np.abs(np.array([L[k] for k in range(41)]) - Lref).max())},
             "whole": {"sum_q": qw.sum(), "sum_X": Xw.sum(), "sum_M": Mw.sum(), "X_over_q": Xw.sum() / qw.sum(),
                       "sum_X_at_wt": Xb.sum(), "sum_X_at_wt1": Xe.sum(),
                       "corr_X_q": corr(Xw, qw), "corr_M_q": corr(Mw, qw), "sum_b": b.sum(), "sum_dL": dL.sum(),
                       "frac_steps_X_pos": float((Xw > 0).mean())},
             "per_step": {"q": qw.tolist(), "X": Xw.tolist(), "M": Mw.tolist(), "b": b.sum(0).tolist(), "dL": dL.tolist()}}
        # step-norm split: what the step rule sees vs the bilinear part
        u["norms"] = {"sum_dW1_sq": ex["dW1_sq"].sum().item(), "sum_dBdA_sq": ex["dBdA_sq"].sum().item(),
                      "median_ratio_dBdA_over_dW1": float(np.median(np.sqrt(ex["dBdA_sq"].sum(0).numpy() /
                                                                            ex["dW1_sq"].sum(0).numpy())))}
        # per pair
        Sq, SX, SM = q.sum(1), Xt.sum(1), Mt.sum(1)
        order = np.argsort(-Sq)
        u["top10"] = [{"name": names[i], "share_q": Sq[i] / Sq.sum(), "sum_q": Sq[i], "sum_X": SX[i], "sum_M": SM[i]}
                      for i in order[:10]]
        by_mod, by_layer = {}, {}
        for i, n in enumerate(names):
            m_ = n.split(".")[-1]; l_ = int(re.search(r"layers\.(\d+)", n).group(1))
            for dct, kk in ((by_mod, m_), (by_layer, l_)):
                e = dct.setdefault(kk, [0.0, 0.0, 0.0]); e[0] += Sq[i]; e[1] += SX[i]; e[2] += SM[i]
        u["by_module"] = {k: {"sum_q": v[0], "sum_X": v[1], "sum_M": v[2], "share_q": v[0] / Sq.sum()} for k, v in by_mod.items()}
        u["by_layer"] = {k: {"sum_q": v[0], "sum_X": v[1], "sum_M": v[2], "share_q": v[0] / Sq.sum()}
                         for k, v in sorted(by_layer.items())}
        # model term on pairs where both sides have shares
        u["N_tok"] = ex["N_tok"]
        for mk in ("model", "model2"):
            if mk not in ex:
                continue
            mt = ex[mk]
            both = [n for n in names if f"{n}|A" in mt and f"{n}|B" in mt]
            idx = [names.index(n) for n in both]
            rows = {}
            for kind in ("c2_centred", "c2_uncentred"):
                c2 = np.array([np.array(mt[f"{n}|A"][kind]) + np.array(mt[f"{n}|B"][kind]) for n in both])  # pairs x 40
                rows[kind] = {"sum_c2": c2.sum(), "c2_over_M": c2.sum() / Mt[idx].sum(), "c2_over_q": c2.sum() / q[idx].sum(),
                              "corr_c2_M_steps": corr(c2.sum(0), Mt[idx].sum(0)),
                              "median_pair_c2_over_M": float(np.median(c2.sum(1) / Mt[idx].sum(1)))}
            u[mk] = {"dirs": ex[mk + "_dirs"], "n_pairs": len(both), "sum_q": q[idx].sum(), "sum_X": Xt[idx].sum(),
                     "sum_M": Mt[idx].sum(), "share_of_whole_q": q[idx].sum() / qw.sum(), **rows}
        out[unit] = u
    if len(out) == 2:
        out["l1_minus_plain"] = {k: out["iter250_l1"]["whole"][k] - out["iter250"]["whole"][k]
                                 for k in ("sum_q", "sum_X", "sum_M", "sum_b", "sum_dL")}
    json.dump(out, open(os.path.join(d, "split.json" if len(units) == 2 else f"split_{units[0]}.json"), "w"),
              indent=1, default=float)
    print(json.dumps({u: {k: out[u][k] for k in ("check", "whole", "norms")} for u in units}, indent=1, default=float))
    for u in units:
        for mk in ("model", "model2"):
            if mk in out[u]:
                print(u, mk, json.dumps(out[u][mk], default=float))
        print(u, "top10", json.dumps(out[u]["top10"], default=float))
        print(u, "by_module", json.dumps(out[u]["by_module"], default=float))
    print("l1-plain", out.get("l1_minus_plain"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt"); ap.add_argument("--iter_dir"); ap.add_argument("--out")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=2)
    ap.add_argument("--share_dirs", default=""); ap.add_argument("--share_dirs2", default="")
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    ap.add_argument("--data_dir", default="data/openmath_instruct_2_2m_packed_seq2048_llama32")
    ap.add_argument("--seq", type=int, default=2048); ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4); ap.add_argument("--n_batches", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max_points", type=int, default=0)
    ap.add_argument("--iterates", default="", help="explicit ordered iterate list (overrides --shard)")
    ap.add_argument("--claim_dir", default="", help="claim files: skip iterates saved or claimed by other workers")
    ap.add_argument("--analyze", default=None, help="directory of finished shard files")
    ap.add_argument("--units", default="iter250,iter250_l1")
    a = ap.parse_args()
    if a.analyze:
        analyze(a.analyze, tuple(a.units.split(",")))
    else:
        run(a)


if __name__ == "__main__":
    main()
