"""Span/bulk coherence test: does the tracked span's share of a real step add coherently across pairs?

Setting: results/signflip/flip.py's units, verbatim (lin_cand_lr0.12 resumed at ckpt250, continuations iter250 and
iter250_l1, steps t in {0,10,20,30}; 112 LoRA pairs p, factors (B_p, A_p); L, g = decomp.py's 50-batch B16 training
loss and factor-space gradient; the loss, data and per-pair products come from flip.py's machinery).

Span/bulk split of each pair's step Delta_p = (dB_p, dA_p), per side s in {A, B}:
  rows R = dA (r x d_in) for s = A, R = dB^T (r x d_out) for s = B.
  (Dinv_s, U_s) = results/common/states.py side(ck250, p, s, "cand"): the candidate tracker's applied d-side
  whitener and stored tracked basis U (d x k, k = 256) from the step-250 checkpoint. U is re-orthonormalized by QR
  (fp64; stored U is orthonormal to ~3e-6, so this changes only the rounding).
  The step the optimizer applies is W = o . X . diag(Dinv), X = I + U (lam^-1/2 - 1) U^T (states.py docstring), so the
  metric's coordinates are R~ = R diag(Dinv)^-1, where X splits span(U) from its orthogonal complement. Hence
      R^U    = ((R diag(1/Dinv)) U U^T) diag(Dinv)       span part (oblique projector in parameter space,
                                                         orthogonal in the whitened coordinates)
      R^perp = R - R^U                                    bulk part
  and Delta_p^U = (dB_p^U, dA_p^U), Delta_p^perp likewise (B side mapped back by transposing).
  U and Dinv are the step-250 states for both continuations and all t (the tracker drifts over the 30 steps).

Second-order terms (factorwise moves, as flip.py: pair p goes to (B_p + sigma_p dB'_p, A_p + sigma_p dA'_p)):
  q(D', sigma) = <g(w_t + sum_p sigma_p D'_p) - g(w_t), sum_p sigma_p D'_p>,  D' in {Delta^U, Delta^perp}
  q_full      = step_decomp's stored e_t - b_t (sigma = +1, D' = Delta), as flip.analyze reads it
  q_U+ = q(Delta^U, +1), q_U~ = mean of 2 per-pair random-sign draws; same for perp.
  kappa_U = q_U+ / q_U~ (coherence ratio: within-pair terms are sign-invariant, cross-pair terms cancel in
            expectation over per-pair signs), kappa_perp likewise.
  cross   = q_full - q_U+ - q_perp+  (span x bulk interaction, 2 Delta^U H Delta^perp + higher order)
  coherent span component = q_U+ - q_U~.
  span share of step norm: |Delta^U|^2 / |Delta|^2 (parameter space, Frobenius over all factors; the oblique split
  means |Delta^U|^2 + |Delta^perp|^2 != |Delta|^2), and the same in whitened coordinates (orthogonal there).
Pooled over t: ratios of means (q_U+ mean over t / q_U~ mean over all draws), as flip.analyze.

Passes per unit: base (first-order products for Delta, Delta^U, Delta^perp from one gradient) + 3 span + 3 bulk.

run (on a 4-GPU allocation, one process per GPU, two units each; HF_HOME=/mnt/home/nghosh/ceph/hf_cache):
  F=/mnt/ceph/users/nghosh/lora_ckpt/t_vs_gn/redo/lin_cand_lr0.12
  CUDA_VISIBLE_DEVICES=0 python -u results/span_coherence/coh.py --ckpt $F/ckpt250 --iter_dir $F/iter250 --ts 0,10 --out results/span_coherence/iter250_a.pt
  CUDA_VISIBLE_DEVICES=1 python -u results/span_coherence/coh.py --ckpt $F/ckpt250 --iter_dir $F/iter250 --ts 20,30 --out results/span_coherence/iter250_b.pt
  (same with iter250_l1 on GPUs 2, 3)
  python results/span_coherence/coh.py --analyze results/span_coherence   # tables, writes summary.json
"""
import argparse
import glob
import json
import os
import sys
import time
import zlib

import numpy as np
import torch
import torch.nn.functional as Fn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "results/signflip"))    # sibling result scripts, not packages
sys.path.insert(0, os.path.join(ROOT, "results/common"))
import flip                                                   # noqa: E402
import states                                                 # noqa: E402

N_DRAWS = 2


def sign_draws(cont, t, part, n):
    g = torch.Generator().manual_seed(zlib.crc32(f"{cont}/{t}/{part}".encode()))
    return [(torch.randint(0, 2, (n,), generator=g) * 2 - 1).float() for _ in range(N_DRAWS)]


def projectors(ckpt, names, dev):
    """{name: {s: (Dinv (d,), Uo (d, k))}} fp64 on dev, candidate rule, Uo = QR-orthonormalized stored U."""
    ck = states.Checkpoint(ckpt)
    out = {}
    for n in names:
        idx = states.pair_index(n)
        out[n] = {}
        for s in ("A", "B"):
            f = states.side(ck, idx, s, "cand", dev=dev)
            assert f["rule"] == "cand", f["rule"]
            Uo, _ = torch.linalg.qr(f["U"])
            out[n][s] = (f["Dinv"], Uo)
    return out


def split(dB, dA, P):
    """(span (dB^U, dA^U), bulk (dB^perp, dA^perp), norms dict) for one pair."""
    res = {}
    for s, R in (("A", dA.double()), ("B", dB.double().T)):
        Dinv, U = P[s]
        assert R.shape[1] == Dinv.shape[0] == U.shape[0], (s, R.shape, Dinv.shape, U.shape)
        Rw = R / Dinv
        Rw_U = (Rw @ U) @ U.T
        RU = Rw_U * Dinv
        res[s] = (RU, R - RU, dict(full=R.pow(2).sum().item(), span=RU.pow(2).sum().item(),
                                   bulk=(R - RU).pow(2).sum().item(), w_full=Rw.pow(2).sum().item(),
                                   w_span=Rw_U.pow(2).sum().item(),
                                   idem=((((RU / Dinv) @ U) @ U.T * Dinv) - RU).norm().item() / max(RU.norm().item(), 1e-30)))
    span = (res["B"][0].T.float().contiguous(), res["A"][0].float())
    bulk = (res["B"][1].T.float().contiguous(), res["A"][1].float())
    nrm = {k: res["A"][2][k] + res["B"][2][k] for k in ("full", "span", "bulk", "w_full", "w_span")}
    nrm["idem"] = max(res["A"][2]["idem"], res["B"][2]["idem"])
    return span, bulk, nrm


def run(a):
    from datasets import load_from_disk
    from torch.utils.data import DataLoader
    from transformers import AutoModelForCausalLM
    from lora_playground.data import PackingCollator
    dev = torch.device("cuda"); t0 = time.time()
    cont = os.path.basename(a.iter_dir.rstrip("/"))
    ts = [int(x) for x in a.ts.split(",")]
    st, names, pts = flip.load_points(a.ckpt, a.iter_dir, ts + [t + 1 for t in ts])
    P = projectors(a.ckpt, names, dev)
    print(f"{cont} step {st}: points {sorted(pts)} + projectors loaded {time.time() - t0:.0f}s", flush=True)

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
    micro = [next(it) for _ in range(a.n_batches * a.accum)]         # decomp.py's microbatches (flip.py verbatim)
    print(f"model + data loaded {time.time() - t0:.0f}s", flush=True)

    def gpass(base, dmove, sigma, dots):
        """L at base + sigma * dmove (factorwise) and {key: per-pair <g_p(point), D_p>} for each D in dots."""
        fac = {}
        with torch.no_grad():
            for i, n in enumerate(names):
                s = float(sigma[i])
                B = base[n][0].to(dev) + s * dmove[n][0]; A = base[n][1].to(dev) + s * dmove[n][1]
                fac[n] = (B, A)
                mods[n].weight.data.copy_(W0[n] + B @ A)
                mods[n].weight.grad = None
        Lsum = 0.0
        for c in micro:          # flip.gpass's loss, with each microbatch's rows run in a.chunks pieces (memory)
            c = {k: v.to(dev) for k, v in c.items()}
            labels = c.pop("labels")
            ntok = int((labels[:, 1:] != -100).sum())                 # normalizer of the WHOLE microbatch, as flip
            nr = labels.shape[0]
            for rows in torch.arange(nr).chunk(a.chunks):
                cc = {k: v[rows] for k, v in c.items()}
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    h = model.model(input_ids=cc["input_ids"], attention_mask=cc.get("attention_mask"),
                                    **{k: v for k, v in cc.items() if k not in ("input_ids", "attention_mask")}
                                    ).last_hidden_state[:, :-1]
                lb = labels[rows][:, 1:]; m = lb != -100
                logits = model.lm_head(h[m].float()).float()
                ce = Fn.cross_entropy(logits, lb[m], reduction="sum")
                loss = ce / (ntok * a.accum * a.n_batches)
                loss.backward()
                Lsum += loss.item()
                del logits, h, ce, loss
        out = {}
        with torch.no_grad():
            for key, D in dots.items():
                v = torch.zeros(len(names), dtype=torch.float64)
                for i, n in enumerate(names):
                    G = mods[n].weight.grad; B, A = fac[n]; dB, dA = D[n]
                    v[i] = ((G @ A.T) * dB).sum().double() + ((B.T @ G) * dA).sum().double()
                out[key] = v
        return Lsum, out

    res = torch.load(a.out, weights_only=False) if os.path.exists(a.out) else \
        dict(step=st, cont=cont, names=names, units={})
    zero, one = torch.zeros(len(names)), torch.ones(len(names))
    for t in ts:
        u = res["units"].setdefault(t, dict(passes={}))
        full, span, bulk, nrm = {}, {}, {}, []
        for n in names:
            dB, dA = ((pts[t + 1][n][j] - pts[t][n][j]).to(dev) for j in (0, 1))
            full[n] = (dB, dA)
            span[n], bulk[n], z = split(dB, dA, P[n])
            nrm.append(z)
        u["norms"] = {k: [z[k] for z in nrm] for k in nrm[0]}
        tot = {k: sum(u["norms"][k]) for k in ("full", "span", "bulk", "w_full", "w_span")}
        print(f"NORMS {cont} t={t}: |DU|^2/|D|^2 {tot['span'] / tot['full']:.4f} |Dperp|^2/|D|^2 "
              f"{tot['bulk'] / tot['full']:.4f} whitened span share {tot['w_span'] / tot['w_full']:.4f} "
              f"max idempotence err {max(u['norms']['idem']):.1e}", flush=True)
        plan = [("base", zero, full, dict(full=full, span=span, bulk=bulk))]
        for part, D in (("span", span), ("bulk", bulk)):
            plan.append((f"{part}+", one, D, {part: D}))
            for i, sg in enumerate(sign_draws(cont, t, part, len(names))):
                plan.append((f"{part}~{i}", sg, D, {part: D}))
        for key, sigma, dmove, dots in plan:
            if key in u["passes"]:
                continue
            tp = time.time()
            L, v = gpass(pts[t], dmove, sigma, dots)
            u["passes"][key] = dict(sigma=sigma, L=L, v=v)
            torch.save(res, a.out + ".tmp"); os.replace(a.out + ".tmp", a.out)
            msg = f"PASS {cont} t={t} {key}: L {L:.7f}"
            if key == "base":
                msg += "  b " + " ".join(f"{k} {x.sum().item():+.4e}" for k, x in v.items())
            else:
                part = key[:4]
                v0 = u["passes"]["base"]["v"][part]
                msg += f"  q {(sigma.double() * (v[part] - v0)).sum().item():+.4e}"
            print(msg + f"  wall {time.time() - tp:.0f}s total {time.time() - t0:.0f}s", flush=True)
        del full, span, bulk
    print("COH_PASSES_OK", sum(len(u["passes"]) for u in res["units"].values()), "of", 7 * len(ts), flush=True)


def analyze(d):
    out = {}
    for cont in ("iter250", "iter250_l1"):
        ref = torch.load(os.path.join(flip.STEP_DECOMP, f"{cont}.pt"), weights_only=False)
        key = {(k, i): j for j, (k, i) in enumerate(zip(ref["kind"], ref["idx"]))}
        M = lambda s, t: ref["gD"][key[("w", s)]][t].item()
        units = {}
        for f in sorted(glob.glob(os.path.join(d, f"{cont}_[ab].pt"))):
            units.update(torch.load(f, weights_only=False)["units"])
        rows = {}
        for t in sorted(units):
            Pp = units[t]["passes"]; v0 = Pp["base"]["v"]
            q = lambda k, part: (Pp[k]["sigma"].double() * (Pp[k]["v"][part] - v0[part])).sum().item()
            nz = {k: sum(x) for k, x in units[t]["norms"].items() if k != "idem"}
            row = dict(b=v0["full"].sum().item(), b_ref=M(t, t), q_full=M(t + 1, t) - M(t, t),
                       b_span=v0["span"].sum().item(), b_bulk=v0["bulk"].sum().item(),
                       share=nz["span"] / nz["full"], share_bulk=nz["bulk"] / nz["full"],
                       share_w=nz["w_span"] / nz["w_full"])
            for part in ("span", "bulk"):
                row[f"q_{part}+"] = q(f"{part}+", part)
                row[f"q_{part}~"] = [q(k, part) for k in Pp if k.startswith(f"{part}~")]
                row[f"mq_{part}~"] = float(np.mean(row[f"q_{part}~"]))
                row[f"kappa_{part}"] = row[f"q_{part}+"] / row[f"mq_{part}~"]
            row["cross"] = row["q_full"] - row["q_span+"] - row["q_bulk+"]
            rows[t] = row
        mean = lambda k: float(np.mean([r[k] for r in rows.values()]))
        pooled = {k: mean(k) for k in ("b", "q_full", "q_span+", "q_bulk+", "cross", "share", "share_bulk", "share_w",
                                       "b_span", "b_bulk")}
        for part in ("span", "bulk"):
            dr = [x for r in rows.values() for x in r[f"q_{part}~"]]
            pooled[f"mq_{part}~"] = float(np.mean(dr)); pooled[f"sd_{part}~"] = float(np.std(dr, ddof=1))
            pooled[f"kappa_{part}"] = pooled[f"q_{part}+"] / pooled[f"mq_{part}~"]
            pooled[f"coh_{part}"] = pooled[f"q_{part}+"] - pooled[f"mq_{part}~"]
        out[cont] = dict(units=rows, pooled=pooled)
        print(f"\n{cont}")
        print(f"{'t':>3s} {'share':>6s} {'q_full':>10s} {'q_U+':>10s} {'q_U~ draws':>23s} {'kU':>6s} "
              f"{'q_perp+':>10s} {'q_perp~ draws':>23s} {'kperp':>6s} {'cross':>10s}  b_ref-b")
        for t, r in rows.items():
            print(f"{t:3d} {r['share']:6.3f} {r['q_full']:+10.3e} {r['q_span+']:+10.3e} {r['q_span~'][0]:+11.3e}"
                  f"{r['q_span~'][1]:+11.3e} {r['kappa_span']:6.2f} {r['q_bulk+']:+10.3e} {r['q_bulk~'][0]:+11.3e}"
                  f"{r['q_bulk~'][1]:+11.3e} {r['kappa_bulk']:6.2f} {r['cross']:+10.3e}  {r['b_ref'] - r['b']:+.1e}")
        p = pooled
        print(f"pooled: share {p['share']:.3f} (bulk {p['share_bulk']:.3f}, whitened span {p['share_w']:.3f}) "
              f"q_full {p['q_full']:+.3e} q_U+ {p['q_span+']:+.3e} q_U~ {p['mq_span~']:+.3e}±{p['sd_span~']:.1e} "
              f"kU {p['kappa_span']:.2f} q_perp+ {p['q_bulk+']:+.3e} q_perp~ {p['mq_bulk~']:+.3e}±{p['sd_bulk~']:.1e} "
              f"kperp {p['kappa_bulk']:.2f} cross {p['cross']:+.3e}")
    a, b = out["iter250"]["pooled"], out["iter250_l1"]["pooled"]
    diff = {k: b[k] - a[k] for k in ("q_full", "q_span+", "coh_span", "mq_span~", "q_bulk+", "coh_bulk", "mq_bulk~",
                                     "cross")}
    out["l1_minus_cand"] = diff
    print("\nl1 - cand (pooled): " + " ".join(f"{k} {v:+.3e}" for k, v in diff.items()))
    json.dump(out, open(os.path.join(d, "summary.json"), "w"), indent=1, default=float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt"); ap.add_argument("--iter_dir"); ap.add_argument("--out")
    ap.add_argument("--ts", default="0,10")
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    ap.add_argument("--data_dir", default="data/openmath_instruct_2_2m_packed_seq2048_llama32")
    ap.add_argument("--seq", type=int, default=2048); ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4); ap.add_argument("--n_batches", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--chunks", type=int, default=2, help="row chunks per microbatch (same loss; fits a 44 GB L40S)")
    ap.add_argument("--analyze", default=None, help="directory of finished .pt files")
    a = ap.parse_args()
    if a.analyze:
        analyze(a.analyze)
        return
    run(a)


if __name__ == "__main__":
    main()
