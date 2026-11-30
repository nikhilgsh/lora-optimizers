"""[sharp_merged.py] Is the candidate rule's trajectory flatter than the full-Phi rule's, in gauge-invariant curvature?

Runs (llama32 openmath r256 B16, lr 0.12): lin_phi_lr0.12 (full Phi) and lin_cand_lr0.12 (candidate).
Points:
  w250, w500 : w̄ = the weight-space mean of the 40 saved iterates in redo/<run>/iter{250,500}:
               W = W0 + (1/40) sum_i B_i A_i  for every one of the 112 adapted modules (alpha/r = 1).
               (Weight-space, not factor-space, mean: B̄ Ā is not invariant under a per-iterate gauge A -> M A,
               B -> B M^-1; mean_i B_i A_i is. The factor-space merge B̄ Ā of jfun_accum.py --iter_dir is also
               computed and its relative distance to the weight mean is logged as `factor_vs_weight_mean_rel`; it is
               0.63% at lin_phi w̄250.)
  raw2000    : the raw checkpoint long_pair/<run>/ckpt_step2000 (no iterates there), W = W0 + B A.

Curvature: the Hessian H of the token-mean cross entropy
    L(W) = (sum over supervised tokens of CE) / (number of supervised tokens)
on a fixed set S of training-split sequences, taken with respect to the MERGED weight matrices W of the adapted
linear modules (--modules all: q,k,v,o,gate,up,down of all 16 layers, d = 973 M; attn: q,k,v,o only), every other
parameter frozen. W -> curvature is invariant under the LoRA gauge, factor-coordinate curvature is not.
Built by nlalib.curvature.curvature_operator("hessian", ...) with one sequence per chunk (a packed row with its own
block-diagonal 4D attention mask from PackingCollator), logits only at supervised positions (logits_to_keep).
Per (run, point, set):
  lam1  = top algebraic Ritz value of nlalib.lanczos_lowmem (m steps, fp32 vectors, fp64 reductions, start vector
          Rademacher seed 0), with the Lanczos residual estimate resid = beta_m |s_m| (s = top tridiagonal
          eigenvector; an estimate: no reorthogonalisation) and the change of the top Ritz value over the last 4 steps;
  trace = Hutchinson mean of z^T H z over n_probes Rademacher probes (nlalib.slq.rademacher, seeds 1000 + p, the same
          probes for every unit), SE = std / sqrt(n_probes); probes are run in groups with NetworkHessian.hvp_multi.
          Also asym = |z1^T H z2 - z2^T H z1| / |z1^T H z2| from the first probe pair (numerical symmetry check).
  --deflate (the production run): lam1 from nlalib.lanczos_full instead (full reorthogonalisation, fp32 basis on
          the host, fp64 reductions; exact residual beta_last |s_m|), and on the same unit both plain paired Hutchinson
          and nlalib.trace.deflated_hutchinson on the complement of the Krylov basis (measure_deflated docstring).
          HVPs in fp32 storage with TF32 matmuls (--tf32); one probe per HVP (hvp_multi of 2 does not fit in 80 GB).
Sets: A and B are disjoint, each the first / next --n_seq rows of the train split shuffled with --data_seed (never
the eval split); the same rows for both runs. B is the noise floor.
Outputs results/t_vs_gn/sharp_merged_{rule}_{point}.json (both sets inside).
usage: python sharp_merged.py [--units phi:w250,cand:w250,...] [--time_only] [--smoke]
"""
import argparse
import glob
import json
import math
import os
import re
import sys
import time

import numpy as np
import torch
from datasets import load_from_disk
from safetensors.torch import load
from scipy.linalg import eigh_tridiagonal
from transformers import AutoModelForCausalLM

from lora_playground.checkpoint import read_checkpoint
from lora_playground.data import PackingCollator
from nlalib.curvature import curvature_operator
from nlalib.lanczos import dot64, lanczos_full, lanczos_lowmem, ritz_top
from nlalib.slq import rademacher
from nlalib.trace import deflated_hutchinson

CK = "/mnt/ceph/users/nghosh/lora_ckpt"
RUNS = {"phi": "lin_phi_lr0.12", "cand": "lin_cand_lr0.12", "l1": "lin_cand_l1_lr0.12"}
ATTN = ("q_proj", "k_proj", "v_proj", "o_proj")
ALL = ATTN + ("gate_proj", "up_proj", "down_proj")
OUT = "/mnt/home/nghosh/lora/results/t_vs_gn"


def mod_name(L, m):
    return f"model.layers.{L}.{'mlp' if m in ('down_proj', 'up_proj', 'gate_proj') else 'self_attn'}.{m}"


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def ckpt_factors(path):
    """{module: (B, A)} fp32 cpu from a checkpoint's PEFT adapter; asserts alpha == r."""
    ck = read_checkpoint(path, adapter_in_memory=True)
    cmd = ck["meta"]["cfg_snapshot"]["command"]
    r = int(re.search(r"--lora_r (\d+)", cmd).group(1)); alpha = int(re.search(r"--lora_alpha (\d+)", cmd).group(1))
    assert alpha == r, (alpha, r)
    out = {}
    for k, v in ck["adapter"].items():
        mm = re.search(r"(model\.layers\.\d+\.\w+\.\w+_proj)\.lora_A\.weight$", k)
        if mm:
            out[mm.group(1)] = (ck["adapter"][k.replace("lora_A", "lora_B")].float(), v.float())
    return out, ck["meta"]["step"], cmd


def iter_factors(path):
    # read the whole file here: load_file memory-maps it, so the ceph read would otherwise happen lazily at first
    # touch, in the main thread, and defeat the prefetch
    with open(path, "rb") as fh:
        sd = load(fh.read())
    out = {}
    for k in sd:
        if k.endswith(".A"):
            name = re.sub(r"^.*?base_model\.model\.", "", k[:-2]).replace("[default]", "")
            out[name] = (sd[k[:-2] + ".B"].float(), sd[k].float())
    return out


def load_point(rule, point):
    """Host-side read of a point's adapters (the ceph read dominates: ~29 GB of iterates per w̄ point), 8 files at
    a time; run in a prefetch thread while the previous unit's HVPs run. Returns (kind, payload)."""
    from concurrent.futures import ThreadPoolExecutor
    run = RUNS[rule]
    if point.startswith("raw"):
        return "raw", ckpt_factors(f"{CK}/long_pair/{run}/ckpt_step{int(point[3:])}")
    st = int(point[1:])
    ck = ckpt_factors(f"{CK}/t_vs_gn/redo/{run}/ckpt{st}")
    ips = sorted(glob.glob(f"{CK}/t_vs_gn/redo/{run}/iter{st}/adapter_step*.safetensors"))
    with ThreadPoolExecutor(8) as ex:
        fs = list(ex.map(iter_factors, ips))
    return "iter", (ck, ips, fs)


def deltas(rule, point, dev, loaded=None):
    """{module: delta W (fp32, dev)} for the point, and a provenance dict."""
    run = RUNS[rule]
    kind, payload = load_point(rule, point) if loaded is None else loaded
    if point.startswith("raw"):
        st = int(point[3:])
        fac, step, cmd = payload
        assert step == st, (step, st)
        assert len(fac) == 112
        return {n: B.to(dev) @ A.to(dev) for n, (B, A) in fac.items()}, dict(source=f"long_pair/{run}/ckpt_step{st}",
                                                                              step=step, command=cmd)
    st = int(point[1:])
    (_, step, cmd), ips, fs = payload                                  # ckpt: provenance (and alpha == r) only
    assert len(ips) == 40, len(ips)
    dw, fb, fa = {}, {}, {}
    for f in fs:
        assert len(f) == 112
        for n, (B, A) in f.items():
            B, A = B.to(dev), A.to(dev)
            if n in dw:
                dw[n].add_(B @ A); fb[n].add_(B); fa[n].add_(A)
            else:
                dw[n] = B @ A; fb[n] = B.clone(); fa[n] = A.clone()
    num = den = 0.0
    for n in dw:
        dw[n].div_(len(ips))
        fm = (fb[n] / len(ips)) @ (fa[n] / len(ips))
        num += (fm - dw[n]).square().sum().item(); den += dw[n].square().sum().item()
    steps = [int(re.search(r"adapter_step(\d+)", p).group(1)) for p in ips]
    return dw, dict(source=f"t_vs_gn/redo/{run}/iter{st}", iterate_steps=[min(steps), max(steps)], n_iterates=len(ips),
                    ckpt_step=step, command=cmd, factor_vs_weight_mean_rel=math.sqrt(num / den))


def contexts(data_dir, n_seq, seed, seq_trunc, dev):
    """Two disjoint sets of n_seq packed rows (lists of per-row inputs, targets, ones-masks)."""
    ds = load_from_disk(os.path.join(data_dir, "train"))
    perm = torch.randperm(len(ds), generator=torch.Generator().manual_seed(seed))[:2 * n_seq].tolist()
    col = PackingCollator(seq_length=2048, mask_dtype=torch.float32)
    return [make_set(ds, col, perm[s * n_seq:(s + 1) * n_seq], seq_trunc, dev) for s in range(2)]


def make_set(ds, col, rows, seq_trunc, dev):
    """One context set: the listed packed rows as per-row inputs, targets and ones-masks on dev."""
    xs, ys, ms = [], [], []
    for i in rows:
        c = col([ds[i]])
        T = seq_trunc or c["input_ids"].shape[1]
        lb = c["labels"][0, 1:T]                                   # target of position t is label t+1
        keep = torch.nonzero(lb != -100)[:, 0]
        xs.append(dict(input_ids=c["input_ids"][:, :T].to(dev), position_ids=c["position_ids"][:, :T].to(dev),
                       attention_mask=c["attention_mask"][:, :, :T, :T].to(dev), keep=keep.to(dev)))
        ys.append(lb[keep][None].to(dev)); ms.append(torch.ones(1, len(keep), device=dev))
    return dict(x=xs, y=ys, mask=ms, rows=list(rows), n_tok=int(sum(len(y[0]) for y in ys)))


def run_sets(a, model, mods, all_names, W0, names, dev, ac):
    """Sets mode (--n_sets S --sets_point P): for s = 0..S-1 the s-th disjoint block of --n_seq rows of the train
    split shuffled with --data_seed (sets 0, 1 are the A, B sets of the unit mode), at point P for BOTH rules on the
    SAME rows and probes: plain Hutchinson with --n_probes probes (seeds 1000 + p) and nlalib.lanczos_full with
    --lanczos_m steps (host fp32 basis, fp64 reductions, start Rademacher seed 0) for the top Ritz values.
    Per set: r_s = tr_phi / tr_cand, log r_s, and the top-5 Ritz sum ratio. Summary: mean ± std_s / sqrt(S).
    Writes results/t_vs_gn/sharp_sets_{P}{tag}.json after every set."""
    ds = load_from_disk(os.path.join(a.data_dir, "train"))
    perm = torch.randperm(len(ds), generator=torch.Generator().manual_seed(a.data_seed))[:a.n_sets * a.n_seq].tolist()
    col = PackingCollator(seq_length=2048, mask_dtype=torch.float32)
    dws, provs = {}, {}
    for rule in ("phi", "cand"):
        dw, provs[rule] = deltas(rule, a.sets_point, "cpu" if dev.type == "cpu" else dev)
        dws[rule] = {n: v.cpu() for n, v in dw.items()}
        del dw
    path = f"{OUT}/sharp_sets_{a.sets_point}{a.tag}.json"
    res = dict(point=a.sets_point, n_seq=a.n_seq, data_seed=a.data_seed, n_sets=a.n_sets, n_probes=a.n_probes,
               lanczos_m=a.lanczos_m, tf32=a.tf32, modules=a.modules, provenance=provs, sets=[])
    for si in range(a.n_sets):
        st = make_set(ds, col, perm[si * a.n_seq:(si + 1) * a.n_seq], a.seq_trunc, dev)
        rec = dict(set=si, rows=st["rows"], n_tok=st["n_tok"])
        for rule in ("phi", "cand"):
            with torch.no_grad():
                for n in all_names:
                    mods[n].weight.data.copy_(W0[n].to(dev)).add_(dws[rule][n].to(dev))
            op = curvature_operator("hessian", model, st["x"], st["y"], chunk=1, autocast=ac,
                                    params=[n + ".weight" for n in names], forward=forward, mask=st["mask"])
            op.slots = None
            hut = hutchinson_trace(lambda vs: op.hvp_multi(vs), op.d, a.n_probes, dev, 1, lambda *x: None)
            lz = lanczos_full(lambda j, q: op.matvec_into_grad(q.to(dev)).cpu(), rademacher(op.d, 0, "cpu", torch.float32),
                              a.lanczos_m, dot_dtype=torch.float32, pin_host=False)
            th, _, resid = ritz_top(lz["alpha"], lz["beta"], 5, lz["beta_last"])
            rec[rule] = dict(trace=hut["trace"], quad=hut["quad"], ritz=th.tolist(), resid=resid.tolist(),
                             top5=float(th.sum()), alpha=lz["alpha"].tolist(), beta=lz["beta"].tolist())
            del op, lz
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        rec["r_trace"] = rec["phi"]["trace"] / rec["cand"]["trace"]
        rec["r_top5"] = rec["phi"]["top5"] / rec["cand"]["top5"]
        rec["r_lam1"] = rec["phi"]["ritz"][0] / rec["cand"]["ritz"][0]
        res["sets"].append(rec)
        summ = {}
        for k in ("r_trace", "r_top5", "r_lam1"):
            v = np.array([r[k] for r in res["sets"]])
            lv = np.log(v)
            se = lambda x: float(x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 1 else float("nan")
            summ[k] = dict(mean=float(v.mean()), se=se(v), log_mean=float(lv.mean()), log_se=se(lv), S=len(v))
        res["summary"] = summ
        json.dump(res, open(path, "w"), indent=1)
        log(f"set {si}: tr phi {rec['phi']['trace']:.5g} cand {rec['cand']['trace']:.5g} r {rec['r_trace']:.4f}; "
            f"top5 r {rec['r_top5']:.4f}; lam1 r {rec['r_lam1']:.4f} | running r_trace {summ['r_trace']['mean']:.4f}"
            f"±{summ['r_trace']['se']:.4f} top5 {summ['r_top5']['mean']:.4f}±{summ['r_top5']['se']:.4f}")
        del st
    log(f"wrote {path}")


def forward(call, xb):
    assert len(xb) == 1
    x = xb[0]
    return call(input_ids=x["input_ids"], position_ids=x["position_ids"], attention_mask=x["attention_mask"],
                logits_to_keep=x["keep"], use_cache=False).logits


def hutchinson_trace(matvec, d, n_probes, dev, group, tlog):
    """Rademacher Hutchinson: mean of z^T H z over probes seeds 1000 + p (the same probes for every unit, so two
    units' traces are paired). matvec(list of d-vectors) -> list of H v."""
    quad, asym, frob = [], None, []
    t1 = time.time()
    for g0 in range(0, n_probes, group):
        zs = [rademacher(d, 1000 + p, dev, torch.float32) for p in range(g0, min(n_probes, g0 + group))]
        hz = matvec(zs)
        quad += [dot64(z, h) for z, h in zip(zs, hz)]
        frob += [dot64(h, h) for h in hz]
        if asym is None and len(zs) > 1:
            x12, x21 = dot64(zs[0], hz[1]), dot64(zs[1], hz[0])
            asym = abs(x12 - x21) / max(abs(x12), 1e-300)
        del zs, hz
        tlog(f"  probes {len(quad)}/{n_probes}: running trace {np.mean(quad):.5g} ({time.time() - t1:.0f} s)")
    quad = np.asarray(quad)
    hut = dict(trace=float(quad.mean()), trace_se=float(quad.std(ddof=1) / math.sqrt(len(quad))) if len(quad) > 1
               else float("nan"), quad=quad.tolist(), n_probes=len(quad), asym_z1Hz2=asym,
               frob_plain=float(np.mean(frob)), seconds=time.time() - t1)
    tlog(f"  trace {hut['trace']:.5g} ± {hut['trace_se']:.3g} (asym {asym}), {hut['seconds']:.0f} s")
    return hut


def xtrace_trace(matvec, d, n_probes, dev, group, tlog):
    """XTrace (Epperly-Tropp-Webber 2301.07825, indefinite version) from nlalib.trace, n_probes HVPs."""
    from nlalib.trace import xtrace
    t1 = time.time()
    out = xtrace(matvec, d, n_probes, device=dev)
    out = dict(out) if isinstance(out, dict) else dict(trace=out)
    out["seconds"] = time.time() - t1
    tlog(f"  xtrace {out}")
    return out


TRACE_ESTIMATORS = {"hutchinson": hutchinson_trace, "xtrace": xtrace_trace}


def measure_deflated(op, d, m, n_probes, dev, tlog):
    """Fully reorthogonalised Lanczos (nlalib.lanczos_full, basis on the host in fp32, same start vector as the
    lowmem path: Rademacher seed 0), top Ritz pair with its exact residual beta_last |s_m|, then BOTH trace
    estimators on this unit: plain paired Hutchinson (probes seeds 1000 + p; frob_plain = mean ||H z||^2) and
    nlalib.trace.deflated_hutchinson on the complement of the Krylov basis Q_m (exact part tr T_m = sum alpha_j;
    probes seed 7, independent of Q; frob_resid = mean ||H P z||^2). Variance ratio = (SE_defl / SE_plain)^2."""
    t0 = time.time()
    # host basis (v0 on the cpu -> every row on the host), fp32 storage; nlalib >= c9e569a accumulates norms, alpha
    # and the Gram-Schmidt coefficients in fp64 (the sharp4 run used an equivalent local copy, validated the same way)
    lz = lanczos_full(lambda j, q: op.matvec_into_grad(q.to(dev)).cpu(), rademacher(d, 0, "cpu", torch.float32), m,
                      dot_dtype=torch.float32, pin_host=False, log=tlog, log_every=4)
    a, b = lz["alpha"], lz["beta"]
    assert lz["Qc"] is None and lz["Qg"].device.type == "cpu"
    th, W, res = ritz_top(a, b, 5, lz["beta_last"])
    th_all = eigh_tridiagonal(a, b[:len(a) - 1])[0]
    th4 = np.sort(eigh_tridiagonal(a[:len(a) - 4], b[:len(a) - 5])[0])[::-1]
    lan = dict(lam1=float(th[0]), lam2=float(th[1]), lam3=float(th[2]), ritz=th.tolist(), resid=res.tolist(), lam_min=float(th_all.min()),
               lam1_at_m_minus_4=float(th4[0]), steps=len(a), beta_last=float(lz["beta_last"]), alpha=a.tolist(),
               beta=b.tolist(), reorth=True, seconds=lz["seconds"])
    tlog(f"  lanczos_full: lam1 {th[0]:.5g} resid {res[0]:.3g} (m-4: {th4[0]:.5g}) lam2 {th[1]:.5g} "
         f"lam_min {th_all.min():.4g}, {lz['seconds']:.0f} s")
    if n_probes <= 0:                                     # lambda only (no trace estimators)
        return {"lanczos": lan, "seconds": time.time() - t0}
    plain = hutchinson_trace(lambda vs: op.hvp_multi(vs), d, n_probes, dev, 1, tlog)
    t1 = time.time()
    Q = lz["Qg"].T                                         # (d, m) view of the host basis
    defl = deflated_hutchinson(lambda z: op.matvec_into_grad(z.to(dev)), d, Q, float(np.sum(a)), n_probes, seed=7,
                               return_samples=True)
    defl["seconds"] = time.time() - t1
    defl["var_ratio_vs_plain"] = (defl["se"] / plain["trace_se"]) ** 2
    tlog(f"  deflated: trace {defl['trace']:.5g} ± {defl['se']:.3g} (exact {defl['exact']:.5g}, resid "
         f"{defl['resid']:.4g}); plain {plain['trace']:.5g} ± {plain['trace_se']:.3g}; var ratio "
         f"{defl['var_ratio_vs_plain']:.3g}; frob_resid/frob_plain {defl['frob_resid'] / plain['frob_plain']:.3g}")
    del Q, lz
    return {"lanczos": lan, "hutchinson": plain, "deflated": defl, "seconds": time.time() - t0}


def measure(op, d, m, n_probes, group, dev, tlog, trace="hutchinson", deflate=False):
    if deflate:
        return measure_deflated(op, d, m, n_probes, dev, tlog)
    t0 = time.time()
    if m <= 0:
        est = TRACE_ESTIMATORS[trace]
        return {"lanczos": None, trace: est(lambda vs: op.hvp_multi(vs), d, n_probes, dev, group, tlog),
                "seconds": time.time() - t0}
    # Lanczos vectors (q, q_prev, w) on the host: three 3.9 GB device vectors on top of the 64.6 GiB HVP peak ran
    # out of memory on an 80 GB card; only the product's input is copied to the device
    lz = lanczos_lowmem(lambda j, q: op.matvec_into_grad(q.to(dev)).cpu(), rademacher(d, 0, "cpu", torch.float32),
                        m, log=tlog, log_every=4)
    a, b = lz["alpha"], lz["beta"]
    k = len(a)
    th, S = eigh_tridiagonal(a, b[:k - 1])
    o = np.argsort(th)[::-1]
    th, S = th[o], S[:, o]
    # lanczos_lowmem does not return the beta after its last step, so the residual estimate is that of the
    # (m-1)-step top Ritz pair: beta_{m-1} |s_{m-1}| (s = its tridiagonal eigenvector)
    th_prev = np.sort(eigh_tridiagonal(a[:k - 1], b[:k - 2])[0])[::-1] if k > 2 else th
    th_prev4 = np.sort(eigh_tridiagonal(a[:k - 4], b[:k - 5])[0])[::-1] if k > 5 else th
    th1m, W1 = eigh_tridiagonal(a[:k - 1], b[:k - 2])
    i1 = int(np.argmax(th1m))
    resid_prev = float(abs(b[k - 2]) * abs(W1[-1, i1]))
    lan = dict(lam1=float(th[0]), lam2=float(th[1]), lam_min=float(th[-1]), steps=k,
               lam1_at_m_minus_1=float(th_prev[0]), resid_at_m_minus_1=resid_prev,
               lam1_at_m_minus_4=float(th_prev4[0]), alpha=a.tolist(), beta=b.tolist(), seconds=lz["seconds"])
    tlog(f"  lanczos: lam1 {th[0]:.5g} (m-1: {th_prev[0]:.5g}, resid {resid_prev:.3g}; m-4: {th_prev4[0]:.5g}) "
         f"lam_min {th[-1]:.4g}, {lz['seconds']:.0f} s")
    est = TRACE_ESTIMATORS[trace]
    tr = est(lambda vs: op.hvp_multi(vs), d, n_probes, dev, group, tlog) if n_probes > 0 else None
    return {"lanczos": lan, trace: tr, "seconds": time.time() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", default="phi:w250,cand:w250,phi:w500,cand:w500,phi:raw2000,cand:raw2000")
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    ap.add_argument("--data_dir", default="/mnt/home/nghosh/lora/data/openmath_instruct_2_2m_packed_seq2048_llama32")
    ap.add_argument("--n_seq", type=int, default=16, help="packed rows per set (16 = one B16 batch)")
    ap.add_argument("--data_seed", type=int, default=20261129)
    ap.add_argument("--modules", default="all", choices=("all", "attn"))
    ap.add_argument("--layers", default=None, help="comma list (smoke); default all 16")
    ap.add_argument("--lanczos_m", type=int, default=20)
    ap.add_argument("--n_probes", type=int, default=12)
    ap.add_argument("--probe_group", type=int, default=3)
    ap.add_argument("--sets", default="A,B")
    ap.add_argument("--autocast", default="none", choices=("none", "bf16"))
    ap.add_argument("--trace", default="hutchinson", choices=("hutchinson", "xtrace"))
    ap.add_argument("--n_sets", type=int, default=0, help="sets mode: number of disjoint row sets (0: unit mode)")
    ap.add_argument("--sets_point", default="w500")
    ap.add_argument("--skip_existing", action="store_true", help="skip a unit whose output json already exists")
    ap.add_argument("--deflate", action="store_true", help="lanczos_full + plain and deflated Hutchinson")
    ap.add_argument("--tf32", action="store_true", help="TF32 matmuls (fp32 storage)")
    ap.add_argument("--seq_trunc", type=int, default=0, help="smoke: truncate rows to this many tokens")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--time_only", action="store_true", help="time one HVP and one hvp_multi group, project, exit")
    ap.add_argument("--tag", default="", help="suffix for output json names (smoke)")
    a = ap.parse_args()
    dev = torch.device(a.device)
    torch.backends.cuda.matmul.allow_tf32 = a.tf32       # fp32 storage and reductions; TF32 tensor-core matmuls
    torch.backends.cudnn.allow_tf32 = a.tf32
    t00 = time.time()
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, attn_implementation="sdpa").to(dev).eval()
    mods = dict(model.named_modules())
    layers = range(16) if a.layers is None else [int(x) for x in a.layers.split(",")]
    names = [mod_name(L, m) for L in layers for m in (ALL if a.modules == "all" else ATTN)]
    all_names = [mod_name(L, m) for L in range(16) for m in ALL]
    W0 = {n: mods[n].weight.detach().clone().cpu() for n in all_names}
    sets = contexts(a.data_dir, a.n_seq, a.data_seed, a.seq_trunc, dev)
    log(f"model loaded, {len(names)} differentiated modules, sets: {[s['n_tok'] for s in sets]} supervised tokens "
        f"in {a.n_seq} rows each ({time.time() - t00:.0f} s)")
    ac = torch.bfloat16 if a.autocast == "bf16" else None
    if a.n_sets > 0:
        run_sets(a, model, mods, all_names, W0, names, dev, ac)
        return
    ops = {}

    def get_op(si):
        s = sets[si]
        op = curvature_operator("hessian", model, s["x"], s["y"], chunk=1, autocast=ac,
                                params=[n + ".weight" for n in names], forward=forward, mask=s["mask"])
        op.slots = None                                     # Lanczos slots of nlalib.inplace, unused here
        return op

    from concurrent.futures import ThreadPoolExecutor
    units = [u.split(":") for u in a.units.split(",")]        # rule:point[:sets], e.g. phi:w500:AB
    pre = ThreadPoolExecutor(1)
    nxt = pre.submit(load_point, *units[0][:2])
    for ui, (rule, point, *uset) in enumerate(units):
        uset = uset[0] if uset else a.sets.replace(",", "")
        outp = f"{OUT}/sharp_merged_{rule}_{point}{a.tag}{'_' + a.trace if a.lanczos_m <= 0 else ''}{'_defl' if a.deflate else ''}.json"
        if a.skip_existing and os.path.exists(outp):
            log(f"skip {rule} {point}: {outp} exists")
            nxt.result() if nxt is not None else None
            nxt = pre.submit(load_point, *units[ui + 1][:2]) if ui + 1 < len(units) else None
            continue
        tu = time.time()
        loaded = nxt.result()
        nxt = pre.submit(load_point, *units[ui + 1][:2]) if ui + 1 < len(units) else None
        log(f"read {rule} {point} (waited {time.time() - tu:.0f} s)")
        with torch.no_grad():
            dw, prov = deltas(rule, point, dev, loaded)
            del loaded
            for n in all_names:
                mods[n].weight.data.copy_(W0[n].to(dev)).add_(dw[n])
        del dw
        torch.cuda.empty_cache() if dev.type == "cuda" else None
        log(f"=== {rule} {point}: merged 112 modules ({time.time() - tu:.0f} s); {prov.get('factor_vs_weight_mean_rel')}")
        res = dict(rule=rule, run=RUNS[rule], point=point, provenance=prov, modules=a.modules, layers=list(layers),
                   n_seq=a.n_seq, data_seed=a.data_seed, autocast=a.autocast, tf32=a.tf32, deflate=a.deflate, lanczos_m=a.lanczos_m,
                   n_probes=a.n_probes, seq_trunc=a.seq_trunc, sets={})
        for si, sname in enumerate(("A", "B")):
            if sname not in uset:
                continue
            op = get_op(si)
            d = op.d
            if a.time_only:
                for rep in range(2):
                    if dev.type == "cuda":
                        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
                    t = time.time()
                    v = rademacher(d, 0, dev, torch.float32)
                    hv = op.matvec_into_grad(v)
                    x = dot64(v, hv)
                    if dev.type == "cuda":
                        torch.cuda.synchronize()
                    t1 = time.time() - t
                    pk = torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else float("nan")
                    log(f"TIME one HVP over {a.n_seq} rows: {t1:.1f} s (vHv {x:.5g}), peak {pk:.1f} GiB, d {d}")
                    if dev.type == "cuda":
                        torch.cuda.reset_peak_memory_stats()
                    t = time.time()
                    zs = [rademacher(d, 1000 + p, dev, torch.float32) for p in range(a.probe_group)]
                    hz = op.hvp_multi(zs)
                    if dev.type == "cuda":
                        torch.cuda.synchronize()
                    t2 = time.time() - t
                    pk = torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else float("nan")
                    log(f"TIME hvp_multi x{a.probe_group}: {t2:.1f} s, peak {pk:.1f} GiB, "
                        f"z1Hz2 {dot64(zs[0], hz[1]):.5g} z2Hz1 {dot64(zs[1], hz[0]):.5g}" if len(zs) > 1 else "")
                    del zs, hz
                per = a.lanczos_m * t1 + math.ceil(a.n_probes / a.probe_group) * t2
                n_units = len(a.units.split(",")) * len(a.sets.split(","))
                log(f"PROJECT per (unit, set) {per / 60:.1f} min; all {n_units}: {n_units * per / 60:.1f} min")
                return
            log(f"--- set {sname}: d {d}, {sets[si]['n_tok']} tokens")
            r = measure(op, d, a.lanczos_m, a.n_probes, a.probe_group, dev, log, a.trace, a.deflate)
            r.update(rows=sets[si]["rows"], n_tok=sets[si]["n_tok"], d=d)
            res["sets"][sname] = r
            del op
            torch.cuda.empty_cache() if dev.type == "cuda" else None
            p = f"{OUT}/sharp_merged_{rule}_{point}{a.tag}{'_' + a.trace if a.lanczos_m <= 0 else ''}{'_defl' if a.deflate else ''}.json"
            json.dump(res, open(p, "w"), indent=1)
            log(f"wrote {p} ({time.time() - tu:.0f} s into unit)")
            print(f"RESULT {rule} {point} set {sname}: lam1 {r['lanczos']['lam1'] if r['lanczos'] else None} "
                  f"trace ({a.trace}) {r[a.trace]['trace'] if r.get(a.trace) else None} "
                  f"resid {r['lanczos']['resid'] if r['lanczos'] and 'resid' in r['lanczos'] else None}", flush=True)
    log(f"done, {time.time() - t00:.0f} s")


if __name__ == "__main__":
    main()
