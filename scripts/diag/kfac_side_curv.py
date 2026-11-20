"""Per-side test of K-FAC's factorised curvature against the exact Gauss-Newton form, rank-1 factor probes.

For an adapted module (scaling s, factors A: r x d_in, B: d_out x r), a step on A alone, dA = u vᵀ (‖u‖ = ‖v‖ = 1),
moves the merged weight by s B u vᵀ; its exact GN curvature h(dA) = Δᵀ G Δ (token-mean, JVP on held-out sequences,
fp32, as branch_curvature.gn_quad) is compared with K-FAC's factorised prediction
    h_KFAC(dA) ∝ (uᵀ F_A u) (vᵀ Σ_x v),   F_A = Bᵀ S_out B (r x r),  Σ_x = S_in (d_in x d_in),
S_in = Σ x xᵀ, S_out = Σ δ δᵀ the sampled-label K-FAC factors over the 64 cached sequences (shared kfac/ eigs).
B factor mirrored: dB = v uᵀ (v ∈ R^{d_out}, u ∈ R^r), h_KFAC ∝ (vᵀ S_out v)(uᵀ F_B u), F_B = A S_in Aᵀ.
Tests per module and factor:
  r-side  v fixed at Σ's top / median / bottom eigvec, u over n_u eigvecs of F spanning its spectrum:
          Pearson(log h, log uᵀFu) and the OLS slope of log h on log uᵀFu (pooled over the 3 v after centring per v)
  d-side  u fixed at F's top / median eigvec, v over n_v eigvecs of Σ (log-spaced incl. the bottom):
          the same against log vᵀΣv, against the δ-weighted diagonal (dstats sxw / sdw) and the momentum-energy
          diagonal (column / row energies of the stored momentum), and the slope on the bottom half of the spectrum.
Usage: python scripts/diag/kfac_side_curv.py --modules 21,25 --out <json>
"""
import argparse
import json
import os
import time

import torch
from datasets import load_from_disk

from lora_playground.branch_curvature import make_logits_fn
from lora_playground.checkpoint import load_optimizer_payload
from lora_playground.cond_decomp import gn_terms
from lora_playground.data import PackingCollator
from lora_playground.training_kernel import build_peft_model
from lora_playground.utils import collect_lora_pairs_named

TYPES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
IN_GROUP = {"q_proj": "attn", "k_proj": "attn", "v_proj": "attn", "o_proj": "o", "gate_proj": "mlp", "up_proj": "mlp",
            "down_proj": "down"}
CKPT = "/mnt/ceph/users/nghosh/lora_ckpt/e15_cbs2_dimuon/r256_lr1e-3/ckpt_step1000"
SHARED = "/mnt/ceph/users/nghosh/dimuon_cond_shared/e15_r256_s1000"


def fit(x, y):
    """Pearson correlation and OLS slope of y on x (1-D float64)."""
    x, y = x - x.mean(), y - y.mean()
    return (x * y).sum().item() / (x.norm() * y.norm()).clamp_min(1e-30).item(), ((x * y).sum() / (x * x).sum()).item()


def h_exact_fn(bare, key, P, fac, ctx, ntok):
    """h(u, v): exact token-mean GN curvature of the factor step dA = u vᵀ (fac A) / dB = v uᵀ (fac B) by JVP."""
    def h(u, v):
        tang = torch.outer(u, v) if fac == "A" else torch.outer(v, u)
        acc = 0.0
        with torch.no_grad():
            for c in ctx:
                lg, dz = torch.func.jvp(make_logits_fn(bare, key, c), (P.detach(),), (tang,))
                acc += gn_terms(lg, dz).item()
        return acc / ntok
    return h


def centred_fit(rows, pred, group="u_idx", bottom_d=None):
    """Pearson / OLS slope of log h on log rows[pred], both centred within each `group` value; and on the probes with
    v_idx < bottom_d (the bottom half of the d-side spectrum) when bottom_d is given."""
    lh = torch.tensor([x["h"] for x in rows]).double().clamp_min(1e-30).log()
    lp = torch.tensor([x[pred] for x in rows]).double().clamp_min(1e-30).log()
    grp = torch.tensor([x[group] for x in rows])
    for g_ in grp.unique():
        m_ = grp == g_
        lh[m_] -= lh[m_].mean()
        lp[m_] -= lp[m_].mean()
    cr, sl = fit(lp, lh)
    out = dict(corr=cr, slope=sl)
    if bottom_d is not None:
        bot = torch.tensor([x["v_idx"] for x in rows]) < bottom_d
        out["corr_bottom_half"], out["slope_bottom_half"] = fit(lp[bot], lh[bot]) if bot.sum() > 2 else (None, None)
    return out


def d_side_test(h, F, lamS, VS, preds, n_v=12):
    """d-side probes: u fixed at F's top and median eigvec (F the r x r K-FAC factor of the other side), v over n_v
    log-spaced eigvecs of the dense d-side K-FAC factor S (ascending lamS / columns VS, incl. the bottom three).
    preds: name -> function(v) -> the predictor's quadratic form vᵀ M v. Returns (fits per predictor, probe rows)."""
    evF, UF = torch.linalg.eigh(0.5 * (F + F.T).double())
    UF = UF.float()
    r, d = UF.shape[0], VS.shape[0]
    vi = torch.unique(torch.logspace(0, torch.log10(torch.tensor(float(d))).item(), n_v).round().long() - 1)
    vi = torch.unique(torch.cat([vi, torch.tensor([0, 1, 2])])).clamp(0, d - 1)
    rows = []
    for uk in (r - 1, r // 2):
        for vj in vi.tolist():
            v = VS[:, vj]
            row = dict(u_idx=uk, v_idx=vj, h=h(UF[:, uk], v), uFu=evF[uk].item(), vSv=lamS[vj].item())
            row.update({nm: f(v) for nm, f in preds.items()})
            rows.append(row)
    return {nm: centred_fit(rows, nm, bottom_d=d // 2) for nm in ("vSv",) + tuple(preds)}, rows


def subspace_overlap(U, E):
    """Mean squared cosine ‖Uᵀ E‖_F² / k between orthonormal U (d x k) and E (d x k), and the median cosine of the
    principal angles; a random k-subspace of R^d gives k / d."""
    U, _ = torch.linalg.qr(U.double())
    s = torch.linalg.svdvals(U.T @ E.double())
    return dict(msq_cos=(s * s).sum().item() / E.shape[1], median_cos=s.median().item(),
                random=E.shape[1] / E.shape[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modules", required=True)
    ap.add_argument("--n_ctx", type=int, default=2)
    ap.add_argument("--n_u", type=int, default=12)
    ap.add_argument("--n_v", type=int, default=12)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    cmd = json.load(open(os.path.join(CKPT, "meta.json")))["cfg_snapshot"]["command"]
    get = lambda k: cmd.split(f"--{k} ")[1].split()[0]
    peft = build_peft_model(model_name=get("model_name"), training_mode="lora", target_modules="all-linear",
                            lora_r=int(get("lora_r")), lora_alpha=int(get("lora_alpha")), lora_dropout=0.0,
                            dtype=torch.bfloat16, attn_implementation="sdpa", use_liger=False, liger_flce=False,
                            gradient_checkpointing=False, compile_mode=None, device=dev, world_size=1, local_rank=0)
    bare = peft.bare_model
    bare.load_adapter(os.path.join(CKPT, "adapter"), adapter_name="default", is_trainable=False)
    bare.set_adapter("default")
    for p in bare.parameters():
        p.requires_grad_(False)
    bare.float()
    trip = collect_lora_pairs_named(bare, "default")
    pname = {id(p): nm for nm, p in bare.named_parameters()}
    st = load_optimizer_payload(CKPT)["pytorch_state"]["state"]
    dst = torch.load(os.path.join(SHARED, "dstats.pt"))
    # held-out contexts: the first n_ctx of dimuon_cond_onestep's joint contexts (same slice arithmetic)
    ds = load_from_disk(os.path.join(get("data_dir"), "train"))
    seqs = int(get("batch_size")) * int(get("grad_accum_steps"))
    start = min(5_000_000, len(ds) - ((64 + 4 + 1) * seqs + 16 + 64))
    coll = PackingCollator(seq_length=int(get("max_seq_length")), mask_dtype=torch.bfloat16)
    c0 = start + (64 + 4 + 1) * seqs
    ctx = [{k: v.to(dev) for k, v in coll([ds[c0 + j]]).items()} for j in range(a.n_ctx)]
    ntok = sum(int((c["labels"][:, 1:] != -100).sum()) for c in ctx)
    res = []
    for i in (int(x) for x in a.modules.split(",")):
        A, B, name = trip[i]
        L, typ = i // 7, TYPES[i % 7]
        assert typ in name and f"layers.{L}." in name, (i, name)
        ein = torch.load(os.path.join(SHARED, "kfac", f"in_{L}_{IN_GROUP[typ]}.pt"))
        eout = torch.load(os.path.join(SHARED, "kfac", f"out_{i}.pt"))
        lin, Vin = (ein["lam"] - 1e-4).clamp_min(0).to(dev), ein["V"].to(dev).float()
        lout, Vout = (eout["lam"] - 1e-4).clamp_min(0).to(dev), eout["V"].to(dev).float()
        Af, Bf = A.detach().float(), B.detach().float()
        Sin, Sout = (Vin * lin) @ Vin.T, (Vout * lout) @ Vout.T
        MA, MB = st[2 * i]["momentum"].to(dev).float(), st[2 * i + 1]["momentum"].to(dev).float()
        for fac in ("A", "B"):
            if fac == "A":
                F = Bf.T @ Sout @ Bf
                lamS, VS = lin, Vin
                dw = dst["sxw"][i].to(dev).float()
                de = MA.pow(2).sum(0)
                P = A
            else:
                F = Af @ Sin @ Af.T
                lamS, VS = lout, Vout
                dw = dst["sdw"][i].to(dev).float()
                de = MB.pow(2).sum(1)
                P = B
            evF, UF = torch.linalg.eigh(0.5 * (F + F.T).double())
            evF, UF = evF.float().clamp_min(0), UF.float()
            r, d = UF.shape[0], VS.shape[0]
            key = [pname[id(P)]]

            def h_exact(u, v):
                tang = torch.outer(u, v) if fac == "A" else torch.outer(v, u)
                acc = 0.0
                with torch.no_grad():
                    for c in ctx:
                        lg, dz = torch.func.jvp(make_logits_fn(bare, key, c), (P.detach(),), (tang,))
                        acc += gn_terms(lg, dz).item()
                return acc / ntok
            ui = torch.linspace(0, r - 1, a.n_u).round().long().unique()           # spread over F's spectrum
            vfix = [d - 1, d // 2, 0]                                            # Σ's top, median, bottom (eigh ascending)
            rr = []
            for vj in vfix:
                v = VS[:, vj]
                for uk in ui.tolist():
                    rr.append(dict(v_idx=vj, u_idx=uk, h=h_exact(UF[:, uk], v), uFu=evF[uk].item(), vSv=lamS[vj].item()))
            vi = torch.unique(torch.logspace(0, torch.log10(torch.tensor(float(d))).item(), a.n_v).round().long() - 1)
            vi = torch.unique(torch.cat([vi, torch.tensor([0, 1, 2])])).clamp(0, d - 1)
            dd = []
            for uk in (r - 1, r // 2):
                u = UF[:, uk]
                for vj in vi.tolist():
                    v = VS[:, vj]
                    dd.append(dict(u_idx=uk, v_idx=vj, h=h_exact(u, v), uFu=evF[uk].item(), vSv=lamS[vj].item(),
                                   v_dw=(v * v * dw).sum().item(), v_de=(v * v * de).sum().item()))
            # r-side: centre log h and log uFu within each fixed v, then pool
            lh = torch.tensor([x["h"] for x in rr]).double().clamp_min(1e-30).log()
            lu = torch.tensor([x["uFu"] for x in rr]).double().clamp_min(1e-30).log()
            grp = torch.tensor([x["v_idx"] for x in rr])
            for g_ in grp.unique():
                m_ = grp == g_
                lh[m_] -= lh[m_].mean()
                lu[m_] -= lu[m_].mean()
            r_corr, r_slope = fit(lu, lh)
            out_d = {}
            for pred in ("vSv", "v_dw", "v_de"):
                lh = torch.tensor([x["h"] for x in dd]).double().clamp_min(1e-30).log()
                lp = torch.tensor([x[pred] for x in dd]).double().clamp_min(1e-30).log()
                grp = torch.tensor([x["u_idx"] for x in dd])
                for g_ in grp.unique():
                    m_ = grp == g_
                    lh[m_] -= lh[m_].mean()
                    lp[m_] -= lp[m_].mean()
                cr, sl = fit(lp, lh)
                bot = torch.tensor([x["v_idx"] for x in dd]) < d // 2
                crb, slb = fit(lp[bot], lh[bot]) if bot.sum() > 2 else (None, None)
                out_d[pred] = dict(corr=cr, slope=sl, corr_bottom_half=crb, slope_bottom_half=slb)
            rec = dict(i=i, name=name, type=typ, factor=fac, r_side=dict(corr=r_corr, slope=r_slope), d_side=out_d,
                       r_probes=rr, d_probes=dd)
            res.append(rec)
            print(json.dumps({"event": "module", "i": i, "factor": fac, "r_side": rec["r_side"],
                              "d_side": {k: (round(v["corr"], 3), round(v["slope"], 3)) for k, v in out_d.items()},
                              "sec": time.time() - t0}), flush=True)
    json.dump(dict(args=vars(a), ntok=ntok, rows=res), open(a.out, "w"), indent=1)
    print(json.dumps({"event": "done", "sec": time.time() - t0}), flush=True)


if __name__ == "__main__":
    main()
