"""down_A first-order Gaussian–Hermite (average-Jacobian) metric test, held-out.

Notation (per token, layer L): x = MLP input (2048), g = W_g x, u = W_u x (both incl. LoRA), σ = SiLU, h = σ(g) ⊙ u
(8192), w = ‖B_dᵀδ‖² (squared grad of the down lora_A output). E_w[·] = Σ w (·) / Σ w over the block's tokens.
    μ = E_w[x], C = E_w[(x−μ)(x−μ)ᵀ], h̄ = E_w[h], α = E_w[u ⊙ σ'(g)], γ = E_w[σ(g)],
    J = Diag(α) W_g + Diag(γ) W_u   (the w-averaged Jacobian ∂h/∂x),
    K = E_w[(h−h̄)(x−μ)ᵀ]  (= J C exactly if x is Gaussian under E_w, by Stein's lemma).
Models (statistics from the fit block, D/R choice and rank-256 correction u_ from its truth T̃_f, scored
KL(T̃_score‖M) on the other block, downA_structure protocol):
    j1 = h̄h̄ᵀ + J C Jᵀ + diag completion to diag E_w[hhᵀ];  j2 = j1 without h̄h̄ᵀ;  j3 = j1 with α = 0;
    j4 = j1 with C -> diag + rank-256 (structure_kl.lowrank);  jls = j1 with J -> K C⁻¹ (least-squares Jacobian).

Subcommands
  gather  (GPU, model) per row block (offsets of the q2 gathers): Σw, Σw x, Σw xxᵀ, Σw h, Σw h², Σw u σ'(g),
          Σw σ(g), Σw h xᵀ for each layer.
  score   one layer: KL table, Gaussianity check ‖K − J C‖/‖K‖, diag(T)-whitened KL split (λ<1 vs λ>1).
"""
import argparse
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from downA_structure import ACC, kl_fit_choose, load_blocks, pair_index, u_correct  # noqa: E402
from mlp_wide_structure import _mm  # noqa: E402
from structure_kl import damp, logdet, lowrank  # noqa: E402
from mlp_wide_structure import corr_cal  # noqa: E402

GDIR = "/mnt/ceph/users/nghosh/downA_structure"
CKPT = ("/mnt/ceph/users/nghosh/lora_ckpt/mfro_lowrank_wsd50_onesided_k256_llama32_openmath_r256_b128/"
        "task_1/ckpt_step1125")
OFFSETS = {"A": 300000, "B": 304096}       # the q2 gathers' row blocks (one inside each dside_kl_fit block)
D_, P_ = 8192, 2048


def cmd_gather(a):
    import torch.nn.functional as F

    from dside_kl_fit import draw_loader, load_frozen
    from metric_vs_truth import _NoStep
    from lora_playground.training_kernel import run_one_train_step

    t0 = time.time()
    dev = torch.device("cuda")
    layers = [int(x) for x in a.layers.split(",")]
    fz = load_frozen(a.ckpt, layers, dev)
    ra, bare, model, opt = fz["ra"], fz["bare"], fz["model"], fz["opt"]
    del fz["ck"]
    assert ra.lora_dropout == 0.0
    mods = dict(bare.named_modules())
    wrap = lambda L, m: next(v for k, v in mods.items() if k.endswith(f"layers.{L}.mlp.{m}"))
    pair_of = {id(A): (A, B) for A, B in opt.pairs}
    W = {}
    for L in layers:
        for m in ("gate", "up"):
            w_ = wrap(L, f"{m}_proj")
            Aw, Bw = pair_of[id(w_.lora_A["default"].weight)]
            W[(L, m)] = (w_.base_layer.weight.detach().float() + float(w_.scaling["default"])
                         * (Bw.detach().float() @ Aw.detach().float())).cpu()
    lora = [p for A_, B_ in opt.pairs for p in (A_, B_)]
    nostep = _NoStep(lora)
    f64 = dict(device=dev, dtype=torch.float64)
    for fold in a.folds.split(","):
        acc, st, handles, chk = {}, {}, [], {}
        for L in layers:
            acc[L] = dict(sw=torch.zeros((), **f64), n=0, x=torch.zeros(P_, **f64), xx=torch.zeros(P_, P_, **f64),
                          h=torch.zeros(D_, **f64), h2=torch.zeros(D_, **f64), a=torch.zeros(D_, **f64),
                          c=torch.zeros(D_, **f64), hx=torch.zeros(D_, P_, **f64))
            st[L] = {}

            def fg(m, inp, out, L=L):
                st[L]["g"] = out.detach().reshape(-1, out.shape[-1]).float()

            def fu(m, inp, out, L=L):
                st[L]["x"] = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
                st[L]["u"] = out.detach().reshape(-1, out.shape[-1]).float()

            def fA(m, inp, out, L=L):
                st[L]["h"] = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()

                def bA(gr, L=L):
                    S_, A_ = st[L], acc[L]
                    w = gr.detach().reshape(-1, gr.shape[-1]).float().square().sum(1)
                    x, g, u, h = S_["x"], S_["g"], S_["u"], S_["h"]
                    sg = torch.sigmoid(g)
                    phi = g * sg
                    dphi = sg * (1 + g * (1 - sg))
                    if L not in chk:
                        chk[L] = ((h - phi * u).norm() / h.norm()).item()
                    hw = h * w[:, None]
                    A_["sw"] += w.double().sum()
                    A_["n"] += x.shape[0]
                    A_["x"] += (x * w[:, None]).double().sum(0)
                    A_["xx"] += _mm((x * w[:, None]).T, x)
                    A_["h"] += hw.double().sum(0)
                    A_["h2"] += (hw * h).double().sum(0)
                    A_["a"] += (u * dphi * w[:, None]).double().sum(0)
                    A_["c"] += (phi * w[:, None]).double().sum(0)
                    A_["hx"] += _mm(hw.T, x)
                out.register_hook(bA)
            handles += [wrap(L, "gate_proj").register_forward_hook(fg), wrap(L, "up_proj").register_forward_hook(fu),
                        wrap(L, "down_proj").lora_A["default"].register_forward_hook(fA)]
        dl, start = draw_loader(ra, a.n_draws, OFFSETS[fold])
        it = iter(dl)
        model.train()
        for n in range(a.n_draws):
            _, _, it, _ = run_one_train_step(model, nostep, it, dl, grad_accum_steps=ra.grad_accum_steps,
                                             max_grad_norm=None, device=dev)
            print(json.dumps({"event": "draw", "fold": fold, "n": n + 1, "h_check": chk,
                              "sec": round(time.time() - t0, 1)}), flush=True)
        for hd in handles:
            hd.remove()
        for L in layers:
            pay = dict(meta=dict(layer=L, fold=fold, data_start=start, n_draws=a.n_draws, ckpt=a.ckpt,
                                 rows=a.n_draws * ra.batch_size * ra.grad_accum_steps, h_check=chk[L],
                                 delta=float(ra.precond_delta)),
                       W_gate=W[(L, "gate")], W_up=W[(L, "up")],
                       acc={k: (v.cpu() if torch.is_tensor(v) else v) for k, v in acc[L].items()})
            torch.save(pay, f"{a.out_dir}/jac_gather_L{L}_f{fold}.pt")
        del acc
        torch.cuda.empty_cache()
    print(json.dumps({"event": "done", "sec": round(time.time() - t0, 1)}), flush=True)


def stats(pay, dev):
    A = pay["acc"]
    sw = A["sw"].item()
    E = lambda k: A[k].to(dev) / sw
    mu, hb = E("x"), E("h")
    C = E("xx") - mu[:, None] * mu[None, :]
    K = E("hx") - hb[:, None] * mu[None, :]
    return dict(mu=mu, C=0.5 * (C + C.T), hb=hb, h2=E("h2"), al=E("a"), ga=E("c"), K=K,
                Wg=pay["W_gate"].to(dev).double(), Wu=pay["W_up"].to(dev).double())


def diag_complete(X, h2):
    """X + diag(max(diag E_w[hhᵀ] − diag X, floor)); floor keeps X + diag PD when the linear part overshoots."""
    gap = h2 - X.diagonal()
    floor = 1e-6 * h2.mean()
    return X + torch.diag(gap.clamp_min(floor)), (gap < 0).double().mean().item()


J_GRID = [0.0] + [10.0 ** (e / 2) for e in range(-16, 1)]


def j_curve(M0, Hf, Hs):
    """J(M) = log det M + d·log(tr(M⁻¹H)/d) (−2 log-lik per row at the best scale; ½ΔJ = ΔKL) on the UNDAMPED
    truths, for M = M0/λ_max(M0) + δI over J_GRID; δ picked on the fit half Hf. Returns (Jf, Js, δ, M)."""
    lam, V = torch.linalg.eigh(0.5 * (M0 + M0.T))
    lam = lam / lam.max()
    hf = ((V.T @ Hf) * V.T).sum(1)
    hs = ((V.T @ Hs) * V.T).sum(1)
    d = lam.numel()
    best = None
    for dl in J_GRID:
        e = lam + dl
        if e.min() <= 0:
            continue
        ld = e.log().sum().item()
        jf = ld + d * math.log((hf / e).sum().item() / d)
        if best is None or jf < best[0]:
            best = (jf, ld + d * math.log((hs / e).sum().item() / d), dl)
    M = (V * (lam + best[2])) @ V.T
    return best[0], best[1], best[2], M


def phi_split(lam):
    ph = lam - 1 - lam.log()
    lo = ph[lam < 1].sum().item()
    hi = ph[lam >= 1].sum().item()
    return dict(kl=0.5 * (lo + hi), frac_lt1=lo / (lo + hi), frac_gt1=hi / (lo + hi),
                n_lt1=int((lam < 1).sum().item()))


def cmd_score(a):
    from head_tail import kl_best_scale
    from metric_vs_truth import used_dense
    from mlp_wide_structure import truth_block
    from dside_kl_fit import ustat_T
    dev = torch.device("cuda")
    t0 = time.time()
    L = a.layer
    q2 = [torch.load(f"{GDIR}/q2_gather_L{L}_f{f}.pt", weights_only=False, mmap=True) for f in "AB"]
    delta = q2[0]["meta"]["delta"]
    Nys = used_dense(*(x.to(dev).double() for x in q2[0]["extra"]["used_down_A"]))
    if L == 15:
        Tof = lambda p: ustat_T(p["acc"]["H"].to(dev).double(), p["acc"]["S"].to(dev).double(), p["acc"]["M"],
                                p["meta"]["accum"], p["meta"]["lora_r"])
        truths = [lambda j=j: Tof(q2[j]) for j in (0, 1)]          # fold j: fit = row block j
        fit_of = {"A": 0, "B": 1}
    else:
        ps = load_blocks(ACC)
        i = pair_index(ps[0]["meta"], L)
        span = lambda p: (p["meta"]["data_start"], p["meta"]["data_start"] + p["meta"]["N"] * p["meta"]["rows_per_draw"])
        truths = [lambda j=j: truth_block(ps[j], i, "A", dev) for j in (0, 1)]
        fit_of = {f: next(j for j, p in enumerate(ps) if span(p)[0] <= OFFSETS[f] < span(p)[1]) for f in "AB"}
    assert sorted(fit_of.values()) == [0, 1], fit_of
    res = {"layer": L, "folds": [], "stored": {}}
    for f in "AB":
        pf = fit_of[f]
        Hf, Hs = (0.5 * (X + X.T) for X in (truths[pf](), truths[1 - pf]()))     # UNDAMPED truths
        Tf, Ts = damp(Hf, delta), damp(Hs, delta)
        ldf, lds = logdet(Tf), logdet(Ts)
        sc = lambda M: kl_best_scale(Ts, M, lds)
        pay = torch.load(f"{a.gdir}/jac_gather_L{L}_f{f}.pt", weights_only=False, mmap=True)
        s = stats(pay, dev)
        C, Wg, Wu, al, ga, hb, K = s["C"], s["Wg"], s["Wu"], s["al"], s["ga"], s["hb"], s["K"]
        J = al[:, None] * Wg + ga[:, None] * Wu
        J3 = ga[:, None] * Wu
        JC = J @ C
        # Gaussianity / Stein check: K = E_w[(h−h̄)(x−μ)ᵀ] vs J C; also in C-whitened x coordinates
        lc, Vc = torch.linalg.eigh(C)
        Cih = (Vc * lc.clamp_min(1e-12 * lc.max()).rsqrt()) @ Vc.T
        R = K - JC
        gauss = dict(rel_F=(R.norm() / K.norm()).item(), rel_F_whitened=((R @ Cih).norm() / (K @ Cih).norm()).item(),
                     cos_K_JC=((K * JC).sum() / (K.norm() * JC.norm())).item(),
                     cov_h_trace=(s["h2"] - hb ** 2).sum().item(),
                     lin_trace_JCJ=(JC * J).sum().item(),
                     lin_trace_KCiK=((K @ Cih).square().sum()).item(),
                     h_check=pay["meta"]["h_check"])
        Jls = K @ (Vc * (1 / lc.clamp_min(1e-12 * lc.max()))) @ Vc.T
        Cr = C + 1e-10 * C.diagonal().mean() * torch.eye(P_, dtype=C.dtype, device=dev)
        try:
            C4 = lowrank(Cr, 256)
        except torch.linalg.LinAlgError:     # cusolver syevd non-convergence: LAPACK on CPU
            C4 = lowrank(Cr.cpu(), 256).to(dev)
        hh = hb[:, None] * hb[None, :]
        base = {"j1": (J @ C @ J.T, True), "j2": (J @ C @ J.T, False), "j3": (J3 @ C @ J3.T, True),
                "j4": (J @ C4 @ J.T, True), "jls": (Jls @ C @ Jls.T, True)}
        Uf, Sf, _ = torch.linalg.svd(K @ Cih, full_matrices=False)        # K C^-1/2 = the LS-regression factor
        for kr in (256, 512):
            Fk = Uf[:, :kr] * Sf[:kr]
            base[f"jls_r{kr}"] = (Fk @ Fk.T, True)
        del Uf, Sf
        jres = {}
        jcur = lambda M0: j_curve(M0, Hf, Hs)

        def jpick(bases):
            best = None
            for nm, M0 in bases:
                t = jcur(M0)
                if best is None or t[0] < best[0]:
                    best = t + (nm,)
            return dict(Jf=best[0], Js=best[1], delta=best[2], base=best[4]), best[3]

        Dn_, Un_, Kn_ = (x.to(dev).double() for x in q2[0]["extra"]["used_down_A"])
        D0 = (Dn_ - delta).clamp_min(0)
        nb = [(f"relD{dn:g}", used_dense(D0 + dn * D0.max(), Un_, Kn_)) for dn in [10.0 ** e for e in range(-8, 1)]]
        jres["nys"], _ = jpick(nb + [("stored", Nys)])
        del nb
        jres["Tfit"], _ = jpick([("Tf", Hf)])
        jres["diagT"], _ = jpick([("diag", torch.diag(Hf.diagonal()))])
        for k in (256, 384, 512):
            jres[f"orc{k}"], _ = jpick([("orc", lowrank(damp(Hf, 1e-6), k))])
        for nm, (X, use_hb) in base.items():
            X = 0.5 * (X + X.T) + (hh if use_hb else 0)
            X, _ = diag_complete(X, s["h2"])
            jres[nm], Mb = jpick([("raw", X), ("D", corr_cal(X, Hf.diagonal().clamp_min(1e-30 * Hf.diagonal().max())))])
            try:
                jres[f"u_{nm}"], _ = jpick([("u", u_correct(damp(Hf, max(jres[nm]["delta"], 1e-8)), Mb))])
            except torch.linalg.LinAlgError:
                jres[f"u_{nm}"] = dict(Jf=float("inf"), Js=float("inf"), delta=None, base=None)
            del Mb
            torch.cuda.empty_cache()
            print(json.dumps({"L": L, "fold": f, "J": nm, "halfdJ_vs_nys": round(0.5 * (jres[nm]["Js"] - jres["nys"]["Js"]), 1),
                              "u_halfdJ_vs_nys": round(0.5 * (jres[f"u_{nm}"]["Js"] - jres["nys"]["Js"]), 1),
                              "sec": round(time.time() - t0, 1)}), flush=True)
        kl, how, neg = {"nys": sc(Nys), "nys_d": sc(damp(Nys, delta)), "Tfit": sc(Tf),
                        "diagT": sc(torch.diag(Tf.diagonal()))}, {}, {}
        for nm, (X, use_hb) in base.items():
            X = 0.5 * (X + X.T) + (hh if use_hb else 0)
            X, neg[nm] = diag_complete(X, s["h2"])
            Mx, how[nm] = kl_fit_choose(Tf, ldf, X, delta)
            if Mx is None:
                kl[nm] = kl[f"u_{nm}"] = float("inf")
                continue
            try:
                kl[nm] = sc(Mx)
                kl[f"u_{nm}"] = sc(u_correct(Tf, Mx))
            except torch.linalg.LinAlgError:
                kl.setdefault(nm, float("inf"))
                kl[f"u_{nm}"] = float("inf")
            print(json.dumps({"L": L, "fold": f, nm: round(kl[nm], 1), "u": round(kl[f"u_{nm}"], 1), "how": how[nm],
                              "neg_gap_frac": round(neg[nm], 4), "sec": round(time.time() - t0, 1)}), flush=True)
            del Mx, X
            torch.cuda.empty_cache()
        # diag(T̃_f)-whitened spectrum split, and the Nystrom residual (relative eigenvalues at best scale)
        q = Tf.diagonal().rsqrt()
        spl = {"diag": phi_split(torch.linalg.eigvalsh(q[:, None] * Tf * q[None, :]).clamp_min(1e-300))}
        for nm, Nm in (("nys", Nys), ("nys_d", damp(Nys, delta))):
            Lc = torch.linalg.cholesky(0.5 * (Nm + Nm.T))
            Y = torch.linalg.solve_triangular(Lc, Tf, upper=False)
            lam = torch.linalg.eigvalsh(torch.linalg.solve_triangular(Lc, Y.T, upper=False)).clamp_min(1e-300)
            spl[nm] = phi_split(lam / lam.mean())
        st = dict(alpha_q=al.float().quantile(torch.tensor([0.01, 0.5, 0.99], device=dev)).tolist(),
                  gamma_q=ga.float().quantile(torch.tensor([0.01, 0.5, 0.99], device=dev)).tolist(),
                  hbar2_over_h2=(hb.square().sum() / s["h2"].sum()).item(),
                  rows=pay["meta"]["rows"], data_start=pay["meta"]["data_start"])
        res["folds"].append(dict(gather=f, fit=pf, J=jres, kl=kl, how=how, neg_gap_frac=neg, gauss=gauss, split=spl, stats=st))
        print(json.dumps({"L": L, "fold": f, "gauss": gauss, "split": spl, "stats": st,
                          "kl": {k: round(v, 1) for k, v in kl.items()}, "sec": round(time.time() - t0, 1)}), flush=True)
        del Tf, Ts, J, J3, JC, K, R, Jls, C4, hh, s, base
        torch.cuda.empty_cache()
    res["kl"] = {k: sum(fo["kl"][k] for fo in res["folds"]) / 2 for k in res["folds"][0]["kl"]}
    res["halfdJ_vs_nys"] = {k: sum(0.5 * (fo["J"][k]["Js"] - fo["J"]["nys"]["Js"]) for fo in res["folds"]) / 2
                            for k in res["folds"][0]["J"]}
    res["ratio_nys"] = {k: v / res["kl"]["nys"] for k, v in res["kl"].items()}
    res["ratio_nys_d"] = {k: v / res["kl"]["nys_d"] for k, v in res["kl"].items()}
    res["stored"] = {"j1": 4 * D_ + P_ + P_ * (P_ + 1) // 2, "j4": 4 * D_ + P_ + P_ + 256 * P_,
                     "u_extra": 256 * D_ + D_, "nys": D_ + 256 * D_}
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({"event": "done", "ratio_nys": {k: round(v, 3) for k, v in res["ratio_nys"].items()},
                      "ratio_nys_d": {k: round(v, 3) for k, v in res["ratio_nys_d"].items()}}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("gather")
    p.add_argument("--ckpt", default=CKPT)
    p.add_argument("--layers", default="3,11,15")
    p.add_argument("--folds", default="A,B")
    p.add_argument("--n_draws", type=int, default=16)
    p.add_argument("--out_dir", default=GDIR)
    p = sub.add_parser("score")
    p.add_argument("--layer", type=int, required=True)
    p.add_argument("--gdir", default=GDIR)
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"gather": cmd_gather, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
