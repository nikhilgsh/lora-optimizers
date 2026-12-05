"""up_B: does a δ-energy-weighted (or supervised-only) gate statistic fix the SwiGLU product model K ⊙ Φ?

Notation (per token t, layer L): δ = ∂L/∂(down_proj output) (2048), a = W_dᵀ δ (8192; W_d = W_down incl. its LoRA
delta), φ = SiLU(gate_proj(x)) (8192), δu = ∂L/∂u = a ⊙ φ, w_t = ‖a_t‖², m_t = 1 if token t has a target
(labels[t+1] ≠ -100, "supervised"), else 0 ("masked"). K = W_dᵀ S_δ W_d, S_δ = E[δδᵀ] (all tokens); K_r = W_dᵀ S_r W_d
with S_r = the stored down_B Nystrom metric (the deployable reuse form).

Gate statistics (8192²):
  Φ    = E[φφᵀ]                              (all tokens; the c_u model)
  Φ_δ  = E[w φφᵀ] / E[w]                      (δ-energy weighted; exact if the direction of a is independent of (‖a‖, φ))
  Φ_s  = E[φφᵀ | m = 1]                       (supervised tokens only)
  rank-1 forms: R_eig(Φ) = λ₁v₁v₁ᵀ + diag(Φ − λ₁v₁v₁ᵀ)₊ (top eigenpair);  R_mu(Φ, μ) = μμᵀ + diag(Φ − μμᵀ)₊ with
                μ_δ = E[w φ]/E[w], μ_s = E[φ | m = 1].
Models: c_u = K⊙Φ; dw = K⊙Φ_δ; sup = K⊙Φ_s; mix2 = π_s K_s⊙Φ_s + π_m K_m⊙Φ_m (per-group S_δ and Φ, groups = m);
  c_m1_reuse = K_r⊙R_eig(Φ); dw_m1_reuse = K_r⊙R_eig(Φ_δ); dw_mu_reuse = K_r⊙R_mu(Φ_δ, μ_δ); sup_m1_reuse, sup_mu_reuse
  likewise with Φ_s; u_<m> = m + rank-256 KL-mass correction fit on T̃_fit in m-whitened coordinates.

Subcommands
  gather  (GPU) one pass over rows [offset, offset + 128·n_draws) hooking every layer's MLP: Σ φφᵀ, Σ_{m=1} φφᵀ,
          Σ w φφᵀ (8192²), Σ δδᵀ, Σ_{m=1} δδᵀ (2048²), Σ φ, Σ_{m=1} φ, Σ w φ, counts and Σ w. Checks: δu = φ ⊙ a on the
          first microbatch; max |δ| over masked tokens at the last layer (0 when the mask is aligned).
  score   held-out fold 0 as score_ladder (scripts/diag/mlp_wide_structure.py): statistics on rows 320000-323071 (=
          depth blocks d0-d2, the ladder rows), D/R choice on T̃_fit (d0-d2), KL(T̃_score‖M) at best scale against
          T̃_score (d3-d5). d2 = E[δu δuᵀ] from the ladder gathers of the same rows.
  tables  results/mlp_dweight/summary.txt from the score jsons.
"""
import argparse
import glob
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from mlp_wide_structure import _depth_T, _mm, base_plus_rank, phi_compressed, whiten_curve  # noqa: E402
from structure_kl import damp, logdet  # noqa: E402

G_DIR = "/mnt/ceph/users/nghosh/mlp_wide_structure"
D_DIR = "/mnt/ceph/users/nghosh/mlp_dweight"
OUT = "results/mlp_dweight"
BIG = ("PP", "PPs", "PPw")
SMALL = ("Sd", "Sds")
VEC = ("mu", "mus", "muw")


def new_acc(dev, d=8192, p=2048):
    A = {k: torch.zeros(d, d, device=dev) for k in BIG}
    A.update({k: torch.zeros(p, p, device=dev) for k in SMALL})
    A.update({k: torch.zeros(d, device=dev, dtype=torch.float64) for k in VEC})
    A.update(n=0, ns=0, sw=0.0, sws=0.0)
    return A


def accumulate(A, phi, delta, Wd, sup, du=None):
    """phi: (T, d), delta: (T, p), Wd: (p, d) effective W_down, sup: (T,) bool, du: (T, d) ∂L/∂u (only when A holds
    "UU" = Σ δu δuᵀ, the token-exact d2). Returns a = δ W_d (T, d)."""
    a = _mm(delta, Wd)
    if "UU" in A:
        A["UU"].add_(_mm(du.T, du))
    w = a.square().sum(1)
    ps, ds = phi[sup], delta[sup]
    A["PP"].add_(_mm(phi.T, phi)); A["PPs"].add_(_mm(ps.T, ps)); A["PPw"].add_(_mm((phi * w[:, None]).T, phi))
    A["Sd"].add_(_mm(delta.T, delta)); A["Sds"].add_(_mm(ds.T, ds))
    A["mu"] += phi.double().sum(0); A["mus"] += ps.double().sum(0); A["muw"] += (phi * w[:, None]).double().sum(0)
    A["n"] += phi.shape[0]; A["ns"] += int(sup.sum().item())
    A["sw"] += w.double().sum().item(); A["sws"] += w[sup].double().sum().item()
    return a


def rank1_mean(Phi, mu):
    """μμᵀ + diag(Φ − μμᵀ)₊."""
    return mu[:, None] * mu[None, :] + torch.diag((Phi.diagonal() - mu.square()).clamp_min(0))


def build_models(st, Wd, Sr):
    """Unscored model matrices from pooled sums st (keys of new_acc), Wd (p, d), Sr (p, p) reuse S_δ."""
    st = {k: (v.double() if torch.is_tensor(v) else v) for k, v in st.items()}
    Wd, Sr = Wd.double(), Sr.double()
    n, ns = st["n"], st["ns"]
    nm = n - ns
    K = Wd.T @ (st["Sd"] / n) @ Wd
    Kr = Wd.T @ Sr @ Wd
    Phi, Phis, Phiw = st["PP"] / n, st["PPs"] / ns, st["PPw"] / st["sw"]
    mus, muw = st["mus"] / ns, st["muw"] / st["sw"]
    P = {"c_u": K * Phi, "dw": K * Phiw, "sup": K * Phis}
    Ks = Wd.T @ (st["Sds"] / ns) @ Wd
    mix = (ns / n) * Ks * Phis
    if nm > 0:
        Km = Wd.T @ ((st["Sd"] - st["Sds"]) / nm) @ Wd
        mix = mix + (nm / n) * Km * ((st["PP"] - st["PPs"]) / nm)
    P["mix2"] = mix
    P["c_m1_reuse"] = Kr * phi_compressed(Phi, 1)
    P["dw_m1_reuse"] = Kr * phi_compressed(Phiw, 1)
    P["dw_mu_reuse"] = Kr * rank1_mean(Phiw, muw)
    P["dw_mu"] = K * rank1_mean(Phiw, muw)
    P["sup_m1_reuse"] = Kr * phi_compressed(Phis, 1)
    P["sup_mu_reuse"] = Kr * rank1_mean(Phis, mus)
    rel = lambda X, Y: ((X / X.diagonal().sum() - Y / Y.diagonal().sum()).norm()
                        / (Y / Y.diagonal().sum()).norm()).item()
    diag = dict(masked_frac=nm / n, w_masked_frac=(st["sw"] - st["sws"]) / st["sw"],
                sd_masked_frac=1 - (st["Sds"].diagonal().sum() / st["Sd"].diagonal().sum()).item(),
                rel_Phiw_Phi=rel(Phiw, Phi), rel_Phis_Phi=rel(Phis, Phi), rel_Phiw_Phis=rel(Phiw, Phis))
    return P, diag


U_OF = ("c_u", "dw", "sup", "mix2", "c_m1_reuse", "dw_m1_reuse", "dw_mu_reuse", "sup_m1_reuse", "sup_mu_reuse",
        "sk_dw", "sk_dw_reuse")
SK_ITERS = (3, 10, 30, 100, 500)
SK_BOX = 30.0          # d / d_matched bounded to [1/30, 30], as score_depth's dfit (DFIT_BOX)


def sinkhorn_fit(Tf, X, iters=SK_ITERS, box=SK_BOX):
    """KL-optimal diagonal rescaling D X D toward Tf (nlalib.spd.gaussian_kl_diag_rescale: balancing q ⊙ (G q) = c,
    G = X⁻¹ ⊙ Tf, q = 1/d). With X = K ⊙ (μμᵀ + Diag(r)) the result is Diag(dμ) K Diag(dμ) + Diag(d² r ⊙ diag K), i.e.
    the KL-optimal rank-1 Φ (diag tied). Returns (M, {iters: in-sample KL}, fraction of d at the box)."""
    from nlalib.spd import gaussian_kl_diag_rescale
    X = 0.5 * (X + X.T)
    X = X + 1e-6 * X.diagonal().mean() * torch.eye(X.shape[0], dtype=X.dtype, device=X.device)
    trace = {}
    for it in iters:
        d, k = gaussian_kl_diag_rescale(Tf, X, iters=it, max_ratio=box)
        trace[it] = k
    d0 = X.diagonal().rsqrt() * Tf.diagonal().sqrt()
    r = d / d0
    at_box = ((r > box * (1 - 1e-6)) | (r < (1 + 1e-6) / box)).double().mean().item()
    return d[:, None] * X * d[None, :], trace, at_box


def cmd_gather(a):
    import torch.nn.functional as F

    from dside_kl_fit import draw_loader, load_frozen
    from metric_vs_truth import _NoStep
    from lora_playground.training_kernel import run_one_train_step

    t0 = time.time()
    dev = torch.device("cuda")
    layers = [int(x) for x in a.layers.split(",")] if a.layers else list(range(a.n_layers))
    fz = load_frozen(a.ckpt, layers, dev)
    ra, bare, model, opt = fz["ra"], fz["bare"], fz["model"], fz["opt"]
    del fz["ck"]
    mods = dict(bare.named_modules())
    wrap = lambda L, m: next(v for k, v in mods.items() if k.endswith(f"layers.{L}.mlp.{m}"))
    pair_of = {id(A): (A, B) for A, B in opt.pairs}
    Wd, acc, st, cur = {}, {}, {}, {}
    for L in layers:
        dn = wrap(L, "down_proj")
        A2, B2 = pair_of[id(dn.lora_A["default"].weight)]
        Wd[L] = dn.base_layer.weight.detach().float() + float(dn.scaling["default"]) * (B2.detach().float()
                                                                                         @ A2.detach().float())
        p_, d_ = Wd[L].shape                       # Llama-3.2-1B 2048 x 8192, Qwen2.5-1.5B 1536 x 8960
        acc[L] = new_acc(dev, d=d_, p=p_)
        if a.uu:
            acc[L]["UU"] = torch.zeros(d_, d_, device=dev)
        st[L] = {}

    def pre(m, args, kwargs):
        lab = kwargs["labels"]
        tg = torch.full_like(lab, -100)
        tg[:, :-1] = lab[:, 1:]
        cur["sup"] = tg.reshape(-1) >= 0

    handles = [model.register_forward_pre_hook(pre, with_kwargs=True)]
    for L in layers:
        g, u, dn = wrap(L, "gate_proj"), wrap(L, "up_proj"), wrap(L, "down_proj")

        def fg(m, inp, out, L=L):
            st[L]["phi"] = F.silu(out.detach().reshape(-1, out.shape[-1]).float())

        def fd(m, inp, out, L=L):
            def bd(gr, L=L):
                st[L]["delta"] = gr.detach().reshape(-1, gr.shape[-1]).float()
            out.register_hook(bd)

        def fu(m, inp, out, L=L):
            def bu(gr, L=L):
                d_, phi, sup = st[L]["delta"], st[L]["phi"], cur["sup"]
                du = gr.detach().reshape(-1, gr.shape[-1]).float()
                av = accumulate(acc[L], phi, d_, Wd[L], sup, du)
                if "chk" not in cur and L == layers[0]:
                    cur["chk"] = ((du - phi * av).norm() / du.norm()).item()
                if L == layers[-1]:
                    mx = d_[~sup].abs().max().item() if (~sup).any() else 0.0
                    cur["masked_delta_max"] = max(cur.get("masked_delta_max", 0.0), mx)
                    cur["delta_max"] = max(cur.get("delta_max", 0.0), d_.abs().max().item())
            out.register_hook(bu)
        handles += [g.register_forward_hook(fg), dn.register_forward_hook(fd), u.register_forward_hook(fu)]
    lora = [p for A_, B_ in opt.pairs for p in (A_, B_)]
    nostep = _NoStep(lora)
    dl, start = draw_loader(ra, a.n_draws, a.data_offset)
    it = iter(dl)
    model.train()
    for n in range(a.n_draws):
        _, _, it, _ = run_one_train_step(model, nostep, it, dl, grad_accum_steps=ra.grad_accum_steps,
                                         max_grad_norm=None, device=dev)
        if n == 0:
            print(json.dumps({"event": "check", "du_identity_rel": cur.get("chk"),
                              "masked_delta_max_lastL": cur.get("masked_delta_max"), "delta_max_lastL": cur.get("delta_max"),
                              "sec": time.time() - t0}), flush=True)
            assert cur["chk"] < 2e-2, cur["chk"]
        print(json.dumps({"event": "draw", "n": n + 1, "sec": round(time.time() - t0, 1)}), flush=True)
    for h in handles:
        h.remove()
    meta = dict(data_start=start, n_draws=a.n_draws, rows=a.n_draws * ra.batch_size * ra.grad_accum_steps,
                du_identity_rel=cur.get("chk"), masked_delta_max_lastL=cur.get("masked_delta_max"),
                delta_max_lastL=cur.get("delta_max"), ckpt=a.ckpt, layers=layers)
    pay = dict(meta=meta, W={f"{L}|W_down": Wd[L].cpu() for L in layers}, acc={f"{L}|{k}": (v.cpu() if torch.is_tensor(v) else v)
                               for L in layers for k, v in acc[L].items()})
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    torch.save(pay, a.out + ".tmp")
    os.replace(a.out + ".tmp", a.out)
    print(json.dumps({"event": "done", "out": a.out, "meta": meta, "sec": time.time() - t0}), flush=True)


def score_models(P, nys, Tf, Ts, delta):
    """Score the unscored models P (consumed) against the held-out truth: Sinkhorn sk_dw / sk_dw_reuse fitted on Tf,
    every other model takes the better on Tf of D (truth-diagonal calibrated) and R (damped raw); KL(Ts‖cM) at best c;
    u_<m> = m + rank-256 KL-mass correction fitted on Tf. Returns (kl, how, sinkhorn info)."""
    from head_tail import kl_best_scale

    ldf, lds = logdet(Tf), logdet(Ts)

    def best(X):
        X = 0.5 * (X + X.T)
        cand = {"D": corr_cal(X, Tf.diagonal()), "R": damp(X, delta)}
        kk = {}
        for h, M in cand.items():
            try:
                kk[h] = kl_best_scale(Tf, M, ldf)
            except torch.linalg.LinAlgError:
                kk[h] = float("inf")
        h = min(kk, key=kk.get)
        return cand[h], h

    M = {"nys": nys}
    how, sk = {}, {}
    for nm, src in (("sk_dw", "dw_mu"), ("sk_dw_reuse", "dw_mu_reuse")):
        M[nm], tr, ab = sinkhorn_fit(Tf, P[src])
        sk[nm] = dict(trace=tr, at_box=ab)
    for nm in list(P):
        M[nm], how[nm] = best(P.pop(nm))
    torch.cuda.empty_cache()
    kl = {nm: kl_best_scale(Ts, Mx, lds) for nm, Mx in M.items()}
    kl["Tfit"] = kl_best_scale(Ts, Tf, lds)
    for nm in U_OF:
        try:
            _, lam, V, Lc = whiten_curve(Tf, M[nm], (256,))
            Mu = base_plus_rank(lam, V, Lc, 256)
            del lam, V, Lc
            kl[f"u_{nm}"] = kl_best_scale(Ts, Mu, lds)
            del Mu
        except (AssertionError, torch.linalg.LinAlgError):
            kl[f"u_{nm}"] = float("inf")
        torch.cuda.empty_cache()
    return kl, how, sk


def cmd_score_ho(a):
    """Two-fold held-out on the dside_kl_fit protocol of mlp_wide_structure score --part ho (TABLE D of
    results/qwen_robustness/summary.txt): statistics from the dweight gather lying inside dside block f, truth T̃_fit =
    block f, scored against T̃_score = the other block; same models and scoring as cmd_score. Optional --ws_gather adds
    TABLE D's 'c' = (W_dᵀ E[wu δδᵀ] W_d) ⊙ E[φφᵀ] from the mlp_wide_structure gather of the same rows (reproduction
    check) and its token-exact 'd1' = E[wu δu δuᵀ]."""
    from metric_vs_truth import used_dense
    from mlp_wide_structure import load_acc, truth_block

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    pays, meta = load_acc(a.acc)
    pays.sort(key=lambda p: p["meta"]["data_start"])
    parts = sorted((torch.load(f, weights_only=False, mmap=True) for f in a.parts.split(",")),
                   key=lambda b: b["meta"]["data_start"])
    wsg = sorted((torch.load(f, weights_only=False, mmap=True) for f in a.ws_gather.split(",")),
                 key=lambda b: b["meta"]["data_start"]) if a.ws_gather else []
    span = lambda p: (p["meta"]["data_start"], p["meta"]["data_start"] + p["meta"]["N"] * p["meta"]["rows_per_draw"])
    folds = []
    for gi, g in enumerate(parts):
        for pi, p in enumerate(pays):
            lo, hi = span(p)
            if lo <= g["meta"]["data_start"] and g["meta"]["data_start"] + g["meta"]["rows"] <= hi:
                folds.append((gi, pi, 1 - pi))
    assert sorted(f[1] for f in folds) == [0, 1], folds
    folds = sorted(folds, key=lambda f: f[1])
    if a.fold >= 0:
        folds = [folds[a.fold]]
    if wsg:
        assert [g["meta"]["data_start"] for g in wsg] == [b["meta"]["data_start"] for b in parts]
    pair = {(L, mod): int(i) for i, (L, mod) in meta["names"].items()}
    delta = meta["delta"]
    rows = []
    for L in [int(x) for x in a.layers.split(",")]:
        iu, idn = pair[(L, "up_proj")], pair[(L, "down_proj")]
        nys = used_dense(*(None if x is None else x.to(dev).double() for x in pays[0]["used"][f"{iu}|B"]))
        Sr = used_dense(*(None if x is None else x.to(dev).double() for x in pays[0]["used"][f"{idn}|B"]))
        for gi, pf, ps in folds:
            b = parts[gi]
            Wd = b["W"][f"{L}|W_down"].to(dev).double()
            stt = {k: b["acc"][f"{L}|{k}"].to(dev).double() for k in BIG + SMALL + VEC + ("UU",)}
            stt.update({k: b["acc"][f"{L}|{k}"] for k in ("n", "ns", "sw", "sws")})
            P, dg = build_models(stt, Wd, Sr)
            P["d2"] = stt["UU"] / stt["n"]
            chk = dict(n=stt["n"], data_start=b["meta"]["data_start"])
            if wsg:
                g = wsg[gi]
                N = g["meta"]["ntok"][L]
                gg = lambda k: g["acc"][f"{L}|{k}"].to(dev).double() / N
                Wg = g["W"][f"{L}|W_down"].to(dev).double()
                chk["Wd_rel_vs_ws"] = ((Wg - Wd).norm() / Wd.norm()).item()
                chk["PP_rel_vs_ws"] = ((gg("PP") - stt["PP"] / stt["n"]).norm() / gg("PP").norm()).item()
                P["c_tabD"] = (Wg.T @ gg("Sdw") @ Wg) * gg("PP")
                P["d1"] = gg("UUw")
            del stt
            Tf = damp(truth_block(pays[pf], iu, "B", dev), delta)
            Ts = damp(truth_block(pays[ps], iu, "B", dev), delta)
            kl, how, sk = score_models(P, nys, Tf, Ts, delta)
            rows.append(dict(layer=L, fold=[gi, pf, ps], d=nys.shape[0], kl=kl, how=how, diag=dg, checks=chk,
                             sinkhorn=sk))
            print(json.dumps({"L": L, "fold": [gi, pf, ps], "kl": {k: round(v, 1) for k, v in kl.items()}, "how": how,
                              "diag": {k: round(v, 4) for k, v in dg.items()}, "checks": chk,
                              "sec": round(time.time() - t0, 1)}), flush=True)
            del Tf, Ts
            torch.cuda.empty_cache()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(args=vars(a), parts=[b["meta"] for b in parts], acc_meta={k: v for k, v in meta.items()
                                                                            if k not in ("gnorms",)}, rows=rows),
              open(a.out, "w"), indent=1, default=str)
    print(json.dumps({"event": "done", "sec": time.time() - t0}), flush=True)


def cmd_merge_ho(a):
    """Merge per-fold score_ho jsons: per (layer) the mean KL over folds (as TABLE D), plus the per-fold rows."""
    rows = [r for f in a.ins.split(",") for r in json.load(open(f))["rows"]]
    out = {}
    for L in sorted({r["layer"] for r in rows}):
        rs = sorted((r for r in rows if r["layer"] == L), key=lambda r: r["fold"][1])
        assert len(rs) == 2, (L, [r["fold"] for r in rs])
        kl = {k: sum(r["kl"][k] for r in rs) / 2 for k in rs[0]["kl"]}
        dg = {k: sum(r["diag"][k] for r in rs) / 2 for k in rs[0]["diag"]}
        out[L] = dict(layer=L, kl=kl, ratio={k: v / kl["nys"] for k, v in kl.items()}, diag=dg, folds=rs)
    json.dump(dict(inputs=a.ins.split(","), layers=out), open(a.out, "w"), indent=1)
    print(json.dumps({L: {k: round(v, 3) for k, v in o["ratio"].items()} for L, o in out.items()}))


TF_COLS = ("c_tabD", "c_u", "dw", "sup", "dw_mu", "sk_dw", "dw_mu_reuse", "sk_dw_reuse", "u_c_u", "u_dw", "u_dw_mu_reuse",
           "u_sk_dw", "u_sk_dw_reuse", "d1", "d2", "Tfit")


def cmd_table_f(a):
    """TABLE F (results/qwen_robustness/summary.txt): KL/nys per candidate, Llama vs Qwen, from merge_ho jsons."""
    out = [f"TABLE F. up_B mlp_dweight candidates (definitions: results/mlp_dweight/summary.txt) on the two-fold dside "
           f"protocol of TABLE D, step 562: KL(T̃_score‖M)/KL(T̃_score‖nys), mean KL over the two folds (each fold: "
           f"statistics from a 16-draw dweight gather inside dside block f, D/R choice and Sinkhorn / rank-256 fits on "
           f"T̃_f, scored on the other block). c_tabD = TABLE D's c = (W_dᵀE[wu δδᵀ]W_d) ⊙ Φ recomputed (check); "
           f"d1 = E[wu δuδuᵀ] (TABLE D 'd'), d2 = E[δuδuᵀ]; rel(Φδ,Φ) = ‖Φ_δ/trΦ_δ − Φ/trΦ‖_F/‖Φ/trΦ‖_F. "
           f"Rule: uniform-acceptable iff every layer ≤ 1.05. Sources: {a.llama} | {a.qwen}",
           "        model |" + "".join(f"{h:>8s}" for h in ("L3", "L11", "Q3", "Q23"))]
    J = [json.load(open(f))["layers"] for f in (a.llama, a.qwen)]
    cols = [(j, L) for j in J for L in sorted(j, key=int)]
    for m in TF_COLS:
        out.append(f"{m.replace('_reuse', '_r'):>13s} |" + "".join(f"{j[L]['ratio'][m]:8.3f}" for j, L in cols))
    out.append(f"{'KL nys (nats)':>13s} |" + "".join(f"{j[L]['kl']['nys']:8.0f}" for j, L in cols))
    out.append(f"{'rel(Φδ,Φ)':>13s} |" + "".join(f"{j[L]['diag']['rel_Phiw_Phi']:8.3f}" for j, L in cols))
    out.append(f"{'rel(Φs,Φ)':>13s} |" + "".join(f"{j[L]['diag']['rel_Phis_Phi']:8.3f}" for j, L in cols))
    out.append(f"{'masked frac':>13s} |" + "".join(f"{j[L]['diag']['masked_frac']:8.3f}" for j, L in cols))
    out.append(f"{'w on masked':>13s} |" + "".join(f"{j[L]['diag']['w_masked_frac']:8.3f}" for j, L in cols))
    txt = "\n".join(out)
    print(txt)
    if a.append:
        open(a.append, "a").write("\n" + txt + "\n")


def cmd_score(a):
    from metric_vs_truth import used_dense

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    parts = sorted((torch.load(f, weights_only=False, mmap=True) for f in a.parts.split(",")),
                   key=lambda b: b["meta"]["data_start"])
    rows_cov = sorted((b["meta"]["data_start"], b["meta"]["data_start"] + b["meta"]["rows"]) for b in parts)
    fit = [torch.load(f"{G_DIR}/depth_d{i}_step1125.pt", weights_only=False, mmap=True) for i in (0, 1, 2)]
    sco = [torch.load(f"{G_DIR}/depth_d{i}_step1125.pt", weights_only=False, mmap=True) for i in (3, 4, 5)]
    LB = [torch.load(f"{G_DIR}/depth_l{i}_step1125.pt", weights_only=False, mmap=True) for i in (0, 1, 2)]
    fs = sorted(b["meta"]["data_start"] for b in fit)
    assert rows_cov[0][0] == fs[0] and all(rows_cov[i][1] == rows_cov[i + 1][0] for i in range(len(rows_cov) - 1))
    assert sorted(b["meta"]["data_start"] for b in LB) == fs, "ladder rows != fit rows"
    w0 = next(b for b in fit + sco if b["extra"])["extra"]
    delta = fit[0]["meta"]["delta"]

    rows = []
    for L in [int(x) for x in a.layers.split(",")]:
        stt = {}
        for k in BIG + SMALL + VEC:
            stt[k] = sum(b["acc"][f"{L}|{k}"].to(dev).double() for b in parts)
        for k in ("n", "ns", "sw", "sws"):
            stt[k] = sum(b["acc"][f"{L}|{k}"] for b in parts)
        Wd = w0[f"{L}|W_down"].to(dev).double()
        Sr = used_dense(*(x.to(dev).double() for x in w0[f"{L}|used_down_proj_B"]))
        nl = sum(b["acc"][f"{L}|n"] for b in LB)
        chk = dict(n_ladder=nl, n_here=stt["n"])
        PPl = sum(b["acc"][f"{L}|PP"].to(dev).double() for b in LB) / nl
        chk["PP_rel_vs_ladder"] = ((stt["PP"] / stt["n"] - PPl).norm() / PPl.norm()).item()
        del PPl
        P, dg = build_models(stt, Wd, Sr)
        P["d2"] = sum(b["acc"][f"{L}|UU"].to(dev).double() for b in LB) / nl
        del stt
        Tf = damp(_depth_T(fit, L, dev)[0], delta)
        Ts = damp(_depth_T(sco, L, dev)[0], delta)
        nys = used_dense(*(x.to(dev).double() for x in w0[f"{L}|used_up_proj_B"]))
        kl, how, sk = score_models(P, nys, Tf, Ts, delta)
        rows.append(dict(layer=L, kl=kl, how=how, diag=dg, checks=chk, sinkhorn=sk))
        print(json.dumps({"L": L, "kl": {k: round(v, 1) for k, v in kl.items()}, "how": how,
                          "diag": {k: round(v, 4) for k, v in dg.items()}, "checks": chk, "sinkhorn": sk,
                          "sec": round(time.time() - t0, 1)}), flush=True)
        del Tf, Ts
        torch.cuda.empty_cache()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(args=vars(a), parts=[b["meta"] for b in parts], rows=rows), open(a.out, "w"), indent=1)
    print(json.dumps({"event": "done", "sec": time.time() - t0}), flush=True)


def corr_cal(X, dT, eps=1e-4):
    from mlp_wide_structure import corr_cal as cc
    return cc(X, dT, eps)


COLS = ("d2", "c_u", "dw", "sup", "mix2", "dw_mu", "sk_dw", "c_m1_reuse", "dw_m1_reuse", "dw_mu_reuse", "sup_m1_reuse",
        "sup_mu_reuse", "sk_dw_reuse")
UCOLS = tuple(f"u_{c}" for c in U_OF)


def _block(rows, cols, ratio, w=8):
    hdr = "  L |" + "nys".rjust(w) + " |" + "".join(c.replace("_reuse", "_r").rjust(w + 3) for c in cols)
    out = [hdr]
    f = (lambda r, c: r["kl"][c] / r["kl"]["nys"]) if ratio else (lambda r, c: r["kl"][c])
    fmt = ".2f" if ratio else ".1f"
    for r in rows:
        out.append(f" {r['layer']:2d} |{r['kl']['nys']:{w}.1f} |" + "".join(f"{f(r, c):{w + 3}{fmt}}" for c in cols))
    tot = {c: sum(r["kl"][c] for r in rows) for c in ("nys",) + tuple(cols)}
    out.append("sum |" + f"{tot['nys']:{w}.0f} |" + "".join(
        (f"{tot[c] / tot['nys']:{w + 3}.2f}" if ratio else f"{tot[c]:{w + 3}.0f}") for c in cols))
    if ratio:
        out.append("wst |" + " " * w + " |" + "".join(f"{max(f(r, c) for r in rows):{w + 3}.2f}" for c in cols))
        out.append(">5% |" + " " * w + " |" + "".join(f"{sum(f(r, c) > 1.05 for r in rows):{w + 3}d}" for c in cols))
    return out


def cmd_tables(a):
    rows = sorted((r for f in sorted(glob.glob(f"{OUT}/score_*.json")) for r in json.load(open(f))["rows"]),
                  key=lambda r: r["layer"])
    out = [open(f"{OUT}/definitions.txt").read().rstrip("\n"), ""]
    out += ["TABLE A. KL(T̃_score‖M), nats, held-out fold 0 (column 'nys' = the checkpoint Nystrom metric; _r = _reuse)."]
    out += _block(rows, COLS, False)
    out += ["", "TABLE B. Ratio KL / KL(nys), base models. sum = 16-layer sum ratio; wst = worst layer; >5% = number of "
            "layers more than 5% worse than nys."] + _block(rows, COLS, True)
    out += ["", "TABLE U. Ratio KL / KL(nys), base + rank-256 correction (u_)."] + _block(rows, UCOLS, True)
    its = SK_ITERS
    out += ["", "TABLE S. Sinkhorn (KL-optimal diagonal D X D, X = K ⊙ R_mu(Φ_δ, μ_δ) with K (sk_dw) or K_r "
            "(sk_dw_reuse)): in-sample KL(T̃_fit‖D X D) after n iterations of gaussian_kl_diag_rescale "
            f"(box {SK_BOX:g}); n90 = first n within 1% of the n = {its[-1]} value's gain over n = {its[0]}; box = fraction of d at the bound.",
            "  L | model       | " + "".join(f"n={i}".rjust(9) for i in its) + " |  n90  box"]
    for r in rows:
        for nm, v in r["sinkhorn"].items():
            tr = {int(k): x for k, x in v["trace"].items()}
            gain = tr[its[0]] - tr[its[-1]]
            n90 = next(i for i in its if tr[i] - tr[its[-1]] <= 0.01 * max(gain, 1e-9) + 1e-9)
            out.append(f" {r['layer']:2d} | {nm:11s} | " + "".join(f"{tr[i]:9.1f}" for i in its)
                       + f" | {n90:4d} {v['at_box']:.3f}")
    out += ["", "TABLE C. Per-layer token statistics and checks. masked = fraction of tokens without a target; "
            "w_m = share of Σ‖a‖² on masked tokens; sd_m = share of tr S_δ on masked tokens; rel(X,Y) = "
            "‖X/trX − Y/trY‖_F / ‖Y/trY‖_F; PPchk = ‖Φ(here) − Φ(ladder gather)‖/‖Φ(ladder)‖ on the same rows; how = D/R "
            "choice (dw, sup, mix2).",
            "  L | masked    w_m   sd_m | rel(Φδ,Φ) rel(Φs,Φ) rel(Φδ,Φs) |   PPchk | how dw/sup/mix2"]
    for r in rows:
        d, h = r["diag"], r["how"]
        out.append(f" {r['layer']:2d} | {d['masked_frac']:.3f} {d['w_masked_frac']:.4f} {d['sd_masked_frac']:.4f} |"
                   f" {d['rel_Phiw_Phi']:9.4f} {d['rel_Phis_Phi']:9.4f} {d['rel_Phiw_Phis']:10.4f} |"
                   f" {r['checks']['PP_rel_vs_ladder']:.1e} | {h['dw']}/{h['sup']}/{h['mix2']}")
    if os.path.exists(f"{OUT}/notes.txt"):
        out += ["", open(f"{OUT}/notes.txt").read().rstrip("\n")]
    open(f"{OUT}/summary.txt", "w").write("\n".join(out) + "\n")
    print("\n".join(out))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("gather")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--n_layers", type=int, default=16)
    p.add_argument("--layers", default="", help="comma list; default = all n_layers")
    p.add_argument("--uu", action="store_true", help="also accumulate Σ δu δuᵀ (d2) per layer")
    p.add_argument("--n_draws", type=int, default=6)
    p.add_argument("--data_offset", type=int, default=320_000)
    p.add_argument("--out", required=True)
    p = sub.add_parser("score")
    p.add_argument("--parts", required=True)
    p.add_argument("--layers", required=True)
    p.add_argument("--out", required=True)
    sub.add_parser("tables")
    p = sub.add_parser("score_ho")
    p.add_argument("--acc", required=True, help="the two dside_kl_fit blocks (truth T of each fold)")
    p.add_argument("--parts", required=True, help="dweight gathers (--uu), one inside each dside block")
    p.add_argument("--ws_gather", default="", help="mlp_wide_structure gathers of the same rows (TABLE D 'c' check)")
    p.add_argument("--layers", required=True)
    p.add_argument("--fold", type=int, default=-1)
    p.add_argument("--out", required=True)
    p = sub.add_parser("table_f")
    p.add_argument("--llama", required=True)
    p.add_argument("--qwen", required=True)
    p.add_argument("--append", default="")
    p = sub.add_parser("merge_ho")
    p.add_argument("--ins", required=True)
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"gather": cmd_gather, "score": cmd_score, "tables": cmd_tables, "score_ho": cmd_score_ho,
     "merge_ho": cmd_merge_ho, "table_f": cmd_table_f}[a.cmd](a)


if __name__ == "__main__":
    main()
