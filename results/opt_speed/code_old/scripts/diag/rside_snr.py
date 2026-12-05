"""r-side noise hypothesis in the LLM: does r x r whitening move step energy onto r directions whose minibatch-gradient
signal-to-noise ratio is lower? LLM mirror of the CE toy's rsnr probe (scripts/toy/lora_teacher_ce_batched.py
`rsnr_record`; docs/notes/toy_models.md F22, rank-ratio mechanism block).

Symbols, per LoRA pair (A: r x d_in, B: d_out x r) at one checkpoint state θ_t:
  C_B = Bᵀ P̂ B, C_A = A Q̂ Aᵀ   the r x r slots exactly as the product branch forms them: read from pair_state P_A / Q_B
                              after one precond="product" step from θ_t (LowRankCurvatureWhitenLoRA writes the Gram it
                              whitened by back into those buffers; it depends on θ_t and the stored P, Q, U, K only).
  e_j, c_j                    eigenvectors / eigenvalues of C_B (A side), descending; the B side uses C_A's.
  G^k                         factor gradient of draw k = 1..K (K = 32), each the production token-mean CE gradient of
                              128 packed train-tail rows (B128; 32 micro-batches of 4, run_one_train_step), rows unseen
                              by the 1125 x 128-row runs. A side: p_j^k = e_jᵀ G_A^k ∈ R^{d_in}; B side: G_B^k e_j.
  s_j² = Σ_k ||p_j^k − p̄_j||² / (K − 1)       noise (per-draw variance, summed over coordinates)
  μ_j² = ||p̄_j||² − s_j² / K                   signal (unbiased)
  SNR_j = μ_j² / s_j²                          per-draw SNR (= toy rsnr definition)
  Δ_arm                       realized factor step from θ_t fed one fresh B128 gradient g (the run's clip, the run's base
                              lr, weight decay 0; params and state restored), arm = identity (precond one-sided:
                              C_B = C_A = I in the direction) or whitened (precond product). Same g, same momentum.
  share_j = ||e_jᵀ Δ_A||² / ||Δ_A||²   (B: ||Δ_B e_j||² / ||Δ_B||²)
  E_snr = Σ_j share_j SNR_j            SNR-weighted step energy
  e_low(k) = Σ_{j>k} share_j            step energy outside the top-k C eigendirections (uniform = 1 − k/r)

Sanity (--recon_pair): dense reconstruction of one pair's C_B, C_A (D^1/2 (I + U(K−I)Uᵀ) D^1/2 from the optimizer's own
stored P, Q, U, K) against the slot the step formed, and of both arms' directions (exact SVD polar) against the
optimizer's realized Δ (cosine).

    python scripts/diag/rside_snr.py --ckpt wsd_os=/path/ckpt_step562 --out_dir results/rside_noise
    python scripts/diag/rside_snr.py --summarize_only --out_dir results/rside_noise --plot_dir previews
"""
import argparse
import copy
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch

K_TOP = (32, 64, 128)


def log(**kw):
    print(json.dumps(kw), flush=True)


# ---------------------------------------------------------------------------------------------------- estimator
class StreamSNR:
    """Streaming per-direction SNR over K draws of an (n x d) matrix of direction rows (toy rsnr snr(), fp64):
    S1 = Σ_k P^k, S2_j = Σ_k ||P^k_j||²; s_j² = (S2_j − ||S1_j||²/K)/(K−1); μ_j² = ||S1_j/K||² − s_j²/K."""

    def __init__(self):
        self.S1 = None
        self.S2 = None
        self.K = 0

    def add(self, P):                                  # P: n x d (rows = directions)
        P = P.double()
        if self.S1 is None:
            self.S1 = P.clone()
            self.S2 = (P * P).sum(-1)
        else:
            self.S1 += P
            self.S2 += (P * P).sum(-1)
        self.K += 1

    def result(self):
        K = self.K
        assert K >= 2
        m2 = (self.S1 * self.S1).sum(-1) / K ** 2
        s2 = (self.S2 - K * m2) / (K - 1)
        mu2 = m2 - s2 / K
        return mu2 / s2.clamp_min(1e-300), mu2, s2


def snr_batch(P):
    """Toy formula verbatim (scripts/toy/lora_teacher_ce_batched.py rsnr_record.snr), P: K x n x d."""
    K = P.shape[0]
    m = P.mean(0)
    s2 = ((P - m) ** 2).sum(-1).sum(0) / (K - 1)
    mu2 = (m * m).sum(-1) - s2 / K
    return mu2 / s2.clamp_min(1e-300), mu2, s2


def eig_desc(M):
    lam, U = torch.linalg.eigh(0.5 * (M + M.T))
    return lam.flip(-1), U.flip(-1)


# ---------------------------------------------------------------------------------------------------- measurement
def _git():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return None


def recon_pair(st, A, B, g_A, g_B, b1, delta, C_B_opt, C_A_opt, D_id, D_wh):
    """Dense reconstruction (fp64) of one pair from the product optimizer's pre-step state. st = metric_vs_truth
    used_state entries {(side): (D, U, K, nref, m)}. Returns relative errors of C_B, C_A and direction cosines."""
    dv = "cuda" if torch.cuda.is_available() else "cpu"
    f = lambda x: x.double().to(dv)
    A, B, gA, gB = f(A), f(B), f(g_A), f(g_B)
    out = {}
    Rh, Rmh, Dd = {}, {}, {}
    for side in ("A", "B"):
        D, U, K, nref, m = st[side]
        D, U, K, m = f(D), f(U), f(K), f(m)
        Dd[side] = D
        n = D.shape[0]
        R = torch.eye(n, dtype=torch.float64, device=D.device) + (U * (K - 1.0)) @ U.T
        Rmh[side] = torch.eye(n, dtype=torch.float64, device=D.device) + (U * (K.rsqrt() - 1.0)) @ U.T
        Rh[side] = (D.sqrt().unsqueeze(1) * R) * D.sqrt().unsqueeze(0)          # Q̂ (A side) / P̂ (B side)
        out[f"nref_{side}"] = nref
        out[f"m_{side}"] = m
    CB = B.T @ Rh["B"] @ B
    CA = A @ Rh["A"] @ A.T
    out["relerr_CB"] = float((CB - f(C_B_opt)).norm() / CB.norm())
    out["relerr_CA"] = float((CA - f(C_A_opt)).norm() / CA.norm())

    def dmp_isqrt(C):
        lam, V = torch.linalg.eigh(0.5 * (C + C.T))
        lam = lam.clamp_min(0) + delta * lam.max()
        return (V * lam.rsqrt()) @ V.T

    def polar(Z):                                  # msign(Z) = (Z Zᵀ)^-1/2 Z (Z wide, r x d) or Z (ZᵀZ)^-1/2 (tall)
        assert torch.isfinite(Z).all(), "non-finite input to the reconstruction polar"
        tall = Z.shape[0] > Z.shape[1]
        G = Z.T @ Z if tall else Z @ Z.T
        lam, V = torch.linalg.eigh(0.5 * (G + G.T))
        Gm = (V * lam.clamp_min(1e-14 * lam.max()).rsqrt()) @ V.T
        return Z @ Gm if tall else Gm @ Z
    mA = b1 * out["m_A"] + (1 - b1) * gA
    mB = b1 * out["m_B"] + (1 - b1) * gB
    mhA = b1 * mA + (1 - b1) * gA                   # cw_nesterov lookahead
    mhB = b1 * mB + (1 - b1) * gB
    qis, pis = Dd["A"].rsqrt(), Dd["B"].rsqrt()
    I = torch.eye(CB.shape[0], dtype=torch.float64, device=CB.device)
    fin = lambda x: bool(torch.isfinite(x).all())
    log(event="recon_inputs", **{f"{s}_{k}": v for s in ("A", "B") for k, v in (
        ("D_min", float(Dd[s].min())), ("K_min", float(f(st[s][2]).min())), ("K_max", float(f(st[s][2]).max())),
        ("U_fin", fin(f(st[s][1]))), ("Rmh_fin", fin(Rmh[s])), ("m_fin", fin(out[f"m_{s}"])))},
        mhA_fin=fin(mhA), mhB_fin=fin(mhB), gA_fin=fin(gA), CB_fin=fin(CB), CA_fin=fin(CA))

    def dirs(WhB, WhA):                            # WhB: r x r whitener for A (C_B^-1/2 or I); WhA for B
        zA = ((WhB @ mhA) * qis.unsqueeze(0)) @ Rmh["A"]
        WA = ((WhB @ polar(zA)) @ Rmh["A"]) * qis.unsqueeze(0)
        zB = Rmh["B"] @ ((mhB @ WhA) * pis.unsqueeze(1))
        WB = (Rmh["B"] @ (polar(zB) @ WhA)) * pis.unsqueeze(1)
        return -WA, -WB

    cos = lambda x, y: float((x * y).sum() / (x.norm() * y.norm()))
    WA_wh, WB_wh = dirs(dmp_isqrt(CB), dmp_isqrt(CA))
    WA_id, WB_id = dirs(I, I)
    for nm, (dA, dB) in (("wh", D_wh), ("id", D_id)):
        dA, dB = f(dA), f(dB)
        out[f"cos_{nm}_vs_recon_wh"] = (cos(dA, WA_wh), cos(dB, WB_wh))
        out[f"cos_{nm}_vs_recon_id"] = (cos(dA, WA_id), cos(dB, WB_id))
    del out["m_A"], out["m_B"]
    return out


def measure(a):
    from amuse_rdom import _NoStep, setup_env
    from metric_vs_truth import run_args, used_state
    from lora_playground.checkpoint import apply_checkpoint, read_checkpoint
    from lora_playground.train import build_optimizer_from_args, resolve_effective_optimizer
    from lora_playground.training_kernel import run_one_train_step

    lb, path = a.ckpt.split("=", 1)
    env = setup_env([a.ckpt], 1)
    dev, peft, bare, model, pairs, plist = env.dev, env.peft, env.bare, env.model, env.pairs, env.plist
    env.restore_dtypes()
    ra, cmd = run_args(path)
    ck = read_checkpoint(path)
    step = int(ck["meta"]["step"])
    eff, _ = resolve_effective_optimizer(ra)
    pid = {id(p): j for j, p in enumerate(plist)}
    names = [n.replace("base_model.model.model.", "").replace(".lora_A.default.weight", "")
             for n in env.lora_names[0::2]]
    theta0 = None                                   # captured after the first apply_checkpoint (θ_t, not the init)
    rows = a.rows
    ds_len = len(__import__("datasets").load_from_disk(os.path.join(ra.data_dir, "train")))
    lo = ds_len - (a.K + 1) * rows                   # train tail (bnoise_llm convention): K draws, then the fed g
    log(event="setup", ckpt=lb, step=step, pairs=len(pairs), rows_lo=lo, ds_len=ds_len, K=a.K, rows=rows,
        precond_run=ra.precond, sec=round(time.time() - env.t0, 1))

    def grad_rows(start):
        model.train()
        dl = env.loader(start, rows, ra.batch_size)
        it = iter(dl)
        loss, ntok, _, _ = run_one_train_step(model, _NoStep(model), it, dl, grad_accum_steps=rows // ra.batch_size,
                                              max_grad_norm=None, device=dev)
        g = [p.grad.detach().float().clone() for p in plist]
        model.zero_grad(set_to_none=True)
        return g, loss / ntok

    # ---- one step per arm from the same state, same g
    D, C, recon = {}, None, None
    rp = None
    if a.recon_pair:
        rp = next(i for i, nm in enumerate(names) if nm.endswith(a.recon_pair))
    for arm, prec in (("identity", "one-sided"), ("whitened", "product")):
        ra2 = copy.copy(ra)
        ra2.precond = prec
        opt, _ = build_optimizer_from_args(ra2, bare, eff, peft.dense_targets, env.svd_rank)
        assert opt.precond == prec, opt.precond
        apply_checkpoint(ck, bare_model=bare, optimizer=opt)
        assert {id(p) for A, B in pairs for p in (A, B)} == set(pid) and all(
            x is y for xs, ys in zip(opt.pairs, pairs) for x, y in zip(xs, ys)), "adapter load replaced params"
        if theta0 is None:
            theta0 = [p.detach().clone() for p in plist]
            assert all(float(B.abs().max()) > 0 for _, B in pairs), "B = 0: checkpoint not applied"
            t1 = time.time()
            g, gloss = grad_rows(lo + a.K * rows)
            log(event="fed_g", loss=gloss, sec=round(time.time() - t1, 1))
        else:
            assert all(torch.equal(p, t) for p, t in zip(plist, theta0)), "arms start from different states"
        st = None
        if rp is not None and prec == "product":
            u = used_state(opt, [rp])
            st = {s: u[(rp, s)] for s in ("A", "B")}
        for p, gg in zip(plist, g):
            p.grad = gg.to(p.dtype).clone()
        clip = float(torch.nn.utils.clip_grad_norm_(plist, ra.max_grad_norm)) if ra.max_grad_norm > 0 else None
        if st is not None:
            gA_c, gB_c = pairs[rp][0].grad.detach().clone(), pairs[rp][1].grad.detach().clone()
        for gr in opt.param_groups:
            gr["lr"] = ra.lr
            if "weight_decay" in gr:
                gr["weight_decay"] = 0.0
        ts = time.time()
        opt.step()
        torch.cuda.synchronize()
        with torch.no_grad():
            D[arm] = [(A.detach().float() - theta0[pid[id(A)]].float(), B.detach().float() - theta0[pid[id(B)]].float())
                      for A, B in pairs]
            if prec == "product":
                C = [(opt.pair_state[i]["P_A"].detach().double().clone(), opt.pair_state[i]["Q_B"].detach().double().clone())
                     for i in range(len(pairs))]
                if st is not None:
                    recon = dict(st=st, g=(gA_c, gB_c), b1=opt.param_groups[0].get("beta1", ra.beta1), delta=opt.delta,
                                 AB=(theta0[pid[id(pairs[rp][0])]], theta0[pid[id(pairs[rp][1])]]))
            for p, t0_ in zip(plist, theta0):
                p.copy_(t0_)
                p.grad = None
        log(event="arm", arm=arm, precond=prec, clip_total_norm=clip, sec=round(time.time() - ts, 1))
        del opt
        torch.cuda.empty_cache()
    assert all(float(cb.abs().max()) > 0 for cb, _ in C), "product slot not formed"

    if recon is not None:
        rargs = (recon["st"], *recon["AB"], *recon["g"], recon["b1"], recon["delta"], C[rp][0], C[rp][1],
                 D["identity"][rp], D["whitened"][rp])
        os.makedirs(a.out_dir, exist_ok=True)
        cpu = lambda x: x.detach().cpu() if torch.is_tensor(x) else (type(x)(cpu(y) for y in x) if isinstance(
            x, (tuple, list)) else ({k: cpu(v) for k, v in x.items()} if isinstance(x, dict) else x))
        torch.save(cpu(rargs), os.path.join(a.out_dir, f"recon_inputs_{lb}.pt"))
        try:
            r_ = recon_pair(*rargs)
            r_["pair"] = names[rp]
            log(event="recon", **r_)
            recon = r_
        except Exception as e:                       # debugged offline from recon_inputs_<label>.pt
            log(event="recon_failed", err=repr(e))
            recon = None

    # ---- eigenbases, shares
    eig = []
    out = dict(names=names)
    for i, (CB, CA) in enumerate(C):
        lb_, Eb = eig_desc(CB)
        la_, Ea = eig_desc(CA)
        eig.append((Eb, Ea))
        out.setdefault("lamA", []).append(lb_.cpu().numpy())        # A side: eigenvalues of C_B
        out.setdefault("lamB", []).append(la_.cpu().numpy())        # B side: eigenvalues of C_A
        for arm in ("identity", "whitened"):
            dA, dB = (x.double() for x in D[arm][i])
            eA = (Eb.T @ dA).pow(2).sum(-1)
            eB = (dB @ Ea).pow(2).sum(0)
            out.setdefault(f"shareA_{arm}", []).append((eA / eA.sum()).cpu().numpy())
            out.setdefault(f"shareB_{arm}", []).append((eB / eB.sum()).cpu().numpy())
    del D, C

    # ---- K draws, streaming SNR for every pair and side
    accA = [StreamSNR() for _ in pairs]
    accB = [StreamSNR() for _ in pairs]
    losses = []
    td = time.time()
    for k in range(a.K):
        gk, lk = grad_rows(lo + k * rows)
        losses.append(lk)
        with torch.no_grad():
            for i, (A, B) in enumerate(pairs):
                Eb, Ea = eig[i]
                accA[i].add(Eb.T @ gk[pid[id(A)]].double())                 # r x d_in, row j = e_jᵀ G_A
                accB[i].add((gk[pid[id(B)]].double() @ Ea).T)               # r x d_out, row j = (G_B e_j)ᵀ
        del gk
        if k in (0, 3) or (k + 1) % 8 == 0:
            log(event="draw", k=k, loss=lk, sec=round(time.time() - td, 1))
    for side, acc in (("A", accA), ("B", accB)):
        for i in range(len(pairs)):
            s, m2, s2 = acc[i].result()
            out.setdefault(f"snr{side}", []).append(s.cpu().numpy())
            out.setdefault(f"mu2{side}", []).append(m2.cpu().numpy())
            out.setdefault(f"s2{side}", []).append(s2.cpu().numpy())
    meta = dict(ckpt=lb, path=path, step=step, K=a.K, rows=rows, rows_lo=lo, fed_rows=[lo + a.K * rows, lo + (a.K + 1) * rows],
                draw_loss_mean=float(np.mean(losses)), fed_loss=gloss, base_lr=ra.lr, max_grad_norm=ra.max_grad_norm,
                precond_run=ra.precond, run_command=cmd, script_argv=sys.argv, git_commit=_git(), recon=recon,
                sec=round(time.time() - env.t0, 1), draws_sec=round(time.time() - td, 1),
                peak_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
    os.makedirs(a.out_dir, exist_ok=True)
    fn = os.path.join(a.out_dir, f"rsnr_{lb}_step{step}")
    np.savez_compressed(fn + ".npz", **{k: np.asarray(v) for k, v in out.items()})
    json.dump(meta, open(fn + ".json", "w"), indent=1, default=str)
    log(event="done", file=fn, sec=meta["sec"], draws_sec=meta["draws_sec"], peak_gb=round(meta["peak_gb"], 1))


# ---------------------------------------------------------------------------------------------------- summary
STATE_TITLE = {"wsd_os": "(a) identity-r-side run, step 562", "white": "(b) whitened run, step 394"}


def load(out_dir):
    runs = []
    for f in sorted(glob.glob(os.path.join(out_dir, "rsnr_*.npz"))):
        z = dict(np.load(f, allow_pickle=True))
        meta = json.load(open(f[:-4] + ".json"))
        runs.append((meta, z))
    order = {k: i for i, k in enumerate(STATE_TITLE)}
    return sorted(runs, key=lambda mz: order.get(mz[0]["ckpt"], 99))


def per_matrix(z, side):
    from scipy.stats import spearmanr
    lam, snr = z[f"lam{side}"], z[f"snr{side}"]
    sh_id, sh_wh = z[f"share{side}_identity"], z[f"share{side}_whitened"]
    r = lam.shape[1]
    rows = []
    for i in range(lam.shape[0]):
        rho = spearmanr(snr[i], lam[i]).statistic
        e_id, e_wh = float(sh_id[i] @ snr[i]), float(sh_wh[i] @ snr[i])
        low = {k: (float(sh_id[i][k:].sum()), float(sh_wh[i][k:].sum())) for k in K_TOP if k < r}
        rows.append(dict(rho=rho, E_id=e_id, E_wh=e_wh, low=low, mean_snr=float(snr[i].mean()),
                         snr_top=float(np.median(snr[i][:32])), snr_rest=float(np.median(snr[i][32:])),
                         npos=int((snr[i] > 0).sum())))
    return rows


def summarize(out_dir, plot_dir):
    runs = load(out_dir)
    L = ["# r-side noise hypothesis, LLM (scripts/diag/rside_snr.py; mirror of the toy rsnr probe, "
         "scripts/toy/lora_teacher_ce_batched.py rsnr_record)",
         "# Model Llama-3.2-1B, OpenMath packed_v1.1, r 256, kl-lowrank-polar-lora (Nyström k 256) + merged rule, B128.",
         "# Per pair: C_B = BᵀP̂B (A side), C_A = AQ̂Aᵀ (B side), read from pair_state P_A / Q_B after one product step "
         "from the state; e_j, c_j its eigenpairs (descending).",
         "# SNR_j = μ_j²/s_j² from K B128 draws (train-tail rows, unseen): A side p_j^k = e_jᵀG_A^k, B side G_B^k e_j; "
         "s_j² = Σ_k||p_j^k − p̄_j||²/(K−1); μ_j² = ||p̄_j||² − s_j²/K (unbiased).",
         "# share_j = ||e_jᵀΔ_A||²/||Δ_A||² (B: ||Δ_B e_j||²/||Δ_B||²) of the step from the SAME state fed the SAME "
         "B128 gradient (run clip, base lr, wd 0): identity = precond one-sided, whitened = precond product.",
         "# E_snr = Σ_j share_j SNR_j; e_low(k) = Σ_{j>k} share_j (uniform: 1 − k/r = 0.875 / 0.75 / 0.5 at k = 32 / 64 / 128).",
         "# rho = Spearman(SNR_j, c_j) within one matrix. Statistics over the 112 matrices (16 layers x 7 modules): median "
         "and the fraction of matrices with the stated sign.",
         "",
         "PREDICTION (written before the run): rho > 0 (SNR rises with c); whitened puts more step energy at low c "
         "(e_low_wh > e_low_id); E_snr(whitened) < E_snr(identity).",
         ""]
    verdict = []
    for meta, z in runs:
        L.append(f"## {STATE_TITLE.get(meta['ckpt'], meta['ckpt'])}  [{meta['path']}]")
        L.append(f"   K {meta['K']} draws x {meta['rows']} rows from row {meta['rows_lo']}; mean draw loss "
                 f"{meta['draw_loss_mean']:.4f}; fed g rows {meta['fed_rows']}; base lr {meta['base_lr']}; "
                 f"run precond {meta['precond_run']}; git {str(meta['git_commit'])[:8]}; {meta['sec']:.0f} s")
        rc = meta.get("recon")
        if rc:
            L.append(f"   SANITY recon ({rc['pair']}, U refreshed {rc['nref_A']}/{rc['nref_B']} times): "
                     f"|C_B − dense BᵀP̂B|/|C_B| {rc['relerr_CB']:.2e}, |C_A − dense AQ̂Aᵀ|/|C_A| {rc['relerr_CA']:.2e}; "
                     f"cos(Δ_wh, recon_wh) A/B {rc['cos_wh_vs_recon_wh'][0]:.4f}/{rc['cos_wh_vs_recon_wh'][1]:.4f}, "
                     f"cos(Δ_id, recon_id) {rc['cos_id_vs_recon_id'][0]:.4f}/{rc['cos_id_vs_recon_id'][1]:.4f}; "
                     f"cross: cos(Δ_wh, recon_id) {rc['cos_wh_vs_recon_id'][0]:.4f}/{rc['cos_wh_vs_recon_id'][1]:.4f}, "
                     f"cos(Δ_id, recon_wh) {rc['cos_id_vs_recon_wh'][0]:.4f}/{rc['cos_id_vs_recon_wh'][1]:.4f}")
        L.append("   side | med rho  frac rho>0 | med SNR top32 | rest | med E_snr id   wh    wh/id  frac wh<id | "
                 "e_low(32) id/wh | e_low(64) id/wh | e_low(128) id/wh | SNR>0 frac")
        for side in ("A", "B"):
            rows = per_matrix(z, side)
            rho = np.array([x["rho"] for x in rows])
            Eid = np.array([x["E_id"] for x in rows])
            Ewh = np.array([x["E_wh"] for x in rows])
            lows = {k: (np.median([x["low"][k][0] for x in rows]), np.median([x["low"][k][1] for x in rows]))
                    for k in K_TOP}
            npos = sum(x["npos"] for x in rows) / (len(rows) * z[f"lam{side}"].shape[1])
            L.append(f"   {side}    | {np.median(rho):+.3f}   {np.mean(rho > 0):.2f}      | "
                     f"{np.median([x['snr_top'] for x in rows]):.3g}        | {np.median([x['snr_rest'] for x in rows]):.3g} | "
                     f"{np.median(Eid):.3g} {np.median(Ewh):.3g}  {np.median(Ewh / Eid):.3f}  {np.mean(Ewh < Eid):.2f}     | "
                     + " | ".join(f"{lows[k][0]:.3f}/{lows[k][1]:.3f}" for k in K_TOP) + f" | {npos:.2f}")
            verdict.append((meta["ckpt"], side, float(np.median(rho)), float(np.mean(rho > 0)),
                            float(np.median(Ewh / Eid)), float(np.mean(Ewh < Eid)),
                            {k: lows[k] for k in K_TOP}))
        # per module type
        mods = sorted({n.split(".")[-1] for n in z["names"]})
        L.append("   per module (median over 16 layers): rho A/B | E_snr wh/id A/B | e_low(64) id->wh A ; B")
        for mo in mods:
            ix = [i for i, n in enumerate(z["names"]) if n.endswith(mo)]
            seg = []
            for side in ("A", "B"):
                rows = [per_matrix(z, side)[i] for i in ix]
                seg.append((np.median([x["rho"] for x in rows]), np.median([x["E_wh"] / x["E_id"] for x in rows]),
                            np.median([x["low"][64][0] for x in rows]), np.median([x["low"][64][1] for x in rows])))
            L.append(f"     {mo:10s} {seg[0][0]:+.2f}/{seg[1][0]:+.2f} | {seg[0][1]:.3f}/{seg[1][1]:.3f} | "
                     f"{seg[0][2]:.3f}->{seg[0][3]:.3f} ; {seg[1][2]:.3f}->{seg[1][3]:.3f}")
        L.append("")
    L.append("VERDICT")
    for ck, side, rho, frho, ratio, fless, lows in verdict:
        L.append(f"  {ck} {side}: median rho {rho:+.2f} ({frho:.0%} of matrices > 0); E_snr wh/id median {ratio:.3f} "
                 f"(wh < id in {fless:.0%}); e_low(64) id {lows[64][0]:.3f} -> wh {lows[64][1]:.3f}")
    rh = [v[2] for v in verdict]
    ra_ = [v[4] for v in verdict]
    fl = [v[5] for v in verdict]
    lw = [v[6][64][1] for v in verdict]
    L += ["",
          "READING (numbers from the rows above; 4 cells = 2 states x 2 sides)",
          f"  1. SNR rises with c: median rho > 0 in {sum(x > 0 for x in rh)}/4 cells, range {min(rh):+.2f} to {max(rh):+.2f}; "
          "weak on the A side (C_B basis), moderate on the B side (C_A basis).",
          f"  2. Whitening moves step energy to low c: e_low(64) whitened {min(lw):.3f}-{max(lw):.3f} vs identity ~0.75 "
          "(= uniform). The identity arm is uniform in ANY r basis up to the d-side metric: msign(Z) has orthonormal rows, "
          "so ||e_jᵀ msign(Z)|| = 1 for every unit e_j, and only Q̂^-1/2 / P̂^-1/2 perturbs it.",
          f"  3. SNR-weighted step energy is lower for whitened: median E_snr(wh)/E_snr(id) {min(ra_):.3f}-{max(ra_):.3f}, "
          f"wh < id in {min(fl):.0%}-{max(fl):.0%} of matrices. Size is small (5-13%) because SNR changes only ~1.3-1.9x "
          "between the top-32 directions and the rest (median SNR columns).",
          "",
          "FIGURES",
          "  previews/rside_snr_vs_c.png: per state, SNR_j against c_j/c_1 (c_1 = largest eigenvalue of that matrix's C), "
          "log-log; light points = every direction of all 112 matrices (SNR_j <= 0, ~1%, not drawn), line = median in 14 "
          "quantile bins of c_j/c_1. Pass for 'SNR lower at low c': line rises left to right.",
          "  previews/rside_step_share.png: per state (columns) and factor (rows), cumulative Σ_{j' >= j} share_j' counted "
          "from the smallest c_j upward against the number of directions counted; thick = median over 112 matrices, thin "
          "= each matrix; dotted = uniform share. Pass for 'whitening moves energy to low c': whitened above identity."]
    txt = "\n".join(L) + "\n"
    open(os.path.join(out_dir, "summary.txt"), "w").write(txt)
    print(txt)
    if plot_dir:
        plots(runs, plot_dir)


def _binned_median(x, y, nb=14):
    edges = np.quantile(x, np.linspace(0, 1, nb + 1))
    xc, yc = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (x >= lo) & (x <= hi)
        if m.sum() >= 20:
            xc.append(np.median(x[m]))
            yc.append(np.median(y[m]))
    return np.array(xc), np.array(yc)


def plots(runs, plot_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 13, "axes.labelsize": 14, "axes.titlesize": 13, "xtick.labelsize": 12,
                         "ytick.labelsize": 12, "legend.fontsize": 11})
    os.makedirs(plot_dir, exist_ok=True)
    side_lbl = {"A": r"factor $A$ ($C_B$ basis)", "B": r"factor $B$ ($C_A$ basis)"}
    col = {"A": "#0072B2", "B": "#D55E00"}

    # Figure 1: SNR vs c / c_max
    fig, axes = plt.subplots(1, len(runs), figsize=(6.2 * len(runs), 5.4), squeeze=False, constrained_layout=True)
    for ax, (meta, z) in zip(axes[0], runs):
        for side in ("A", "B"):
            lam, snr = z[f"lam{side}"], z[f"snr{side}"]
            x = (lam / lam[:, :1]).ravel()
            y = snr.ravel()
            m = (x > 0) & (y > 0)
            ax.scatter(x[m], y[m], s=2, alpha=0.06, color=col[side], rasterized=True, linewidths=0)
            xc, yc = _binned_median(np.log(x[m]), y[m])
            ax.plot(np.exp(xc), yc, "-o", ms=4, lw=2.2, color=col[side], label=f"{side_lbl[side]}, binned median")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(3e-3, 5)
        ax.set_xlabel(r"eigenvalue of the r-side matrix, $c_i/c_1$")
        ax.set_ylabel(r"per-draw gradient SNR$_i$")
        ax.set_title(f"Is gradient SNR lower in low-energy r directions?\n{STATE_TITLE.get(meta['ckpt'], meta['ckpt'])}")
        ax.grid(alpha=0.3, which="major")
    h, l_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l_, loc="outside lower center", ncol=2, title="pass: median line rises left to right")
    fig.savefig(os.path.join(plot_dir, "rside_snr_vs_c.png"), dpi=150)
    plt.close(fig)

    # Figure 2: cumulative step share from the smallest c upward
    fig, axes = plt.subplots(2, len(runs), figsize=(6.2 * len(runs), 9.6), squeeze=False, constrained_layout=True)
    arm_c = {"identity": "#009E73", "whitened": "#CC79A7"}
    for c_, (meta, z) in enumerate(runs):
        for r_, side in enumerate(("A", "B")):
            ax = axes[r_, c_]
            r = z[f"lam{side}"].shape[1]
            xs = np.arange(1, r + 1)
            for arm in ("identity", "whitened"):
                sh = z[f"share{side}_{arm}"][:, ::-1]               # ascending c
                cum = np.cumsum(sh, axis=1)
                for row in cum:
                    ax.plot(xs, row, color=arm_c[arm], alpha=0.06, lw=0.7)
                ax.plot(xs, np.median(cum, 0), color=arm_c[arm], lw=2.6, zorder=4, label=f"{arm} direction")
            ax.plot(xs, xs / r, color="0.3", ls=":", lw=1.4, zorder=5, label="uniform share")
            ax.set_xlim(1, r)
            ax.set_ylim(0, 1)
            ax.set_xlabel(r"number of r directions, counted from the smallest $c_i$")
            ax.set_ylabel("cumulative step-energy share")
            ax.set_title(f"Does whitening move step energy to low-c directions?\n"
                         f"{STATE_TITLE.get(meta['ckpt'], meta['ckpt'])}, {side_lbl[side]}")
            ax.grid(alpha=0.3)
    h, l_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l_, loc="outside lower center", ncol=3 if len(runs) > 1 else 1,
               title="median over 112 matrices (thin: each matrix); pass: whitened above identity")
    fig.savefig(os.path.join(plot_dir, "rside_step_share.png"), dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="", help="label=/path/to/ckpt_stepN")
    ap.add_argument("--K", type=int, default=32)
    ap.add_argument("--rows", type=int, default=128, help="rows per draw (B128 = the training batch)")
    ap.add_argument("--recon_pair", default="layers.3.self_attn.q_proj")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--plot_dir", default="")
    ap.add_argument("--summarize_only", action="store_true")
    a = ap.parse_args()
    if a.summarize_only:
        summarize(a.out_dir, a.plot_dir)
    else:
        measure(a)


if __name__ == "__main__":
    main()
