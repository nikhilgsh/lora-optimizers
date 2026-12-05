"""Linear-regression LoRA toy, batched over a ladder of rates at one rank (ported from scripts/toy/mse_lora_toy.py;
same seed -> same instance and trajectory as that script).

Population: lora_playground.toy.population (x ~ N(0, Sigma_x), y = W* x + noise_std eps, student W0 + B A, B0 = 0).
Factor steps (--opt):
  signsgd : B <- B - eta sign(G_B)            (A <- A - eta sign(G_A) with --train_A)
  sgd     : B <- B - eta G_B                  (plain SGD, no momentum; negative control)
  polora  : polar directions with the PoLoRA magnitude rule, rho = eta/(smax(A)+smax(B)), each factor step at
            spectral norm rho (so ||U||_2 <= eta), as kl-diag-polar-lora without its diagonal whitening
  polar   : B <- B - eta polar(G_B)           (A <- A - eta polar(G_A) with --train_A); Product-Muon form
  frob    : polar directions on both factors, then the merged step U = dB A + B dA rescaled to ||U||_F = eta, so the
            ladder variable IS the merged Frobenius step S (as the shared-S PoLoRA runs, results/frob_ema/)
Population excess loss 1/2 tr(E Sigma E^T), E = B A - D*. S = run mean of ||dB A + B dA||_F (first-order merged step,
same definition as train.py merged_step); Sx = run mean of ||U Sigma^1/2||_F (the feature change per step, the
quantity muP / muA hold fixed). S*, eta* = vertex of a quadratic in log S / log eta through the 3 grid points around
the lowest final loss."""
import argparse
import json
import math

import numpy as np
import torch

from lora_playground.toy.analysis import vertex
from lora_playground.toy.linalg import eigh_safe, polar, smax
from lora_playground.toy.population import linear_instance

# --pq_probe columns. P, Q: probe-convention first/second-order coefficients on the factor path (P = -(4f(1/2)-f(1)),
# Q = 2(f(1)-2f(1/2))); S = ||U||_F; lin = -c1 = -<grad_W L, U>; c2u = 1/2 <U Sigma, U>; c2v = <grad_W L, V> (V = dB dA);
# c3, c4: cubic/quartic coefficients; gnorm = ||grad_W L||_F; cos = lin / (gnorm S); kappa = <U Sigma, U> / S^2;
# Svert = P S / (2Q) (per-step loss-vertex scale in S units); Vnorm = ||V||_F; S2 = S^2; f1 = L(after) - L(before); n = 1
PQ_KEYS = ["P", "Q", "S", "lin", "c2u", "c2v", "c3", "c4", "gnorm", "cos", "kappa", "Svert", "Vnorm", "S2", "f1", "n"]


def meanflow(A, Dst, Sig, lam, Qx, eta, a, dev):
    """--meanflow: no-sampling prediction of the run from the instance's spectra only (Sigma = curvature, gradient noise
    s (I (x) Sigma) with s = noise_std^2 / batch, teacher D*), no loss data used. Central-flow / linear-response closure:
      mean factors (Ab, Bb) follow the step map linearised in the noise-dominated regime: polar(m) ~ m Gram^-1/2 with
      Gram = E[m^T m] = d s_m K_A + mb^T mb (B), E[m m^T] = s_m tr(Sigma) K_B + mb mb^T (A), s_m = s (1-beta)/(1+beta)
      the EMA variance; K_A = E[A Sigma A^T], K_B = E[B^T B] including the iterate noise; mean gradients E[G_B] =
      Bb K_A - D* Sigma Ab^T, E[G_A] = K_B Ab Sigma - Bb^T D* Sigma; PoLoRA rho = eta / (smax A + smax B) (sgd: rho = eta,
      Gram = I).
      iterate noise per mode (adiabatic, in the current eigenbasis of the Grams): B-mode k (eigvec v_k of Gram_B, per
      output row): curvature mu_k = v_k^T K_A v_k, lr l_k = rho / sqrt(g_k), x <- (1 - l_k mu_k)^2 x + l_k^2 s mu_k;
      A-mode (l, j) (eigvec u_l of Gram_A, input mode q_j): curvature nu_l lam_j, x <- (1 - l_l nu_l lam_j)^2 x + l_l^2 s nu_l lam_j.
    Predicted E L = L(Ab, Bb) + 1/2 d sum_k mu_k x_k + 1/2 sum_lj nub_l lam_j x_lj (nub from Bb^T Bb, no double count);
    S^2 = rho^2 (E||A||_F^2 + E||B||_F^2) (unit singular values of the polar factor)."""
    L, r, d = A.shape
    s = a.noise_std ** 2 / a.batch; sm = s * (1 - a.beta1) / (1 + a.beta1); trS = float(torch.trace(Sig))
    lamq = lam.view(1, 1, d); DS = Dst @ Sig; I = torch.eye(r, device=dev)
    Ab, Bb = A.clone(), torch.zeros(L, d, r, device=dev)
    xB = torch.zeros(L, r, device=dev); xA = torch.zeros(L, r, d, device=dev)
    VB = I.expand(L, r, r).clone(); UA = I.expand(L, r, r).clone()
    sgd = a.opt == "sgd"; out = {}; S_sum = torch.zeros(L, device=dev); hist = {k: [] for k in ("L_mean", "N_B", "N_A")}
    ev = set(a.evals) | {a.steps // 2}; b_sum = torch.zeros(L, device=dev)
    for t in range(1, a.steps + 1):
        AAn =(UA * xA.sum(2).unsqueeze(1)) @ UA.transpose(1, 2)
        ASAn = (UA * (xA * lamq).sum(2).unsqueeze(1)) @ UA.transpose(1, 2)
        BBn = d * (VB * xB.unsqueeze(1)) @ VB.transpose(1, 2)
        KA = Ab @ Sig @ Ab.transpose(1, 2) + ASAn; KB = Bb.transpose(1, 2) @ Bb + BBn
        GB = Bb @ KA - DS @ Ab.transpose(1, 2); GA = KB @ Ab @ Sig - Bb.transpose(1, 2) @ DS
        if a.beta1:
            mB = GB.clone() if t == 1 else a.beta1 * mB + (1 - a.beta1) * GB
            if t > 1:
                mA = GA.clone() if t == 2 else a.beta1 * mA + (1 - a.beta1) * GA
        else:
            mB, mA = GB, GA
        if sgd:
            rho = eta.view(-1); gB, VB = torch.ones(L, r, device=dev), I.expand(L, r, r).clone(); gA, UA = gB.clone(), VB.clone()
        else:
            # diverged rates (non-finite Grams) are replaced by I so the batched eigh stays defined; their loss is non-finite anyway
            fin = lambda M: torch.where(torch.isfinite(M).all((1, 2), keepdim=True) & (M.abs().amax((1, 2), keepdim=True) < 1e30), M, I)
            gB, VB = eigh_safe(fin(d * sm * KA + mB.transpose(1, 2) @ mB + 1e-12 * I))
            gA, UA = eigh_safe(fin(sm * trS * KB + (mA @ mA.transpose(1, 2) if t > 1 else 0) + 1e-12 * I))
            gB, gA = gB.clamp_min(1e-30), gA.clamp_min(1e-30)
            smA = eigh_safe(fin(Ab @ Ab.transpose(1, 2) + AAn))[0][:, -1].clamp_min(0).sqrt()
            smB = eigh_safe(fin(KB))[0][:, -1].clamp_min(0).sqrt()
            rho = eta.view(-1) / (smA + smB)
        lB = rho.view(L, 1) / gB.sqrt(); lA = rho.view(L, 1) / gA.sqrt()
        S_sum += rho * ((Ab.square().sum((1, 2)) + AAn.diagonal(dim1=1, dim2=2).sum(1)) + KB.diagonal(dim1=1, dim2=2).sum(1)).sqrt()
        if t > a.steps // 2 and not sgd:
            # second-order step cost b = 1/2 E<U Sigma, U>, noise part: B factor 1/2 rho^2 tr(K_A Gram_B^-1 d s_m K_A ...)
            # ~ 1/2 rho^2 tr(K_A) (Gram_B ~ E m^T m), A factor 1/2 rho^2 tr(K_B Gram_A^-1/2 E[m_A Sigma m_A^T] Gram_A^-1/2)
            GAih = (UA / gA.sqrt().unsqueeze(1)) @ UA.transpose(1, 2)
            EmSm = sm * float(torch.trace(Sig @ Sig)) * KB + (mA @ Sig @ mA.transpose(1, 2) if t > 1 else 0)
            b_sum = b_sum + 0.5 * rho.square() * (KA.diagonal(dim1=1, dim2=2).sum(1)
                                                  + (KB * (GAih @ EmSm @ GAih)).sum((1, 2)) * float(a.train_A))
        # mean steps: dB = -mB (lB in VB basis), dA = -(lA in UA basis) mA
        dB = -((mB @ VB) * lB.unsqueeze(1)) @ VB.transpose(1, 2)
        dA = -(UA * lA.unsqueeze(1)) @ UA.transpose(1, 2) @ mA if t > 1 and a.train_A else torch.zeros_like(Ab)
        mu = ((VB.transpose(1, 2) @ KA) * VB.transpose(1, 2)).sum(2)                 # v_k^T K_A v_k
        nu = ((UA.transpose(1, 2) @ KB) * UA.transpose(1, 2)).sum(2)                 # u_l^T K_B u_l
        xB = (1 - lB * mu).square() * xB + lB.square() * s * mu
        if t > 1 and a.train_A:
            rA = (lA * nu).unsqueeze(2) * lamq
            xA = (1 - rA).square() * xA + (lA.square() * s * nu).unsqueeze(2) * lamq
        Ab, Bb = Ab + dA, Bb + dB
        if t in ev:
            E = Bb @ Ab - Dst; Lm = 0.5 * ((E @ Sig) * E).sum((1, 2))
            # loss-side noise terms with the updated state (K_A, Bb^T Bb recomputed after the step)
            KA2 = Ab @ Sig @ Ab.transpose(1, 2) + (UA * (xA * lamq).sum(2).unsqueeze(1)) @ UA.transpose(1, 2)
            NB = 0.5 * d * (((VB.transpose(1, 2) @ KA2) * VB.transpose(1, 2)).sum(2) * xB).sum(1)
            nub = ((UA.transpose(1, 2) @ (Bb.transpose(1, 2) @ Bb)) * UA.transpose(1, 2)).sum(2)
            NA = 0.5 * ((nub.unsqueeze(2) * lamq) * xA).sum((1, 2))
            out[t] = {"loss": (Lm + NB + NA).tolist(), "L_mean": Lm.tolist(), "N_B": NB.tolist(), "N_A": NA.tolist(),
                      "Sbar": (S_sum / t).tolist(), "BA_norm": torch.linalg.matrix_norm(Bb @ Ab).tolist(),
                      "rate_B_med": (lB * mu).median(1).values.tolist(),
                      "rate_A_top": (lA * nu).max(1).values.tolist()}            # per-step relaxation rates (lam_j = 1 for A)
    if not sgd:
        # predicted 2nd-half t* = -a / (2b), a = (per-step predicted loss change) - b
        h = a.steps - a.steps // 2; b = b_sum / h
        dl = (torch.tensor(out[a.steps]["loss"], device=dev) - torch.tensor(out[a.steps // 2]["loss"], device=dev)) / h
        out[a.steps].update({"b_pred": b.tolist(), "tstar_pred": (-(dl - b) / (2 * b)).tolist()})
    return out


def run(rank, lrs, a, dev):
    g = torch.Generator(device=dev).manual_seed(a.seed)
    d, L = a.d, len(lrs)
    rn = lambda *s: torch.randn(*s, generator=g, device=dev)
    inst = linear_instance(a, rn, dev)
    Dst, lam, Qx, Lx, Sig = inst.Dst, inst.lam, inst.Qx, inst.Lx, inst.Sig
    A = (rn(rank, d) / math.sqrt(d)).expand(L, rank, d).clone()
    eta = torch.tensor(lrs, device=dev, dtype=torch.float32).view(L, 1, 1)
    B = torch.zeros(L, d, rank, device=dev)
    if a.meanflow:
        return meanflow(A, Dst, Sig, lam, Qx, eta, a, dev)
    step = {"signsgd": torch.sign, "polar": polar, "polora": polar, "frob": polar,
            "sgd": lambda G: G}[a.opt]   # sgd: plain gradient step, no momentum
    assert not (a.opt == "frob" and a.drain), "--drain steps with the raw map; use --drop for --opt frob"
    def fstep(MB, MA, A, B, a_on):
        """Factor steps from the step inputs MB, MA; a_on = A is trained this step."""
        if a.opt == "frob":
            # polar directions on both factors, merged first-order step rescaled to ||dB A + B dA||_F = eta
            dB = -polar(MB)
            dA = -polar(MA) if a.train_A and a_on else torch.zeros_like(A)
            c = eta.view(-1) / (torch.linalg.matrix_norm(dB @ A + B @ dA) + 1e-30)
            return c.view(-1, 1, 1) * dB, c.view(-1, 1, 1) * dA
        if a.opt == "polora":
            # PoLoRA magnitude rule (optim.py, c_A = c_B = 1): rho = eta / (smax(A) + smax(B)); each factor step is the
            # polar direction rescaled to spectral norm rho, so ||dB A + B dA||_2 <= eta. No diagonal whitening here.
            rho = (eta.view(-1) / (smax(A) + smax(B) + 1e-30)).view(-1, 1, 1)
            WB = polar(MB); dB = -rho * WB / (smax(WB).view(-1, 1, 1) + 1e-30)
            if a.train_A and a_on:
                WA = polar(MA); return dB, -rho * WA / (smax(WA).view(-1, 1, 1) + 1e-30)
            return dB, torch.zeros_like(A)
        dB = -eta * step(MB)
        return dB, (-eta * step(MA) if a.train_A and a_on else torch.zeros_like(A))   # G_A = 0 at B = 0 (t = 1)
    def pop(A, B):
        E = B @ A - Dst
        return 0.5 * ((E @ Sig) * E).sum((1, 2))
    # residual E = B A - D* and grad_W L = E Sigma of the CURRENT (A, B), computed once per state: the step loop, the
    # probes and the post-update population loss all read them (same expressions as before, so bitwise-equal values)
    st = {}
    def resid():
        if "E" not in st:
            st["E"] = B @ A - Dst
        return st["E"]
    def resid_sig():
        if "ES" not in st:
            st["ES"] = resid() @ Sig
        return st["ES"]
    def pop_cur():
        return 0.5 * (resid_sig() * resid()).sum((1, 2))
    S_sum, evals, out = torch.zeros(L, device=dev), set(a.evals), {}
    Sx_sum = torch.zeros(L, device=dev)
    # mean population loss over the last tenth of the run: a normalized step never converges at constant S, so the
    # final-iterate loss carries the oscillation phase; the tail mean removes it (key loss_tail in the last record)
    tail_sum, tail_n, tail_from = torch.zeros(L, device=dev, dtype=torch.float64), 0, a.steps - max(a.steps // 10, 1)
    al_sum = torch.zeros(L, device=dev)
    sn_sum = torch.zeros(L, 4, device=dev)
    sr_sum, sr_n = torch.zeros(L, device=dev, dtype=torch.float64), 0
    fo_sum = torch.zeros(L, 3, device=dev)
    fo_late = torch.zeros(L, 3, device=dev)
    pq_nb = 10                                                          # --pq_probe: time bins of steps // 10
    pq_sum = torch.zeros(L, pq_nb, len(PQ_KEYS), device=dev, dtype=torch.float64)
    pq_loss = torch.zeros(L, pq_nb, device=dev, dtype=torch.float64)
    if a.diag_modes:
        # weight-space Hessian of the population loss is I_d (x) Sigma: curvature modes = Sigma's eigenvectors q_j (eigenvalue
        # lam_j, multiplicity d). Modes binned by index octave j in [2^k, 2^(k+1)). Per bin, 2nd-half means sampled every
        # diag_every steps: ell = sum 1/2 lam_j ||E q_j||^2 (loss), a1 = sum lam_j <E q_j, U q_j> (first-order loss change),
        # b2 = sum 1/2 lam_j ||U q_j||^2 (second-order), sE = sum ||U q_j||^2 (step energy), c = sum ||(G_W - E Sigma) q_j||^2
        # (gradient-noise energy, G_W = R X^T / batch the full-weight minibatch gradient), cb = sum lam_j * that,
        # sB / sA = ||dB A q_j||^2 / ||B dA q_j||^2 (step energy split by factor)
        jj = torch.arange(1, d + 1, device=dev); md_bin = torch.floor(torch.log2(jj.float())).long(); md_nb = int(md_bin.max()) + 1
        md_oh = torch.zeros(d, md_nb, device=dev); md_oh[torch.arange(d, device=dev), md_bin] = 1.0
        MD_KEYS = ["ell", "a1", "b2", "sE", "c", "cb", "sB", "sA"]
        md_sum = torch.zeros(L, len(MD_KEYS), md_nb, device=dev, dtype=torch.float64); md_n = 0
        ell_of = lambda E: (0.5 * lam * (E @ Qx).square().sum(1)) @ md_oh                          # L x nb
        md_ell0 = ell_of((B @ A - Dst))
    for t in range(1, a.steps + 1):
        X = Lx @ rn(d, a.batch)
        R = resid() @ X - a.noise_std * rn(d, a.batch)
        if a.noise_free:
            # population gradients (draws above kept so the RNG stream matches the noisy run)
            ES = resid_sig()
            GB, GA = ES @ A.transpose(1, 2), B.transpose(1, 2) @ ES
        else:
            GB = (R @ (A @ X).transpose(1, 2)) / a.batch
            GA = (B.transpose(1, 2) @ R @ X.T) / a.batch if a.train_A else None
        MB, MA = GB, GA                                                 # step inputs (raw gradients unless beta1 > 0)
        if a.beta1:
            # EMA momentum on the factor gradients before the step map, as in the real PoLoRA (beta1 = 0.9)
            mB = GB.clone() if t == 1 else a.beta1 * mB + (1 - a.beta1) * GB
            MB = mB
            if a.train_A and t > 1:
                mA = GA.clone() if t == 2 else a.beta1 * mA + (1 - a.beta1) * GA
                MA = mA
        dB, dA = fstep(MB, MA, A, B, t > 1)
        U = dB @ A + B @ dA
        S_sum += torch.linalg.matrix_norm(U)
        US = U @ Sig; uSu = (US * U).sum((1, 2))                       # U Sigma and <U Sigma, U>, shared by the probes below
        Sx_sum += uSu.clamp_min(0).sqrt()                              # ||U Sigma^1/2||_F, feature change per step
        ESw = resid_sig()                                              # grad_W L before this step's update
        fo = torch.stack([-(ESw * U).sum((1, 2)), 0.5 * uSu, U.square().sum((1, 2))], 1)
        fo_sum += fo
        if t > a.steps - a.steps // 4:
            fo_late += fo
        if t > a.steps - 200:
            # input alignment of the step: ||U Sigma^1/2||_F^2 / (||U||_F^2 tr(Sigma)/d); 1 = blind to Sigma_x
            al_sum += uSu / (U.square().sum((1, 2)) * (torch.trace(Sig) / d))
            if a.srank and t % 20 == 0:
                # stable rank of the merged step, ||U||_F^2 / ||U||_2^2 (U has rank <= 2r)
                sv = torch.linalg.matrix_norm(U.double(), ord=2)
                sr_sum += U.double().square().sum((1, 2)) / sv.square(); sr_n += 1
            # signal and noise of the factor gradients: population gradients and per-entry rms of (batch - population)
            PB, PA = ESw @ A.transpose(1, 2), B.transpose(1, 2) @ ESw
            sn_sum += torch.stack([PB.square().sum((1, 2)), PA.square().sum((1, 2)),
                                   (GB - PB).square().mean((1, 2)),
                                   (GA - PA).square().mean((1, 2)) if GA is not None else torch.zeros(L, device=dev)], 1)
            # measured per-step loss change split: first order -<grad_W L, U> (grad_W L = E Sigma) and second order
            # 1/2 ||U Sigma^1/2||_F^2 (exact for this quadratic loss, merged-step part only)
        if a.pq_probe:
            # Per-step loss change along the FACTOR path (A + s dA, B + s dB), mirroring train.py's loss_delta probe but
            # on the exact population loss: f(s) = L(s) - L(0) = c1 s + c2 s^2 + c3 s^3 + c4 s^4 with W(s) = W + s U + s^2 V,
            # U = dB A + B dA, V = dB dA. Probe convention: a = 4 f(1/2) - f(1), b = 2 (f(1) - 2 f(1/2)); P = -a, Q = b.
            V = dB @ dA
            c1 = (ESw * U).sum((1, 2)); c2u = 0.5 * uSu; c2v = (ESw * V).sum((1, 2))
            c3 = (US * V).sum((1, 2)); c4 = 0.5 * ((V @ Sig) * V).sum((1, 2))
            f1 = c1 + c2u + c2v + c3 + c4; fh = c1 / 2 + (c2u + c2v) / 4 + c3 / 8 + c4 / 16
            Pp, Qp = -(4 * fh - f1), 2 * (f1 - 2 * fh)
            Sn, gn = torch.linalg.matrix_norm(U), torch.linalg.matrix_norm(ESw)
            pq_sum[:, (t - 1) * pq_nb // a.steps] += torch.stack([
                Pp, Qp, Sn, -c1, c2u, c2v, c3, c4, gn, -c1 / (gn * Sn + 1e-30), 2 * c2u / (Sn.square() + 1e-30),
                Pp * Sn / (2 * Qp), torch.linalg.matrix_norm(V), Sn.square(), f1, torch.ones_like(Sn)], 1).double()
        if a.diag_modes and t > a.steps // 2 and t % a.diag_every == 0:
            EQ, UQ = resid() @ Qx, U @ Qx
            GW = (R @ X.T) / a.batch if not a.noise_free else ESw
            NQ = (GW - ESw) @ Qx; sBQ, sAQ = (dB @ A) @ Qx, (B @ dA) @ Qx
            md_sum += torch.stack([0.5 * lam * EQ.square().sum(1), lam * (EQ * UQ).sum(1), 0.5 * lam * UQ.square().sum(1),
                                   UQ.square().sum(1), NQ.square().sum(1), lam * NQ.square().sum(1),
                                   sBQ.square().sum(1), sAQ.square().sum(1)], 1).matmul(md_oh).double(); md_n += 1
        A, B = A + dA, B + dB
        st.clear()                                                     # new state: E, E Sigma recomputed on demand
        if t > tail_from:
            tail_sum += pop_cur().double(); tail_n += 1
        if a.pq_probe and t % (a.steps // pq_nb) == 0:
            pq_loss[:, t // (a.steps // pq_nb) - 1] = pop_cur().double()
        if t in evals:
            out[t] = {"loss": pop_cur().tolist(), "Sbar": (S_sum / t).tolist(), "Sxbar": (Sx_sum / t).tolist(),
                      "BA_norm": torch.linalg.matrix_norm(B @ A).tolist()}     # ||Delta W_t||_F, final adapter displacement
    out[a.steps]["loss_tail"] = (tail_sum / max(tail_n, 1)).tolist()
    q1 = Qx[:, 0]
    out[a.steps].update({
        "align": (al_sum / 200).tolist(),
        # last-200-step means: [||G_B,pop||_F^2, ||G_A,pop||_F^2, sigma_B^2, sigma_A^2] (sigma^2 = per-entry batch-noise var)
        "signal_noise": (sn_sum / 200).tolist(),
        # whole-run means: [first-order gain -<E Sigma, U>, second-order cost 1/2 ||U Sigma^1/2||^2, ||U||_F^2]
        "step_terms": (fo_sum / a.steps).tolist(),
        "step_terms_late": (fo_late / (a.steps // 4)).tolist(),                # same, last quarter of the run
        # ||A q1||^2 / (||A||_F^2 / d): energy of A on Sigma_x's top direction relative to a random A of the same norm
        "Aq1_rel": ((A @ q1).square().sum(1) / (A.square().sum((1, 2)) / d)).tolist()})
    if a.srank:
        out[a.steps]["step_srank"] = (sr_sum / max(sr_n, 1)).tolist()   # mean stable rank of U, last 200 steps (every 20th)
    if a.diag_modes:
        out[a.steps]["L0"] = float(md_ell0[0].sum())                                # loss at BA = 0 (same for every rate)
        out[a.steps]["modes"] = {"keys": MD_KEYS, "mean": (md_sum / max(md_n, 1)).tolist(), "ell0": md_ell0[0].tolist(),
                                 "ellT": ell_of(B @ A - Dst).tolist(), "lam_bin": ((lam @ md_oh) / md_oh.sum(0)).tolist(),
                                 "n_bin": md_oh.sum(0).tolist(), "Aq": ((A @ Qx).square().sum(1) @ md_oh).tolist()}
    if a.pq_probe:
        # per rate, per time bin: sums over the bin's steps of PQ_KEYS (divide by the "n" column for means); loss at bin end
        out[a.steps]["pq"] = {"keys": PQ_KEYS, "sum": pq_sum.tolist(), "loss_end": pq_loss.tolist()}
    if a.drop:
        # drop test through the run's own step map (momentum buffers continued, PoLoRA magnitude rule kept): continue at
        # eta/10 for a.drop steps; drop_floor = L(T) - L(T + drop); losses after 1/8, 1/4, 1/2, 1 of the drop recorded
        eta_run, eta = eta, 0.1 * eta; A2, B2, L0, Ld = A.clone(), B.clone(), pop(A, B), []
        mB2 = mB.clone() if a.beta1 else None; mA2 = mA.clone() if a.beta1 and a.train_A else None
        for k in range(1, a.drop + 1):
            X = Lx @ rn(d, a.batch)
            R = (B2 @ A2 - Dst) @ X - a.noise_std * rn(d, a.batch)
            GB = (R @ (A2 @ X).transpose(1, 2)) / a.batch
            GA = (B2.transpose(1, 2) @ R @ X.T) / a.batch if a.train_A else None
            if a.noise_free:
                # population gradients, as in the main loop (draws above kept for the RNG stream)
                ES2 = (B2 @ A2 - Dst) @ Sig
                GB, GA = ES2 @ A2.transpose(1, 2), (B2.transpose(1, 2) @ ES2 if a.train_A else None)
            MB, MA = GB, GA
            if a.beta1:
                mB2 =a.beta1 * mB2 + (1 - a.beta1) * GB; MB = mB2
                if a.train_A:
                    mA2 = a.beta1 * mA2 + (1 - a.beta1) * GA; MA = mA2
            dB2, dA2 = fstep(MB, MA, A2, B2, True)
            A2, B2 = A2 + dA2, B2 + dB2
            if k in (a.drop // 8, a.drop // 4, a.drop // 2, a.drop):
                Ld.append(pop(A2, B2).tolist())
        eta = eta_run
        out[a.steps]["drop_floor"] = (L0 - pop(A2, B2)).tolist()
        out[a.steps]["drop_losses"] = Ld
    if a.drain:
        # floor test: continue at eta/10 for a.drain steps; floor = L(T) - L(T + drain), same as the real-model drop test
        A2, B2, L0 = A.clone(), B.clone(), pop(A, B)
        for _ in range(a.drain):
            X = Lx @ rn(d, a.batch)
            R = (B2 @ A2 - Dst) @ X - a.noise_std * rn(d, a.batch)
            GB = (R @ (A2 @ X).transpose(1, 2)) / a.batch
            dB = -0.1 * eta * step(GB)
            dA = -0.1 * eta * step((B2.transpose(1, 2) @ R @ X.T) / a.batch) if a.train_A else 0
            A2, B2 = A2 + dA, B2 + dB
        out[a.steps]["floor"] = (L0 - pop(A2, B2)).tolist()
    if a.noise_probe:
        # update-noise probe, as lora_playground/update_noise.py: from the final state (momentum as is), take one step
        # on K fresh batches; N = between-draw RMS scatter of U, signal = ||E U||_F bias-corrected; at batch and batch/4
        for key, nb in (("noise_probe", a.batch), ("noise_probe_q", max(a.batch // 4, 1))):
            Us = []
            for _ in range(a.noise_probe):
                X = Lx @ rn(d, nb)
                R = (B @ A - Dst) @ X - a.noise_std * rn(d, nb)
                GB = (R @ (A @ X).transpose(1, 2)) / nb
                GA = (B.transpose(1, 2) @ R @ X.T) / nb
                MB = a.beta1 * mB + (1 - a.beta1) * GB if a.beta1 else GB
                MA = a.beta1 * mA + (1 - a.beta1) * GA if a.beta1 else GA
                dBp, dAp = fstep(MB, MA, A, B, True)
                Us.append(dBp @ A + B @ dAp)
            Us = torch.stack(Us); K = len(Us); Ub = Us.mean(0)
            N2 = (Us - Ub).square().sum((2, 3)).sum(0) / (K - 1)
            sig2 = (Ub.square().sum((1, 2)) - N2 / K).clamp_min(0)
            out[a.steps][key] = (N2.sqrt() / sig2.sqrt()).tolist()        # N / signal per rate
    if getattr(a, "snr_probe", 0):
        # weight-space gradient SNR at the final state: gbar = E Sigma (population gradient), per-sample noise
        # tr C_1 = E||r x^T - gbar||_F^2 = E[||r||^2 ||x||^2] - ||gbar||^2 from snr_probe fresh samples.
        # B_simple = tr C_1 / ||gbar||^2 (the batch at which SNR_W = 1, McCandlish et al.'s simple noise scale)
        E = B @ A - Dst; gbar = E @ Sig
        X = Lx @ rn(d, a.snr_probe)
        R = E @ X - a.noise_std * rn(d, a.snr_probe)
        trC1 = (R.square().sum(1) * X.square().sum(0)).mean(1) - gbar.square().sum((1, 2))
        out[a.steps]["B_simple"] = (trC1 / gbar.square().sum((1, 2))).tolist()
    return out




def add_args(p):
    """CLI flags of the linear toy (identical to the former scripts/toy/mse_lora_toy.py, plus --opt frob, --snr_probe)."""
    p.add_argument("--opt", choices=["signsgd", "polar", "polora", "sgd", "frob"], default="polar")
    p.add_argument("--train_A", action="store_true")
    p.add_argument("--d", type=int, default=1024); p.add_argument("--ranks", default="4,16,64,256")
    p.add_argument("--lr_min", type=float, default=1e-4); p.add_argument("--lr_max", type=float, default=1.0)
    p.add_argument("--n_lr", type=int, default=25); p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--evals", default="300,1000,3000"); p.add_argument("--batch", type=int, default=64)
    p.add_argument("--alpha", type=float, default=0.5); p.add_argument("--xalpha", type=float, default=1.0)
    p.add_argument("--dnorm", type=float, default=1.0); p.add_argument("--noise_std", type=float, default=4.0)
    p.add_argument("--seed", type=int, default=0); p.add_argument("--device", default="cuda"); p.add_argument("--out", default=None)
    p.add_argument("--drop", type=int, default=0,
                   help=">0: drop test through the run's step map (momentum and magnitude rule kept) at eta/10")
    p.add_argument("--drain", type=int, default=0, help=">0: floor test, continue at eta/10 for this many steps")
    p.add_argument("--uninformative_top", type=int, default=0, help="k>0: remove the teacher's component on Sigma_x's top-k directions")
    p.add_argument("--noise_free", action="store_true", help="step on the population gradient (same RNG stream); progress-only reference")
    p.add_argument("--spike", type=float, default=0.0, help=">0: set lam_1/mean(lam) to this value (default power law gives ~136 at d=1024)")
    p.add_argument("--srank", dest="srank", action="store_true", default=False,
                   help="step_srank probe: mean stable rank of U over the last 200 steps, every 20th (fp64 SVDs, ~2 min "
                        "per rank on an A6000). Opt-in; it was ON by default (off with --no_srank) before the toy speed-up")
    p.add_argument("--no_srank", dest="srank", action="store_false", default=False,
                   help="no-op, kept for old launchers (step_srank is off unless --srank)")
    p.add_argument("--noise_probe", type=int, default=0, help="K>0: final-state update-noise probe with K fresh batches")
    p.add_argument("--snr_probe", type=int, default=0, help="n>0: final-state B_simple = tr C_1 / ||gbar||^2 from n samples")
    p.add_argument("--beta1", type=float, default=0.0, help="EMA momentum on factor gradients before the step map (0 = none)")
    p.add_argument("--teacher_k", type=int, default=0, help="k>0: teacher = k equal top singular values plus a power-law tail")
    p.add_argument("--teacher_tail", type=float, default=0.0, help="fraction of ||D*||_F^2 in the tail when --teacher_k > 0")
    p.add_argument("--pq_probe", action="store_true",
                   help="per-step factor-path loss-change coefficients P, Q (train.py loss_delta convention), exact on the "
                        "population loss, with their decomposition; binned into 10 time bins (steps must divide by 10)")
    p.add_argument("--diag_modes", action="store_true",
                   help="per-curvature-mode (Sigma eigenbasis, octave bins) loss / step-energy / gradient-noise diagnostics, 2nd half")
    p.add_argument("--diag_every", type=int, default=10, help="--diag_modes sampling interval (steps)")
    p.add_argument("--meanflow", action="store_true",
                   help="no-sampling central-flow prediction of loss and Sbar from the instance spectra (see meanflow())")
    return p


def parse(argv=None):
    a = add_args(argparse.ArgumentParser()).parse_args(argv)
    a.evals = [int(x) for x in a.evals.split(",")]
    return a


def ladders(a, verbose=True):
    """Run the rate ladder at every rank of a.ranks; per rank and eval step add S_star, eta_star, BA_star, Sx_star
    (vertices against the loss), edge flag and Lmin. Returns (lrs, {rank: {T: record}})."""
    lrs = list(np.exp(np.linspace(np.log(a.lr_min), np.log(a.lr_max), a.n_lr)))
    res = {}
    for r in [int(x) for x in a.ranks.split(",")]:
        res[r] = run(r, lrs, a, a.device)
        for T, v in res[r].items():
            Lv, Sv = np.array(v["loss"]), np.array(v["Sbar"]); ok = np.isfinite(Lv); i = int(np.nanargmin(np.where(ok, Lv, np.inf)))
            S_star, e1 = vertex(Sv, Lv, i); eta_star, e2 = vertex(np.array(lrs), Lv, i)
            BA_star, _ = vertex(np.array(v["BA_norm"]), Lv, i)          # ||BA||_F at the loss-optimal rate
            v.update({"S_star": S_star, "eta_star": eta_star, "BA_star": BA_star, "edge": bool(e1 or e2), "Lmin": float(Lv[i])})
            if "Sxbar" in v:
                v["Sx_star"] = vertex(np.array(v["Sxbar"]), Lv, i)[0]
        last = res[r][a.steps]
        if verbose:
            print(f"r{r}: S*={last['S_star']:.4g} eta*={last['eta_star']:.3g} BA*={last['BA_star']:.4g} Lmin={last['Lmin']:.4f}{' EDGE' if last['edge'] else ''}", flush=True)
    return lrs, res


def main(argv=None):
    a = parse(argv)
    lrs, res = ladders(a)
    if a.out:
        json.dump({"args": vars(a), "lrs": lrs, "res": {str(r): {str(T): v for T, v in d.items()} for r, d in res.items()}}, open(a.out, "w"))
