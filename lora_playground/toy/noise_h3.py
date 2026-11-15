"""H3 toy: linear teacher-student LoRA with a choice of GRADIENT-NOISE MODEL (ported from scripts/toy/h3_noise_toy.py;
same flags, seed -> same instance, trajectory and JSON). Instance from lora_playground.toy.population.linear_instance
(same RNG order as `toy.py linear`; its teacher_k / spike options are not exposed here), polora and sgd paths and
--pq_probe semantics as in lora_playground.toy.linear.

Loss L(W) = 1/2 E[(W x - y)^T Omega (W x - y)], y = W* x + eps, W* = W0 + D*, student W0 + B A (PEFT shapes, A: r x d,
B: d x r, B = 0 at init). Hessian H = Omega (x) Sigma (Omega = I by default, as in the linear toy). Population excess
loss 1/2 tr(Omega E Sigma E^T), E = B A - D*. Minibatch gradient G_W = Omega R X^T / n, R = E X - eps.

Noise models (all keep E[G_W] = Omega E Sigma):
  label   : eps ~ noise_std * N(0, Omega^-q) (q = --noise_out_pow; gradient-noise covariance noise_std^2 Omega^(2-q) (x)
            Sigma / n, so q = 1 gives C proportional to H on both sides, q = 2 gives an output-isotropic C). Fresh x.
  mult    : noise_std = 0 is the multiplicative case: G_W - E Sigma = E (X X^T / n - Sigma); state-dependent, scales with
            the residual. Use with --noise_std 0 (any label noise is added on top).
  heavy   : per-example scale zeta_i (x_i and eps_i both multiplied by zeta_i), zeta^2 = (nu - 2) / chi2_nu, E zeta^2 = 1,
            infinite 4th moment for nu <= 4 (per-example gradient norms ~ zeta^2: heavy-tailed).
  seq     : batch = n / seq_len sequences of seq_len tokens; tokens of a sequence share a latent: x = sqrt(1-c) z_i +
            sqrt(c) z_seq, eps likewise (correlated tokens, Sigma unchanged).
  synth   : no samples; G_W = Omega E Sigma + Gaussian noise with covariance s Omega^a (x) Sigma^c (a = --syn_out_pow,
            c = --syn_in_pow; trace equal to the label case). c = 1 (a = 1) is label noise without the sample
            randomness of X; c = 2 concentrates the noise on high-curvature modes, c = 0 is curvature-blind.
  --n_train > 0: draw minibatches from a FIXED pool of n_train examples (finite training set); loss is still population.
Optimizers: polora (polar directions, rho = eta / (smax A + smax B), each factor step at spectral norm rho; beta1 EMA
momentum on factor gradients) and sgdm (dB = -eta m_B, dA = -eta m_A, same EMA momentum).
Probes (as `toy.py linear --pq_probe`): f(s) along the factor path, P = -(4 f(1/2) - f(1)), Q = 2 (f(1) - 2 f(1/2)),
t* = P / (2 Q), 10 time bins. --diag_modes: second-half per-curvature-bin means in the eigenbasis of H (eigenvalue
h = omega_k lam_j, octave bins of h): step energy |U'|^2, b-share 1/2 h |U'|^2, gradient-noise energy |N'|^2,
population-gradient energy |G'|^2, loss 1/2 h |E'|^2, first-order term a1 = h E' U' (c1 per bin; a1 + b2 summed
over bins = c1 + c2u).
Usage: python scripts/toy/toy.py noise_h3 [flags]"""
import argparse
import json
import math

import numpy as np
import torch

from lora_playground.toy.analysis import vertex
from lora_playground.toy.linalg import polar, smax
from lora_playground.toy.population import linear_instance

PQ_KEYS = ["P", "Q", "S", "lin", "c2u", "c2v", "c3", "c4", "gnorm", "cos", "kappa", "Svert", "Vnorm", "S2", "f1", "n"]
MD_KEYS = ["sE", "b2", "nE", "gE", "ell", "sB", "sA", "a1"]


def run(rank, lrs, a, dev):
    g = torch.Generator(device=dev).manual_seed(a.seed)
    d, L = a.d, len(lrs)
    rn = lambda *s: torch.randn(*s, generator=g, device=dev)
    # instance: lora_playground.toy.population (RNG order Q1, Q2, Qx; teacher_k / spike off), uninformative_top applied
    inst = linear_instance(a, rn, dev)
    Dst, lam, Qx, Lx, Sig = inst.Dst, inst.lam, inst.Qx, inst.Lx, inst.Sig
    A = (rn(rank, d) / math.sqrt(d)).expand(L, rank, d).clone()
    # output curvature Omega (drawn from a separate generator so omega_alpha = 0 reproduces the linear toy's stream)
    g2 = torch.Generator(device=dev).manual_seed(a.seed + 7919)
    om = torch.arange(1, d + 1, device=dev, dtype=torch.float32) ** (-a.omega_alpha); om = om / om.mean()
    Qo = torch.linalg.qr(torch.randn(d, d, generator=g2, device=dev))[0] if a.omega_alpha else torch.eye(d, device=dev)
    Om = (Qo * om) @ Qo.T
    # label-noise output covariance Omega^-q, scaled so the gradient-noise trace equals the Omega = I case
    epw = om ** (-a.noise_out_pow / 2); epw = epw * math.sqrt(d / float((om ** 2 * epw ** 2).sum()))
    Leps = Qo * epw                                                       # eps = noise_std * Leps z
    eta = torch.tensor(lrs, device=dev, dtype=torch.float32).view(L, 1, 1)
    B = torch.zeros(L, d, rank, device=dev)
    Hm = lambda M: Om @ M @ Sig if a.omega_alpha else M @ Sig            # H applied to a d x d (batched) matrix

    pool = None
    def draw(n):
        """returns X (d x n), eps (d x n) under the chosen noise model."""
        if pool is not None:
            idx = torch.randint(0, a.n_train, (n,), generator=g, device=dev)
            return pool[0][:, idx], pool[1][:, idx]
        if a.noise == "seq":
            ns = max(n // a.seq_len, 1); c = a.seq_rho
            z = math.sqrt(1 - c) * rn(d, n) + math.sqrt(c) * rn(d, ns).repeat_interleave(a.seq_len, 1)[:, :n]
            e = math.sqrt(1 - c) * rn(d, n) + math.sqrt(c) * rn(d, ns).repeat_interleave(a.seq_len, 1)[:, :n]
            return Lx @ z, a.noise_std * (Leps @ e)
        X = Lx @ rn(d, n); e = a.noise_std * (Leps @ rn(d, n))
        if a.noise == "heavy":
            # Chi2 sampling takes no generator: seed a forked global RNG from the run's generator g so heavy-noise runs
            # are reproducible (the pre-port script drew from the unseeded global RNG)
            sub = int(torch.randint(0, 2 ** 62, (1,), generator=g, device=dev))
            with torch.random.fork_rng(devices=[torch.device(dev)] if torch.device(dev).type == "cuda" else []):
                torch.manual_seed(sub)
                chi = torch.distributions.Chi2(torch.tensor(float(a.heavy_nu), device=dev)).sample((n,))
            zeta = ((a.heavy_nu - 2) / chi).sqrt()
            X, e = X * zeta, e * zeta
        return X, e
    if a.n_train:
        pool = draw(a.n_train)
    if a.noise == "synth":
        # trace normalised to the label-noise case: tr C = noise_std^2 d^2 / batch
        po, pi = om ** a.syn_out_pow, lam ** a.syn_in_pow
        sc = a.noise_std * math.sqrt(d * d / (a.batch * float(po.sum()) * float(pi.sum())))
        syn_o = sc * (Qo * po.sqrt()) @ Qo.T; syn_i = (Qx * pi.sqrt()) @ Qx.T

    def fstep(MB, MA, A, B, a_on):
        if a.opt == "polora":
            rho = (eta.view(-1) / (smax(A) + smax(B) + 1e-30)).view(-1, 1, 1)
            WB = polar(MB); dB = -rho * WB / (smax(WB).view(-1, 1, 1) + 1e-30)
            if a_on:
                WA = polar(MA); return dB, -rho * WA / (smax(WA).view(-1, 1, 1) + 1e-30)
            return dB, torch.zeros_like(A)
        return -eta * MB, (-eta * MA if a_on else torch.zeros_like(A))
    def pop(A, B):
        E = B @ A - Dst
        return 0.5 * (Hm(E) * E).sum((1, 2))
    # residual E = B A - D* and grad_W L = H[E] of the CURRENT (A, B), computed once per state and shared by the step,
    # the probes and the post-update population loss (same expressions as before, so bitwise-equal values)
    st = {}
    def resid():
        if "E" not in st:
            st["E"] = B @ A - Dst
        return st["E"]
    def resid_h():
        if "HE" not in st:
            st["HE"] = Hm(resid())
        return st["HE"]
    def pop_cur():
        return 0.5 * (resid_h() * resid()).sum((1, 2))

    S_sum, evals, out = torch.zeros(L, device=dev), set(a.evals), {}
    pq_nb = 10
    pq_sum = torch.zeros(L, pq_nb, len(PQ_KEYS), device=dev, dtype=torch.float64)
    pq_loss = torch.zeros(L, pq_nb, device=dev, dtype=torch.float64)
    L0 = float(pop(A[:1], B[:1])[0])
    if a.diag_modes:
        h = om.view(d, 1) * lam.view(1, d)                                 # eigenvalue of H on (output k, input j)
        lb = torch.floor(torch.log2(h)).long(); lb = lb - lb.min(); nbin = int(lb.max()) + 1
        oh = torch.zeros(d * d, nbin, device=dev); oh[torch.arange(d * d, device=dev), lb.view(-1)] = 1.0
        md_sum = torch.zeros(L, len(MD_KEYS), nbin, device=dev, dtype=torch.float64); md_n = 0
        # to the eigenbasis of H (Qo = I when omega_alpha = 0: the identity product is skipped, same values)
        rot = (lambda M: Qo.T @ M @ Qx) if a.omega_alpha else (lambda M: M @ Qx)
        binsum = lambda M: (M.reshape(L, d * d) @ oh)                     # L x nbin
        # marginal (index-octave) bins: output mode k of Omega (k = 1..d by decreasing omega), input mode j of Sigma
        ib = torch.floor(torch.log2(torch.arange(1, d + 1, device=dev).float())).long(); nmb = int(ib.max()) + 1
        ohm = torch.zeros(d, nmb, device=dev); ohm[torch.arange(d, device=dev), ib] = 1.0
        MG_KEYS = ["b2", "sB", "sA", "a1", "colB", "colB_state", "rowA", "rowA_state"]
        mo_sum = torch.zeros(L, len(MG_KEYS), nmb, device=dev, dtype=torch.float64)
        mi_sum = torch.zeros(L, len(MG_KEYS), nmb, device=dev, dtype=torch.float64)
    for t in range(1, a.steps + 1):
        if a.noise == "synth":
            # population gradient plus Gaussian noise with covariance s Omega^a (x) Sigma^c (shared across rates)
            GW = resid_h() + syn_o @ rn(d, d) @ syn_i
            GB, GA = GW @ A.transpose(1, 2), B.transpose(1, 2) @ GW
        else:
            X, e = draw(a.batch)
            R = resid() @ X - e
            if a.omega_alpha:
                R = Om @ R
            GB = (R @ (A @ X).transpose(1, 2)) / a.batch
            GA = (B.transpose(1, 2) @ R @ X.T) / a.batch
        mB = GB.clone() if t == 1 else a.beta1 * mB + (1 - a.beta1) * GB
        MB = mB
        if t > 1:
            mA = GA.clone() if t == 2 else a.beta1 * mA + (1 - a.beta1) * GA
        MA = mA if t > 1 else None
        dB, dA = fstep(MB, MA, A, B, t > 1)
        U = dB @ A + B @ dA
        S_sum += torch.linalg.matrix_norm(U)
        E0 = resid()
        ESw = resid_h()                                                    # grad_W L before this step
        US, V = Hm(U), dB @ dA
        c1 = (ESw * U).sum((1, 2)); c2u = 0.5 * (US * U).sum((1, 2)); c2v = (ESw * V).sum((1, 2))
        c3 = (US * V).sum((1, 2)); c4 = 0.5 * (Hm(V) * V).sum((1, 2))
        f1 = c1 + c2u + c2v + c3 + c4; fh = c1 / 2 + (c2u + c2v) / 4 + c3 / 8 + c4 / 16
        Pp, Qp = -(4 * fh - f1), 2 * (f1 - 2 * fh)
        Sn, gn = torch.linalg.matrix_norm(U), torch.linalg.matrix_norm(ESw)
        pq_sum[:, (t - 1) * pq_nb // a.steps] += torch.stack([
            Pp, Qp, Sn, -c1, c2u, c2v, c3, c4, gn, -c1 / (gn * Sn + 1e-30), 2 * c2u / (Sn.square() + 1e-30),
            Pp * Sn / (2 * Qp), torch.linalg.matrix_norm(V), Sn.square(), f1, torch.ones_like(Sn)], 1).double()
        if a.diag_modes and t > a.steps // 2 and t % a.diag_every == 0:
            if a.noise != "synth":
                GW = (R @ X.T) / a.batch
            Ur, Er, Nr, Gr = rot(U), rot(E0), rot(GW - ESw), rot(ESw)
            hh = h.view(1, d, d)
            sBr, sAr = rot(dB @ A).square(), rot(B @ dA).square()
            md_sum += torch.stack([binsum(Ur.square()), binsum(0.5 * hh * Ur.square()), binsum(Nr.square()),
                                   binsum(Gr.square()), binsum(0.5 * hh * Er.square()),
                                   binsum(sBr), binsum(sAr),
                                   binsum(hh * Er * Ur)], 1).double(); md_n += 1
            # marginals over output (sum over input index) and input (sum over output index). colB = |Qo^T dB|^2 per
            # output mode (column space of the B step), colB_state = same for B; rowA / rowA_state = |dA Qx|^2, |A Qx|^2
            full = [0.5 * hh * Ur.square(), sBr, sAr, hh * Er * Ur]
            cB, cBs = (Qo.T @ dB).square().sum(2), (Qo.T @ B).square().sum(2)
            rA, rAs = (dA @ Qx).square().sum(1), (A @ Qx).square().sum(1)
            mo_sum += torch.stack([M.sum(2) @ ohm for M in full] + [cB @ ohm, cBs @ ohm, (rA @ ohm) * 0, (rAs @ ohm) * 0], 1).double()
            mi_sum += torch.stack([M.sum(1) @ ohm for M in full] + [(cB @ ohm) * 0, (cBs @ ohm) * 0, rA @ ohm, rAs @ ohm], 1).double()
        A, B = A + dA, B + dB
        st.clear()                                                         # new state: E, H[E] recomputed on demand
        if t % (a.steps // pq_nb) == 0:
            pq_loss[:, t // (a.steps // pq_nb) - 1] = pop_cur().double()
        if t in evals:
            out[t] = {"loss": pop_cur().tolist(), "Sbar": (S_sum / t).tolist(),
                      "BA_norm": torch.linalg.matrix_norm(B @ A).tolist()}
    out[a.steps]["L0"] = L0
    out[a.steps]["pq"] = {"keys": PQ_KEYS, "sum": pq_sum.tolist(), "loss_end": pq_loss.tolist()}
    if a.diag_modes:
        hb = (h.view(-1) @ oh) / oh.sum(0).clamp_min(1)
        out[a.steps]["modes"] = {"keys": MD_KEYS, "mean": (md_sum / max(md_n, 1)).tolist(), "h_bin": hb.tolist(),
                                 "n_bin": oh.sum(0).tolist(),
                                 "marg_keys": MG_KEYS, "out": (mo_sum / max(md_n, 1)).tolist(), "in": (mi_sum / max(md_n, 1)).tolist(),
                                 "om_bin": ((om @ ohm) / ohm.sum(0)).tolist(), "lam_bin": ((lam @ ohm) / ohm.sum(0)).tolist()}
    return out


def add_args(p):
    """CLI flags (identical to the former scripts/toy/h3_noise_toy.py)."""
    p.add_argument("--opt", choices=["polora", "sgdm"], default="polora"); p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--d", type=int, default=1024); p.add_argument("--ranks", default="16,256")
    p.add_argument("--lr_min", type=float, default=1e-5); p.add_argument("--lr_max", type=float, default=1e-1)
    p.add_argument("--n_lr", type=int, default=25); p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--evals", default="500,1000,2000"); p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--alpha", type=float, default=0.5); p.add_argument("--xalpha", type=float, default=1.0)
    p.add_argument("--dnorm", type=float, default=1.0); p.add_argument("--noise_std", type=float, default=4.0)
    p.add_argument("--uninformative_top", type=int, default=1)
    p.add_argument("--noise", choices=["label", "mult", "heavy", "seq", "synth"], default="label")
    p.add_argument("--heavy_nu", type=float, default=3.0); p.add_argument("--seq_len", type=int, default=64)
    p.add_argument("--seq_rho", type=float, default=0.5); p.add_argument("--n_train", type=int, default=0)
    p.add_argument("--omega_alpha", type=float, default=0.0, help="output curvature Omega eigenvalues ~ k^-omega_alpha (0 = I)")
    p.add_argument("--noise_out_pow", type=float, default=1.0, help="label noise cov ~ Omega^-q (1: C ~ H; 2: output-isotropic C)")
    p.add_argument("--syn_in_pow", type=float, default=1.0, help="synth: input-side noise covariance Sigma^c")
    p.add_argument("--syn_out_pow", type=float, default=1.0, help="synth: output-side noise covariance Omega^a")
    p.add_argument("--diag_modes", action="store_true"); p.add_argument("--diag_every", type=int, default=20)
    p.add_argument("--seed", type=int, default=1); p.add_argument("--device", default="cuda"); p.add_argument("--out", default=None)
    return p


def parse(argv=None):
    a = add_args(argparse.ArgumentParser()).parse_args(argv); a.evals = [int(x) for x in a.evals.split(",")]
    assert a.steps in a.evals and a.steps % 10 == 0
    return a


def main(argv=None):
    a = parse(argv)
    torch.backends.cuda.matmul.allow_tf32 = False
    lrs = list(np.exp(np.linspace(np.log(a.lr_min), np.log(a.lr_max), a.n_lr)))
    res = {}
    for r in [int(x) for x in a.ranks.split(",")]:
        res[r] = run(r, lrs, a, a.device)
        for T, v in res[r].items():
            Lv, Sv = np.array(v["loss"]), np.array(v["Sbar"]); ok = np.isfinite(Lv); i = int(np.nanargmin(np.where(ok, Lv, np.inf)))
            S_star, e1 = vertex(Sv, Lv, i); eta_star, e2 = vertex(np.array(lrs), Lv, i)
            BA_star, _ = vertex(np.array(v["BA_norm"]), Lv, i)
            v.update({"S_star": S_star, "eta_star": eta_star, "BA_star": BA_star, "edge": bool(e1 or e2), "Lmin": float(Lv[i])})
        last = res[r][a.steps]
        print(f"r{r}: S*={last['S_star']:.4g} eta*={last['eta_star']:.3g} BA*={last['BA_star']:.4g} Lmin={last['Lmin']:.4f} L0={last['L0']:.4f}{' EDGE' if last['edge'] else ''}", flush=True)
        if a.out:
            json.dump({"args": vars(a), "lrs": lrs, "res": {str(r): {str(T): v for T, v in dd.items()} for r, dd in res.items()}}, open(a.out, "w"))

