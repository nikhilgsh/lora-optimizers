"""H2 toy: does STATE-DEPENDENT curvature (a nonlinear loss in the adapted weight) put a LoRA toy in the real model's
regime (t* ~ 0.5-0.6 at eta*, b ~ Sbar^p with p ~ 1.2-1.4)?

    u = (W0 + B A) x                                   adapted layer (LoRA on a frozen pretrained-like W0, d x d)
    arch lin : z = u                                   (K = d logits)
    arch norm: z = V (u / rms(u))                      (RMSNorm after the adapted layer, fixed readout V, K x d)
    arch mlp : z = V act(u)                            (frozen nonlinearity + readout)
    loss ce  : train on labels y ~ softmax(z*) (teacher z* from W0 + D*); eval = KL(teacher || student), exact over K
    loss mse : train on z* + noise_std eps; eval = 1/2 ||z - z*||^2 (excess over the noise floor)
x ~ N(0, Sigma_x), Sigma_x spectrum i^-xalpha (mean 1); D* power-law singular values i^-alpha, ||D*||_F = dnorm.
W0 rows ~ N(0, w0^2 / d) so per-unit preactivations are O(w0); V entries N(0, vscale^2 / d).
Optimizer: PoLoRA magnitude rule (as mse_lora_toy.py --opt polora, beta1 EMA momentum on factor gradients), or
SGD with EMA momentum (--opt sgdm, dB = -eta m_B). Batched over the lr ladder (each lr its own copy, same data stream).

Probe (as train.py loss_delta, float64, on a fixed held-out set of n_eval inputs): along the factor path
(A + t dA, B + t dB) of the step just taken, f(t) = L(t) - L(0); a = 4 f(1/2) - f(1), b = 2 (f(1) - 2 f(1/2)).
Every probe_every steps in the second half. Reported per lr: a, b, S (= ||dB A + B dA||_F) window means;
t*_probe = -mean(a) / (2 mean(b)); slope = least-squares d L_eval / dt over the second half (from the probe's L(0));
t*_slope = -(slope - b) / (2 b) (as e4d_probe_variance.txt's t*_slope); kappa = 2 b / mean(S^2).
--spec: at the end, curvature of the eval loss along the late steps split by component: the merged-update
direction's Hessian quadratic form (Gauss-Newton + residual) via exact second differences in W along U and along V.
"""
import argparse, json, math, time
import numpy as np
import torch

from lora_playground.toy.analysis import vertex
from lora_playground.toy.linalg import polar, smax


def build(a, dev):
    g = torch.Generator(device=dev).manual_seed(a.seed)
    rn = lambda *s: torch.randn(*s, generator=g, device=dev, dtype=torch.float64)
    d, K = a.d, (a.d if a.arch == "lin" else a.K)
    lam = torch.arange(1, d + 1, device=dev, dtype=torch.float64) ** (-a.xalpha); lam = lam / lam.mean()
    Qx, _ = torch.linalg.qr(rn(d, d)); Lx = Qx * lam.sqrt()
    W0 = a.w0 * rn(d, d) / math.sqrt(d)
    s = torch.arange(1, d + 1, device=dev, dtype=torch.float64) ** (-a.alpha); s = a.dnorm * s / s.norm()
    Q1, _ = torch.linalg.qr(rn(d, d)); Q2, _ = torch.linalg.qr(rn(d, d))
    if a.sig_offset >= 0:                    # teacher input directions = input eigvecs from index sig_offset (cyclic):
        Q2 = torch.roll(Qx, -a.sig_offset, 1)  # large offset puts the signal on low-variance (flat) inputs
    Dst = (Q1 * s) @ Q2.T
    V = a.vscale * rn(K, d) / math.sqrt(d)
    Xe = Lx @ rn(d, a.n_eval)
    return dict(g=g, Lx=Lx, W0=W0, Dst=Dst, V=V, Xe=Xe, K=K)


def head(u, a, V):
    """u: (..., d, n) preactivations -> outputs z (..., K, n)."""
    if a.arch == "lin":
        return u
    if a.arch == "norm":
        return V @ (u / u.square().mean(-2, keepdim=True).add(1e-12).sqrt())
    act = {"gelu": torch.nn.functional.gelu, "tanh": torch.tanh, "relu": torch.relu, "id": lambda x: x}[a.act]
    return V @ act(u)


def per_loss(z, tgt, a, labels=None):
    """Mean over samples (last dim). ce: tgt = teacher logits; labels given -> sampled-label CE, else KL(teacher||student)."""
    if a.loss == "ce":
        ls = torch.log_softmax(z / a.temp, -2)
        if labels is not None:
            return -ls.gather(-2, labels.expand(z.shape[:-2] + (1, labels.shape[-1]))).squeeze(-2).mean(-1)
        lt = torch.log_softmax(tgt / a.temp, -2)
        return (lt.exp() * (lt - ls)).sum(-2).mean(-1)
    return 0.5 * (z - tgt).square().sum(-2).mean(-1) if labels is None else 0.5 * (z - labels).square().sum(-2).mean(-1)


def eval_loss(A, B, M, a, chunk=1024):
    """float64 eval loss per lr on the held-out set."""
    W0, V, Xe, Zt = M["W0"].double(), M["V"].double(), M["Xe"], M["Zt"]
    A, B = A.double(), B.double(); tot = 0
    for i in range(0, Xe.shape[1], chunk):
        X = Xe[:, i:i + chunk]
        u = W0 @ X + B @ (A @ X)
        tot = tot + per_loss(head(u, a, V), Zt[:, i:i + chunk], a) * X.shape[1]
    return tot / Xe.shape[1]


def floor_geometry(BA_T, BA_D, M, a, hs=(0.25, 0.5)):
    """Where the floor sits: D = BA_T - BA_drained (the displacement the drain removes). Returns per lr ||D||_F, the
    eval-loss curvature along D-hat at the drained state (central second difference at step h*||D||), and the
    quadratic floor estimate 0.5*kD*||D||^2, to compare with the measured floor F = L(T) - L(drained)."""
    W0, V, Xe, Zt = M["W0"], M["V"], M["Xe"], M["Zt"]
    def Lw(Dw, chunk=1024):
        tot = 0
        for i in range(0, Xe.shape[1], chunk):
            X = Xe[:, i:i + chunk]; tot = tot + per_loss(head(W0 @ X + Dw @ X, a, V), Zt[:, i:i + chunk], a) * X.shape[1]
        return tot / Xe.shape[1]
    D = BA_T - BA_D; n = torch.linalg.matrix_norm(D); Dh = D / n.view(-1, 1, 1).clamp_min(1e-30)
    out = {"D_norm": n.tolist(), "e_in_D": (Dh @ M["Lx"]).square().sum((1, 2)).tolist(),   # input variance along D
           "e_out_D": (M["V"] @ Dh).square().sum((1, 2)).tolist()}                    # readout gain along D
    L0 = Lw(BA_D)
    for h in hs:
        st = (h * n).view(-1, 1, 1)
        k = (Lw(BA_D + st * Dh) - 2 * L0 + Lw(BA_D - st * Dh)) / (h * n).clamp_min(1e-30) ** 2
        out[f"kD_h{h:g}"] = k.tolist()
    LT, Lm = Lw(BA_T), Lw(BA_D - D)                                         # F = first + quad exactly at h = 1
    out["L_at_T_dense"] = LT.tolist(); out["L_drained_dense"] = L0.tolist()
    out["F_first"] = ((LT - Lm) / 2).tolist(); out["F_quad"] = ((LT + Lm - 2 * L0) / 2).tolist()
    return out


def river_geometry(BA_D, M, a, ks=(1, 4, 16, 64)):
    """Is the progress low-dimensional? P_j = BA_drained(lr_{j+1}) - BA_drained(lr_j), the extra displacement a larger
    rate buys after the floor is drained. Per adjacent pair j: Frobenius energy fraction in P_j's top-k singular
    directions, and loss fraction = [L(BA_j + P_j^(k)) - L(BA_j)] / [L(BA_j + P_j) - L(BA_j)] with P_j^(k) the rank-k
    truncation. Also the singular vectors' overlap with the teacher's top-16 input/output directions."""
    W0, V, Xe, Zt = M["W0"], M["V"], M["Xe"], M["Zt"]
    def Lw(Dw, chunk=1024):
        tot = 0
        for i in range(0, Xe.shape[1], chunk):
            X = Xe[:, i:i + chunk]; tot = tot + per_loss(head(W0 @ X + Dw @ X, a, V), Zt[:, i:i + chunk], a) * X.shape[1]
        return tot / Xe.shape[1]
    P = BA_D[1:] - BA_D[:-1]; base = BA_D[:-1]
    U, sv, Vh = torch.linalg.svd(P)
    e2 = sv.square(); tot = e2.sum(-1).clamp_min(1e-30)
    L0 = Lw(base); dfull = Lw(base + P) - L0
    out = {"energy": {}, "loss_frac": {}, "dL_full": dfull.tolist()}
    for k in ks:
        out["energy"][k] = (e2[:, :k].sum(-1) / tot).tolist()
        Pk = (U[:, :, :k] * sv[:, None, :k]) @ Vh[:, :k]
        out["loss_frac"][k] = ((Lw(base + Pk) - L0) / dfull).tolist()
    Ut, _, Vt = torch.linalg.svd(M["Dst"])                                  # teacher's top-16 output / input directions
    out["teacher_overlap_out16"] = ((Ut[:, :16].T @ U[:, :, :16]).square().sum((1, 2)) / 16).tolist()
    out["teacher_overlap_in16"] = ((Vt[:16] @ Vh[:, :16].transpose(1, 2)).square().sum((1, 2)) / 16).tolist()
    return out


def run(rank, lrs, a, dev):
    M = build(a, dev); g = M["g"]; d = a.d; L = len(lrs)
    W0f, Vf, Lx = M["W0"].float(), M["V"].float(), M["Lx"].float()
    Wt = (M["W0"] + M["Dst"])
    M["Zt"] = head(Wt @ M["Xe"], a, M["V"])                                     # teacher outputs on the eval set
    Wtf = Wt.float()
    A = (torch.randn(rank, d, generator=g, device=dev) / math.sqrt(d)).expand(L, rank, d).clone()
    B = torch.zeros(L, d, rank, device=dev)
    eta = torch.tensor(lrs, device=dev, dtype=torch.float32)
    T, h0 = a.steps, a.steps // 2
    S_sum = torch.zeros(L, device=dev, dtype=torch.float64)
    acc = {k: torch.zeros(L, device=dev, dtype=torch.float64) for k in ("a", "b", "S", "S2", "f1", "n")}
    tl, Ls, evals = [], [], {}
    L0 = eval_loss(A, B, M, a)
    mB = mA = None
    t_start = time.perf_counter()
    fin_T = None
    for t in range(1, T + a.drain_steps + 1):
        if t == T + 1:                                                         # drain: continue at eta*drain_factor
            fin_T = eval_loss(A, B, M, a); eta = eta * a.drain_factor; BA_T = (B @ A).double()
            Lxf = M["Lx"].float()                                               # input variance seen by A's rows
            e_in_A = ((A @ Lxf).square().sum((1, 2)) / A.square().sum((1, 2)).clamp_min(1e-30)).tolist()
        if t in (10, 50) or t % max(T // 10, 1) == 0:                         # progress + ETA on stdout
            el = time.perf_counter() - t_start
            print(f"  [r{rank}] step {t}/{T}  {el:.0f}s elapsed  eta {el / t * (T - t):.0f}s", flush=True)
        X = Lx @ torch.randn(d, a.batch, generator=g, device=dev)
        with torch.no_grad():
            zt = head(Wtf @ X, a, Vf)
            if a.loss == "ce":
                lab = torch.multinomial(torch.softmax(zt / a.temp, 0).T, 1, generator=g).T          # 1 x n
            else:
                lab = zt + a.noise_std * torch.randn(zt.shape, generator=g, device=dev)
        Ar, Br = A.clone().requires_grad_(True), B.clone().requires_grad_(True)
        z = head(W0f @ X + Br @ (Ar @ X), a, Vf)
        per_loss(z, None, a, labels=lab).sum().backward()
        GA, GB = Ar.grad, Br.grad
        if a.beta1:
            mB = GB.clone() if t == 1 else a.beta1 * mB + (1 - a.beta1) * GB
            if t > 1:
                mA = GA.clone() if t == 2 else a.beta1 * mA + (1 - a.beta1) * GA
        else:
            mB, mA = GB, GA
        if a.opt == "polora":
            rho = (eta / (smax(A) + smax(B) + 1e-30)).view(-1, 1, 1)
            WB = polar(mB); dB = -rho * WB / (smax(WB).view(-1, 1, 1) + 1e-30)
            if t > 1:
                WA = polar(mA); dA = -rho * WA / (smax(WA).view(-1, 1, 1) + 1e-30)
            else:
                dA = torch.zeros_like(A)
        else:
            dB = -eta.view(-1, 1, 1) * mB
            dA = -eta.view(-1, 1, 1) * mA if t > 1 else torch.zeros_like(A)
        U = dB @ A + B @ dA
        Sn = torch.linalg.matrix_norm(U).double(); S_sum += Sn * (t <= T)
        if h0 < t <= T and (t - h0) % a.probe_every == 0:
            f0 = eval_loss(A, B, M, a); fh = eval_loss(A + dA / 2, B + dB / 2, M, a) - f0
            f1 = eval_loss(A + dA, B + dB, M, a) - f0
            for k, v in (("a", 4 * fh - f1), ("b", 2 * (f1 - 2 * fh)), ("S", Sn), ("S2", Sn ** 2), ("f1", f1),
                         ("n", torch.ones_like(Sn))):
                acc[k] += v
            tl.append(t); Ls.append(f0)
        A, B = A + dA, B + dB
        if t in a.evals:
            evals[t] = {"loss": eval_loss(A, B, M, a).tolist(), "Sbar": (S_sum / t).tolist()}
        if not torch.isfinite(A).all() or not torch.isfinite(B).all():
            bad = ~(torch.isfinite(A).flatten(1).all(1) & torch.isfinite(B).flatten(1).all(1))
            A[bad] = 0; B[bad] = 0                                             # diverged rates: freeze at 0 (marked by loss=nan)
            eta[bad] = 0
    fin = eval_loss(A, B, M, a); fin[eta == 0] = float("nan")
    drained = None; fluct = None
    if fin_T is not None:
        drained = fin.tolist(); fin = fin_T; fin[eta == 0] = float("nan")
        fluct = floor_geometry(BA_T, (B @ A).double(), M, a); fluct["e_in_A"] = e_in_A
        fluct["river"] = river_geometry((B @ A).double(), M, a)
    m = {k: (acc[k] / acc["n"]).cpu().numpy() for k in acc if k != "n"}
    tt = np.array(tl, float); LL = torch.stack(Ls).cpu().numpy()                                      # n_probe x L
    slope = np.polyfit(tt, LL, 1)[0]
    out = {"loss": fin.tolist(), "drained": drained, "fluct": fluct, "L0": float(L0[0]), "Sbar": (S_sum / T).tolist(), "a": m["a"].tolist(),
           "b": m["b"].tolist(), "S_late": m["S"].tolist(), "S2_late": m["S2"].tolist(), "f1": m["f1"].tolist(),
           "slope": slope.tolist(), "tstar_probe": (-m["a"] / (2 * m["b"])).tolist(),
           "tstar_slope": (-(slope - m["b"]) / (2 * m["b"])).tolist(), "kappa": (2 * m["b"] / m["S2"]).tolist(),
           "BA_norm": torch.linalg.matrix_norm(B @ A).tolist(), "evals": evals,
           "W0_norm": float(torch.linalg.matrix_norm(M["W0"])), "D_norm": float(torch.linalg.matrix_norm(M["Dst"]))}
    if a.spec:
        out["spec"] = spec(A, B, M, a, mB, mA, eta)
    return out


def spec(A, B, M, a, mB, mA, eta):
    """Curvature of the eval loss at the final state along (i) the momentum-direction merged step U (the next step,
    without applying it) and (ii) random rank-r directions in W of the same Frobenius norm, plus the top Hessian
    eigenvalue restricted to the r-dim factor-row space via Lanczos-free power iteration on Hv products in W.
    kU = d^2 L / ds^2 along W + s U_hat (unit-norm U_hat), by a central second difference in float64."""
    rho = (eta / (smax(A) + smax(B) + 1e-30)).view(-1, 1, 1)
    WB = polar(mB); dB = -rho * WB / (smax(WB).view(-1, 1, 1) + 1e-30)
    WA = polar(mA); dA = -rho * WA / (smax(WA).view(-1, 1, 1) + 1e-30)
    U = (dB @ A + B @ dA).double(); Uh = U / torch.linalg.matrix_norm(U).view(-1, 1, 1).clamp_min(1e-30)
    W0, V, Xe, Zt = M["W0"], M["V"], M["Xe"], M["Zt"]; BA = (B @ A).double()
    def Lw(Dw, chunk=1024):
        tot = 0
        for i in range(0, Xe.shape[1], chunk):
            X = Xe[:, i:i + chunk]; tot = tot + per_loss(head(W0 @ X + Dw @ X, a, V), Zt[:, i:i + chunk], a) * X.shape[1]
        return tot / Xe.shape[1]
    out = {}
    # fixed reference directions shared by every lr: rank-r Gaussian product and full-rank Gaussian (unit Frobenius)
    gg = torch.Generator(device=BA.device).manual_seed(12345); d, r = BA.shape[-1], A.shape[1]
    Rr = torch.randn(d, r, generator=gg, device=BA.device, dtype=torch.float64) @ torch.randn(r, d, generator=gg, device=BA.device, dtype=torch.float64)
    Rf = torch.randn(d, d, generator=gg, device=BA.device, dtype=torch.float64)
    Rr, Rf = Rr / Rr.norm(), Rf / Rf.norm()
    Z = torch.zeros_like(BA)
    # kU: own step direction at own state (what the probe's b sees); kU_base: same direction at the base state BA = 0
    # (state held fixed, direction varies with lr); kRr / kRf: fixed directions at own state (direction fixed, state varies)
    for name, Dir, St in (("kU", Uh, BA), ("kU_base", Uh, Z), ("kRr", Rr, BA), ("kRf", Rf, BA)):
        for hs in (1e-2, 1e-1):
            out[f"{name}_h{hs:g}"] = ((Lw(St + hs * Dir) - 2 * Lw(St) + Lw(St - hs * Dir)) / hs ** 2).tolist()
    # top eigenvalue of the W-space Hessian of the eval loss at the final state (per lr), power iteration on
    # Hessian-vector products (autograd, float64), deterministic start = the step direction Uh. Edge pinning predicts
    # lmax ~ 1/eta across the ladder above eta*; a fixed / slowly varying lmax refutes it.
    def hvp(Dw, Vv, chunk=1024):
        Dw = Dw.detach().requires_grad_(True); Hv = 0
        for i in range(0, Xe.shape[1], chunk):
            X = Xe[:, i:i + chunk]
            l = (per_loss(head(W0 @ X + Dw @ X, a, V), Zt[:, i:i + chunk], a) * X.shape[1] / Xe.shape[1]).sum()
            gW, = torch.autograd.grad(l, Dw, create_graph=True)
            Hv = Hv + torch.autograd.grad((gW * Vv).sum(), Dw)[0]
        return Hv
    v = Uh.clone()
    for _ in range(a.lmax_iters):
        Hv = hvp(BA, v); lam = (Hv * v).sum((1, 2)); v = Hv / torch.linalg.matrix_norm(Hv).view(-1, 1, 1).clamp_min(1e-30)
    out["lmax"] = lam.tolist()
    out["eta_lmax"] = (lam * eta.double()).tolist()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", choices=["lin", "norm", "mlp"], default="lin"); p.add_argument("--act", default="gelu")
    p.add_argument("--loss", choices=["ce", "mse"], default="ce"); p.add_argument("--opt", choices=["polora", "sgdm"], default="polora")
    p.add_argument("--d", type=int, default=1024); p.add_argument("--K", type=int, default=1024)
    p.add_argument("--ranks", default="16,256"); p.add_argument("--lr_min", type=float, default=1e-5)
    p.add_argument("--lr_max", type=float, default=1e-1); p.add_argument("--n_lr", type=int, default=25)
    p.add_argument("--steps", type=int, default=2000); p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--w0", type=float, default=1.0); p.add_argument("--vscale", type=float, default=1.0)
    p.add_argument("--dnorm", type=float, default=4.0); p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--xalpha", type=float, default=1.0); p.add_argument("--temp", type=float, default=1.0)
    p.add_argument("--noise_std", type=float, default=1.0); p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--n_eval", type=int, default=4096); p.add_argument("--probe_every", type=int, default=5)
    p.add_argument("--evals", default="250,500,1000"); p.add_argument("--spec", action="store_true")
    p.add_argument("--lmax_iters", type=int, default=20)
    p.add_argument("--drain_steps", type=int, default=0, help="after T, continue this many steps at eta*drain_factor; loss at T is 'loss', after drain 'drained'")
    p.add_argument("--drain_factor", type=float, default=0.1)
    p.add_argument("--sig_offset", type=int, default=-1, help="-1: random teacher input directions; k>=0: aligned to input eigvecs k, k+1, ...")
    p.add_argument("--seed", type=int, default=0); p.add_argument("--out", default=None)
    a = p.parse_args(); a.evals = [int(x) for x in a.evals.split(",") if x]
    torch.backends.cuda.matmul.allow_tf32 = False
    lrs = list(np.exp(np.linspace(np.log(a.lr_min), np.log(a.lr_max), a.n_lr)))
    res = {}
    for r in [int(x) for x in a.ranks.split(",")]:
        v = run(r, lrs, a, "cuda"); res[r] = v
        Lv, Sv = np.array(v["loss"]), np.array(v["Sbar"]); i = int(np.nanargmin(np.where(np.isfinite(Lv), Lv, np.inf)))
        v["S_star"], e1 = vertex(Sv, Lv, i); v["eta_star"], e2 = vertex(np.array(lrs), Lv, i)
        v["edge"], v["Lmin"], v["i_best"] = bool(e1 or e2), float(Lv[i]), i
        print(f"r{r}: S*={v['S_star']:.4g} eta*={v['eta_star']:.3g} Lmin={v['Lmin']:.5g} L0={v['L0']:.5g} "
              f"t*slope@best={v['tstar_slope'][i]:.3f} t*probe@best={v['tstar_probe'][i]:.3f}{' EDGE' if v['edge'] else ''}", flush=True)
        for j, lr in enumerate(lrs):
            print(f"  lr={lr:.3g} L={Lv[j]:.5g} Sbar={Sv[j]:.3g} b={v['b'][j]:.3g} a={v['a'][j]:.3g} slope={v['slope'][j]:.3g} "
                  f"t*s={v['tstar_slope'][j]:.3f} t*p={v['tstar_probe'][j]:.3f} kappa={v['kappa'][j]:.3g}", flush=True)
    if a.out:
        json.dump({"args": vars(a), "lrs": lrs, "res": {str(r): v for r, v in res.items()}}, open(a.out, "w"))


if __name__ == "__main__":
    main()
