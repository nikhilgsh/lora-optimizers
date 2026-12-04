"""Dense fp64 toy: how well do the A (FA tail) and B (PPCA at polon's D) d-side models approximate
Sigma* = T + theta I, theta = c mean diag T?  Scale-free KL (merged Frobenius rule removes a side's scale):
  KLs(S*, S^) = 0.5 [ d log(tr(S^^-1 S*)/d) - logdet(S^^-1 S*) ] / d.
A variants mirror optim.py@0fe82525 `_refresh_fit` (fa branch), `_refresh_rr`, `_fa_tail` (exact sketch, no EMA noise):
  nofill = deployed (core + theta Qg' Psi_o^-1 Qg);  fill = polon's residual fill added (the pre-fix rule).
B mirrors the cand tracker's fixed point: top-k eigenpairs of N = D^-1/2 T D^-1/2 (D = x + delta), level =
complement mean (trace conserving), K >= level (floor), deployed D^1/2 (N_model / level) D^1/2 + (theta/level) I."""
import torch, math
torch.set_default_dtype(torch.float64)
def make_T(d, seed, alpha=1.0, spikes=8, het=1.5):
    g = torch.Generator().manual_seed(seed)
    Q, _ = torch.linalg.qr(torch.randn(d, d, generator=g))
    ev = torch.arange(1, d + 1, dtype=torch.float64) ** -alpha
    ev[:spikes] *= 20.0
    C = (Q * ev) @ Q.T
    Dg = torch.exp(het * torch.randn(d, generator=g))
    T = Dg.sqrt()[:, None] * C * Dg.sqrt()[None, :]
    return T / T.diagonal().max()
def kls(S, Sh):
    d = S.shape[0]
    L = torch.linalg.cholesky(Sh)
    M = torch.cholesky_solve(S, L)
    ld = torch.linalg.slogdet(M)[1]
    return (0.5 * (d * math.log(M.trace().item() / d) - ld.item())) / d
def fa_step(Tr, x, th, Psi_o, k, l, g, Uprev=None, fill=False):
    d = x.numel()
    s = Psi_o.sqrt()
    R = Tr / s[:, None] / s[None, :]                  # Psi_o^-1/2 T Psi_o^-1/2 (x units)
    if l >= d:
        Qg = torch.eye(d); core = R.clone()
    else:
        G = torch.randn(d, l - (0 if Uprev is None else Uprev.shape[1]), generator=g)
        Om = G if Uprev is None else torch.cat([Uprev, G], 1)
        Y = R @ Om
        Bm = Om.T @ Y; Bm = 0.5 * (Bm + Bm.T)
        Lc = torch.linalg.cholesky(Bm + 1e-12 * Bm.trace() * torch.eye(Bm.shape[0]))
        F = torch.linalg.solve_triangular(Lc, Y.T, upper=False).T
        Qg, Rg = torch.linalg.qr(F)
        core = Rg @ Rg.T                                # R_low = Qg core Qg'
    Kf = core + th * Qg.T @ (Qg / Psi_o[:, None])
    if fill:
        cd = x / Psi_o
        res = (cd - ((Qg @ core) * Qg).sum(1)).clamp_min(0)
        Kf = Kf + Qg.T @ (res[:, None] * Qg)
    lam, V = torch.linalg.eigh(0.5 * (Kf + Kf.T))
    lam = lam.clamp_min(1e-8)
    sel = torch.argsort(lam - 1 - lam.log(), descending=True)[:k]
    U, kap = Qg @ V[:, sel], lam[sel]
    h = Psi_o * (U ** 2 * (kap - 1)).sum(1)
    Psi = torch.maximum(x + th - h, torch.full_like(x, th))
    E = Psi_o / Psi
    Vv = E.sqrt()[:, None] * U
    sv, Wg = torch.linalg.eigh(Vv.T @ Vv)
    core2 = (Wg * sv.sqrt()).T @ ((kap - 1)[:, None] * (Wg * sv.sqrt()))
    t, Wt = torch.linalg.eigh(0.5 * (core2 + core2.T))
    Un = Vv @ (Wg * sv.rsqrt()) @ Wt
    fth = th * (Un ** 2 / Psi[:, None]).sum(0)
    Kn = torch.maximum(1 + t, fth).clamp_min(1e-8)
    Sig = Psi.sqrt()[:, None] * (torch.eye(d) + (Un * (Kn - 1)) @ Un.T) * Psi.sqrt()[None, :]
    nshrink = int((kap < 1).sum()); nguard = int((1 + t < fth).sum())
    return Psi, Sig, Un, nshrink, nguard
def ppca(Tr, x, th, k, delta):
    d = x.numel()
    D = x + delta
    N = Tr / D.sqrt()[:, None] / D.sqrt()[None, :]
    lam, V = torch.linalg.eigh(N)
    U, K = V[:, -k:], lam[-k:]
    lev = (N.trace() - K.sum()) / (d - k)
    K = torch.maximum(K, lev)
    Nm = (U * K) @ U.T + lev * (torch.eye(d) - U @ U.T)
    return D.sqrt()[:, None] * (Nm / lev) * D.sqrt()[None, :] + (th / lev) * torch.eye(d), lev.item()
for d, k, p, alpha, het in [(1024, 128, 32, 1.0, 1.5), (1024, 128, 32, 0.7, 1.0), (512, 128, 32, 1.0, 2.0)]:
    Tr = make_T(d, 0, alpha=alpha, het=het)
    x = Tr.diagonal().clone()
    th = 0.1 * x.mean().item()
    S = Tr + th * torch.eye(d)
    out = {"diag(x+th)": kls(S, torch.diag(x + th))}
    for name, l, fill in [("A dense", d, False), ("A sketch nofill", k + p, False), ("A sketch fill", k + p, True)]:
        g = torch.Generator().manual_seed(1)
        Psi_o, Up = x + th, None
        vals = []
        for it in range(5):
            Psi, Sig, Un, ns, ng = fa_step(Tr, x, th, Psi_o, k, l, g, Uprev=Up, fill=fill)
            vals.append(f"{kls(S, Sig):.4f}(shr{ns},gd{ng})")
            Up = Un if l < d else None
            Psi_o = Psi
        out[name] = " ".join(vals)
    Sb, lev = ppca(Tr, x, th, k, 1e-4)
    out["B ppca(level %.3f)" % lev] = kls(S, Sb)
    Sb0, _ = ppca(Tr, x, th, k, 0.0)
    out["B ppca delta=0"] = kls(S, Sb0)
    print(f"d={d} k={k} p={p} alpha={alpha} het={het} mean x={x.mean().item():.3e} theta={th:.3e} frac x<1e-4={(x<1e-4).double().mean().item():.3f}")
    for a, b in out.items():
        print(f"   {a:28s} {b if isinstance(b, str) else f'{b:.4f}'}")
