"""River-valley noisy quadratic with a temperature cost: does decoupling temperature from progress (Schedule-Free
averaging, fixed or Polyak-set step) change the final-loss gap between a strong and a weak preconditioner, compared
with a decaying lr?  Companion to docs/notes/precond_schedule_decoupling.md (symbols as there).

Model.  Valley modes v (curvature h_v^0 phi, phi the sharpness factor), river modes r (curvature h_r):
    L(th) = L* + R(th_R) + phi(th_R) E0(th_V),   R = sum_r h_r th_r^2 / 2,   E0 = sum_v h_v^0 th_v^2 / 2,
    phi = 1 + kappa (R0 - R) / R0          (progressive sharpening: the valley stiffens as the river is descended)
so the river gradient is h_r th_r (1 - kappa E0 / R0): valley jiggle energy E0 (the temperature) slows the river.
kappa = 0 is the plain quadratic NQM.  Gradient noise: label noise, per-example covariance C = 2 L* H(th).
Step th <- th - eta_t P g.  The arms share P on the valley (P = (H^0)^-1/2) and differ on the river only:
p_r(strong) = q p_r(weak).  River spectra (initial loss per river mode R_r0 = R0/N_R * w_r):
    flat   h_r log-uniform on [1e-6, 1e-2], equal R_r0     -> eps(Phi) ~ constant   (b = 0)
    linear h_r in [3e-6, 3e-5] (no river mode converges)-> eps(Phi) ~ Phi        (b = 1)
    power  h_r log-uniform, R_r0 ~ h_r^0.5 (diminishing)   -> eps(Phi) ~ Phi^-0.5   (b = -0.5)

Dynamics are evaluated by first- and second-moment recurrences with a mean-field closure (phi and the river factor
computed from expectations; exact as the number of valley modes grows); --mc compares against sampled ensembles of
the full nonlinear dynamics.

Schemes: linear / wsd50 (preconditioned SGD, lr tuned per arm, last iterate shipped); sf_tuned (Schedule-Free,
beta = 0.9, fixed gamma tuned per arm, average x shipped); sf_polyak (Schedule-Free + flow-level SF+ Polyak step with
I_t, f* = 0, not tuned).

Checks (prediction vs measured): C1 shipped SF valley floor is P- and gamma-independent; C2 Polyak operating point;
C3 first-order gap Delta = ln q * eps; C4 decoupled/coupled gap ratio = eps ratio ~ (Phi ratio)^b; C5 normalized
step = preconditioned SGD at eta_eff = gamma / sqrt(E||P g||^2).

    python scripts/theory/precond_schedule_decoupling.py [--q 1.5] [--B 16] [--T 3000] [--kappa 0.5] [--mc]
"""
import argparse
import math
import time

import torch

DT = torch.float64
torch.set_num_threads(8)

N_V, H_V_LO = 96, 1e-2
N_R = 16
L_STAR = 1.0
R0 = 0.32
V0_PER_VALLEY = 0.002
BETA = 0.9
WARM_FRAC = 0.02
SPECTRA = {"flat": (1e-6, 1e-2, 0.0), "linear": (3e-6, 3e-5, 0.0), "power": (1e-6, 1e-2, 0.5)}


def build(q, spectrum, kappa):
    lo, hi, alpha = SPECTRA[spectrum]
    hv = torch.logspace(math.log10(H_V_LO), 0, N_V, dtype=DT)
    hr = torch.logspace(math.log10(lo), math.log10(hi), N_R, dtype=DT)
    wr = hr ** alpha
    Rr0 = R0 * wr / wr.sum()
    h = torch.cat([hv, hr])
    m0 = torch.cat([(2 * V0_PER_VALLEY / hv).sqrt(), (2 * Rr0 / hr).sqrt()])
    river = torch.cat([torch.zeros(N_V, dtype=torch.bool), torch.ones(N_R, dtype=torch.bool)])
    p_s = torch.cat([hv ** -0.5, torch.ones(N_R, dtype=DT)])
    p_w = p_s.clone()
    p_w[river] /= q
    return dict(h=h, m0=m0, river=river, P=torch.stack([p_s, p_w]), kappa=kappa)


def sched(kind, T):
    t = torch.arange(T, dtype=DT)
    if kind == "warm":
        return torch.clamp((t + 1) / (WARM_FRAC * T), max=1.0)
    hold = {"linear": 0.0, "wsd50": 0.5, "const": 1.0}[kind]
    if hold == 1.0:
        return torch.ones(T, dtype=DT)
    return torch.where(t < hold * T, torch.ones_like(t), (T - t) / ((1 - hold) * T))


def field(M, m, v):
    """Mean-field sharpness phi, river factor psi, effective curvature and noise for state moments (m, v)."""
    h, r, kap = M["h"], M["river"], M["kappa"]
    e2 = 0.5 * h * (m * m + v)
    Rv = (e2 * r).sum(-1, keepdim=True)
    E0 = (e2 * ~r).sum(-1, keepdim=True)
    phi_raw = 1 + kap * (R0 - Rv) / R0
    phi = phi_raw.clamp(min=0.1)
    psi = torch.where(phi_raw > 0.1, 1 - kap * E0 / R0, torch.ones_like(E0))
    heff = torch.where(r, h * psi, h * phi)
    ceff = torch.where(r, 2 * L_STAR * h, 2 * L_STAR * h * phi)
    return Rv.squeeze(-1), E0.squeeze(-1), phi.squeeze(-1), psi.squeeze(-1), heff, ceff


def loss(M, m, v):
    Rv, E0, phi, _, _, _ = field(M, m, v)
    return L_STAR + Rv + phi * E0


def run(M, lr, P, T, B, sf, s=None, polyak=False, gseq=None, track=False):
    """Moment recurrences. sf=False: preconditioned SGD with schedule s, ships the last iterate.
    sf=True: Schedule-Free with warmup, ships x; polyak -> flow-level SF+ Polyak step; gseq -> given step sequence.
    lr: (G,). P: (A, N). Returns final (m, v) of the shipped point, plus traces if track."""
    beta = BETA if sf else 0.0
    G, A = len(lr), P.shape[0]
    mx = M["m0"].expand(G, A, -1).clone(); mz = mx.clone()
    sxx = torch.zeros_like(mx); sxz = torch.zeros_like(mx); szz = torch.zeros_like(mx)
    w = sched("warm", T) if sf else s
    wsum = 0.0
    ema, emw = torch.zeros(G, A, dtype=DT), 0.0
    tr = {"gam": [], "E0y": [], "psi": [], "N0": [], "gnP": [], "A": []}
    div = torch.zeros(G, A, dtype=torch.bool)
    for t in range(T):
        my = beta * mx + (1 - beta) * mz
        vy = beta ** 2 * sxx + 2 * beta * (1 - beta) * sxz + (1 - beta) ** 2 * szz
        Rv, E0, phi, psi, heff, ceff = field(M, my, vy)
        div |= ~((Rv + phi * E0) < 1e3)              # a real run would have diverged (the linear moments recover)
        if polyak:
            EF = L_STAR + Rv + phi * E0
            cyzx = beta * sxz - beta * sxx + (1 - beta) * szz - (1 - beta) * sxz
            EI = beta * (heff * (my * (mz - mx) + cyzx)).sum(-1)
            ED = (P * (heff * heff * (my * my + vy) + ceff / B)).sum(-1)
            ema = 0.9 * ema + 0.1 * ED; emw = 0.9 * emw + 0.1
            g = (w[t] * (EF + EI).clamp(min=0) / (ema / emw)).unsqueeze(-1)
            if track:
                tr["N0"].append((EF - 0.5 * (heff * vy).sum(-1) + beta * (heff * my * (mz - mx)).sum(-1))[0].clone())
                tr["gnP"].append((P * (heff * my) ** 2).sum(-1)[0].clone())
                tr["A"].append((heff * vy).sum(-1)[0].clone())
        elif gseq is not None:
            g = gseq[t] * torch.ones(G, A, 1, dtype=DT)
        else:
            g = (lr * w[t]).view(-1, 1, 1)
        if track:
            tr["gam"].append(g[..., 0][0].clone()); tr["E0y"].append(E0[0].clone()); tr["psi"].append(psi[0].clone())
        if sf:
            wsum += w[t].item() ** 2
            cc = w[t].item() ** 2 / wsum
        else:
            cc = 1.0
        k = g * P * heff
        a21 = -k * beta
        a22 = 1 - k * (1 - beta)
        a11 = 1 - cc + cc * a21
        a12 = cc * a22
        nz = (g * P) ** 2 * ceff / B
        mx, mz = a11 * mx + a12 * mz, a21 * mx + a22 * mz
        sxx, sxz, szz = (a11 * a11 * sxx + 2 * a11 * a12 * sxz + a12 * a12 * szz + cc * cc * nz,
                         a11 * a21 * sxx + (a11 * a22 + a12 * a21) * sxz + a12 * a22 * szz + cc * nz,
                         a21 * a21 * sxx + 2 * a21 * a22 * sxz + a22 * a22 * szz + nz)
    out = (mx, sxx) if sf else (mz, szz)
    out = (torch.where(div.unsqueeze(-1), torch.full_like(out[0], float("inf")), out[0]), out[1])
    if track:
        return out, {kk: torch.stack(vv) for kk, vv in tr.items() if vv}
    return out


def tune(M, grid, T, B, sf, s=None):
    """Grid over lr for both arms at once, then a parabola in log lr through the best point and its neighbours
    (re-evaluated). Returns per arm (loss, lr, interior)."""
    m, v = run(M, grid, M["P"], T, B, sf, s)
    L = loss(M, m, v)
    L = torch.where(torch.isfinite(L), L, torch.full_like(L, 1e9))
    out = []
    for a in range(2):
        i = int(torch.argmin(L[:, a]))
        interior = 0 < i < len(grid) - 1
        if interior:
            x = grid[i - 1:i + 2].log()
            y = L[i - 1:i + 2, a]
            d = (x[1] - x[0]).item()
            curv = (y[0] - 2 * y[1] + y[2]).item()
            xs = x[1].item() + 0.5 * d * (y[0] - y[2]).item() / curv if curv > 0 else x[1].item()
            lr = math.exp(xs)
        else:
            lr = grid[i].item()
        mm, vv = run(M, torch.tensor([lr], dtype=DT), M["P"][a:a + 1], T, B, sf, s)
        val = loss(M, mm, vv)[0, 0].item()
        if val > L[i, a].item():
            lr, val = grid[i].item(), L[i, a].item()
        out.append((val, lr, interior))
    return out


def eps_at(M, T, B, sf, lr, s=None, gseq=None):
    """eps = -dL/d ln p_r at the geometric-mean river preconditioner, fixed lr (or step sequence); central difference."""
    d = 0.01
    r = M["river"]
    Pm = (M["P"][0] * M["P"][1]).sqrt()
    Ps = torch.stack([Pm.clone(), Pm.clone()])
    Ps[0, r] *= math.exp(d); Ps[1, r] *= math.exp(-d)
    m, v = run(M, torch.tensor([lr], dtype=DT), Ps, T, B, sf, s, gseq=gseq)
    L = loss(M, m, v)[0]
    return -(L[0] - L[1]).item() / (2 * d)


def study(spectrum, q, B, T, kappa, verbose=True):
    M = build(q, spectrum, kappa)
    r = M["river"]
    k = 1 / (1 - BETA)
    t0 = time.time()
    grid = torch.logspace(-3, 0.5, 71, dtype=DT)
    sgrid = torch.logspace(-2, 1.5, 71, dtype=DT)
    res, eps, phi, lead = {}, {}, {}, {}
    for kind in ("linear", "wsd50"):
        s = sched(kind, T)
        res[kind] = tune(M, grid, T, B, False, s)
        lr = math.sqrt(res[kind][0][1] * res[kind][1][1])
        eps[kind] = eps_at(M, T, B, False, lr, s)
        _, trc = run(M, torch.tensor([lr], dtype=DT), M["P"][:1], T, B, False, s, track=True)
        phi[kind] = (trc["gam"][:, 0] * trc["psi"][:, 0]).sum().item()      # temperature-discounted distance
    res["sf_tuned"] = tune(M, sgrid, T, B, True)
    lr = math.sqrt(res["sf_tuned"][0][1] * res["sf_tuned"][1][1])
    eps["sf_tuned"] = eps_at(M, T, B, True, lr)
    wts = 1 - torch.arange(T, dtype=DT) / T
    _, trc = run(M, torch.tensor([lr], dtype=DT), M["P"][:1], T, B, True, track=True)
    phi["sf_tuned"] = (trc["gam"][:, 0] * trc["psi"][:, 0] * wts).sum().item()
    (mp, vp), trp = run(M, torch.ones(1, dtype=DT), M["P"], T, B, True, polyak=True, track=True)
    Lp = loss(M, mp, vp)[0]
    res["sf_polyak"] = [(Lp[a].item(), trp["gam"][T // 2:, a].mean().item(), True) for a in range(2)]
    gseq = (trp["gam"][:, 0] * trp["gam"][:, 1]).sqrt()
    eps["sf_polyak"] = eps_at(M, T, B, True, 1.0, gseq=gseq)
    phi["sf_polyak"] = (trp["gam"][:, 0] * trp["psi"][:, 0] * wts).sum().item()
    out = dict(res=res, eps=eps, phi=phi)
    if not verbose:
        return out
    print(f"\n######## spectrum={spectrum} (h_r in [{SPECTRA[spectrum][0]:g},{SPECTRA[spectrum][1]:g}], R_r0 ~ h^"
          f"{SPECTRA[spectrum][2]}), q={q}, B={B}, T={T}, kappa={kappa}   ({time.time() - t0:.1f}s)")
    print(f"{'scheme':10s} {'L_s-L*':>9s} {'lr_s':>8s} {'L_w-L*':>9s} {'lr_w':>8s} {'Delta':>10s} {'ln q eps':>10s} "
          f"{'ratio':>6s} {'Phi':>9s} interior")
    lnq = math.log(q)
    for kind, arms in res.items():
        (ls, es, i1), (lw, ew, i2) = arms
        dlt = ls - lw
        print(f"{kind:10s} {ls - L_STAR:9.5f} {es:8.4f} {lw - L_STAR:9.5f} {ew:8.4f} {dlt:10.6f} {-lnq * eps[kind]:10.6f} "
              f"{dlt / (-lnq * eps[kind]):6.3f} {phi[kind]:9.1f} {i1 and i2}")
    for ref in ("linear", "wsd50"):
        for dec in ("sf_tuned", "sf_polyak"):
            gm = (res[dec][0][0] - res[dec][1][0]) / (res[ref][0][0] - res[ref][1][0])
            b = SPECTRA_B[spectrum]
            print(f"  C4 {dec:9s}/{ref:6s}: gap ratio {gm:6.3f}   eps ratio {eps[dec] / eps[ref]:6.3f}   "
                  f"(Phi ratio)^b = ({phi[dec] / phi[ref]:.3f})^{b} = {(phi[dec] / phi[ref]) ** b:6.3f}")
    # WSD hold-end lead vs final, decomposed
    s = sched("wsd50", T)
    lead = []
    for a in range(2):
        mm, vv = run(M, torch.tensor([res["wsd50"][a][1]], dtype=DT), M["P"][a:a + 1], T // 2, B, False, s[:T // 2])
        lead.append((loss(M, mm, vv)[0, 0].item(), loss(M, mm, torch.zeros_like(vv))[0, 0].item()))
    print(f"  WSD hold-end lead (strong - weak) {lead[0][0] - lead[1][0]:.6f} (of which mean-path part "
          f"{lead[0][1] - lead[1][1]:.6f}); final WSD gap {res['wsd50'][0][0] - res['wsd50'][1][0]:.6f}")
    # C2 Polyak operating point (strong arm, second half)
    h2 = slice(T // 2, T)
    E0y = trp["E0y"][h2, 0].mean().item()
    Ay = trp["A"][h2].mean().item()
    N0 = trp["N0"][h2].mean().item()
    gnP = trp["gnP"][h2].mean().item()
    gam = trp["gam"][h2, 0].mean().item()
    lhs = gam * gnP + (3 - BETA) / (2 * (1 - BETA)) * Ay
    print(f"  C2 Polyak: gamma {gam:.4f}; (star) gamma|gradL|_P^2 + (3-b)/(2(1-b)) A = {lhs:.4f} vs N0 = {N0:.4f}; "
          f"jiggle gap A/2 over N0 {Ay / 2 / N0:.5f} vs (1-b)/(3-b) = {(1 - BETA) / (3 - BETA):.5f}; "
          f"psi_y {trp['psi'][h2, 0].mean().item():.3f}")
    # C1 shipped SF valley floor
    floor_pred = N_V * L_STAR * k * k / ((2 * k - 1) * B * T)
    fl = []
    for g in (0.5 * res["sf_tuned"][0][1], res["sf_tuned"][0][1]):
        mm, vv = run(M, torch.tensor([g], dtype=DT), M["P"], T, B, True)
        _, _, ph, _, _, _ = field(M, mm, vv)
        fl.append(((0.5 * M["h"] * vv * ~r).sum(-1) * ph)[0].tolist())
    print(f"  C1 SF shipped valley variance energy: prediction N_V L* k^2/((2k-1)BT) = {floor_pred:.6f}; measured "
          f"(strong, weak) at gamma*/2: ({fl[0][0]:.6f}, {fl[0][1]:.6f}), at gamma*: ({fl[1][0]:.6f}, {fl[1][1]:.6f})")
    return out


SPECTRA_B = {"flat": 0, "linear": 1, "power": -0.5}


def mc(spectrum, q, B, T, kappa, R=2000, seed=0):
    """Sampled ensembles of the full nonlinear dynamics (realized phi, realized river factor, realized noise) at the
    tuned operating points of the strong arm, vs the mean-field moment recurrences; plus the normalized step."""
    M = build(q, spectrum, kappa)
    out = study(spectrum, q, B, T, kappa, verbose=False)
    res = out["res"]
    gen = torch.Generator().manual_seed(seed)
    h, r, P = M["h"], M["river"], M["P"][0]
    N = len(h)

    def grad(th):
        Rv = (0.5 * h * th * th * r).sum(-1, keepdim=True)
        E0 = (0.5 * h * th * th * ~r).sum(-1, keepdim=True)
        phr = 1 + kappa * (R0 - Rv) / R0
        ph = phr.clamp(min=0.1)
        ps = torch.where(phr > 0.1, 1 - kappa * E0 / R0, torch.ones_like(E0))
        heff = torch.where(r, h * ps, h * ph)
        ceff = torch.where(r, 2 * L_STAR * h, 2 * L_STAR * h * ph)
        xi = torch.randn(th.shape, generator=gen, dtype=DT) * (ceff / B).sqrt()
        return heff * th + xi

    def Lof(th):
        Rv = (0.5 * h * th * th * r).sum(-1)
        E0 = (0.5 * h * th * th * ~r).sum(-1)
        return L_STAR + Rv + (1 + kappa * (R0 - Rv) / R0).clamp(min=0.1) * E0

    print(f"\n## MC vs mean-field moments ({spectrum}, strong arm, R = {R})")
    e = res["wsd50"][0][1]; s = sched("wsd50", T)
    th = M["m0"].expand(R, -1).clone()
    for t in range(T):
        th = th - e * s[t] * P * grad(th)
    Lm = Lof(th)
    print(f"   wsd50 lr {e:.4f}: moments {res['wsd50'][0][0] - L_STAR:.6f}   MC {Lm.mean().item() - L_STAR:.6f} "
          f"± {Lm.std().item() / math.sqrt(R):.6f}")
    g = res["sf_tuned"][0][1]
    x = M["m0"].expand(R, -1).clone(); z = x.clone(); w = sched("warm", T); wsum = 0.0
    for t in range(T):
        y = BETA * x + (1 - BETA) * z
        z = z - g * w[t] * P * grad(y)
        wsum += w[t].item() ** 2; cc = w[t].item() ** 2 / wsum
        x = (1 - cc) * x + cc * z
    Lm = Lof(x)
    print(f"   sf gamma {g:.4f}: moments {res['sf_tuned'][0][0] - L_STAR:.6f}   MC {Lm.mean().item() - L_STAR:.6f} "
          f"± {Lm.std().item() / math.sqrt(R):.6f}")
    # C5 normalized step th <- th - gamma P g / ||P g||  (P = M^-1/2 role) at constant gamma, vs SGD at eta_eff
    gam = 0.05
    Tn = 2000
    th = M["m0"].expand(R, -1).clone()
    acc_n2, acc_inv, cnt = 0.0, 0.0, 0
    for t in range(Tn):
        D = P * grad(th)
        nrm = D.norm(dim=-1, keepdim=True)
        th = th - gam * D / nrm
        if t >= Tn // 2:
            acc_n2 += (nrm ** 2).mean().item(); acc_inv += (1 / nrm).mean().item(); cnt += 1
    eta_eff = gam / math.sqrt(acc_n2 / cnt)
    eta_jen = gam * acc_inv / cnt
    Lm = Lof(th)
    m2, v2 = run(M, torch.tensor([eta_eff], dtype=DT), M["P"][:1], Tn, B, False, sched("const", Tn))
    print(f"   C5 normalized step gamma {gam}: eta_eff = gamma/sqrt(E||Pg||^2) = {eta_eff:.5f} "
          f"(E[gamma/||Pg||] = {eta_jen:.5f}); final loss MC {Lm.mean().item() - L_STAR:.6f} ± "
          f"{Lm.std().item() / math.sqrt(R):.6f} vs preconditioned SGD at eta_eff {loss(M, m2, v2)[0, 0].item() - L_STAR:.6f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--q", type=float, default=1.5)
    ap.add_argument("--B", type=float, default=16)
    ap.add_argument("--T", type=int, default=3000)
    ap.add_argument("--kappa", type=float, default=0.5)
    ap.add_argument("--spectra", default="flat,linear,power")
    ap.add_argument("--mc", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    print(f"# river-valley NQM with sharpening: N_V={N_V} valley h0 in [{H_V_LO},1], N_R={N_R}, C = 2 L* H, L*={L_STAR}, "
          f"R0={R0}, beta={BETA}, warmup {WARM_FRAC}")
    for sp in args.spectra.split(","):
        study(sp, args.q, args.B, args.T, args.kappa)
        if args.mc:
            mc(sp, args.q, args.B, args.T, args.kappa)
    print(f"# total {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
