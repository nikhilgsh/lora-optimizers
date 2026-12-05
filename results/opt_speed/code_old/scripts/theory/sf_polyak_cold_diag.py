"""Why does ScheduleFree+ (Polyak, I_t on, m=1) run COLD at small batch on linear regression?

Toy = tests/test_schedule_free.py::test_polyak_quadratic_temperature (d=10, lam = linspace(0.5, 2), label noise
sigma=1, SGD base, beta=0.9, beta_p=0.9, f*=0, L* = sigma^2/2), re-implemented in numpy and vectorized over R
independent replicas so each one-change variant is a single run. The reference variant is checked against
lora_playground.schedule_free.ScheduleFreeWrapper (`--check_wrapper`).

Per step (t = 1, 2, ...), every replica:
    F = 0.5 mean_b (x_b.y - lab_b)^2,  g = grad F at y,  I = beta <g_I, z - x>   (g_I = g unless 'I_src' says otherwise)
    num = F + I (or variants),  den = ||g||^2
    n_hat, e_hat = bias-corrected EMAs (coef beta_p) of num, den (or raw, per variant)
    alpha = m * max(floor, n_hat) / e_hat
    z -= alpha g;  x = (1-c) x + c z (c = gmax^2 / sum gmax^2, gmax = running max alpha);  y = beta x + (1-beta) z
Reported over t > T/3: gap_y / L* (pooled), alpha mean, alpha CV (per-replica std/mean over time, averaged),
clip_raw = frac of steps with raw F + I < 0, clip_hat = frac with the clipped quantity n_hat < floor.
Prediction (note (*)): gap_y/L* = m(1-beta)/(4 - m(1-beta)) at m = 2/(2-beta) for I-free; SF+ maps to the same
point, 0.0476 at beta = 0.9.

Usage: python scripts/theory/sf_polyak_cold_diag.py [--R 64 --T 30000 --check_wrapper] --out results/toy_sf/cold_diag.json
"""
import argparse
import json
import time

import numpy as np

D, SIGMA, BETA, BP = 10, 1.0, 0.9, 0.9
LAM = np.linspace(0.5, 2.0, D)
LSTAR = SIGMA ** 2 / 2

# variant -> option overrides
BASE = dict(I="on", m=1.0, ema_num=True, ema_den=True, floor=0.0, I_src="same", num_form="F+I", flow=False)
VARIANTS = {
    "ref SF+ (I on, m=1)": {},
    "ref I-free m=2/(2-b)": dict(I="off", m=2 / (2 - BETA)),
    "H1a num raw, den EMA": dict(ema_num=False),
    "H1b num raw, den raw": dict(ema_num=False, ema_den=False),
    "H2a floor 1e-2*EMA(F)": dict(floor="rel"),
    "H2b num = raw F + EMA(I)": dict(num_form="sep_clip"),
    "H3a I from fresh minibatch": dict(I_src="fresh"),
    "H3b I from exact grad": dict(I_src="exact"),
    "flow: ensemble-mean step": dict(flow=True),
}


def run(B, T, R, seed, opt):
    o = {**BASE, **opt}
    rng = np.random.default_rng(seed)
    w_star = rng.standard_normal((R, D))
    z = np.zeros((R, D)); x = np.zeros((R, D)); y = np.zeros((R, D))
    n_ema = np.zeros(R); e_ema = np.zeros(R); fI_ema = np.zeros(R); f_ema = np.zeros(R)
    gmax = np.zeros(R); wsum = np.zeros(R)
    sq = np.sqrt(LAM)
    t0 = T // 3
    gap_sum = 0.0; ngap = 0
    a_sum = np.zeros(R); a_sq = np.zeros(R)
    clip_raw = 0; clip_hat = 0; nmeas = 0
    for t in range(1, T + 1):
        X = rng.standard_normal((R, B, D)) * sq
        lab = np.einsum("rbd,rd->rb", X, w_star) + SIGMA * rng.standard_normal((R, B))
        res = np.einsum("rbd,rd->rb", X, y) - lab
        F = 0.5 * (res ** 2).mean(1)
        g = np.einsum("rbd,rb->rd", X, res) / B
        if o["I_src"] == "same":
            gI = g
        elif o["I_src"] == "fresh":
            X2 = rng.standard_normal((R, B, D)) * sq
            lab2 = np.einsum("rbd,rd->rb", X2, w_star) + SIGMA * rng.standard_normal((R, B))
            gI = np.einsum("rbd,rb->rd", X2, np.einsum("rbd,rd->rb", X2, y) - lab2) / B
        else:
            gI = LAM * (y - w_star)
        I = BETA * (gI * (z - x)).sum(1) if o["I"] == "on" else np.zeros(R)
        num = F + I
        den = (g * g).sum(1)
        bc = 1 - BP ** t
        e_ema = BP * e_ema + (1 - BP) * den
        n_ema = BP * n_ema + (1 - BP) * num
        f_ema = BP * f_ema + (1 - BP) * F
        fI_ema = BP * fI_ema + (1 - BP) * I
        e_hat = e_ema / bc if o["ema_den"] else den
        if o["num_form"] == "sep_clip":
            n_hat = F + fI_ema / bc                                   # raw F, I replaced by its EMA
        else:
            n_hat = n_ema / bc if o["ema_num"] else num
        floor = 1e-2 * f_ema / bc if o["floor"] == "rel" else 0.0
        if o["flow"]:                                                 # one deterministic step shared by all replicas
            alpha = np.full(R, o["m"] * max(n_hat.mean(), 0.0) / e_hat.mean())
        else:
            alpha = o["m"] * np.maximum(n_hat, floor) / e_hat
        if t > t0:
            clip_raw += int((num < 0).sum()); clip_hat += int((n_hat < floor).sum()); nmeas += R
            a_sum += alpha; a_sq += alpha ** 2
        gmax = np.maximum(gmax, alpha)
        wt = gmax ** 2
        wsum += wt
        c = np.where(wsum > 0, wt / np.where(wsum > 0, wsum, 1), 1.0)
        z = z - alpha[:, None] * g
        x = (1 - c)[:, None] * x + c[:, None] * z
        y = BETA * x + (1 - BETA) * z
        if t > t0:
            gap_sum += (0.5 * (LAM * (y - w_star) ** 2).sum(1)).sum(); ngap += R
    n = T - t0
    am = a_sum / n
    asd = np.sqrt(np.maximum(a_sq / n - am ** 2, 0))
    gx = 0.5 * (LAM * (x - w_star) ** 2).sum(1).mean() / LSTAR
    return dict(gap_y=gap_sum / ngap / LSTAR, gap_x=float(gx), alpha_mean=float(am.mean()),
                alpha_cv=float((asd / am).mean()), eta_y_lam1=float((1 - BETA) * am.mean() * LAM[-1]),
                clip_raw=clip_raw / nmeas, clip_hat=clip_hat / nmeas)


def wrapper_check(B, T, include_I, m):
    """The production wrapper on one replica (the test's loop), for the reference variants."""
    import torch
    from torch import nn
    from lora_playground import schedule_free as sfm
    torch.manual_seed(0)
    lam = torch.tensor(LAM, dtype=torch.float32)
    w_star = torch.randn(D)
    w = nn.Parameter(torch.zeros(D))
    o = sfm.ScheduleFreeWrapper(torch.optim.SGD([w], lr=1.0), lr=1.0, beta=BETA, step_mode="polyak", m=m,
                                include_I=include_I, polyak_beta=BP, log_every=0)
    gaps, al = [], []
    for t in range(T):
        X = torch.randn(B, D) * lam.sqrt()
        yv = X @ w_star + SIGMA * torch.randn(B)
        w.grad = None
        loss = 0.5 * (X @ w - yv).pow(2).mean()
        loss.backward()
        o.set_step_loss(loss.item())
        o.step()
        if t > T // 3:
            with torch.no_grad():
                gaps.append(0.5 * (lam * (w - w_star).pow(2)).sum().item())
            al.append(o.last["alpha"])
    al = np.array(al)
    return dict(gap_y=float(np.mean(gaps) / LSTAR), alpha_mean=float(al.mean()), alpha_cv=float(al.std() / al.mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--R", type=int, default=64)
    ap.add_argument("--T", type=int, default=30000)
    ap.add_argument("--Bs", default="1,8")
    ap.add_argument("--long_mult", type=int, default=10, help="H4: rerun the reference at this many x T")
    ap.add_argument("--long_R", type=int, default=16)
    ap.add_argument("--check_wrapper", action="store_true")
    ap.add_argument("--only", default=None, help="comma-separated variant-name prefixes")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    Bs = [int(b) for b in a.Bs.split(",")]
    out = {"args": vars(a), "rows": {}}
    variants = dict(VARIANTS)
    variants[f"H4 SF+ at {a.long_mult}x T"] = dict(_long=True)
    if a.only:
        keep = a.only.split(",")
        variants = {k: v for k, v in variants.items() if any(k.startswith(p) for p in keep)}
    pred = (2 / (2 - BETA)) * (1 - BETA) / (4 - (2 / (2 - BETA)) * (1 - BETA))
    print(f"prediction gap_y/L* = {pred:.4f}")
    print(f"{'variant':42s} {'B':>3s} {'gap_y/L*':>9s} {'gap_x/L*':>9s} {'a_mean':>8s} {'a_CV':>6s} "
          f"{'clip_raw':>8s} {'clip_hat':>8s} {'sec':>5s}")
    for name, opt in variants.items():
        opt = dict(opt)
        long = opt.pop("_long", False)
        for B in Bs:
            t0 = time.time()
            r = run(B, a.T * (a.long_mult if long else 1), a.long_R if long else a.R, seed=B, opt=opt)
            r["sec"] = time.time() - t0
            out["rows"][f"{name}|B={B}"] = r
            print(f"{name:42s} {B:3d} {r['gap_y']:9.4f} {r['gap_x']:9.4f} {r['alpha_mean']:8.4f} {r['alpha_cv']:6.3f} "
                  f"{r['clip_raw']:8.3f} {r['clip_hat']:8.4f} {r['sec']:5.0f}", flush=True)
    if a.check_wrapper:
        for nm, inc, m in [("wrapper SF+", True, 1.0), ("wrapper I-free", False, 2 / (2 - BETA))]:
            for B in Bs:
                r = wrapper_check(B, a.T, inc, m)
                out["rows"][f"{nm}|B={B}"] = r
                print(f"{nm:42s} {B:3d} {r['gap_y']:9.4f} {'':9s} {r['alpha_mean']:8.4f} {r['alpha_cv']:6.3f}", flush=True)
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
