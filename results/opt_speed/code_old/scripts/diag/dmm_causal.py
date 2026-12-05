"""Causal rules inside the diagonal + rank-k family, scored on the NEXT interval, on captured early-training rows.

Same replay as scripts/diag/dmm_replay.py. Every rule runs its own sketch (its level changes the coordinates the
sketch is whitened in) and, at a refresh, first does polon's own refit (U, K in the coordinates of the new raw
diagonal, top-λ or KL selection as stated), then post-processes (U, K) with statistics the sketch has:
  F Fᵀ   the sketch's Nyström form of X (as `refresh` builds it), X' = sc X sc its re-based form, sc = (Dw / raw)^1/2
  XU     = sc ∘ F Fᵀ (sc ∘ U)                         (X' U for the NEW basis: Nyström, one power step short)
  G      = Uᵀ XU,   E = XUᵀ XU - G²                   (core and coupling to the complement)
  tr X'  = Σ xd sc²                                    (exact: xd is the tracked diagonal of X)
  tr X'² ≈ (d / p) Σ (sc ∘ Y_G)² · (Σ sc² xd / Σ xd)   (Hutchinson on the p fresh probe columns; the second sc² by its
                                                        trace-weighted mean)
  a = tr X' - tr G,   b = tr X'² - 2 ‖XU‖² + ‖G‖²      (tr and tr² of the leftover off the new basis)
Rules (rule=...):
  polon        nothing (KL selection)                polon_top    nothing (top-λ selection)
  level_ritz   z = (tr X'² - Σ K²) / (tr X' - Σ K)   (S2 / S1 of the leftover with the Ritz values as eigenvalues)
  level_opt    z = 1 / w, w the J-optimal level given polon's core diag(K): w = (a c3 - c1 c2) / (b c1 - a c2),
               c1 = tr(N G), c2 = tr(N E), c3 = tr(N G N G), N = Uᵀ-diag(1 / K)
  core         N = G^-1 - G^-1 E G^-1 (the J-optimal core at level 1), U <- U V, K <- eig(N^-1)
  core_level   N = G^-1 - w G^-1 E G^-1 with the joint optimum w (scripts/diag/dmm_leftover.py `best_core`)
  *_x          the same rule with the EXACT sketched matrix X' in place of the sketch statistics (not causal: what the
               rule would do without estimator error)
Applying a level z: D <- z D, K <- K / z (the complement, modeled at 1, then sits at z in polon's coordinates); the
sketch is whitened by raw ∘ z until the next refresh and re-seeded with the K / z prior. Stateless: z is measured anew
at each refresh in the coordinates of the new raw diagonal. z and the core's inverse are clamped to stay positive.
Scores, J_T,w against the dense reference C: "fresh" (at the refresh, on C of that step) and "next" (the same metric
at the following refresh step, on C of that step, before it is refitted: the end of its deployment interval);
hindsight columns per scoring step from dmm_leftover.best_core on polon's own basis.

    python scripts/diag/dmm_causal.py --side 3.up_proj.B --out <json>
"""
import argparse
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from dmm_leftover import best_core, eig_desc, L_of  # noqa: E402
from dmm_replay import ROWS, Sim, dense_c, due, lowrank_j, parse  # noqa: E402
from lora_playground.warm_sketch import probe_columns, refresh, reseed  # noqa: E402

RULES = "polon,polon_top,level_ritz,level_opt,core,core_level,level_ritz_x,level_opt_x,core_x,core_level_x"


class RuleSim(Sim):
    def __init__(self, rule, *a):
        super().__init__(parse("rule=none"), *a)
        self.rule = rule
        self.z = 1.0
        self.log = []

    def refresh_rule(self, raw, W, a_w):
        k, d, rule = self.k, self.d, self.rule
        rawc = raw.clamp_min(raw.max() * 1e-12 + 1e-30)
        Y, Om, Dw = self.Ny, self.Om, self.Dw
        exact = rule.endswith("_x")
        base = rule[:-2] if exact else rule
        U, K = refresh(Y, Om, Dw, rawc, k, "kl" if base == "polon" else "top")
        z, clamped = 1.0, False
        if base not in ("polon", "polon_top") and self.nref > 0:
            sc = (Dw / rawc).sqrt()
            if exact:
                X = self.exact_x(W, a_w) * sc.unsqueeze(1) * sc.unsqueeze(0)
                XU, trX, trX2 = X @ U, X.diagonal().sum(), X.square().sum()
                del X
            else:
                nu = 1e-6 * Y.norm()
                for _ in range(6):
                    Yn = Y + nu * Om
                    Cc, info = torch.linalg.cholesky_ex(0.5 * (Om.T @ Yn + Yn.T @ Om))
                    if int(info) == 0:
                        break
                    nu = nu * 10
                F = torch.linalg.solve_triangular(Cc, Yn.T, upper=False).T
                XU = sc.unsqueeze(1) * (F @ (F.T @ (sc.unsqueeze(1) * U)))
                trX = (self.xd * sc * sc).sum()
                trX2 = (sc.unsqueeze(1) * Y[:, k:]).square().sum() * (d / self.p) * (trX / self.xd.sum())
            G = (U.T @ XU).double()
            G = 0.5 * (G + G.T)
            XUd = XU.double()
            E = XUd.T @ XUd - G @ G
            a = trX.double() - G.diagonal().sum()
            b = trX2.double() - 2.0 * XUd.square().sum() + G.square().sum()
            if base == "level_ritz":
                z = ((trX2.double() - K.double().square().sum()) / (trX.double() - K.double().sum())).item()
            elif base == "level_opt":
                N = torch.diag(1.0 / K.double())
                NG = N @ G
                c1, c2, c3 = NG.diagonal().sum(), (N * E).sum(), (NG * NG.T).sum()
                z = (1.0 / ((a * c3 - c1 * c2) / (b * c1 - a * c2))).item()
            else:
                Gi = torch.linalg.inv(G)
                GE = Gi @ E
                w = 1.0 if base == "core" else ((a - GE.diagonal().sum()) / (b - (GE * GE.T).sum())).item()
                if not (w > 0 and math.isfinite(w)):
                    w, clamped = 1.0, True
                N = Gi - w * GE @ Gi
                ev, Q = torch.linalg.eigh(0.5 * (N + N.T))
                if bool(ev[0] <= ev[-1] * 1e-6):
                    clamped = True
                kap = 1.0 / ev.clamp_min(ev[-1] * 1e-6)
                U, K, z = U @ Q.float(), kap.float(), 1.0 / w
            if not (z > 0 and math.isfinite(z)):
                z, clamped = 1.0, True
            K = (K / z).clamp_min(1e-8)
        self.U, self.K, self.z = U, K, z
        self.Dw = rawc * z
        self.mlt = torch.full_like(rawc, z)
        self.G = probe_columns(d, self.p, self.gen, "rademacher", U.dtype, U.device)
        self.Om, self.Ny = reseed(U, K, self.G)
        self.xd = 1.0 + (U.square() * (K - 1.0)).sum(1)
        self.xdok = True
        self.nref += 1
        return dict(z=z, clamped=clamped)

    def score(self, C, trC2):
        return lowrank_j(C, trC2, self.U, self.K, None if self.z == 1.0 else self.mlt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", required=True)
    ap.add_argument("--rows", default=ROWS)
    ap.add_argument("--rules", default=RULES)
    ap.add_argument("--extra_steps", default="300", help="non-refresh steps at which the deployed metrics are scored")
    ap.add_argument("--hind_from", type=int, default=16, help="hindsight columns (an eigh of C) from this step on")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.time()
    dev = torch.device(a.device)
    f = torch.load(os.path.join(a.rows, f"rows_{a.side}.pt"), map_location="cpu", weights_only=False)
    rows, raws = f["rows"].to(dev), f["raw"].to(dev)
    n, r, d = rows.shape
    cb, stride, every, warm = f["curvature_beta"], f["sketch_stride"], f["refresh_every"], f["refresh_warmup"]
    delta = f["delta"] if f.get("rdinv_delta") is None else f["rdinv_delta"]
    p, k = f["oversample"], max(min(f["rank"], d - f["oversample"]), 1)
    b = cb ** stride
    rules = a.rules.split(",")
    extra = {int(x) for x in a.extra_steps.split(",") if x}
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    U0 = torch.linalg.qr(torch.randn(d, k, generator=gen, device=dev)).Q
    G0 = probe_columns(d, p, gen, "rademacher", torch.float32, dev)
    sims = [RuleSim(x, d, k, p, torch.Generator(device=dev).manual_seed(a.seed + 1), dev, U0, G0) for x in rules]
    Td = torch.zeros(d, d, device=dev)
    W = torch.zeros(d, d, device=dev)
    a_w, seen, fitted = 1.0, False, None
    out = dict(side=a.side, d=d, k=k, rules=rules, rows=[])
    for t in range(1, n + 1):
        Z = rows[t - 1].float() / math.sqrt(r)
        if t % stride == 0:
            Td.mul_(b).addmm_(Z.T, Z, alpha=1.0 - b)
            W.mul_(b).addmm_(Z.T, Z, alpha=1.0 - b)
            a_w *= b
            seen = True
            for s in sims:
                s.observe(Z, b)
        is_due = due(t, every, warm) and seen
        if not (is_due or t in extra):
            continue
        C = dense_c(Td, delta)
        trC2 = C.square().sum()
        row = dict(step=t, refresh=bool(is_due), fit=fitted, J_diag=(1.0 - (d / trC2).sqrt()).item())
        if fitted is not None:
            row["next"] = [s.score(C, trC2) for s in sims]
            if t >= a.hind_from:
                lam, _ = eig_desc(C)
                lb = lam[k:].double()
                row["L_now"] = L_of(lb.sum(), lb.square().sum(), k, d)
                row["hind_core_level"] = best_core(C, trC2, sims[0].U)[0]
        if is_due:
            row["var"] = [s.refresh_rule(raws[t - 1], W, a_w) for s in sims]
            row["fresh"] = [s.score(C, trC2) for s in sims]
            W.zero_()
            a_w, fitted = 1.0, t
        out["rows"].append(row)
        del C
    out["wall_s"] = time.time() - t0
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    F = lambda v, w=6: " " * (w - 1) + "-" if v is None else f"{v:{w}.3f}"
    print(f"## {a.side} d={d} k={k}   rules: " + " ".join(f"r{i}={x}" for i, x in enumerate(rules)))
    print("NEXT (scored at the step, fitted at the previous refresh): step(fit) | J_diag | " + " ".join(f"{'r' + str(i):>6}" for i in range(len(rules)))
          + " | hindsight best core+level on polon's U | exact top-k now (L)")
    for x in out["rows"]:
        if "next" in x:
            print(f"  {x['step']:4d}{' ' if x['refresh'] else '*'}({x['fit']:3d}) | {F(x['J_diag'])} | " + " ".join(F(v) for v in x["next"])
                  + f" | {F(x.get('hind_core_level'))} | {F(x.get('L_now'))}")
    print("FRESH (scored at its own refresh): step | " + " ".join(f"{'r' + str(i):>6}" for i in range(len(rules))) + " | z per rule")
    for x in out["rows"]:
        if "fresh" in x:
            print(f"  {x['step']:4d} | " + " ".join(F(v) for v in x["fresh"]) + " | "
                  + " ".join(f"{v['z']:.2f}{'!' if v['clamped'] else ''}" for v in x["var"]))
    print(f"DMM_CAUSAL_OK {a.side} wall {out['wall_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
