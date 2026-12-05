"""Offline wall/river energy split of the d-side step: Φ (D = oiD) vs candidate (D = polon diagonal) on identical momenta.
usage: python energy_split.py <blocks dir> <out json> [side substrings...]
Per side (rows in r x d orientation, g = √r Z):
  m_t = β1 m_{t-1} + (1-β1) g_t from step 200 (m=0), Nesterov m̂_t = β1 m_t + (1-β1) g_t (optim.py:4083-4094, 4402-4409).
  N^-1/2 = ℓ^-1/2 (I - UUᵀ) + U K^-1/2 Uᵀ (U, K, ℓ = tracker state at step 400, same for every rule).
  W(D) = msign(m̂ D^-1/2 N^-1/2) N^-1/2 D^-1/2, ‖W‖_F = 1; raw: W = m̂/‖m̂‖_F.
  T̂ = mean_{t=200..400} Z_tᵀZ_t (raw coords), eigen-decomposed (descending).
  c = tr(W T̂ Wᵀ) / (tr T̂ / d); frac_S = ‖W V_S‖² for V_S = top 1% / 10% / 256 / bottom 50% eigvecs; spanU = ‖W Q‖²,
  Q = orth(D_Φ^1/2 U). Metrics per step t in 300..400, mean; Φ - cand paired, SE by step bootstrap (iid and block 10).
Candidate D variants: m (tracker oim, step 400), qstate (polon's own P/Q state at 400), qrec (debiased EMA 0.99 of
diag(ZᵀZ) over 200..400 recomputed from the blocks)."""
import glob, json, os, sys, time
import numpy as np
import torch

DIR, OUTJ = sys.argv[1], sys.argv[2]
SEL = sys.argv[3:]
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cuda.matmul.allow_tf32 = False
B1, T0, T1 = 0.9, 300, 400
RNG = np.random.default_rng(0)


def boot_se(x, nb=2000, bl=1):
    n = len(x)
    nblk = int(np.ceil(n / bl))
    st = RNG.integers(0, n - bl + 1, (nb, nblk))
    idx = (st[:, :, None] + np.arange(bl)[None, None]).reshape(nb, -1)[:, :n]
    return float(x[idx].mean(1).std())


def msign(X):
    P, S, Qh = torch.linalg.svd(X, full_matrices=False)
    return P @ Qh


def run(path):
    t0 = time.time()
    rec = torch.load(path, weights_only=False, map_location="cpu")
    Z = rec["Z"].to(dev).float()
    T, r, d = Z.shape
    steps = np.array(rec["steps"])
    assert np.all(np.diff(steps) == 1) and steps[0] == 200 and steps[-1] == 400, steps[[0, -1]]
    U = torch.linalg.qr(rec["U"].to(dev).double())[0].float()
    k = U.shape[1]
    K, l = rec["K"].to(dev).float(), rec["l"].to(dev).float()
    DPhi, m, qs = (rec[x].to(dev).float() for x in ("D", "m", "q"))
    q = torch.zeros(d, device=dev)
    for t in range(T):
        q = 0.99 * q + 0.01 * Z[t].square().sum(0)
    q = q / (1 - 0.99 ** T)
    Ds = {"phi": DPhi, "cand_m": m, "cand_qstate": qs, "cand_qrec": q}
    for nm, D in Ds.items():
        assert torch.isfinite(D).all() and (D > 0).all(), nm
    # T̂ raw, eigen
    F = Z.reshape(-1, d)
    That = (F.T @ F / T).double()
    lam, V = torch.linalg.eigh(That)
    lam, V = lam.flip(0).float(), V.flip(1).float()
    trT = lam.sum()
    That = That.float()
    sets = {"top1pct": V[:, :max(1, int(np.ceil(0.01 * d)))], "top10pct": V[:, :int(np.ceil(0.1 * d))],
            "top256": V[:, :256], "bot50pct": V[:, d - d // 2:]}
    Q = torch.linalg.qr((DPhi.sqrt()[:, None] * U).double())[0].float()
    sets["spanU"] = Q
    rand = {s: v.shape[1] / d for s, v in sets.items()}
    Kis, lis = K.rsqrt(), l.rsqrt()

    def Nis(X):
        XU = X @ U
        return lis * (X - XU @ U.T) + (XU * Kis) @ U.T

    def metrics(W):
        W = W / W.norm()
        out = {"c": ((W @ That) * W).sum().item() / (trT.item() / d)}
        for s, v in sets.items():
            out[s] = (W @ v).square().sum().item()
        return out

    rules = ["raw"] + list(Ds)
    res = {ru: {mt: [] for mt in ["c"] + list(sets)} for ru in rules}
    mom = torch.zeros(r, d, device=dev)
    sr = float(np.sqrt(r))
    for i in range(T):
        g = sr * Z[i]
        mom.mul_(B1).add_(g, alpha=1 - B1)
        if steps[i] < T0:
            continue
        mh = mom * B1 + (1 - B1) * g
        Ws = {"raw": mh}
        for nm, D in Ds.items():
            Di = D.rsqrt()
            Ws[nm] = Nis(msign(Nis(mh * Di))) * Di
        for ru, W in Ws.items():
            for mt, v in metrics(W).items():
                res[ru][mt].append(v)
    out = dict(name=rec["name"], side=rec["side"], d=d, k=k, n_steps=len(res["raw"]["c"]), random=rand,
               D_logcorr={nm: float(np.corrcoef(DPhi.log().cpu(), D.log().cpu())[0, 1]) for nm, D in Ds.items()},
               D_ratio_spread={nm: float((DPhi / D).log().std()) for nm, D in Ds.items()},
               m_over_qrec_median=float((m / q).median()), qstate_over_qrec_median=float((qs / q).median()),
               lam_top1pct_share=float(lam[:sets["top1pct"].shape[1]].sum() / trT),
               lam_top10pct_share=float(lam[:sets["top10pct"].shape[1]].sum() / trT),
               mean={ru: {mt: float(np.mean(v)) for mt, v in res[ru].items()} for ru in rules}, diff={})
    for cn in [x for x in Ds if x != "phi"] + ["raw"]:
        out["diff"][f"phi-{cn}"] = {}
        for mt in res["phi"]:
            dd = np.array(res["phi"][mt]) - np.array(res[cn][mt])
            out["diff"][f"phi-{cn}"][mt] = dict(mean=float(dd.mean()), se_iid=boot_se(dd), se_blk10=boot_se(dd, bl=10),
                                                frac_pos=float((dd > 0).mean()))
    out["sec"] = time.time() - t0
    return out


paths = sorted(glob.glob(os.path.join(DIR, "*.pt")))
if SEL:
    paths = [p for p in paths if any(s in p for s in SEL)]
allres = json.load(open(OUTJ)) if os.path.exists(OUTJ) else []
done = {(o["name"], o["side"]) for o in allres}
for p in paths:
    o = run(p)
    allres = [x for x in allres if (x["name"], x["side"]) != (o["name"], o["side"])] + [o]
    json.dump(allres, open(OUTJ, "w"), indent=1)
    M = o["mean"]
    print(f"== {o['name']} {o['side']} d={o['d']} k={o['k']} n={o['n_steps']} {o['sec']:.0f}s rand={ {s: round(v,3) for s,v in o['random'].items()} }")
    print("   Dlogcorr", {a: round(b, 3) for a, b in o["D_logcorr"].items()}, "m/qrec", round(o["m_over_qrec_median"], 3),
          "qstate/qrec", round(o["qstate_over_qrec_median"], 3))
    for ru, mm in M.items():
        print(f"   {ru:12s} " + " ".join(f"{a}={b:.4f}" for a, b in mm.items()))
    for cn, dd in o["diff"].items():
        print(f"   {cn:16s} " + " ".join(f"{a}={b['mean']:+.4f}±{b['se_blk10']:.4f}" for a, b in dd.items()), flush=True)
print("DONE", len(allres))
