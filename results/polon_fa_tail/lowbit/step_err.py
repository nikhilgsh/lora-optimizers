"""Relative step error ‖Σ̂⁻¹G − Σ_ref⁻¹G‖_F / ‖Σ_ref⁻¹G‖_F on 64 fresh gradient rows (same distribution, fresh draws),
Σ̂ = Dw^½ (I + U (K - 1) Uᵀ) Dw^½ from the saved factors (inverse by Woodbury, valid for non-orthonormal int8 U')."""
import sys, glob, os, json, torch, statistics as st
SAVE = sys.argv[1]
def apply_inv(f, G):
    U, K, Dw = f["U"].double(), f["K"].double(), f["Dw"].double()
    Dm = torch.diag(K - 1)
    W = G / Dw.sqrt()
    Mid = torch.linalg.solve(torch.eye(len(K), dtype=torch.float64) + (U.T @ U) @ Dm, U.T @ W.T)
    return (W.T - U @ (Dm @ Mid)).T / Dw.sqrt()
fresh = {}
def rows(D, seed):
    if (D, seed) not in fresh:
        g = torch.Generator().manual_seed(1 + 1000 * seed)
        sc = (torch.arange(1, D + 1, dtype=torch.float64) ** -0.5)[torch.randperm(D, generator=g)]
        Lf = torch.randn(D, 8, generator=g, dtype=torch.float64) * sc[:, None]
        h = torch.Generator().manual_seed(777 + seed)
        fresh[(D, seed)] = (torch.randn(64, D, generator=h, dtype=torch.float64) * sc
                            + torch.randn(64, 8, generator=h, dtype=torch.float64) @ Lf.T)
    return fresh[(D, seed)]
TAGS = ("fp32_p1", "a_p0", "c_p0", "h_p0", "iq_p0", "cq_p0", "k8_p0", "k4_p0", "l8_p0", "l4_p0", "kl8_p0", "kl4_p0")
out = {}
for fn in sorted(glob.glob(f"{SAVE}/fp32_*_p0_s*.pt")):
    _, D, seed, _, s = os.path.basename(fn)[:-3].split("_")
    D, seed, step = int(D), int(seed), int(s[1:])
    G = rows(D, seed); ref = apply_inv(torch.load(fn), G); nr = ref.norm()
    for tag in TAGS:
        arm, p = tag.split("_")
        f2 = f"{SAVE}/{arm}_{D}_{seed}_{p}_s{step}.pt"
        if os.path.exists(f2):
            e = ((apply_inv(torch.load(f2), G) - ref).norm() / nr).item()
            out.setdefault((D, tag, step), []).append(e)
names = {"c_p0": "(c) resid8, fp32 U' (no guard)", "k8_p0": "(k) resid8", "k4_p0": "(k) resid4 SR", "l8_p0": "(l) resid8", "l4_p0": "(l) resid4 SR", "kl8_p0": "(k+l) resid8", "kl4_p0": "(k+l) resid4 SR", "fp32_p1": "fp32 FA, probe re-draw (spread)", "a_p0": "(a) bf16 RN", "h_p0": "(h) resid4 SR + guard",
         "iq_p0": "(i) resid8 + guard", "cq_p0": "cq resid8 (no guard)"}
for D in sorted({k[0] for k in out}):
    print(f"== d={D}  (cells: max / median over seeds)")
    for tag in names:
        cells = []
        for step in (20, 40, 60, 80):
            v = out.get((D, tag, step))
            cells.append(f"{max(v):.3f} / {st.median(v):.3f}" if v else "-")
        print(f"{names[tag]} | " + " | ".join(cells))
