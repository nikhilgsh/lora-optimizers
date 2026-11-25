"""How informative is the step-1..3 metric about later metrics? A*_s = msign(R Q̂_s^{1/2}) Q̂_s^{-1/2} built from the
metric at early step s, isotropy measured in Q̂_t (t = 112, 562, 1125); vs random R (identity-metric init) and vs
A* built at 112. Also the diagonal's log-correlation with later diagonals. Mirror for P / B."""
import torch, numpy as np
from pathlib import Path
import ml_utils.checkpoint as mc
sp = Path(__file__).parent
exec(open(sp / "stale.py").read().split("steps = (112")[0])          # helpers: gram, iso, msign, apply_pow, mods, root
early = Path("/mnt/ceph/users/nghosh/lora_ckpt/probe_unroll_step3_polon")
E = {s: mc.load_state(early / f"ckpt_step{s}", name="optimizer")["pair_state"] for s in (2, 3)}
L = {t: mc.load_state(root / f"ckpt_step{t}", name="optimizer")["pair_state"] for t in (112, 562, 1125)}
print("step1 pair0 keys", sorted(E[2][0].keys()))
def logcorr(a, b):
    a, b = (a / a.max() + delta).log(), (b / b.max() + delta).log(); a, b = a - a.mean(), b - b.mean()
    return ((a * b).sum() / (a.norm() * b.norm())).item()
res = {}
for i in range(0, 112, 4):
    r = E[2][i]["m_A"].shape[0]; din = E[2][i]["m_A"].shape[1]; dout = E[2][i]["m_B"].shape[0]
    g = torch.Generator().manual_seed(i); RA, RB = torch.randn(r, din, generator=g), torch.randn(r, dout, generator=g)
    cands = {"rand": (RA, RB)}
    for s, st in list(E.items()) + [(112, L[112])]:
        e = st[i]
        cands[f"s{s}"] = (apply_pow(msign(apply_pow(RA, e["Q"].float(), e, "A", .5)), e["Q"].float(), e, "A", -.5),
                          apply_pow(msign(apply_pow(RB, e["P"].float(), e, "B", .5)), e["P"].float(), e, "B", -.5))
    for t, st in L.items():
        e = st[i]
        for name, (a, b) in cands.items():
            res.setdefault(("A", t, name), []).append(iso(gram(a, e["Q"].float(), e, "A")))
            res.setdefault(("B", t, name), []).append(iso(gram(b, e["P"].float(), e, "B")))
        for s in (2, 3):
            res.setdefault(("Qcorr", t, f"s{s}"), []).append(logcorr(E[s][i]["Q"].float(), e["Q"].float()))
            res.setdefault(("Pcorr", t, f"s{s}"), []).append(logcorr(E[s][i]["P"].float(), e["P"].float()))
for side in ("A", "B", "Qcorr", "Pcorr"):
    for t in (112, 562, 1125):
        ks = [k for k in res if k[0] == side and k[1] == t]
        print(side, t, "  ".join(f"{k[2]} {np.median(res[k]):.2f}" for k in ks))
