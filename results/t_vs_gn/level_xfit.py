"""Item 1 (estimation bias of the level): the candidate's deployed level against its cross-fitted level.
Per side, the rule's own lr-0.12 run and checkpoint (states.side), whitened coordinates C = Dinv T Dinv:
  ℓ_dep = the tracker's level at the checkpoint (oil);
  ℓ̃    = tr((I − Π̂) C_ho) / (d − k), Π̂ = projector on the stored U (QR), C_ho from T_ho = E[ZᵀZ] on batches the tracker
          never saw, at w̄ of the 40 steps after the checkpoint (redo shares bar<step>_s1,2) -- dside_metric_coherent.md
          Proposition 11(i), with a ~20-step drift between fit and scoring;
  K̃_i  = u_iᵀ C_ho u_i against the deployed K_i (span ratio).
The held-out T and the tracker live at different overall scales, so both levels are compared scale-free, as the
level over the mean eigenvalue of the model / of C_ho:  r_dep = ℓ_dep d / (ΣK + (d−k) ℓ_dep),  r̃ = ℓ̃ d / tr C_ho
(r = the complement's share of the trace per coordinate; PPCA at unit trace gives r_dep = ℓ_dep).
Reported per side: r_dep, r̃, r̃/r_dep, median of the span weights' ratio (K̃_i/(tr C_ho/d)) / (K_i/mean); split-half
floor of r̃ (h0 vs h1).
usage: python level_xfit.py <rule> <ckpt dir> <share dir1,dir2> <out json>"""
import json, os, sys
import torch
sys.path.insert(0, "/mnt/home/nghosh/lora/results/common")      # shared results helper dir, not a package
from states import Checkpoint, pair_index, side  # noqa: E402
dev = "cuda" if torch.cuda.is_available() else "cpu"
rule, ckp, shares, outp = sys.argv[1], sys.argv[2], sys.argv[3].split(","), sys.argv[4]
ck = Checkpoint(ckp)
res = []
for stem in sorted(s[:-3] for s in os.listdir(shares[0]) if s.startswith("L")):
    P = [torch.load(os.path.join(dd, stem + ".pt"), weights_only=False, map_location=dev) for dd in shares]
    name, s = P[0]["name"], P[0]["side"]
    Th = [sum(p[f"emp_h{j}"].double() * p["n_half"][j] for p in P) / sum(p["n_half"][j] for p in P) for j in (0, 1)]
    w = [sum(p["n_half"][j] for p in P) for j in (0, 1)]
    T = (Th[0] * w[0] + Th[1] * w[1]) / (w[0] + w[1])
    f = side(ck, pair_index(name), s, rule, dev=dev)
    Di = f["Dinv"]; Uo = torch.linalg.qr(f["U"])[0]; d, k = Uo.shape
    def lev(Tm):
        C = Di[:, None] * Tm * Di[None, :]
        Kt = torch.einsum("di,de,ei->i", Uo, C, Uo)
        m = torch.trace(C) / d
        return ((torch.trace(C) - Kt.sum()) / (d - k) / m).item(), Kt / m
    lt, Kt = lev(T); l0, _ = lev(Th[0]); l1, _ = lev(Th[1])
    K, ld = f["K"], f["l"].item()
    md = (K.sum() + (d - k) * ld) / d
    rd = ld / md.item()
    r = {"name": name, "side": s, "d": d, "k": k, "l_dep": ld, "r_dep": rd, "r_xfit": lt, "ratio": lt / rd,
         "K_ratio_med": (Kt / (K / md)).median().item(), "floor": abs(l0 - l1) / lt}
    res.append(r)
    print(f"{stem:16s} ℓ_dep {ld:.3f} r_dep {rd:.3f} r̃ {lt:.3f} ratio {lt/rd:.2f} span ratio med {r['K_ratio_med']:.2f} floor {r['floor']:.3f}", flush=True)
json.dump(res, open(outp, "w"), indent=1)
import statistics as st
print("LEVEL_XFIT_OK", rule, len(res), "median ratio", st.median(x["ratio"] for x in res))
