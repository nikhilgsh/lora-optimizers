"""Which part of the linearized step model is ~80x off the measured progress? One-step decomposition at the
candidate's own lr-0.12 checkpoint (step 250), using the REAL momentum m stored in the checkpoint.

Row form per side (A: r x d_in; B: rows of Bᵀ, r x d_out). The applied step (states.py docstring, optim.py
`_cw_apply_grouped` + `merged_fro_step`):
    z = m diag(Dinv) X,   W = msign(z) X diag(Dinv),   Δ = -s W / ||W||_F,   s = lr / ||B dA + dB A||_F (per pair,
    dA, dB the unit-Frobenius directions; same s on both sides).
The linearized model (level_dl.py) replaces msign(z) by z:  W_lin = m Y,  Y = diag(Dinv) X² diag(Dinv).
Per side, with G the mean gradient at w̄ (redo shares, both halves pooled) and the actual first step Δ1 = w_251 - w_250:
  u      = <m, G> / ||G||²                 unit check (E[m] = ḡ gives ≈ 1, noisy)
  cos_ms = cos(Δ1, -W(m)),  cos_lin = cos(Δ1, -W_lin(m))   which map the real step follows (m_250 vs m_251: < 1)
  R_ms(m)  = s1 <G, W(m)>/||W(m)||,  R_lin(m) = s1 <G, W_lin(m)>/||W_lin(m)||      s1 = ||Δ1||
  R_ms(ḡ)  = the same with m := ḡ (noise-free direction), R_ms(anti) = mean over m and its antithetic 2ḡ - m
  R_meas   = the 39-step measured progress (prog38.json), R_1 = -<G, Δ1>
  level one (λ := K): R_ms_l1 = s1 (n_ppca / n_l1) <G, W_l1(m)>/||W_l1(m)||  (n = ||B dA + dB A||, merged scale)
usage: python step_model.py <step> <out json>"""
import json
import os
import sys

import torch
from safetensors import safe_open

sys.path.insert(0, "/mnt/home/nghosh/lora/results/common")      # shared results helper dir, not a package
from states import Checkpoint, X_of, pair_index, side  # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"
F = "/mnt/ceph/users/nghosh/lora_ckpt/t_vs_gn/redo/lin_cand_lr0.12/"
STEP, outp = int(sys.argv[1]), sys.argv[2]
PROG = f"/mnt/home/nghosh/lora/results/t_vs_gn/redo_lin_cand_lr0.12_{STEP}.prog38.json"
ck = Checkpoint(F + f"ckpt{STEP}")
dirs = [F + f"bar{STEP}_s{i}" for i in (1, 2)]
ad0 = safe_open(F + f"ckpt{STEP}/adapter/adapter_model.safetensors", "pt", device="cpu")
ad1 = safe_open(F + f"iter{STEP}/adapter_step{STEP + 1}.safetensors", "pt", device="cpu")
prog = {(x["name"], x["side"]): x["R"] for x in json.load(open(PROG))}


def key0(name, s):
    return next(k for k in ad0.keys() if k.endswith(f"{name}.lora_{s}.weight"))


def rowform(t, s):
    return t.to(dev).double() if s == "A" else t.to(dev).double().T


def msign(z):
    U, _, Vh = torch.linalg.svd(z, full_matrices=False)
    return U @ Vh


def directions(m, f, lam):
    g = dict(f, lam=lam)
    X = X_of(g)
    Di = f["Dinv"]
    z = (m * Di[None, :]) @ X
    W = (msign(z) @ X) * Di[None, :]
    Wl = ((z @ X) * Di[None, :])
    return W, Wl


def merged_norm(A, B, dA_row, dB_row):
    """||B dA + dB A||_F with unit dA (r x d_in) and dB (d_out x r) = dB_row.T."""
    dA, dB = dA_row / dA_row.norm(), dB_row.T / dB_row.norm()
    return (B @ dA + dB @ A).norm().item()


stems = sorted(s[:-3] for s in os.listdir(dirs[0]) if s.startswith("L"))
want = {}
for stem in stems:
    P = [torch.load(os.path.join(d, stem + ".pt"), weights_only=False, map_location=dev) for d in dirs]
    r = P[0]["zsum_emp"].shape[0]
    n = sum(sum(p["n_half"]) for p in P)
    want[(P[0]["name"], P[0]["side"])] = sum(p["zsum_emp"].double() for p in P) * r ** 0.5 / n
res = []
for name in sorted({k[0] for k in want}):
    idx = pair_index(name)
    st = ck.ps[idx]
    A = ad0.get_tensor(key0(name, "A")).to(dev).double()
    B = ad0.get_tensor(key0(name, "B")).to(dev).double()
    per = {}
    for s in ("A", "B"):
        m = rowform(st[f"m_{s}"], s)
        f = side(ck, idx, s, "cand", dev=dev)
        W, Wl = directions(m, f, f["lam"])
        W1, _ = directions(m, f, f["K"])
        per[s] = dict(m=m, f=f, W=W, Wl=Wl, W1=W1)
    n_pp = merged_norm(A, B, per["A"]["W"], per["B"]["W"])
    n_l1 = merged_norm(A, B, per["A"]["W1"], per["B"]["W1"])
    for s in ("A", "B"):
        if (name, s) not in want:
            continue
        G, q = want[(name, s)], per[s]
        key1 = f"_orig_mod.base_model.model.{name}[default].{s}"
        D1 = rowform(ad1.get_tensor(key1), s) - (A if s == "A" else B.T)
        s1 = D1.norm().item()

        def cos(a, b):
            return ((a * b).sum() / (a.norm() * b.norm())).item()

        def R(W):
            return s1 * ((G * W).sum() / W.norm()).item()

        Wg, _ = directions(G, q["f"], q["f"]["lam"])
        Wa, _ = directions(2 * G - q["m"], q["f"], q["f"]["lam"])
        W1a, _ = directions(2 * G - q["m"], q["f"], q["f"]["K"])
        res.append({
            "name": name, "side": s, "u": ((q["m"] * G).sum() / G.square().sum()).item(),
            "cos_ms": cos(D1, -q["W"]), "cos_lin": cos(D1, -q["Wl"]), "s1": s1,
            "R_ms": R(q["W"]), "R_lin": R(q["Wl"]), "R_ms_g": R(Wg), "R_ms_anti": 0.5 * (R(q["W"]) + R(Wa)),
            "R_ms_l1": (n_pp / n_l1) * R(q["W1"]), "R_ms_l1_anti": (n_pp / n_l1) * 0.5 * (R(q["W1"]) + R(W1a)),
            "R_1": -(G * D1).sum().item(), "R_meas": prog[(name, s)], "s_ratio_l1": n_pp / n_l1,
            "l": q["f"]["l"].item()})
        x = res[-1]
        print(f"{name.split('model.')[-1]:28s} {s} u {x['u']:+.2f} cos_ms {x['cos_ms']:.3f} cos_lin {x['cos_lin']:.3f}"
              f" R_lin {x['R_lin']:.2e} R_ms {x['R_ms']:.2e} R_ms_anti {x['R_ms_anti']:.2e} R_1 {x['R_1']:.2e}"
              f" R_meas {x['R_meas']:.2e}", flush=True)
json.dump(res, open(outp, "w"), indent=1)
tot = {k: sum(x[k] for x in res) for k in ("R_lin", "R_ms", "R_ms_g", "R_ms_anti", "R_ms_l1", "R_ms_l1_anti",
                                           "R_1", "R_meas")}
print("STEP_MODEL_OK", len(res), json.dumps({k: f"{v:.3e}" for k, v in tot.items()}))
