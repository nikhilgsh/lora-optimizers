"""Do the top eigenvectors of the d-side gradient second moment T (the proxy for H_d under C = cH) rotate slowly?
Candidate's own lr-0.12 run, redo shares at w̄ of steps 250 and 500 (bar<step>_s1, _s2; T = E[ZᵀZ], 50 B16 batches
each). Per side and k: overlap(X, Y) = ‖U_Xᵀ U_Y‖_F² / k for the top-k eigenvectors of T_X, T_Y (raw coordinates).
  noise   = overlap(step s, share 1 vs share 2): the estimation floor at one step (same w̄, disjoint batches)
  drift   = overlap(step 250 vs step 500), each step's two shares pooled
  random  = k / d
Slow rotation predicts drift close to noise (both well above random).
usage: python results/t_vs_gn/eigvec_drift.py <out json>"""
import json, os, sys
import torch
dev = "cuda" if torch.cuda.is_available() else "cpu"
F = "/mnt/ceph/users/nghosh/lora_ckpt/t_vs_gn/redo/lin_cand_lr0.12/"
KS = (8, 32, 128)
def T_of(st, i):
    o = torch.load(os.path.join(F, f"bar{st}_s{i}", stem + ".pt"), weights_only=False, map_location=dev)
    nh = o["n_half"]
    return (o["emp_h0"].double() * nh[0] + o["emp_h1"].double() * nh[1]) / sum(nh), o["name"], o["side"]
def top(T, k):
    e, V = torch.linalg.eigh(0.5 * (T + T.T)); return V[:, -k:]
res = []
for stem in sorted(s[:-3] for s in os.listdir(F + "bar250_s1") if s.startswith("L")):
    T = {(st, i): T_of(st, i) for st in (250, 500) for i in (1, 2)}
    name, side = T[(250, 1)][1], T[(250, 1)][2]
    d = T[(250, 1)][0].shape[0]
    row = {"name": name, "side": side, "d": d}
    for k in KS:
        ov = lambda X, Y: ((top(X, k).T @ top(Y, k)) ** 2).sum().item() / k
        row[k] = {"noise250": ov(T[(250, 1)][0], T[(250, 2)][0]), "noise500": ov(T[(500, 1)][0], T[(500, 2)][0]),
                  "drift": ov(T[(250, 1)][0] + T[(250, 2)][0], T[(500, 1)][0] + T[(500, 2)][0]), "random": k / d}
    res.append(row)
    print(f"{stem:16s} d={d} " + " | ".join(f"k{k} noise {row[k]['noise250']:.2f}/{row[k]['noise500']:.2f} drift {row[k]['drift']:.2f} rand {row[k]['random']:.3f}" for k in KS), flush=True)
    json.dump(res, open(sys.argv[1], "w"), indent=1)
    del T; torch.cuda.empty_cache()
print("EIGVEC_DRIFT_OK", len(res))
