"""Companion of eigvec_drift.py: do the top eigenVALUES of the d-side gradient second moment T move between the
w̄ of steps 250 and 500 (candidate's own lr-0.12 run, redo shares bar<step>_s1/_s2, 50 B16 batches each)?
Per side and k: ratio_drift = mean(top-k eig T_500) / mean(top-k eig T_250) (each step's two shares pooled);
ratio_noise = the same ratio between the two shares at one step (max |log| over steps 250 and 500), the same-seed
split-half floor; also tr T_500 / tr T_250. T = E[ZᵀZ] = (signal + c H_d)/N-scale: its eigenvalues move with the
noise scale c as well as with H_d, so only the SHAPE (top-k over trace) is a proxy for H_d's spectrum:
  shape_drift = (top-k mean / tr) at 500 over the same at 250.
usage: python results/t_vs_gn/eigval_drift.py <out json>"""
import json, os, sys
import torch
dev = "cuda" if torch.cuda.is_available() else "cpu"
F = "/mnt/ceph/users/nghosh/lora_ckpt/t_vs_gn/redo/lin_cand_lr0.12/"
KS = (1, 8, 32)
res = []
for stem in sorted(s[:-3] for s in os.listdir(F + "bar250_s1") if s.startswith("L")):
    ev = {}
    for st in (250, 500):
        for i in (1, 2):
            o = torch.load(os.path.join(F, f"bar{st}_s{i}", stem + ".pt"), weights_only=False, map_location=dev)
            nh = o["n_half"]
            T = (o["emp_h0"].double() * nh[0] + o["emp_h1"].double() * nh[1]) / sum(nh)
            ev[(st, i)] = (torch.linalg.eigvalsh(0.5 * (T + T.T)).flip(0), T.trace().item())
            name, side = o["name"], o["side"]; del o, T
    row = {"name": name, "side": side, "d": ev[(250, 1)][0].numel()}
    for k in KS:
        top = lambda st, i: ev[(st, i)][0][:k].mean().item()
        pooled = lambda st: 0.5 * (top(st, 1) + top(st, 2))      # top-k of the pooled T would need its own eigh;
        tr = lambda st: 0.5 * (ev[(st, 1)][1] + ev[(st, 2)][1])  # the mean of the two shares' top-k is used instead
        noise = max(abs(torch.log(torch.tensor(top(st, 1) / top(st, 2))).item()) for st in (250, 500))
        row[k] = {"ratio_drift": pooled(500) / pooled(250), "log_noise": noise, "tr_ratio": tr(500) / tr(250),
                  "shape_drift": (pooled(500) / tr(500)) / (pooled(250) / tr(250))}
    res.append(row)
    print(f"{stem:16s} " + " | ".join(f"k{k} drift {row[k]['ratio_drift']:.2f} (noise ×{2.718281828**row[k]['log_noise']:.2f}) shape {row[k]['shape_drift']:.2f}" for k in KS)
          + f" | tr {row[1]['tr_ratio']:.2f}", flush=True)
    json.dump(res, open(sys.argv[1], "w"), indent=1)
    torch.cuda.empty_cache()
print("EIGVAL_DRIFT_OK", len(res))
