"""In-sample s2_j (fx_s4500_polon.pt, used by the coupled model's signal reservoir) vs cross-fit s2_j on a disjoint
batch set (results/head_xf/dir_{attn,mlp}.json, 'xf' set, bias-corrected sig - n/n_b) on the same polon s4500 state.
Per matched side: tau agreement, total s2 ratio, and ratio by rank band. Prediction: in-sample s2 is inflated by basis
selection on the same batches, so sum s2_in / sum s2_xf >> 1, consistent with the fitted beta = 0.068 << 1.
# SPLIT: compares the in-sample estimate with the disjoint 'xf' set; selects nothing
"""
import json, numpy as np, torch
d = torch.load("/mnt/home/nghosh/lora/results/matched_states/fx_s4500_polon.pt", map_location="cpu", weights_only=False)
raw, names = d["side_stats"]["raw"], d["names"]
print("fx key example", next(iter(raw.keys())), "names[0]", names[0] if isinstance(names, list) else type(names))
rows = []
for f in ["dir_attn", "dir_mlp"]:
    j = json.load(open(f"/mnt/home/nghosh/lora/results/head_xf/{f}.json"))
    for rec in j["per_side"].values():
        i = names.index(rec["name"]) if rec["name"] in names else None
        key = (i, rec["side"])
        if key not in raw: print("no match", rec["name"], rec["side"]); continue
        s = raw[key]; tin = s["tau"].double().numpy(); s2in = np.clip(s["s2"].double().numpy(), 0, None)
        txf = np.array(rec["tau_dir"]); s2xf = np.array(rec["s2dir_xf"]); n = min(len(tin), len(txf))
        c = np.corrcoef(np.log(np.clip(tin[:n], 1e-30, None)), np.log(np.clip(txf[:n], 1e-30, None)))[0, 1]
        bands = [(0, 16), (16, 64), (64, 256), (256, n)]
        br = [s2in[a:b].sum() / max(s2xf[a:b].sum(), 1e-300) for a, b in bands]
        rows.append((rec["name"], rec["side"], c, s2in[:n].sum() / s2xf[:n].sum(), br, (s2xf[:n] < 0).mean()))
for r_ in rows:
    print(f"{r_[0][-22:]:22s} {r_[1]}: corr log tau {r_[2]:.3f}  s2_in/s2_xf total {r_[3]:7.2f}  bands {' '.join(f'{x:7.2f}' for x in r_[4])}  xf<0 {r_[5]:.2f}")
tot = np.array([r_[3] for r_ in rows]); B = np.array([r_[4] for r_ in rows])
print(f"median total ratio {np.median(tot):.2f} (q10 {np.quantile(tot,.1):.2f}, q90 {np.quantile(tot,.9):.2f}); band medians {np.median(B,0).round(2).tolist()}")
print("S2XF_DONE")
