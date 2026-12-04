"""Step error on real fresh rows: B128 means of batches 112-119 and 120-127 (512 rows), against the fp32 arm (p0)."""
import sys, glob, os, json, torch, statistics as st
SV = sys.argv[1]
TS = [int(v) for v in sys.argv[2].split(',')] if len(sys.argv) > 2 else [20, 40, 60, 80]
def apply_inv(f, G):
    U, K, Dw = f["U"].double(), f["K"].double(), f["Dw"].double()
    Dm = torch.diag(K - 1); W = G / Dw.sqrt()
    Mid = torch.linalg.solve(torch.eye(len(K), dtype=torch.float64) + (U.T @ U) @ Dm, U.T @ W.T)
    return (W.T - U @ (Dm @ Mid)).T / Dw.sqrt()
res = {}
for fn in sorted(glob.glob(f"{SV}/fp32_*_p0_s*.pt")):
    base = os.path.basename(fn)[:-3]; side = base[5:base.index("_p0_")]; t = int(base.split("_s")[-1])
    X = torch.load(f"/mnt/ceph/users/nghosh/estimator_fa_T/rows562_seed21/{side}.pt", map_location="cpu", weights_only=False, mmap=True)["X"]
    G = torch.cat([X[112:120].double().mean(0), X[120:128].double().mean(0)])
    ref = apply_inv(torch.load(fn), G); nr = ref.norm()
    for tag in ("fp32_p1", "a_p0", "k8_p0", "m8_p0", "c8_p0", "n4_p0", "n1_p0"):
        arm, p = tag.split("_")
        f2 = f"{SV}/{arm}_{side}_{p}_s{t}.pt"
        if os.path.exists(f2):
            res.setdefault((X.shape[-1], tag, t), []).append(((apply_inv(torch.load(f2), G) - ref).norm() / nr).item())
names = {"fp32_p1": "fp32 probe re-draw (spread)", "a_p0": "(a) bf16 RN", "k8_p0": "(k) bf16 int.1 -> resid8",
         "m8_p0": "(m) fp32 int.1 -> resid8", "c8_p0": "(c) resid8 throughout", "n4_p0": "(n4) fp32 to step-4 refresh -> resid8", "n1_p0": "(n1) step-1 refresh -> resid8"}
for d in sorted({k[0] for k in res}):
    print(f"== d={d} (max / median over sides)")
    for tag, nm in names.items():
        cells = [f"{max(v):.3f} / {st.median(v):.3f}" if (v := res.get((d, tag, t))) else "-" for t in TS]
        print(nm + " | " + " | ".join(cells))
