"""group.py <unit dir>: component table from analysis.json (paths -> components by innermost meaningful range)."""
import json
import sys
from collections import defaultdict
from pathlib import Path

a = json.loads((Path(sys.argv[1]) / "analysis.json").read_text())


def comp(p):
    parts = [x for x in p.split("/") if x != "s:cw_basis_proj"]
    leaf = parts[-1] if parts else ""
    has = lambda n: n in parts
    if has("s:cw_refresh"):
        return "cw_refresh: eigh-path QR(P_A U_A), QR(Q_B U_B) of all pairs (output unread under one-sided)"
    if has("m:_oi_orth") or has("m:_cholqr2"):
        return "_cholqr2 (tracker orthonormalization)"
    if has("m:_oi_commit"):
        return "_oi_commit: _oi_dcommit D-step + U write"
    if has("m:_oi_observe"):
        return "_oi_observe rest (Zt U, Zt^T V/K, K/l, clip, checks)"
    if has("m:_lowrank_observe"):
        return "_lowrank_observe leftovers outside the tracker (Zw = Z Dw^-1/2, ...)"
    if has("m:_lowrank_group"):
        return ("_lowrank_group: sketch-store U dequant (_U, dead under oi)" if leaf == "m:_U"
                else "_lowrank_group: tracked U (_oi_U) + K/l")
    if has("m:_lowrank_isqrt") or has("s:op_whiten") or has("s:op_unwhiten") or has("m:_rdinv_side"):
        return "d-side apply: whiten/unwhiten (N^-1/2 rank part, D^-1/2)"
    if has("f:msign_gram_shared") or has("s:op_polar"):
        return "msign / polar express"
    if has("f:merged_fro_step"):
        return "merged-Frobenius step"
    if has("s:op_gather"):
        return "op_gather: stack grads/factors + momentum EMA"
    if has("f:_foreach_add_cast"):
        return "param update (_foreach_add_cast)"
    if has("s:cw_curv_grams"):
        return "cw_curv_grams self (Q/P diagonal EMA)"
    return "everything else (step body glue)"


g, L = defaultdict(float), defaultdict(float)
for p, v in a["cuda_by_path"].items():
    g[comp(p)] += v
for p, v in a["launch_by_path"].items():
    L[comp(p)] += v
tot = sum(g.values())
st = a["steps"]
launches = sum(s["launches"] for s in st) / len(st)
nsync = sum(c for k, (c, t) in a["sync_by_path"].items() if "Synchronize" in k)
tsync = sum(t for k, (c, t) in a["sync_by_path"].items() if "Synchronize" in k)
nmc = sum(c for k, (c, t) in a["sync_by_path"].items() if "Memcpy" in k)
print(f"optimizer.step wall (median 40-60, unprofiled) {a['optim_ms']:.1f} ms = {100 * a['optim_ms'] / a['step_ms']:.1f}% "
      f"of training step {a['step_ms']:.1f} ms; profiled: kernel sum {tot:.1f} ms, cpu {st[0]['cpu_ms']:.1f} ms, "
      f"launches/step {launches:.0f}; cudaStreamSynchronize/step {nsync:.0f} (host stall {tsync:.1f} ms), "
      f"D2H memcpy {nmc:.0f}")
print(f"| component | CUDA ms | % of opt-step kernel time | launches |")
for k, v in sorted(g.items(), key=lambda x: -x[1]):
    print(f"| {k} | {v:.2f} | {100 * v / tot:.1f}% | {L[k]:.0f} |")
