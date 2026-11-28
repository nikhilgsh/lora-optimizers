"""Extra CPU checks on the clean candidate: dtypes, dead sketch state, scale invariance of the step, rebase lag."""
import sys
sys.path.insert(0, "/tmp/claude-2635/-mnt-home-nghosh-lora/ca266854-fe26-47f2-98fb-5225209d7045/scratchpad/af885_audit")
import contextlib, io
import torch
from h import CAND_RUN, build, grads, swap

clean = swap(swap(CAND_RUN, "precond_delta", "1e-8"), "lowrank_sketch_stride", 1)
f64 = torch.float64

# 1. dtypes and state inventory after 12 steps
args, m, opt = build(clean)
calls = {"dq": 0, "G": 0, "ny": 0, "refresh_members": 0}
orig_dq, orig_G, orig_ny, orig_rm = opt._dqU, opt._G, opt._ny_ema, opt._refresh_members
opt._dqU = lambda *a, **k: (calls.__setitem__("dq", calls["dq"] + 1), orig_dq(*a, **k))[1]
opt._G = lambda *a, **k: (calls.__setitem__("G", calls["G"] + 1), orig_G(*a, **k))[1]
opt._ny_ema = lambda *a, **k: (calls.__setitem__("ny", calls["ny"] + 1), orig_ny(*a, **k))[1]
opt._refresh_members = lambda *a, **k: (calls.__setitem__("refresh_members", calls["refresh_members"] + 1), orig_rm(*a, **k))[1]
snap0 = {key: {x: v.clone() for x, v in st.items()} for key, st in opt._lr_store.items()}
with contextlib.redirect_stdout(io.StringIO()):
    for t in range(1, 13):
        grads(m, t); opt.step()
print("calls in 12 steps (6 group-sides):", calls)
for key, st in opt._lr_store.items():
    print("store", key, {x: (str(v.dtype).replace("torch.", ""), tuple(v.shape)) for x, v in st.items()})
    sk = [x for x in st if not x.startswith("oi")]
    print("   sketch-path tensors unchanged since init:", {x: bool(torch.equal(st[x], snap0[key][x])) for x in sk})
    b_sk = sum(st[x].numel() * st[x].element_size() for x in sk)
    b_oi = sum(st[x].numel() * st[x].element_size() for x in st if x.startswith("oi"))
    print(f"   bytes: sketch-path {b_sk}, tracker {b_oi}")
    break
ps = opt.pair_state[0]
print("pair_state dtypes:", {k: str(v.dtype).replace("torch.", "") for k, v in ps.items() if torch.is_tensor(v) and v.dim() > 0})
print("attrs:", {a: getattr(opt, a) for a in ("delta", "rdinv_delta", "rdinv_variant", "curvature_beta", "beta1", "beta2", "eps",
                                              "precond", "precond_method", "polar_method", "ns_steps", "cw_nesterov",
                                              "cw_merged_fro", "cw_merged_lora_scale", "lora_plus_multiplier",
                                              "lowrank_rank", "lowrank_oversample", "lowrank_refresh_every",
                                              "lowrank_refresh_warmup", "lowrank_sketch_stride", "lowrank_state",
                                              "lowrank_probe", "lowrank_ny_store", "lowrank_u_bits", "cw_momentum_dtype",
                                              "lowrank_select", "lowrank_level_rule", "lowrank_floor_ref",
                                              "lowrank_dside_power", "cw_metric_init", "center_stats", "msign",
                                              "msign_precision", "cw_small_side", "alg1_magnitude_floor",
                                              "lowrank_track", "lowrank_track_start", "lowrank_track_floor",
                                              "lowrank_track_rebase", "lowrank_track_diag", "lowrank_forward_est")})


# 2. the step ignores a side's overall metric scale (Table 3: "the step applies K_i / l at unit level, that is l Y")
def run_scaled(c, steps=10):
    args, m, opt = build(clean)
    og = opt._lowrank_group

    def scaled(idxs):
        out = og(idxs)
        if c == 1.0:
            return out
        new = dict(out)
        for side in ("A", "B"):
            U, km1, kmh = out[side]
            lam = (km1 + 1.0) / c            # R -> c R  (I -> the complement is rescaled through D below)
            new[side] = (U, lam - 1.0, lam.rsqrt() - 1.0)
        return new
    opt._lowrank_group = scaled
    with contextlib.redirect_stdout(io.StringIO()):
        for t in range(1, steps + 1):
            grads(m, t); opt.step()
    return torch.cat([p.detach().flatten() for p in m.parameters()])


a = run_scaled(1.0)
print("sanity: wrapper at c=1 changes nothing vs itself:", bool(torch.equal(a, run_scaled(1.0))))

# a pure scale of the whole metric on one side = scaling D: do it by scaling the gradient-statistics-free way,
# i.e. multiply W by a constant per side before the magnitude rule. merged_fro_step normalizes each factor's direction:
import lora_playground.optim as O
src = O.merged_fro_step
def run_wscale(cA, cB, steps=10):
    args, m, opt = build(clean)
    def patched(Aw, Bw, WA, WB, *a, **k):
        return src(Aw, Bw, WA * cA, WB * cB, *a, **k)
    O.merged_fro_step = patched
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            for t in range(1, steps + 1):
                grads(m, t); opt.step()
    finally:
        O.merged_fro_step = src
    return torch.cat([p.detach().flatten() for p in m.parameters()])
b0, b1 = run_wscale(1.0, 1.0), run_wscale(7.0, 0.3)
print("per-side scale of the direction (c_A = 7, c_B = 0.3): max |d param| =", (b0 - b1).abs().max().item(),
      " param scale", b0.abs().max().item())

# 3. rebase lag: the step applies D_q(t-1) with (U, K, l) expressed in the diagonal of block t-1 (= D_q(t-2) c_{t-1})
args, m, opt = build(clean)
worst = 0.0
with contextlib.redirect_stdout(io.StringIO()):
    for t in range(1, 41):
        grads(m, t)
        if t >= 4:
            for idxs, gkey in opt._lr_groups.items():
                for side, dkey in (("A", "Q"), ("B", "P")):
                    st = opt._lr_store[(gkey, side)]
                    q = torch.stack([opt.pair_state[i][dkey].float() for i in idxs])
                    tau = q.amax(-1, keepdim=True)
                    s0 = 1.0 - opt.curvature_beta ** (t - 1)
                    wh = opt._rdinv(q) * (s0 / tau).sqrt()          # this step's whitening (as _oi_observe forms it)
                    sc = wh / st["oiW"]
                    U2, K2, l2 = opt._oi_reexpress(st["oiU"], st["oiK"], st["oil"], sc)
                    for j in range(len(idxs)):
                        d = U2.shape[1]
                        I = torch.eye(d, dtype=f64)
                        Ra = I + (st["oiU"][j].double() * (st["oil"][j] / st["oiK"][j] - 1).double()) @ st["oiU"][j].double().T
                        Rb = I + (U2[j].double() * (l2[j] / K2[j] - 1).double()) @ U2[j].double().T
                        worst = max(worst, (torch.linalg.norm(Ra - Rb) / torch.linalg.norm(Rb)).item())
        opt.step()
print("rebase lag: max over steps 4..40 of ||R_applied - R_rebased_to_the_applied_diagonal||_F / ||.||_F =", worst)
