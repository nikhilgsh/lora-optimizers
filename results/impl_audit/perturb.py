"""Live / dead by perturbation: each config key changed alone on the candidate arm; bitwise parameters after N steps."""
import sys, json
sys.path.insert(0, "/tmp/claude-2635/-mnt-home-nghosh-lora/ca266854-fe26-47f2-98fb-5225209d7045/scratchpad/af885_audit")
import torch
from h import CAND_RUN, run, swap

STEPS = 24
BASES = {"run": CAND_RUN,
         "clean": swap(swap(CAND_RUN, "precond_delta", "1e-8"), "lowrank_sketch_stride", 1)}
PERT = [
    ("precond_delta", "1e-8"), ("precond_delta", "1e-4"), ("precond_delta", "1e-6"),
    ("precond_delta_relative", True), ("rdinv_delta", "1e-3"), ("rdinv_variant", "B"),
    ("lowrank_floor_ref", "lambda_max"), ("lowrank_floor_ref", "prequential"), ("lowrank_floor_pq_every", 2),
    ("curvature_beta", 0.95), ("lowrank_sketch_stride", 1), ("lowrank_sketch_stride", 2), ("lowrank_sketch_stride", 3),
    ("lowrank_refresh_every", 7), ("lowrank_refresh_every", 200), ("lowrank_refresh_warmup", None),
    ("lowrank_refresh_every_frac", None),
    ("lowrank_oversample", 8), ("lowrank_oversample", 64), ("lowrank_probe", "gauss"), ("lowrank_probe", None),
    ("lowrank_ny_store", "dense"), ("lowrank_ny_store", None), ("lowrank_state", "fp32"), ("lowrank_u_bits", 4),
    ("lowrank_core_only", True), ("lowrank_refresh_core", "ns"),
    ("cw_momentum_dtype", "fp32"), ("cw_momentum_dtype", None),
    ("cw_merged_fro", None), ("cw_merged_keep_split", True), ("cw_mfro_s_every", 2), ("cw_mfro_gram_resync", 4),
    ("precond", "product"), ("precond", None),
    ("lowrank_dside_power", 0.5), ("lowrank_select", "top"), ("lowrank_level_rule", "kl"), ("lowrank_level_fit", True),
    ("lowrank_level_scale", 2.0), ("lowrank_diag_fit", True), ("lowrank_diag_mm", True), ("lowrank_dense_ref", True),
    ("lowrank_forward_est", None), ("lowrank_track_log_every", None), ("lowrank_track_log_every", 3),
    ("log_basic_diagnostics", None), ("optim_diagnostics_every", 1), ("optim_diagnostics_every", None),
    ("lowrank_track_floor", None), ("lowrank_track_rebase", None), ("lowrank_track_start", "sketch"),
    ("lowrank_track_diag", True), ("lowrank_rank", 4), ("lowrank_rank", None),
    ("polar_method", "ns"), ("polar_method", None), ("muon_ns_steps", 8), ("muon_ns_steps", None),
    ("precond_method", "gram_ns"), ("precond_method", "higham"), ("higham_iters", 16), ("precond_refresh_every", 10),
    ("beta1", 0.8), ("beta2", 0.99), ("cw_nesterov", True), ("cw_nesterov", False), ("cw_metric_init", "1e-10"),
    ("cw_metric_init", "zero"),
    ("cw_center_stats", True), ("cw_picard_iters", 2), ("cw_no_radius", True), ("cw_no_diag_curv", True),
    ("cw_unpinned", True), ("cw_solved_rho", True), ("cw_fro_magnitude", True), ("cw_rebalance_every", 5),
    ("cw_factor_a", 0.5), ("cw_factor_b", 0.5), ("cw_stacked_state", True), ("cw_fold_apply", True),
    ("cw_lowp_gemms", "apply"), ("cw_lowp_gemms", "mfro"), ("cw_step_fuse", "mfro"), ("cw_rside_whiten", "expected_gram"),
    ("cw_rside_estimator", "identity"), ("cw_rside_direction", "identity"),
    ("head_block_base", "qkvo"), ("head_split_msign", "qk"), ("msign", "diag"), ("msign_precision", "bf16"),
    ("lowrank_live_spectrum", True), ("lowrank_stagger", 2), ("lowrank_innovation", "current"),
    ("lowrank_off_sides", "l1.B"), ("lowrank_share", "basis"),
    ("lora_plus_multiplier", 4.0), ("weight_decay", 0.1), ("precond_ema_beta", 0.9), ("precond_gamma", 0.25),
    ("max_grad_norm", 0.5), ("lora_alpha", 12), ("lr", "4e-2"), ("polar_norm_dir", "spec"), ("polar_sigma_power", 0.5),
    ("picard_alpha", 0.5), ("soap_beta", 0.9), ("anderson_m", 2), ("dms_w", 0.3), ("ssc_nsteps", 5),
    ("step_compile", True), ("tf32", False), ("bf16", True),
]
which = sys.argv[1] if len(sys.argv) > 1 else "clean"
base = BASES[which]
ref, _, _ = run(base, STEPS)
print("BASE", which, "param checksum", ref.double().sum().item(), flush=True)
rows = []
for name, val in PERT:
    fl = swap(base, name, val)
    if fl == base or sorted(fl) == sorted(base):
        st = "same-as-base"
    else:
        try:
            out, _, _ = run(fl, STEPS)
            st = "DEAD (bitwise)" if torch.equal(out, ref) else f"LIVE (max|d|={(out - ref).abs().max().item():.2e})"
        except SystemExit as e:
            st = f"PARSER-REFUSED ({e})"
        except Exception as e:       # noqa: BLE001
            st = f"REFUSED {type(e).__name__}: {str(e)[:150]}"
    rows.append((name, val, st))
    print(f"{name:28s} -> {str(val):16s} {st}", flush=True)
json.dump(rows, open(f"/tmp/claude-2635/-mnt-home-nghosh-lora/ca266854-fe26-47f2-98fb-5225209d7045/scratchpad/af885_audit/perturb_{which}.json", "w"), indent=1)
