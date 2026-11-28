import json, glob, os
R = "/mnt/home/nghosh/lora/results/dmm_short"
for f in sorted(glob.glob(R + "/*.out")):
    g, cfg, last = [], None, None
    for line in open(f):
        if not line.startswith("{"):
            continue
        try:
            d = json.loads(line)
        except Exception:
            continue
        if "_cli_args" in d and cfg is None:
            cfg = d
        if d.get("event") == "train_norms":
            g.append(d["grad_l2"])
        if d.get("event") == "eval":
            last = d["step"]
    if cfg is None:
        continue
    c = cfg["_cli_args"]
    print(f"{os.path.basename(f):22s} commit {cfg.get('git_commit')} delta {c.get('precond_delta')} stride {c.get('lowrank_sketch_stride')} "
          f"track {c.get('lowrank_track')}/{c.get('lowrank_track_start')} floor {c.get('lowrank_track_floor')} rebase {c.get('lowrank_track_rebase')} "
          f"diag {c.get('lowrank_track_diag')} fwd {c.get('lowrank_forward_est')} lvlfit {c.get('lowrank_level_fit')}/{c.get('lowrank_level_rule')} "
          f"dgf {c.get('lowrank_diag_fit')} dmm {c.get('lowrank_diag_mm')} dense {c.get('lowrank_dense_ref')} sel {c.get('lowrank_select')} "
          f"clip {c.get('max_grad_norm')} max_grad_l2 {max(g) if g else None} last_eval {last}")
