"""Build the B optimizer from A's logged optimizer_config with only the metric flags swapped (toy model, CPU)."""
import json, sys, inspect, torch
sys.path.insert(0, ".")
from lora_playground.optim import LowRankCurvatureWhitenLoRA as LR
from tests.test_damped_oi import _One
cfg = json.load(open(sys.argv[1]))["optimizer_config"]
cfg = {k: v for k, v in cfg.items() if not k.startswith("_")}
cfg.pop("lowrank_floor_ref")          # internal (set by lowrank_fa_tail); CLI value is diag_max
swap = dict(lowrank_damping_ref="max", lowrank_damping=None, lowrank_fa_tail=False,
            lowrank_track="oi", lowrank_track_start="first", lowrank_track_floor=True, lowrank_track_rebase=True,
            lowrank_track_orth="cholqr2", damped_placement="raw", damped_theta_rule="mean", damped_theta_value=0.1)
cfg.update(swap)
cfg["lowrank_rank"] = 4; cfg["lowrank_oversample"] = 4      # toy width
torch.manual_seed(0)
m = _One()
for p in m.parameters():
    torch.nn.init.normal_(p, std=0.3)
try:
    o = LR(m, **cfg)
    print("B builds from A's config with metric flags swapped:", o._oi_on, o._dmp_on, o.damped_theta_rule,
          "delta", o.delta, "refresh_every", o.lowrank_refresh_every, "state", o.lowrank_state if hasattr(o, "lowrank_state") else None)
except Exception as e:
    print("FAIL", type(e).__name__, e)
