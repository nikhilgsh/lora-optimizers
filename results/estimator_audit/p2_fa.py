"""A: theta before / at / after the first refresh; the live Psi_t's implied theta in raw units vs max-q drift."""
import torch, sys
sys.path.insert(0, ".")
from tests.test_polon_fa_tail import _opt, C
from tests.test_polon_theta import _run
m, o = _opt(lowrank_damping_ref="mean", lowrank_damping=C, lowrank_fa_tail=True, lowrank_refresh_every=4)
for t in range(1, 7):
    _run(m, o, t, t)
    for (idxs, gkey) in list(o._lr_groups.items())[:1]:
        for side in ("A", "B"):
            s = o._lr_store[(gkey, side)]
            key = "Q" if side == "A" else "P"
            q = o.pair_state[idxs[0]][key].double()
            xr = q / q.max()
            psi = o._fa_psi(s["fat"][:1], s["fah"][:1], q.float().unsqueeze(0))[0].double()
            # implied live theta: min of psi (floor) and value of psi - x + h where unfloored
            print(f"A step {t} side {side} d={q.numel()}: fat={s['fat'][0].item():.4e} c*mean x={C*xr.mean().item():.4e} "
                  f"min psi={psi.min().item():.4e} nref={int(s['nref'][0])}")
