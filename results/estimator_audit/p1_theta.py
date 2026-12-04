"""P1/P2: B's theta before the first refresh, and theta in common units (c mean q / max q) for A and B."""
import torch, sys
sys.path.insert(0, ".")  # scratch export of the audited commit (bootstrap: not installed)
from tests.test_damped_oi import _cand, _feed, _spiked, D, R
_, half = _spiked()
c = 0.1
m, o = _cand(refresh_every=5, warmup=False, damped_placement="raw", damped_theta_rule="mean", damped_theta_value=c)
for t in range(1, 8):
    _feed(m, o, half, t, t)
    for side, key in (("A", "Q"), ("B", "P")):
        s = o._lr_store[((D, D), side)]
        q = o.pair_state[0][key].double()
        tgt = c * q.mean().item() / q.max().item()
        print(f"B step {t} side {side}: active={o._dmp_active.get(id(s), False)} Xth*oil={s['Xth'][0].item()*s['oil'][0].item():.4e} "
              f"c*mean q/max q={tgt:.4e} delta={o._lf_delta():.1e}")
