"""End to end, the REAL optimizer (LowRankCurvatureWhitenLoRA.step) on CPU, fp32 vs compact state from identical
nonstationary gradients. Records at refresh 1 (step 20): r = diag R_low / (x/Ψ_o) per side (hooked in _refresh_rr) and the
FA margin; and checksums of the probe the sketch increments used (lr[side][0], _G) vs the refresh's (_U(s), _G).
Bisect switches (compact only): NYF32=1 (Ny stored fp32), UF32=1 (U held fp32, no int8)."""
import sys, os, json, torch
from torch import nn
sys.path.insert(0, "/mnt/home/nghosh/lora")  # bootstrap: test helpers live in tests/
from lora_playground.optim import LowRankCurvatureWhitenLoRA as LR
from tests.test_lowrank_refresh_cholqr import PROD, Lora

STATE = sys.argv[1]; NYF32 = os.environ.get("NYF32") == "1"; UF32 = os.environ.get("UF32") == "1"
D, RNK, K, P, NSTEP = int(os.environ.get("D", 512)), int(os.environ.get("RNK", 64)), 256, 64, 20
class M(nn.Module):
    def __init__(s):
        super().__init__(); s.l1 = Lora(D, D, RNK); s.l2 = Lora(D, D, RNK)
torch.manual_seed(0)
m = M()
for prm in m.parameters():
    nn.init.normal_(prm, std=0.02)
REC = {"r": [], "obs": [], "ref": []}
_rr = LR._refresh_rr
def rr_hook(self, G, Mf, lamf, cdiag, eye, step, side):
    out = _rr(self, G, Mf, lamf, cdiag, eye, step, side)
    if cdiag is not None:
        Qg, _, core, _ = out
        dl = ((Qg @ core) * Qg).sum(-1)
        r = dl / cdiag
        REC["r"].append(dict(step=step, side=side, r_max=r.max().item(), r_q99=r.quantile(0.99).item()))
    return out
LR._refresh_rr = rr_hook
o = LR(m, lr=1e-3, **PROD, lowrank_rank=K, lowrank_oversample=P, lowrank_refresh_every=NSTEP, lowrank_state=STATE,
       precond="one-sided", lowrank_damping_ref="mean", lowrank_damping=0.1, lowrank_fa_tail=True)
if STATE == "compact" and NYF32:
    for s in o._lr_store.values():
        s["Ny"] = s["Ny"].float()
if STATE == "compact" and UF32:
    for (gkey, side), s in o._lr_store.items():
        idxs = [i for i, g in o._lr_groups.items() if g == gkey][0]
        n, d = s["Dw"].shape
        s["_Ufp"] = torch.linalg.qr(torch.stack([o._probe_columns(i, side, -1, d, K) for i in idxs]))[0]
    _U0, _sU = LR._U, LR._set_U
    LR._U = lambda self, s: s["_Ufp"] if "_Ufp" in s else _U0(self, s)
    def setU(self, s, js, U):
        _sU(self, s, js, U)
        if "_Ufp" in s:
            s["_Ufp"] = s["_Ufp"].clone(); s["_Ufp"][torch.tensor(js)] = U.float()
    LR._set_U = setU
# probe checksums: observe (lr[side][0] and _G) vs refresh (_U(s), _G)
_obs = LR._lowrank_observe
def obs_hook(self, idxs, gA, PAinv, gB, QBinv, cb, lr=None, want_sq=False):
    for side in ("A", "B"):
        s = self._store(idxs, side)
        Uo = lr[side][0] if lr is not None else self._U(s)
        REC["obs"].append((side, float(Uo.double().abs().sum()), float(self._U(s).double().abs().sum()),
                           float(self._G(s, idxs, side).double().abs().sum())))
    return _obs(self, idxs, gA, PAinv, gB, QBinv, cb, lr=lr, want_sq=want_sq)
LR._lowrank_observe = obs_hook
g = torch.Generator().manual_seed(3)
base0 = (torch.arange(1, D + 1, dtype=torch.float32) ** -1.0)
perm0, perm1 = torch.randperm(D, generator=g), torch.randperm(D, generator=g)
FAC = float(os.environ.get('FAC', '0'))
L0 = torch.randn(D, 8, generator=g) * base0[perm0].sqrt().unsqueeze(1); L1 = torch.randn(D, 8, generator=g) * base0[perm1].sqrt().unsqueeze(1)
for t in range(1, NSTEP + 1):
    a = (t - 1) / (NSTEP - 1)
    sc = (base0[perm0] ** (1 - a)) * (base0[perm1] ** a) * 10 ** a    # dominant coordinates shift, scale grows ~10x
    for name, prm in m.named_parameters():
        z = torch.randn(prm.shape, generator=g)
        Lt = ((1 - a) * L0 + a * L1) * 10 ** (a / 2) * FAC
        if 'lora_A' in name:
            prm.grad = (z * sc.sqrt() + torch.randn(prm.shape[0], 8, generator=g) @ Lt.T) * 1e-3
        else:
            prm.grad = (z * sc.sqrt().unsqueeze(1) + Lt @ torch.randn(8, prm.shape[1], generator=g)) * 1e-3
    o.step()
st = o._fa_stats if o._fa_stats else []
obs_mm = max(abs(a - b) / max(a, 1e-30) for _, a, b, _ in REC["obs"])
print(json.dumps(dict(state=STATE, nyf32=NYF32, uf32=UF32,
      r_max=max(x["r_max"] for x in REC["r"]), r_q99=max(x["r_q99"] for x in REC["r"]),
      n_refresh_sides=len(REC["r"]), observe_U_vs_store_U_rel_diff=obs_mm)))
