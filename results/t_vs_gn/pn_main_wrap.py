"""Per-step dump of the MAIN rule only (coupling test; copy of results/precond_noise/pn_wrap.py; no tracked file edited).
Sides: the 38 lag-test sides (env PN_SIDES38=1) or PN_SIDES as "L.mod.side,...". Also saves the raw gradient g.

Run with --lowrank_track oi --lowrank_track_shadow phi --lowrank_track_descent (read-only hook). For the sides in
SIDES, at optimizer steps in [PN_LO, PN_HI], `_oi_ds_group` (called inside the step with the momentum the step
consumed and the state the step read, before `_oi_commit`) is wrapped to save, per side and per rule
("main" = the applied cand rule, "sh" = the phi shadow):
    Dinv : the d-side D^-1/2 the direction applies (`_rdinv_side(..., oi_rule=R)` then `_dside_diag`), (d,)
    U, K, l, kp : the tracked basis (d, k), its K (k,), level l, and K^-1/2-power factor `_dside_kpow(K/l)` (k,)
plus m (whA/whB applied momentum, as r x d; B transposed) and the applied main direction d_main (r x d).
T-hat: the running ZᵀZ at the tracker's decay cb from the main `_oi_observe` rows (Z raw, r x d per member),
debiased by 1 - cb^t, saved every PN_TEVERY steps inside the window.
Writes $PN_DIR/step{N}.pt and $PN_DIR/T_step{N}.pt (CPU fp32).
usage: python pn_wrap.py <train_lora.py args>   (cwd = repo root)"""
import os, re, runpy, sys
import torch
import lora_playground
from lora_playground import optim as O

ROOT = "/mnt/home/nghosh/lora"
LO = int(os.environ.get("PN_LO", "100"))
HI = int(os.environ.get("PN_HI", "150"))
TEV = int(os.environ.get("PN_TEVERY", "10"))
OUT = os.environ["PN_DIR"]
SIDES = [(L, m, s) for L in (3, 11) for m, s in (("q_proj", "A"), ("q_proj", "B"), ("v_proj", "B"), ("down_proj", "A"), ("up_proj", "B"))]
SIDES += [(L, "q_proj", s) for L in range(16) for s in ("A", "B") if (L, "q_proj", s) not in SIDES]
print(f"PN_WRAP lora_playground.__file__={lora_playground.__file__} OUT={OUT} window=[{LO},{HI}]", flush=True)
C = O.LowRankCurvatureWhitenLoRA
_orig_ds, _orig_obs = C._oi_ds_group, C._oi_observe
_T = {}         # side tag -> {"T": (d, d) fp32, "w": debias weight sum}


def _tag_of(name):
    for L, m, s in SIDES:
        if re.search(rf"layers\.{L}\.(self_attn|mlp)\.{m}(\[\w+\])?$", name):
            return L, m, s
    return None


def _members(self, idxs, side):
    out = []
    for j, i in enumerate(idxs):
        t = _tag_of(self._oi_names[i])
        if t is not None and t[2] == side:
            out.append((j, f"L{t[0]}.{t[1]}.{side}"))
    return out


@torch.no_grad()
def _obs(self, s, idxs, side, Z, cb, R=None):
    if R is None:
        for j, tag in _members(self, idxs, side):
            z = Z[j].float()
            e = _T.get(tag)
            if e is None:
                e = _T[tag] = {"T": torch.zeros(z.shape[1], z.shape[1], device=z.device), "w": 0.0}
            e["T"].mul_(cb).add_(z.transpose(0, 1) @ z, alpha=1.0 - cb)
            e["w"] = cb * e["w"] + (1.0 - cb)
    return _orig_obs(self, s, idxs, side, Z, cb, R)


@torch.no_grad()
def _ds(self, idxs, grp, gA, gB, mA, mB, dA, dB, Q, P, whA, whB):
    step = int(self.pair_state[idxs[0]]["step"])
    if LO <= step <= HI:
        rec = {}
        for side, m_, d_, g_ in (("A", whA(mA), dA, gA), ("B", whB(mB), dB, gB)):
            mem = _members(self, idxs, side)
            if not mem:
                continue
            s = self._store(idxs, side)
            rules = {}
            for rn, R in (("main", self._oi_main),):
                Qi = self._rdinv_side(idxs, "A", Q, partner_trace=P.sum(dim=-1, keepdim=True), oi_rule=R)
                Pi = self._rdinv_side(idxs, "B", P, partner_trace=Q.sum(dim=-1, keepdim=True), oi_rule=R)
                Qw, Pw = self._dside_diag(Qi, Pi)
                U, K, l = self._oi_U(s, R), s[R.k("oiK")], s[R.k("oil")]
                rules[rn] = (Qw if side == "A" else Pw, U, K, l, self._dside_kpow(K / l.unsqueeze(-1)))
            for j, tag in mem:
                r = {"m": (m_[j] if side == "A" else m_[j].transpose(0, 1)).float().cpu().clone(),
                     "d_main": (d_[j] if side == "A" else d_[j].transpose(0, 1)).float().cpu().clone(),
                     "g": (g_[j] if side == "A" else g_[j].transpose(0, 1)).float().cpu().clone()}
                for rn, (Dw, U, K, l, kp) in rules.items():
                    r[rn] = {"Dinv": Dw[j].float().cpu().clone(), "U": U[j].float().cpu().clone(),
                             "K": K[j].float().cpu().clone(), "l": l[j].float().cpu().clone(),
                             "kp": kp[j].float().cpu().clone()}
                rec[tag] = r
        os.makedirs(OUT, exist_ok=True)
        for tag, r in rec.items():
            torch.save(r, os.path.join(OUT, f"step{step}_{tag}.pt"))
        if rec:
            print(f"PN_DUMP step {step} {sorted(rec)}", flush=True)
        if (step - LO) % TEV == 0 and getattr(self, "_pn_T_done", None) != step:
            self._pn_T_done = step
            torch.save({k: (v["T"] / v["w"]).cpu() for k, v in _T.items()}, os.path.join(OUT, f"T_step{step}.pt"))
            print(f"PN_T step {step} {sorted(_T)}", flush=True)
    return _orig_ds(self, idxs, grp, gA, gB, mA, mB, dA, dB, Q, P, whA, whB)


C._oi_ds_group, C._oi_observe = _ds, _obs
sys.argv = [os.path.join(ROOT, "train_lora.py")] + sys.argv[1:]
runpy.run_path(os.path.join(ROOT, "train_lora.py"), run_name="__main__")
