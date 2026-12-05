"""Block-dump wrapper around train_lora.py (no tracked file edited).
Wraps LowRankCurvatureWhitenLoRA._oi_observe (main rule only): for the selected members/sides, keeps the raw rows
Z (r, d) of every update with step in [SNR_START, SNR_END] on the CPU (native dtype), with their step numbers.
After step() at SNR_END saves per side {Z (T, r, d), steps, U, K, l, D, m, name, side} to $SNR_BLOCKS/<name>_<side>.pt.
usage: python snr_wrap.py <train_lora.py args>   (cwd = code dir)"""
import os, re, runpy, sys
import torch
import lora_playground
from lora_playground import optim as O

print("LP_FILE", lora_playground.__file__, "OPTIM_FILE", O.__file__, flush=True)
CODE = os.environ.get("SNR_CODE", os.getcwd())
START, END = int(os.environ.get("SNR_START", 200)), int(os.environ.get("SNR_END", 400))
OUT = os.environ["SNR_BLOCKS"]
SEL = {("q_proj", "A"), ("q_proj", "B"), ("v_proj", "B"), ("down_proj", "A"), ("up_proj", "B")}
LAYERS = {3, 11}
PAT = re.compile(r"layers\.(\d+)\.(?:self_attn|mlp)\.(\w+_proj)")
BUF = {}          # (pair index, side) -> {"Z": [...], "steps": [...]}
_obs, _step = O.LowRankCurvatureWhitenLoRA._oi_observe, O.LowRankCurvatureWhitenLoRA.step


def _sel(name, side):
    m = PAT.search(str(name))
    return m is not None and int(m.group(1)) in LAYERS and (m.group(2), side) in SEL


@torch.no_grad()
def _oi_observe(self, s, idxs, side, Z, cb, R=None):
    if R is None or R is self._oi_main:
        step = int(self.pair_state[idxs[0]]["step"])
        if START <= step <= END:
            for j, i in enumerate(idxs):
                if _sel(self._oi_names[i], side):
                    b = BUF.setdefault((i, side), {"Z": [], "steps": []})
                    b["Z"].append(Z[j].detach().to("cpu").clone())
                    b["steps"].append(step)
            if step == START and not getattr(self, "_snr_said", False):
                self._snr_said = True
                print(f"SNR first capture step {step} Z dtype {Z.dtype} shape {tuple(Z.shape)}", flush=True)
    return _obs(self, s, idxs, side, Z, cb, R)


@torch.no_grad()
def step(self, closure=None):
    loss = _step(self, closure)
    s = int(self.pair_state[0]["step"])
    if s == END and not getattr(self, "_snr_done", False):
        self._snr_done = True
        os.makedirs(OUT, exist_ok=True)
        for (gkey, side), st in self._lr_store.items():
            idxs = list(self._lr_groups_inv[gkey]) if hasattr(self, "_lr_groups_inv") else \
                [list(k) for k, v in self._lr_groups.items() if v == gkey][0]
            U = self._oi_U(st)
            for j, i in enumerate(idxs):
                if (i, side) not in BUF:
                    continue
                b = BUF[(i, side)]
                rec = {"Z": torch.stack(b["Z"]), "steps": b["steps"], "name": self._oi_names[i], "side": side,
                       "U": U[j].float().cpu().clone(), "K": st["oiK"][j].float().cpu().clone(),
                       "l": st["oil"][j].float().cpu().clone(), "D": st["oiD"][j].float().cpu().clone(),
                       "m": st["oim"][j].float().cpu().clone(), "delta": self.delta, "step": s,
                       "q": self.pair_state[i]["Q" if side == "A" else "P"].float().cpu().clone()}
                tag = re.sub(r"[^0-9A-Za-z]+", "_", PAT.search(self._oi_names[i]).group(0)) + "_" + side
                torch.save(rec, os.path.join(OUT, tag + ".pt"))
                print(f"SNR saved {tag} Z {tuple(rec['Z'].shape)} steps {b['steps'][0]}..{b['steps'][-1]} "
                      f"n={len(b['steps'])}", flush=True)
        print(f"SNR done step {s}: {len(BUF)} sides", flush=True)
    return loss


O.LowRankCurvatureWhitenLoRA._oi_observe = _oi_observe
O.LowRankCurvatureWhitenLoRA.step = step
sys.argv = [os.path.join(CODE, "train_lora.py")] + sys.argv[1:]
runpy.run_path(os.path.join(CODE, "train_lora.py"), run_name="__main__")
