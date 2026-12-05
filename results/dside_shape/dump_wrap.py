"""State-dump wrapper around train_lora.py (no tracked file edited).
After LowRankCurvatureWhitenLoRA.step() at the optimizer steps in DUMP_STEPS (default 100,200,400) saves, per
side-store (all members): oiD, oim, oiU (fp32), oiK, oil, oion, plus polon's Q (side A) / P (side B) from pair_state,
member names, delta and rdinv variant, to $DUMP_DIR/step{N}.pt (CPU tensors).
usage: python dump_wrap.py <train_lora.py args>   (cwd = repo root)"""
import os, runpy, sys
import torch
from lora_playground import optim as O

ROOT = "/mnt/home/nghosh/lora"
STEPS = {int(x) for x in os.environ.get("DUMP_STEPS", "100,200,400").split(",")}
OUT = os.environ.get("DUMP_DIR", ROOT + "/results/dside_shape")
_orig = O.LowRankCurvatureWhitenLoRA.step


@torch.no_grad()
def _dump(self, step):
    inv = {v: list(k) for k, v in self._lr_groups.items()}
    rec = {"step": step, "delta": self.delta, "rdinv_variant": self.rdinv_variant,
           "rdinv_delta": self.rdinv_delta, "stores": {}}
    for (gkey, side), st in self._lr_store.items():
        idxs = inv[gkey]
        d = {x: st[x].detach().float().cpu().clone() for x in ("oiD", "oim", "oiK", "oil", "oion") if x in st}
        d["oiU"] = self._oi_U(st).detach().float().cpu().clone()
        d["q"] = torch.stack([self.pair_state[i]["Q" if side == "A" else "P"].float() for i in idxs]).cpu()
        d["names"] = [self._oi_names[i] for i in idxs] if hasattr(self, "_oi_names") else idxs
        d["gkey"] = gkey
        rec["stores"][f"{gkey[0]}x{gkey[1]}_{side}"] = d
    os.makedirs(OUT, exist_ok=True)
    torch.save(rec, os.path.join(OUT, f"step{step}.pt"))
    print(f"DUMP step {step} -> {OUT}/step{step}.pt stores={list(rec['stores'])}", flush=True)


def step(self, closure=None):
    loss = _orig(self, closure)
    s = int(self.pair_state[0]["step"])
    if s in STEPS and getattr(self, "_dumped_" + str(s), None) is None:
        setattr(self, "_dumped_" + str(s), True)
        _dump(self, s)
    return loss


O.LowRankCurvatureWhitenLoRA.step = step
sys.argv = [os.path.join(ROOT, "train_lora.py")] + sys.argv[1:]
runpy.run_path(os.path.join(ROOT, "train_lora.py"), run_name="__main__")
