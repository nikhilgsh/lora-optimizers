"""Run train_lora.py with the oi tracker's own diagonal switched off for the step (no tracked file edited).
DSTEP_RULE=cand: before the first step after the checkpoint load, every store's "oiD" is zeroed. The step's d-side
D^-1/2 (`LowRankCurvatureWhitenLoRA._rdinv_side`, optim.py:9772) then falls back to `_rdinv` of polon's Q / P (its
damped diagonal, optim.py:2612) where `dmax > 0` fails, with the SAME tracker U, K, ℓ: the candidate's d-side metric.
DSTEP_RULE=phi: unchanged (the step reads oiD). Everything else (msign / polar express, merged-Frobenius scale, both
factors, momentum) is the production step path.  usage: DSTEP_RULE=<phi|cand> python dstep_wrap.py <train_lora args>"""
import os
import runpy
import sys

import torch

from lora_playground import optim as O

RULE = os.environ.get("DSTEP_RULE", "phi")
CODE = os.environ.get("DSTEP_CODE", os.getcwd())
_step = O.LowRankCurvatureWhitenLoRA.step


@torch.no_grad()
def step(self, closure=None):
    if RULE == "cand" and not getattr(self, "_dstep_done", False):
        self._dstep_done = True
        n = 0
        for st in self._lr_store.values():
            if "oiD" in st:
                st["oiD"].zero_(); n += 1
        assert n > 0, "no oiD store"
        print(f"DSTEP cand: zeroed oiD on {n} stores at step {int(self.pair_state[0]['step'])}", flush=True)
    return _step(self, closure)


O.LowRankCurvatureWhitenLoRA.step = step
print("DSTEP rule", RULE, "optim", O.__file__, flush=True)
sys.argv = [os.path.join(CODE, "train_lora.py")] + sys.argv[1:]
runpy.run_path(os.path.join(CODE, "train_lora.py"), run_name="__main__")
