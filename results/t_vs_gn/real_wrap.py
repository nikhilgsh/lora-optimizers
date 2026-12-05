"""Run train_lora.py (one resumed step) with a chosen d-side rule applied, from REAL rule states (no tracked file edited).
REAL_RULE=cand : unchanged (long_cand's applied rule: main state, polon's damped diagonal, rebase).
REAL_RULE=phi  : before the first step, the Φ shadow state ("sh" keys: oiU, oiK, oil, oion, oiD, oim) is copied into the
                 main slots and the main rule is switched to the Φ options (diag on, rebase off; floor unchanged), so the
                 step's d-side D^-1/2 is the shadow's oiD^-1/2 (`_rdinv_side`, optim.py) with the shadow's U, K, ℓ; the
                 shadow itself is switched off for this step.
REAL_SELFTEST=1 (with REAL_RULE=phi, on a checkpoint whose MAIN rule is Φ and has no shadow): the main state is first
                 moved into fake "sh" slots and the main slots zeroed / diag switched off, then the same swap runs; the
                 step must reproduce the unswapped Φ step (dstep_phi).
usage: REAL_RULE=<cand|phi> python real_wrap.py <train_lora args>"""
import os
import runpy
import sys

import torch

from lora_playground import optim as O

RULE = os.environ.get("REAL_RULE", "cand")
SELF = os.environ.get("REAL_SELFTEST") == "1"
CODE = os.environ.get("REAL_CODE", os.getcwd())
_step = O.LowRankCurvatureWhitenLoRA.step
KEYS = ("oiU", "oiK", "oil", "oion")


@torch.no_grad()
def step(self, closure=None):
    if RULE == "phi" and not getattr(self, "_real_done", False):
        self._real_done = True
        n = 0
        for st in self._lr_store.values():
            if SELF:                                  # move the main Φ state into fake shadow slots, wreck the main
                for x in KEYS + ("oiD", "oim"):
                    st["sh" + x] = st[x].clone()
                for x in KEYS + ("oiD", "oim"):
                    st[x].zero_()
            assert "shoiD" in st, "no Φ shadow state in this store"
            for x in KEYS:
                st[x].copy_(st["sh" + x])
            st["oiD"] = st["shoiD"].clone()
            st["oim"] = st["shoim"].clone()
            n += 1
        self._oi_diag = True
        self._oi_rebase = False
        self._oi_main.diag, self._oi_main.rebase = True, False
        self._oi_sh = None
        self._lr_cache = {}
        if getattr(self, "_oi_rule_of", None):
            self._oi_rule_of = {}
        print(f"REAL phi: shadow state swapped into the main slots on {n} stores at step "
              f"{int(self.pair_state[0]['step'])} (selftest={SELF})", flush=True)
    return _step(self, closure)


O.LowRankCurvatureWhitenLoRA.step = step
print("REAL rule", RULE, "selftest", SELF, "optim", O.__file__, flush=True)
sys.argv = [os.path.join(CODE, "train_lora.py")] + sys.argv[1:]
runpy.run_path(os.path.join(CODE, "train_lora.py"), run_name="__main__")
