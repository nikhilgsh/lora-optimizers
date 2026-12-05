"""CPU tests for the CE toy output-curvature statistics (scripts/toy/lora_teacher_ce_outcurv.py)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "toy"))  # scripts/toy is not a package
import lora_teacher_ce_outcurv as oc  # noqa: E402


def test_spec_stats_power_law_and_flat():
    j = np.arange(1, 513, dtype=float)
    st = oc.spec_stats(np.random.default_rng(0).permutation(j ** -1.5))   # order-free
    assert abs(st["alpha"] - 1.5) < 1e-9 and st["d"] == 512
    assert abs(st["top1"] - 1 / (j ** -1.5).sum()) < 1e-12
    flat = oc.spec_stats(np.ones(256))
    assert abs(flat["pr_d"] - 1) < 1e-12 and abs(flat["alpha"]) < 1e-12 and abs(flat["top1"] - 1 / 256) < 1e-12


def test_v_is_an_integer_knob():
    name, over, _ = oc.hd.parse_km_spec("V2048:V=2048,base_scale=3")
    assert name == "V2048" and over == {"V": 2048, "base_scale": 3.0} and isinstance(over["V"], int)
