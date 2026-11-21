"""CPU tests for the per-layer step multiplier / noise knobs of the deep toy (lora_playground.toy.deep.run) and the eq (1)
fit of lora_playground.toy.experiments.layer_step."""
import numpy as np
import torch

from lora_playground.toy import deep
from lora_playground.toy.experiments import layer_step


def _args():
    return deep.parse(["--depth", "2", "--d", "16", "--K", "8", "--steps", "12", "--batch", "32", "--n_eval", "64",
                       "--probe_every", "3", "--evals", "", "--seed", "3"])


def test_unit_multiplier_and_zero_noise_reproduce_baseline():
    a = _args(); lrs = [0.01, 0.05]
    v0 = deep.run(4, lrs, a, "cpu")
    v1 = deep.run(4, lrs, a, "cpu", lmult=torch.ones(2, 2), lnoise=torch.zeros(2, 2))
    assert v0["loss"] == v1["loss"] and v0["Sbar"] == v1["Sbar"]


def test_zero_multiplier_freezes_layer_and_multiplier_scales_its_step():
    a = _args(); lrs = [0.02, 0.02]
    lm = torch.tensor([[0.0, 2.0], [1.0, 1.0]])
    v = deep.run(4, lrs, a, "cpu", lmult=lm, return_state=True)
    BA = v["state"]["BA_T"]
    assert float(BA[0, 0].abs().max()) == 0.0 and float(BA[0, 1].abs().max()) > 0
    S = np.array(v["Sbar_layer"])
    assert S[0, 0] == 0.0 and 1.5 < S[0, 1] / S[1, 1] < 2.5


def test_noise_changes_only_with_positive_std():
    a = _args(); lrs = [0.02]
    v0 = deep.run(4, lrs, a, "cpu")
    v1 = deep.run(4, lrs, a, "cpu", lnoise=torch.tensor([[1e-2], [0.0]]))
    assert v0["loss"] != v1["loss"]


def test_eq1_fit_recovers_exponents():
    y = np.linspace(-2, 1.5, 22)
    L = layer_step.eq1(y, 0.3, 0.05, 0.03, 0.8, 1.4)
    p = layer_step.fit_eq1(y, L)
    assert abs(p[3] - 0.8) < 1e-3 and abs(p[4] - 1.4) < 1e-3
