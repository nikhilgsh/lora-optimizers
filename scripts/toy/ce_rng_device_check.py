"""Fingerprint of the CE toy's CUDA-generated data on this GPU model: held-out set (ce.make_problem) and the first
training minibatch of seed 100 at the sweep-G setting. Different GPU models give different numbers (CUDA generator
streams), so CE-toy results compare only within one GPU model.

    PYTHONPATH=scripts/toy python scripts/toy/ce_rng_device_check.py
"""
import torch

import ce_mgd as mg
import lora_teacher_ce as ce


def fingerprint():
    """The line printed by this script: '<GPU name> x_eval .. p_eval .. x .. y ..'."""
    a_ = mg.g_namespace()
    pb = ce.make_problem(a_, "cuda")
    g = torch.Generator(device="cuda").manual_seed(1_000_100)
    x, p = ce.sample(pb, a_, 16384, g, "cuda")
    y = torch.multinomial(p, 1, generator=g)
    return torch.cuda.get_device_name(0) + " x_eval %.6f p_eval %.6f x %.6f y %d" % (
        pb["x_eval"].double().sum().item(), (pb["p_eval"].double() ** 2).sum().item(), x.double().sum().item(),
        y.sum().item())


if __name__ == "__main__":
    print(fingerprint())
