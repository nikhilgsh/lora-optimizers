"""train.note_inert_refresh_flag: --precond_refresh_every is reported as inert on the curvature-whiten
family under gram_ns (the production path) and stays silent where it acts (eigh) or is unset."""
from argparse import Namespace

from torch import nn

from lora_playground.optim import build_optimizer
from lora_playground.train import note_inert_refresh_flag


class Lora(nn.Module):
    def __init__(self, d_in, d_out, r):
        super().__init__()
        self.lora_A = nn.ModuleDict({"default": nn.Linear(d_in, r, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(r, d_out, bias=False)})


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = Lora(32, 24, 4)


def _opt(name, method, K):
    return build_optimizer(Tiny(), name, lr=1e-2, precond_method=method, precond_refresh_every=K,
                           polar_method="polar_express", cw_nesterov=True, lowrank_rank=4,
                           lowrank_oversample=4)


def test_note_on_gram_ns_recipe(capsys):
    msg = note_inert_refresh_flag(Namespace(precond_refresh_every=10),
                                  _opt("kl-lowrank-polar-lora", "gram_ns", 10))
    assert msg and "no effect" in msg and "--lowrank_refresh_every 200" in msg
    assert msg in capsys.readouterr().out


def test_note_on_gram_ns_polora():
    msg = note_inert_refresh_flag(Namespace(precond_refresh_every=10),
                                  _opt("kl-diag-polar-lora", "gram_ns", 10))
    assert msg and "lowrank" not in msg


def test_silent_where_it_acts_or_is_unset():
    assert note_inert_refresh_flag(Namespace(precond_refresh_every=10),
                                   _opt("kl-diag-polar-lora", "eigh", 10)) is None
    assert note_inert_refresh_flag(Namespace(precond_refresh_every=1),
                                   _opt("kl-lowrank-polar-lora", "gram_ns", 1)) is None
