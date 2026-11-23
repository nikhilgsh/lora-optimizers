"""The opt-in optimizer-step timer: same update as the untimed path, and it reports its fields."""
from types import SimpleNamespace

import torch

from lora_playground.optim_step_timing import OptimStepTimer
from lora_playground.training_kernel import run_one_train_step


class TinyLossModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([1.0, -2.0]))

    def forward(self, input_ids, labels):
        target = input_ids.float().mean()
        return SimpleNamespace(loss=(self.weight - target).pow(2).sum())


class RefreshingSGD(torch.optim.SGD):
    """Stands in for the Nystrom family: step() calls self._lowrank_refresh()."""
    def __init__(self, params, lr):
        super().__init__(params, lr=lr)
        self.refresh_calls = 0

    def _lowrank_refresh(self):
        self.refresh_calls += 1

    def step(self, closure=None):
        out = super().step(closure)
        self._lowrank_refresh()
        return out


def _run(timed: bool):
    torch.manual_seed(0)
    model = TinyLossModel()
    opt = RefreshingSGD(model.parameters(), lr=0.1)
    batches = [{"input_ids": torch.tensor([[1, 2, 3]]), "labels": torch.tensor([[1, 2, 3]])}] * 3
    timer = OptimStepTimer(opt) if timed else None
    events = []
    if timer is not None:
        timer.mark_start()
    for step in (1, 2, 3):
        run_one_train_step(model, opt, iter(batches), batches, grad_accum_steps=1, max_grad_norm=None,
                           device=torch.device("cpu"),
                           step_fn=None if timer is None else timer.step_fn(step))
        if timer is not None:
            events.append(timer.end_step(step))
    return model.weight.detach().clone(), opt.refresh_calls, events


def test_timed_step_matches_untimed_and_reports_fields():
    w0, n0, _ = _run(timed=False)
    w1, n1, events = _run(timed=True)
    assert torch.equal(w0, w1)
    assert n0 == n1 == 3
    assert [e["step"] for e in events] == [1, 2, 3]
    for e in events:
        assert e["event"] == "optim_step_time"
        assert e["step_sec"] >= e["optim_sec"] >= e["refresh_sec"] >= 0.0
        assert e["profiled"] is False


def test_prof_range_default_is_noop(monkeypatch):
    """Without LORA_PROFILE_WINDOW the kernel's ranges are a nullcontext (no profiler state touched)."""
    import contextlib
    from lora_playground import optim_step_timing as ost
    monkeypatch.delenv("LORA_PROFILE_WINDOW", raising=False)
    assert ost._RANGES_ON is False
    assert isinstance(ost.prof_range("forward"), contextlib.nullcontext)
