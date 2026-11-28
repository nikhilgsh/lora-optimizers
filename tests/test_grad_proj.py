"""--grad_proj_dump (lora_playground/grad_proj.py): projection correctness against a direct G Q, the dumped gradient is
the one optimizer.step() reads (post-clip, both clip paths), flush / resume de-duplication, the basis builder, and
the flag leaves training bitwise identical through the production entry point (train_lora.py, CPU tiny Llama)."""
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from lora_playground.grad_proj import GradProjDumper, load_grad_proj
from lora_playground.training_kernel import run_one_train_step

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts", "diag"))   # script under test, not a package
from make_grad_proj_basis import basis_from_fisher  # noqa: E402


def _orth(d, m, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.linalg.qr(torch.randn(d, m, generator=g, dtype=torch.float64))[0].float()


def _pairs(r=3, d_in=10, d_out=7, n=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = []
    for i in range(n):
        A = torch.nn.Parameter(torch.randn(r, d_in, generator=g))
        B = torch.nn.Parameter(torch.randn(d_out, r, generator=g))
        out.append((A, B, f"base_model.model.model.layers.{i}.self_attn.q_proj[default]"))
    return out


def _basis_file(tmp_path, specs):
    """specs: {key: Q}"""
    p = tmp_path / "basis.pt"
    torch.save({"bases": specs, "n_top": {k: Q.shape[1] for k, Q in specs.items()}}, p)
    return str(p)


def test_projection_matches_direct(tmp_path):
    pairs = _pairs()
    QA, QB = _orth(10, 6, 1), _orth(7, 4, 2)
    bp = _basis_file(tmp_path, {"model.layers.1.self_attn.q_proj:A": QA, "model.layers.1.self_attn.q_proj:B": QB})
    dmp = GradProjDumper(pairs, bp, str(tmp_path / "out"), flush_every=10)
    A, B, _ = pairs[1]
    want = []
    for t in range(1, 4):
        A.grad = torch.randn_like(A) * 10.0 ** (-t)
        B.grad = torch.randn_like(B) * 10.0 ** (-t)
        dmp.record(t)
        want.append((A.grad.clone() @ QA, B.grad.t() @ QB, A.grad.square().sum(), B.grad.square().sum()))
    dmp.flush()
    got = load_grad_proj(str(tmp_path / "out"))
    assert got["steps"].tolist() == [1, 2, 3]
    for i, (pa, pb, ga, gb) in enumerate(want):
        PA = got["proj"]["model.layers.1.self_attn.q_proj:A"][i]
        PB = got["proj"]["model.layers.1.self_attn.q_proj:B"][i]
        # fp16 with a per-column scale: relative error per column <= 2^-11
        assert torch.allclose(PA, pa, rtol=0, atol=1e-3 * pa.abs().amax().item())
        assert torch.allclose(PB, pb, rtol=0, atol=1e-3 * pb.abs().amax().item())
        assert torch.allclose(got["g_sq"]["model.layers.1.self_attn.q_proj:A"][i], ga, rtol=1e-6)
        direct_res_a = ga - pa.square().sum()
        assert torch.allclose(got["resid_sq"]["model.layers.1.self_attn.q_proj:A"][i], direct_res_a, rtol=1e-4)
        assert torch.allclose(got["g_sq"]["model.layers.1.self_attn.q_proj:B"][i], gb, rtol=1e-6)


def test_residual_is_complement_norm(tmp_path):
    pairs = _pairs()
    Q = _orth(10, 4, 3)
    bp = _basis_file(tmp_path, {"model.layers.0.self_attn.q_proj:A": Q})
    dmp = GradProjDumper(pairs, bp, str(tmp_path / "o"), flush_every=5)
    A = pairs[0][0]
    A.grad = torch.randn_like(A)
    dmp.record(1)
    dmp.flush()
    got = load_grad_proj(str(tmp_path / "o"))
    direct = (A.grad - A.grad @ Q @ Q.T).square().sum()
    assert torch.allclose(got["resid_sq"]["model.layers.0.self_attn.q_proj:A"][0], direct, rtol=1e-4)


def test_basis_key_must_match_one_pair(tmp_path):
    bp = _basis_file(tmp_path, {"q_proj:A": _orth(10, 2, 0)})     # matches both layers
    with pytest.raises(ValueError, match="matches 2"):
        GradProjDumper(_pairs(), bp, str(tmp_path / "o"))
    bp = _basis_file(tmp_path, {"model.layers.0.self_attn.q_proj:A": _orth(7, 2, 0)})   # wrong d
    with pytest.raises(ValueError, match="shape"):
        GradProjDumper(_pairs(), bp, str(tmp_path / "o"))


def test_flush_cadence_and_resume_dedup(tmp_path):
    pairs = _pairs()
    Q = _orth(10, 3, 0)
    bp = _basis_file(tmp_path, {"model.layers.0.self_attn.q_proj:A": Q})
    out = str(tmp_path / "o")
    A = pairs[0][0]

    def grad_at(t):
        g = torch.Generator().manual_seed(t)
        return torch.randn(A.shape, generator=g)

    dmp = GradProjDumper(pairs, bp, out, flush_every=4)
    for t in range(1, 11):                 # files at 4, 8; steps 9, 10 buffered and then lost (crash)
        A.grad = grad_at(t)
        dmp.record(t)
    files = sorted(f for f in os.listdir(out) if f.startswith("gproj"))
    assert files == ["gproj_s0000001_e0000004.pt", "gproj_s0000005_e0000008.pt"]
    # resume from a step-6 checkpoint: steps 7.. re-run (the re-run gradients differ here, to see which wins)
    import time
    time.sleep(0.01)
    dmp2 = GradProjDumper(pairs, bp, out, flush_every=4)
    for t in range(7, 13):
        A.grad = grad_at(t) * 2.0
        dmp2.record(t)
    dmp2.flush()
    got = load_grad_proj(out)
    assert got["steps"].tolist() == list(range(1, 13))
    key = "model.layers.0.self_attn.q_proj:A"
    for i, t in enumerate(range(1, 13)):
        want = (grad_at(t) * (2.0 if t >= 7 else 1.0)) @ Q
        assert torch.allclose(got["proj"][key][i], want, atol=1e-3 * want.abs().max().item()), t


class _LoRAToy(torch.nn.Module):
    def __init__(self, d_in=10, d_out=7, r=3):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.W = torch.randn(d_out, d_in, generator=g)
        self.A = torch.nn.Parameter(torch.randn(r, d_in, generator=g) * 0.3)
        self.B = torch.nn.Parameter(torch.randn(d_out, r, generator=g) * 0.3)

    def forward(self, input_ids, labels):
        x = input_ids.float()
        y = x @ (self.W + self.B @ self.A).T
        return SimpleNamespace(loss=(y - labels.float()).square().mean())


class _RecordingSGD(torch.optim.SGD):
    """Records the gradient it consumes (p.grad x grad_scale_buf when that buffer is set)."""
    def __init__(self, params, lr, scale_buf=False):
        super().__init__(params, lr=lr)
        self.seen = []
        if scale_buf:
            self.grad_scale_buf = torch.ones(())

    def step(self, closure=None):
        s = getattr(self, "grad_scale_buf", None)
        self.seen.append([p.grad.clone() * (s if s is not None else 1.0) for p in self.param_groups[0]["params"]])
        if s is not None:
            for p in self.param_groups[0]["params"]:
                p.grad.mul_(s)
        return super().step(closure)


@pytest.mark.parametrize("fused", [False, True])
def test_dumped_gradient_is_the_consumed_gradient(tmp_path, fused, monkeypatch):
    model = _LoRAToy()
    opt = _RecordingSGD([model.A, model.B], lr=0.1, scale_buf=fused)
    if fused:   # emulate the stacked-state fused-clip path: the kernel hands the coefficient over instead of clipping
        import lora_playground.training_kernel as tk
        monkeypatch.setattr(tk, "_stacked_buffers", lambda m, o: ([model.A, model.B], [model.A.grad, model.B.grad]))
    named = [(model.A, model.B, "model.layers.0.self_attn.q_proj[default]")]
    bp = _basis_file(tmp_path, {"model.layers.0.self_attn.q_proj:A": torch.eye(10),
                                "model.layers.0.self_attn.q_proj:B": torch.eye(7)})
    dmp = GradProjDumper(named, bp, str(tmp_path / "o"), flush_every=10)
    g = torch.Generator().manual_seed(1)
    batches = [{"input_ids": torch.randn(4, 10, generator=g), "labels": torch.randn(4, 7, generator=g) * 50}
               for _ in range(4)]
    it = iter(batches)
    coefs = []
    for step in (1, 2):
        def probe(step=step, **kw):
            coefs.append(kw["clip_coef"])
            assert (kw["grad_scale"] is not None) == fused       # the intended clip path ran
            dmp.record(step, **kw)
        _, _, it, ns = run_one_train_step(model, opt, it, batches, grad_accum_steps=2, max_grad_norm=0.5,
                                          device=torch.device("cpu"), grad_probe=probe)
    dmp.flush()
    got = load_grad_proj(str(tmp_path / "o"))
    assert all(c < 1.0 for c in coefs), "clip must be active for this test to discriminate"
    for i in range(2):
        gA, gB = opt.seen[i]
        PA = got["proj"]["model.layers.0.self_attn.q_proj:A"][i]
        PB = got["proj"]["model.layers.0.self_attn.q_proj:B"][i]
        assert torch.allclose(PA, gA, atol=1e-3 * gA.abs().max().item())
        assert torch.allclose(PB, gB.t(), atol=1e-3 * gB.abs().max().item())
        assert torch.allclose(got["g_sq"]["model.layers.0.self_attn.q_proj:A"][i], gA.square().sum(), rtol=1e-5)
        assert got["resid_sq"]["model.layers.0.self_attn.q_proj:A"][i].abs() < 1e-5 * gA.square().sum()
        assert abs(got["clip_coef"][i].item() - coefs[i]) < 1e-6


def test_basis_builder_top_eigs_and_complement():
    g = torch.Generator().manual_seed(0)
    U = torch.linalg.qr(torch.randn(20, 20, generator=g, dtype=torch.float64))[0]
    lam = torch.logspace(0, -6, 20, dtype=torch.float64)
    F = U @ torch.diag(lam) @ U.T
    Q, ray, ev, k = basis_from_fisher(F, m=5, n_rand=4, gen=torch.Generator().manual_seed(1))
    assert Q.shape == (20, 9) and k == 5 and Q.dtype == torch.float32
    assert torch.allclose(ev, lam, rtol=1e-8)
    assert torch.allclose(ray[:5], lam[:5], rtol=1e-5)
    assert (Q.double().T @ Q.double() - torch.eye(9, dtype=torch.float64)).abs().max() < 1e-6
    assert (Q[:, 5:].double().T @ U[:, :5]).abs().max() < 1e-6      # complement columns avoid the top span
    Q2, _, _, k2 = basis_from_fisher(F[:4, :4], m=5, n_rand=4, gen=torch.Generator())
    assert Q2.shape == (4, 4) and k2 == 4


def _run(tmp, extra):
    out = tmp / ("run_" + str(len(list(tmp.iterdir()))))
    out.mkdir()
    cmd = [sys.executable, os.path.join(ROOT, "train_lora.py"), "--model_name", "meta-llama/Llama-3.2-1B",
           "--random_init_base", "--random_init_overrides",
           "num_hidden_layers=2,hidden_size=64,intermediate_size=128,num_attention_heads=4,"
           "num_key_value_heads=2,head_dim=16",
           "--train_file", os.path.join(ROOT, "tests/fixtures/tiny_code_train.jsonl"),
           "--eval_file", os.path.join(ROOT, "tests/fixtures/tiny_code_eval.jsonl"),
           "--device", "cpu", "--max_steps", "5", "--allow_multi_epoch", "--eval_every", "5",
           "--batch_size", "1", "--grad_accum_steps", "2", "--max_seq_length", "64", "--lora_r", "4",
           "--lora_alpha", "4", "--lr_scheduler_type", "constant", "--merged_step_every", "0",
           "--optimizer", "kl-lowrank-polar-lora", "--lr", "5.5e-2", "--precond", "one-sided", "--cw_merged_fro",
           "--precond_delta", "1e-4", "--polar_method", "polar_express", "--muon_ns_steps", "6",
           "--lowrank_rank", "4", "--lowrank_oversample", "4", "--lowrank_refresh_every", "2",
           "--save_final_adapter", str(out / "final.safetensors")] + extra
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", WANDB_MODE="offline", HF_HUB_OFFLINE="1")
    r = subprocess.run(cmd, cwd=str(out), env=env, capture_output=True, text=True, timeout=600)
    if r.returncode != 0 and ("OSError" in r.stderr or "LocalEntryNotFoundError" in r.stderr):
        pytest.skip("Llama-3.2-1B tokenizer/config not in the local HF cache")
    assert r.returncode == 0, r.stderr[-3000:]
    ev = [json.loads(l) for l in r.stdout.splitlines() if l.startswith("{")]
    from safetensors.torch import load_file
    return ev, load_file(str(out / "final.safetensors"))


def test_flag_on_is_bitwise_identical_end_to_end(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    bp = _basis_file(tmp_path, {"model.layers.1.self_attn.q_proj:A": _orth(64, 8, 0),
                                "model.layers.1.self_attn.q_proj:B": _orth(64, 8, 1),
                                "model.layers.0.self_attn.v_proj:B": _orth(32, 32, 2),
                                "model.layers.0.mlp.down_proj:A": _orth(128, 16, 3)})
    _, ad_off = _run(runs, [])
    dump = tmp_path / "dump"
    ev, ad_on = _run(runs, ["--grad_proj_dump", str(dump), "--grad_proj_basis", bp, "--grad_proj_flush_every", "2"])
    assert set(ad_off) == set(ad_on)
    for k in ad_off:
        assert torch.equal(ad_off[k], ad_on[k]), k
    assert any(e.get("event") == "grad_proj_start" for e in ev)
    got = load_grad_proj(str(dump))
    assert got["steps"].tolist() == [1, 2, 3, 4, 5]
    assert got["proj"]["model.layers.0.mlp.down_proj:A"].shape == (5, 4, 16)
    v = "model.layers.0.self_attn.v_proj:B"       # full basis: residual is rounding only
    assert (got["resid_sq"][v].abs() <= 1e-4 * got["g_sq"][v]).all()
    assert (got["g_sq"][v] > 0).all()
