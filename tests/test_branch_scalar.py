"""CPU checks of the per-branch scalar sign model in lora_playground/branch_curvature.py: the factor-gradient slope
identity s = -<grad_A L, dA>/||u_A|| = -<grad_W L, e_A> with alpha/r != 1; the two-JVP bilinear GN form (c_A, c_B and
the cross term) against an explicit Jacobian; branch inner products; the line fit; the summary statistics on draws
whose answer is known; the line-pair picker; and mean_step_draws' on_draw path (pre-clip gradients, no storage)."""
import math

import numpy as np
import torch

import lora_playground.branch_curvature as bc
from lora_playground.branch_curvature import (branch_energy, branch_inner, branch_scalar_ratios, branch_scalar_summary,
                                              gn_bilinear, line_fit, pick_line_pairs, softmax_gn_bilinear,
                                              softmax_gn_quad)


def _toy(seed=0, n=12, d_in=7, d_out=9, r=3):
    g = torch.Generator().manual_seed(seed)
    mk = lambda *s: torch.randn(*s, generator=g, dtype=torch.float64)
    y = torch.randint(0, d_out, (n,), generator=g)
    return mk(n, d_in), mk(d_out, d_in), mk(r, d_in), mk(d_out, r), mk(r, d_in), mk(d_out, r), y


def _explicit_bilinear(X, W, U1, U2):
    f = lambda w: X @ w.reshape(W.shape).T
    J = torch.autograd.functional.jacobian(f, W.reshape(-1))
    p = torch.softmax(f(W.reshape(-1)), -1)
    tot = 0.0
    for t in range(X.shape[0]):
        H = torch.diag(p[t]) - torch.outer(p[t], p[t])
        tot += (U1.reshape(-1) @ J[t].T @ H @ J[t] @ U2.reshape(-1)).item()
    return tot


def test_bilinear_consistent_with_quad():
    g = torch.Generator().manual_seed(1)
    lg, d1, d2 = (torch.randn(6, 13, generator=g) for _ in range(3))
    q11, q22, q12 = (x.item() for x in softmax_gn_bilinear(lg, d1, d2))
    assert abs(q11 - softmax_gn_quad(lg, d1).item()) < 1e-4 * q11
    assert abs(q22 - softmax_gn_quad(lg, d2).item()) < 1e-4 * q22
    assert abs(softmax_gn_quad(lg, d1 + d2).item() - (q11 + q22 + 2 * q12)) < 1e-4 * (q11 + q22)


def test_slope_identity_and_curvature_with_scale():
    X, W0, A, B, dA, dB, y = _toy()
    s = 2.5                                              # alpha/r != 1
    A, B = A.clone().requires_grad_(), B.clone().requires_grad_()
    loss = torch.nn.functional.cross_entropy(X @ (W0 + s * B @ A).T, y)
    gA, gB = torch.autograd.grad(loss, [A, B])
    W = (W0 + s * B @ A).detach().requires_grad_()
    gW, = torch.autograd.grad(torch.nn.functional.cross_entropy(X @ W.T, y), [W])
    A, B = A.detach(), B.detach()
    EA, EB = branch_energy(A, B, dA, dB)
    nA, nB = s * math.sqrt(EA), s * math.sqrt(EB)
    eA, eB = s * B @ dA / nA, s * dB @ A / nB
    assert abs(-(gA * dA).sum().item() / nA - (-(gW * eA).sum().item())) < 1e-10
    assert abs(-(gB * dB).sum().item() / nB - (-(gW * eB).sum().item())) < 1e-10
    logits = lambda a, b: X @ (W0 + s * b @ a).T
    q11, q22, q12 = (x.item() for x in gn_bilinear(logits, [A, B], [dA / nA, torch.zeros_like(B)],
                                                   [torch.zeros_like(A), dB / nB]))
    W = W0 + s * B @ A
    assert abs(q11 - _explicit_bilinear(X, W, eA, eA)) < 1e-5 * max(1, q11)
    assert abs(q22 - _explicit_bilinear(X, W, eB, eB)) < 1e-5 * max(1, q22)
    assert abs(q12 - _explicit_bilinear(X, W, eA, eB)) < 1e-5 * max(1, abs(q12))


def test_branch_inner():
    _, _, A, B, dA, dB, _ = _toy(2)
    g = torch.Generator().manual_seed(3)
    dA2, dB2 = torch.randn(dA.shape, generator=g, dtype=torch.float64), torch.randn(dB.shape, generator=g,
                                                                                    dtype=torch.float64)
    iA, iB = branch_inner(A, B, dA, dB, dA2, dB2)
    assert abs(iA - ((B @ dA) * (B @ dA2)).sum().item()) < 1e-9
    assert abs(iB - ((dB @ A) * (dB2 @ A)).sum().item()) < 1e-9
    assert np.allclose(branch_inner(A, B, dA, dB, dA, dB), branch_energy(A, B, dA, dB))


def test_line_fit_exact_quadratic():
    z = [-2.0, -1.0, 1.0, 2.0]
    L0, mu, c = 1.3, 0.04, 0.7
    mf, cf = line_fit(z, [L0 - mu * x + c * x * x / 2 for x in z], L0)
    assert abs(mf - mu) < 1e-12 and abs(cf - c) < 1e-12


def test_summary_known_answer():
    rng = np.random.default_rng(0)
    D, M = 40000, 20000
    mu = np.array([[0.3, 0.6], [1.0, 0.5]])          # (P=2, 2)
    sd = np.array([[1.0, 2.0], [0.5, 1.0]])
    c = np.array([[2.0, 1.0], [4.0, 1.0]])
    s = mu + sd * rng.standard_normal((D, 2, 2))
    q = np.sign(s)                                    # an exact sign step along e: <q, e> = sign(s)
    rows = branch_scalar_summary(s, q, c, np.zeros(2), np.array([0.6, 0.7]), M)
    g = lambda k: np.asarray(rows[k])
    assert np.allclose(g("mu"), mu, atol=0.03) and np.allclose(g("sigma2"), sd ** 2, rtol=0.03)
    assert np.allclose(g("l"), mu ** 2 / (2 * c), atol=0.01)
    assert np.allclose(g("noise_to_curv"), sd ** 2 / c, rtol=0.03)
    assert np.allclose(g("m"), g("pred_m"), atol=0.02)
    assert np.allclose(g("p_perp"), 0, atol=1e-12) and np.allclose(g("sign_agree"), 1)
    assert np.allclose(g("w_eq"), c[:, 0] / c.sum(1))
    out = branch_scalar_ratios(rows)
    Y = np.sqrt((mu[:, 0] ** 2 / c[:, 0]) / (mu[:, 1] ** 2 / c[:, 1]))
    assert abs(out["Y_A_over_Y_B"]["median"] - np.median(Y)) < 0.03
    nc = (sd[:, 0] ** 2 / c[:, 0]) / (sd[:, 1] ** 2 / c[:, 1])
    assert abs(out["nc_A_over_nc_B"]["median"] - np.median(nc)) < 0.03
    assert out["n_valid_l"] == 2 and out["prediction"]["band"] == [0.7, 1.4]


def test_bias_correction_removes_pure_noise():
    rng = np.random.default_rng(1)
    s = rng.standard_normal((200000, 1, 2))           # mu = 0: l estimates 0 (uncorrected mu^2 would be 1/M > 0)
    rows = branch_scalar_summary(s, np.sign(s), np.ones((1, 2)), np.zeros(1), np.zeros(1), 32)
    blk = lambda k: s[k * 32:(k + 1) * 32]
    l_mean = np.mean([branch_scalar_summary(blk(k), np.sign(blk(k)), np.ones((1, 2)), np.zeros(1), np.zeros(1),
                                            32)["l"][0][0] for k in range(5000)])
    assert abs(l_mean) < 2e-3
    assert np.isfinite(rows["l"][0][0])


def test_pick_line_pairs():
    mods = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    names = [f"base_model.model.model.layers.{L}.{'self_attn' if m[0] in 'qkvo' else 'mlp'}.{m}[default]"
             for L in range(16) for m in mods]
    idx = pick_line_pairs(names)
    assert len(idx) == 7 and len({names[i].split(".")[-1] for i in idx}) == 7
    assert [int(names[i].split("layers.")[1].split(".")[0]) for i in idx] == [0, 2, 5, 8, 10, 12, 15]
    assert pick_line_pairs(names, "layers.3.mlp.up_proj,layers.0.self_attn.q") == [3 * 7 + 5, 0]


def test_mean_step_draws_on_draw_undoes_clip(monkeypatch):
    torch.manual_seed(0)
    pairs = [(torch.zeros(2, 3, requires_grad=True), torch.zeros(4, 2, requires_grad=True)) for _ in range(3)]

    class Model:
        def parameters(self):
            return [p for ab in pairs for p in ab]
    monkeypatch.setattr(bc, "load_checkpoint", lambda *a, **k: [p.data.zero_() for ab in pairs for p in ab])
    monkeypatch.setattr(bc, "snapshot_lora_factors", lambda ps: [(A.detach().clone(), B.detach().clone()) for A, B in ps])

    def fake_step(model, optimizer, it, loader, *, grad_accum_steps, max_grad_norm, device, pre_step_callback=None):
        for j, (A, B) in enumerate(pairs):
            A.grad, B.grad = torch.full_like(A, float(j + 1)), torch.full_like(B, -1.0)
        pre = torch.norm(torch.stack([p.grad.norm() for p in model.parameters()])).item()
        for p in model.parameters():                    # clip_grad_norm_ to max_grad_norm
            p.grad.mul_(max_grad_norm / pre)
        pre_step_callback()
        with torch.no_grad():
            for j, (A, B) in enumerate(pairs):
                A.add_(j + 1)
                A.grad.zero_()                          # an optimizer that consumes .grad must not matter
        return 0.0, 0, it, {"grad_l2": pre}
    monkeypatch.setattr(bc, "run_one_train_step", fake_step)
    got = []
    dAs, _, _ = bc.mean_step_draws(ckpt=None, bare_model=None, model=Model(), optimizer=None, scheduler=None,
                                   pairs=pairs, train_iter=None, train_loader=None, n_draws=2, accum=4,
                                   max_grad_norm=0.5, device="cpu", log=lambda e: None, t0=0.0,
                                   on_draw=lambda d, sA, sB, g: got.append(([x[0, 0].item() for x in sA],
                                                                            [gA[0, 0].item() for gA, _ in g],
                                                                            [gB[0, 0].item() for _, gB in g])))
    assert all(len(x) == 0 for x in dAs) and len(got) == 2
    for steps, gAs, gBs in got:
        assert steps == [1.0, 2.0, 3.0]
        assert np.allclose(gAs, [1.0, 2.0, 3.0], rtol=1e-6) and np.allclose(gBs, -1.0, rtol=1e-6)


def test_gram_cosines_line_and_noise():
    from lora_playground.branch_curvature import gram_cosines
    rng = np.random.default_rng(0)
    e = rng.standard_normal(50)
    U = np.outer(rng.uniform(0.5, 2, 6), e)               # all draws on one line (same sign)
    r = gram_cosines(U @ U.T)
    assert np.allclose(r["cos_loo"], 1) and abs(r["p_loo"]) < 1e-12 and abs(r["m_loo"] - 1) < 1e-12
    V = rng.standard_normal((6, 20000))                   # independent isotropic draws: cosines ~ 0
    r = gram_cosines(V @ V.T)
    assert abs(r["m_loo"]) < 0.05 and r["p_loo"] > 0.99
    # LOO formula against a direct computation
    W = rng.standard_normal((5, 30)) + 2 * e[:30]
    r = gram_cosines(W @ W.T)
    q = W / np.linalg.norm(W, axis=1, keepdims=True)
    for j in range(5):
        o = q[np.arange(5) != j].sum(0)
        assert abs(r["cos_loo"][j] - q[j] @ o / np.linalg.norm(o)) < 1e-12


def test_gram_residual_pca():
    from lora_playground.branch_curvature import gram_cosines
    rng = np.random.default_rng(1)
    e, f = rng.standard_normal(400), rng.standard_normal(400)
    U = 5 * e + np.outer(rng.standard_normal(10), f)       # mean direction + one noise direction
    r = gram_cosines(U @ U.T)["resid_pca"]
    q = U / np.linalg.norm(U, axis=1, keepdims=True)
    lam = np.linalg.svd(q - q.mean(0), compute_uv=False) ** 2
    assert abs(r["top1_frac"] - lam[0] / lam.sum()) < 1e-10
    assert abs(r["participation_ratio"] - lam.sum() ** 2 / (lam ** 2).sum()) < 1e-8
    assert r["top1_frac"] > 0.95 and r["max_rank"] == 9


def test_token_terms_target_direction_closed_form():
    from lora_playground.branch_curvature import token_gn_terms
    g = torch.Generator().manual_seed(0)
    n, V = 5, 7
    lg = torch.randn(n, V, generator=g, dtype=torch.float64)
    y = torch.randint(0, V, (n,), generator=g)
    p = torch.softmax(lg, -1)
    for t in range(n):
        S = torch.diag(p[t]) - torch.outer(p[t], p[t])
        r = torch.nn.functional.one_hot(y[t], V).double() - p[t]
        d = torch.linalg.pinv(S) @ r
        assert abs((r @ d).item() - (1 / p[t, y[t]] - 1).item()) < 1e-8          # ||d_tgt||_p^2 = 1/p_y - 1
        x = torch.randn(V, generator=g, dtype=torch.float64)
        assert abs((x @ S @ d).item() - (x[y[t]] - p[t] @ x).item()) < 1e-8     # <x, d_tgt>_p = x_y - p^T x
    # dz in the span of (lg, d_tgt): span explains everything; along d_tgt only: d_tgt explains everything
    dtgt = torch.stack([torch.linalg.pinv(torch.diag(p[t]) - torch.outer(p[t], p[t]))
                        @ (torch.nn.functional.one_hot(y[t], V).double() - p[t]) for t in range(n)])
    dz1, dz2 = 2 * lg + 3 * dtgt, -lg + 0.5 * dtgt
    T = token_gn_terms(lg, dz1, dz2, y)
    for k in ("11", "22", "12"):
        assert torch.allclose(T[f"s{k}"], T[f"q{k}"], rtol=1e-6, atol=1e-10)
    T = token_gn_terms(lg, 2 * dtgt, -dtgt, y)
    assert torch.allclose(T["g12"], T["q12"], rtol=1e-6) and torch.allclose(T["g11"], T["q11"], rtol=1e-6)
    # q terms equal softmax_gn_bilinear's sums
    q11, q22, q12 = softmax_gn_bilinear(lg, dz1, dz2)
    T = token_gn_terms(lg, dz1, dz2, y)
    assert abs(T["q12"].sum().item() - q12.item()) < 1e-8 * max(1, abs(q12.item()))


def test_token_concentration():
    from lora_playground.branch_curvature import token_concentration
    n = 1000
    q11 = np.ones(n); q22 = np.ones(n); q12 = np.full(n, 0.5)
    q12[0] = 100.0
    z = np.zeros(n)
    r = token_concentration({"q11": q11, "q22": q22, "q12": q12, **{f"{d}{k}": z for d in "tgs" for k in ("11", "22", "12")}})
    assert abs(r["top1pct_share_q12"] - (100 + 9 * 0.5) / (100 + 999 * 0.5)) < 1e-12
    assert abs(r["cos_drop_top1pct_by_abs_q12"] - 0.5) < 1e-12 and r["frac_span_q12"] == 0


def test_token_terms_near_deterministic_float32_input():
    """A near-one-hot token (p_y ~ 1 - 1e-9) fed as float32 must give bounded explained fractions."""
    from lora_playground.branch_curvature import token_concentration, token_gn_terms
    g = torch.Generator().manual_seed(4)
    n, V = 64, 50
    lg = torch.randn(n, V, generator=g)
    y = torch.randint(0, V, (n,), generator=g)
    lg[:8].scatter_(1, y[:8, None], 25.0)                 # deterministic tokens
    dz1, dz2 = torch.randn(n, V, generator=g), torch.randn(n, V, generator=g)
    T = token_gn_terms(lg, dz1, dz2, y)
    for k in ("11", "22"):
        for d in "tgs":
            assert torch.all(T[f"{d}{k}"] <= T[f"q{k}"] * (1 + 1e-9) + 1e-30)   # projection <= total
            assert torch.all(T[f"{d}{k}"] >= -1e-30)
    r = token_concentration(T)
    assert all(0 <= r[f"frac_{d}_q{k}"] <= 1 for d in ("temp", "tgt", "span") for k in ("11", "22"))
    q11, q22, q12 = softmax_gn_bilinear(lg.double(), dz1.double(), dz2.double())
    assert abs(T["q12"].sum().item() - q12.item()) < 1e-9 * max(1, abs(q12.item()))


def test_joint_gn_gram_tiny_peft():
    """_joint_gn_gram on a tiny PEFT Llama: GN entries equal gn_bilinear's, Euclidean entries equal explicit merged
    matrices (u_A = B dA, u_B = dB A summed over pairs)."""
    transformers = __import__("transformers")
    peft = __import__("peft")
    from lora_playground.branch_curvature import _joint_gn_gram
    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(vocab_size=40, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                   num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=32)
    model = peft.get_peft_model(transformers.LlamaForCausalLM(cfg).float(),
                                peft.LoraConfig(r=4, lora_alpha=4, target_modules=["q_proj", "down_proj"]))
    named = dict(model.named_parameters())
    for nme, p in named.items():
        if "lora_B" in nme:
            torch.nn.init.normal_(p, std=0.1)
    an = sorted(n for n in named if "lora_A" in n)
    pairs = [(named[a], named[a.replace("lora_A", "lora_B")]) for a in an]
    K = 3
    hostA = [[torch.randn_like(A) for _ in range(K)] for A, _ in pairs]
    hostB = [[torch.randn_like(B) for _ in range(K)] for _, B in pairs]
    ids = torch.randint(0, 40, (2, 9))
    labels = ids.clone()
    labels[:, :2] = -100
    loader = [{"input_ids": ids, "labels": labels}]
    res = _joint_gn_gram(model, pairs, hostA, hostB, iter(loader), loader, 2, "cpu", 2, lambda e: None, 0.0)
    G, E, lab = np.array(res["gn_gram"]), np.array(res["euclid_gram"]), res["labels"]
    # explicit merged directions
    def merged(br, coef):
        out = []
        for i, (A, B) in enumerate(pairs):
            if br == "A":
                out.append((B @ sum(c * x for c, x in zip(coef, hostA[i]))).detach().reshape(-1))
            else:
                out.append((sum(c * x for c, x in zip(coef, hostB[i])) @ A).detach().reshape(-1))
        return torch.cat(out)
    co = {"mA": ("A", [1 / 3] * 3), "mB": ("B", [1 / 3] * 3), "rA1": ("A", [-1 / 3, 2 / 3, -1 / 3]),
          "rB0": ("B", [2 / 3, -1 / 3, -1 / 3])}
    for a in co:
        for b in co:
            ref = (merged(*co[a]) @ merged(*co[b])).item()
            assert abs(E[lab.index(a), lab.index(b)] - ref) < 1e-4 * max(1, abs(ref))
    # GN entry (rA1, rB0) vs gn_bilinear on the same contexts
    keys_all = {id(p): n for n, p in model.named_parameters()}
    params = [p for pr in pairs for p in pr]
    t1, t2 = [], []
    for i, (A, B) in enumerate(pairs):
        t1 += [sum(c * x for c, x in zip(co["rA1"][1], hostA[i])), torch.zeros_like(B)]
        t2 += [torch.zeros_like(A), sum(c * x for c, x in zip(co["rB0"][1], hostB[i]))]
    acc = np.zeros(3)
    for j in range(2):
        c = {"input_ids": ids[j:j + 1], "labels": labels[j:j + 1]}
        acc += [x.item() for x in gn_bilinear(bc.make_logits_fn(model, [keys_all[id(p)] for p in params], c),
                                              [p.detach() for p in params], t1, t2)]
    ntok = int((labels[:, 1:] != -100).sum())
    ia, ib = lab.index("rA1"), lab.index("rB0")
    assert abs(G[ia, ia] - acc[0] / ntok) < 1e-4 * acc[0] / ntok
    assert abs(G[ia, ib] - acc[2] / ntok) < 1e-4 * max(abs(acc[2]) / ntok, 1e-8)
