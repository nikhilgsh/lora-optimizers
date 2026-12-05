"""Is rebalancing a pure learning-rate rescale of PoLoRA's next merged update?

Resumes a checkpoint through train.main, computes ONE minibatch gradient, and takes the
optimizer step twice from identical state:
  old  current factorization;
  bal  after the balancing re-factorization A' = R A, B' = B R⁻¹ (utils.balance_lora_pair's
       R), with the factor gradients and momenta transported as they transform:
       g_A' = R⁻ᵀ g_A, g_B' = g_B Rᵀ (the weight gradient G is unchanged).
Power-iteration warm starts (v_sigma_*) are dropped in BOTH arms so they start alike.

Per pair, the linearized merged update ΔW = B dA + dB A is compared in weight space
(inner products from the rank-2r factors; nothing d_out x d_in is formed):
  c_glob   = Σ<old, bal> / Σ||bal||²           one scalar for all layers (a global lr change)
  res_glob = sqrt(Σ||old - c_glob bal||² / Σ||old||²)
  c_i      = <old_i, bal_i> / ||bal_i||²        per-layer scalar
  res_layer= sqrt(Σ||old_i - c_i bal_i||² / Σ||old_i||²)
res_layer is the part no per-layer scale can absorb (A/B reweighting within a layer);
res_glob - res_layer is added by the spread of c_i across layers.
"""
import argparse
import json
import os
import sys
import tempfile

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from magnitude_headroom import build_argv  # noqa: E402


@torch.no_grad()
def gauge_R(A, B):
    """R with A' = R A, B' = B R⁻¹ balanced (the same construction as utils.balance_lora_pair)."""
    A64, B64 = A.double(), B.double()
    _, Rb = torch.linalg.qr(B64)
    _, Ra = torch.linalg.qr(A64.T)
    U, S, Vh = torch.linalg.svd(Rb @ Ra.T)
    sh = S.sqrt()
    R = (sh.unsqueeze(1) * Vh) @ torch.linalg.inv(Ra.T)          # S^1/2 Vᵀ R_a^-ᵀ
    Rinv = Ra.T @ (Vh.T * sh.reciprocal())                       # R_a^ᵀ V S^-1/2
    return R, Rinv


def lowrank_ip(X1, Y1, X2, Y2):
    """<X1 Y1, X2 Y2>_F without forming the products."""
    return ((X1.T @ X2) * (Y1 @ Y2.T)).sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--arm", choices=["diag", "identity"], required=True)
    ap.add_argument("--micro_batch", type=int, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from lora_playground import optim, train
    from lora_playground.run_schema import CHECKPOINT_IDENTITY_ENV
    from lora_playground.utils import balance_lora_pair
    scratch = tempfile.mkdtemp(prefix="rebaldir_")
    argv, step = build_argv(a.ckpt, a.arm, scratch, a.micro_batch)
    os.environ[CHECKPOINT_IDENTITY_ENV] = json.load(
        open(os.path.join(a.ckpt, "meta.json")))["checkpoint_identity"]
    lr = float(argv[argv.index("--lr") + 1])
    orig_step = optim.CurvatureWhitenLoRA.step

    def clone_state(ps):
        return {i: {k: (v.clone() if torch.is_tensor(v) else v) for k, v in st.items()} for i, st in ps.items()}

    def restore_state(opt, snap):
        for i in snap:
            opt.pair_state[i].clear()
            opt.pair_state[i].update({k: (v.clone() if torch.is_tensor(v) else v) for k, v in snap[i].items()})

    def step_hook(self, closure=None):
        assert self.cw_no_diag_curv == (a.arm == "identity")
        pairs = self.pairs
        for st in self.pair_state.values():
            for k in [k for k in st if k.startswith("v_sigma")]:
                del st[k]
        A0 = [A.detach().clone() for A, _ in pairs]
        B0 = [B.detach().clone() for _, B in pairs]
        gA0 = [A.grad.detach().clone() for A, _ in pairs]
        gB0 = [B.grad.detach().clone() for _, B in pairs]
        snap = clone_state(self.pair_state)

        orig_step(self, closure)                                   # arm: old gauge
        old = [((B0[i], (B.detach() - B0[i])), ((A.detach() - A0[i]), A0[i]))
               for i, (A, B) in enumerate(pairs)]                  # ΔW = [B0, dB] @ [dA; A0]

        with torch.no_grad():                                      # restore, then rebalance
            for i, (A, B) in enumerate(pairs):
                A.copy_(A0[i]); B.copy_(B0[i]); A.grad.copy_(gA0[i]); B.grad.copy_(gB0[i])
        restore_state(self, snap)
        bal_fac, max_err = [], 0.0
        with torch.no_grad():
            for i, (A, B) in enumerate(pairs):
                R, Rinv = gauge_R(A, B)
                st = self.pair_state[i]
                ref_A, ref_B = A.detach().clone(), B.detach().clone()
                out = balance_lora_pair(ref_A, ref_B)              # library result, for the check
                assert out["balanced"], i
                An = (R @ A.double()).to(A.dtype); Bn = (B.double() @ Rinv).to(B.dtype)
                max_err = max(max_err, ((An - ref_A).norm() / ref_A.norm()).item(),
                              ((Bn - ref_B).norm() / ref_B.norm()).item())
                A.copy_(An); B.copy_(Bn)
                A.grad.copy_((Rinv.T @ A.grad.double()).to(A.grad.dtype))   # R⁻ᵀ g_A
                B.grad.copy_((B.grad.double() @ R.T).to(B.grad.dtype))      # g_B Rᵀ
                st["m_A"].copy_((Rinv.T @ st["m_A"].double()).to(st["m_A"].dtype))
                st["m_B"].copy_((st["m_B"].double() @ R.T).to(st["m_B"].dtype))
                bal_fac.append((A.detach().clone(), B.detach().clone()))
        assert max_err < 1e-3, f"gauge_R disagrees with balance_lora_pair: {max_err}"
        orig_step(self, closure)                                   # arm: balanced gauge
        bal = [((bal_fac[i][1], (B.detach() - bal_fac[i][1])), ((A.detach() - bal_fac[i][0]), bal_fac[i][0]))
               for i, (A, B) in enumerate(pairs)]

        rows = []
        for i in range(len(pairs)):
            (Xo1, Xo2), (Yo1, Yo2) = old[i]; (Xb1, Xb2), (Yb1, Yb2) = bal[i]
            Xo = torch.cat([Xo1, Xo2], 1).double(); Yo = torch.cat([Yo1, Yo2], 0).double()
            Xb = torch.cat([Xb1, Xb2], 1).double(); Yb = torch.cat([Yb1, Yb2], 0).double()
            oo = lowrank_ip(Xo, Yo, Xo, Yo).item(); bb = lowrank_ip(Xb, Yb, Xb, Yb).item()
            ob = lowrank_ip(Xo, Yo, Xb, Yb).item()
            rows.append(dict(pair=i, shape=list(pairs[i][0].shape[1:]) + [pairs[i][1].shape[0]],
                             oo=oo, bb=bb, ob=ob))
        So = sum(r["oo"] for r in rows); Sb = sum(r["bb"] for r in rows); Sob = sum(r["ob"] for r in rows)
        c_glob = Sob / Sb
        res_glob = max(So - 2 * c_glob * Sob + c_glob ** 2 * Sb, 0.0) / So
        res_layer = sum(max(r["oo"] - r["ob"] ** 2 / r["bb"], 0.0) for r in rows) / So
        c_i = [r["ob"] / r["bb"] for r in rows]
        cos_i = [r["ob"] / (r["oo"] * r["bb"]) ** 0.5 for r in rows]
        q = lambda v: [float(torch.quantile(torch.tensor(v), p)) for p in (0.1, 0.5, 0.9)]
        info = dict(ckpt=a.ckpt, arm=a.arm, step=step, lr=lr, gaugeR_vs_library_max_rel_err=max_err,
                    c_glob=c_glob, res_glob=res_glob ** 0.5, res_layer=res_layer ** 0.5,
                    c_layer_p10_p50_p90=q(c_i), cos_layer_p10_p50_p90=q(cos_i),
                    norm_ratio_bal_over_old=(Sb / So) ** 0.5, rows=rows)
        with open(a.out, "w") as fh:
            json.dump(info, fh)
        print(json.dumps({"event": "rebalance_direction_done", **{k: info[k] for k in
              ("arm", "c_glob", "res_glob", "res_layer", "c_layer_p10_p50_p90", "cos_layer_p10_p50_p90")}}), flush=True)
        os._exit(0)

    optim.CurvatureWhitenLoRA.step = step_hook
    sys.argv = ["train_lora.py"] + argv
    train.main()
    raise SystemExit("train.main returned without an optimizer step")


if __name__ == "__main__":
    main()
