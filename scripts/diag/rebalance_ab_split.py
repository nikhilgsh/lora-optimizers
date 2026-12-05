"""Does PoLoRA's gauge-dependent A/B split put more movement on the more useful side?

Linearized merged update per pair: ΔW = H_A + H_B with H_A = B dA (A-side step) and
H_B = dB A (B-side step). Rebalancing (A' = R A, B' = B R⁻¹) should leave each side's
DIRECTION unchanged (up to the damping) and change only the split m_A : m_B, where
m_X = ||H_X||_F.  Usefulness is measured on an INDEPENDENT minibatch G_ho that never entered
the momentum: the optimizer's first call records its factor gradients and returns without
stepping; the second call runs both arms (old / balanced gauge) from identical state.

Per pair, per arm:  m_A, m_B;  u_X = -<G_ho, H_X> / m_X  (first-order held-out decrease per
unit Frobenius movement; <G_ho, B dA> = <Bᵀ G_ho, dA> = <g_A^ho, dA> in that arm's gauge).
Reported: cos(H_X old, H_X bal) (the decomposition check), the correlation across pairs of
log(m_A/m_B) with log(u_A/u_B) in the old gauge, the balanced-arm split, and the held-out
first-order decrease of each arm's whole update at equal ||ΔW||_F.
"""
import argparse
import json
import math
import os
import sys
import tempfile

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from magnitude_headroom import build_argv  # noqa: E402
from rebalance_direction import gauge_R  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--arm", choices=["diag", "identity"], required=True)
    ap.add_argument("--micro_batch", type=int, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from lora_playground import optim, train
    from lora_playground.run_schema import CHECKPOINT_IDENTITY_ENV
    scratch = tempfile.mkdtemp(prefix="rebalab_")
    argv, step = build_argv(a.ckpt, a.arm, scratch, a.micro_batch)
    j = argv.index("--max_steps"); argv[j + 1] = str(step + 2)
    os.environ[CHECKPOINT_IDENTITY_ENV] = json.load(
        open(os.path.join(a.ckpt, "meta.json")))["checkpoint_identity"]
    orig_step = optim.CurvatureWhitenLoRA.step
    calls = {"n": 0, "ho": None}

    def clone_state(ps):
        return {i: {k: (v.clone() if torch.is_tensor(v) else v) for k, v in st.items()} for i, st in ps.items()}

    def restore_state(opt, snap):
        for i in snap:
            opt.pair_state[i].clear()
            opt.pair_state[i].update({k: (v.clone() if torch.is_tensor(v) else v) for k, v in snap[i].items()})

    def run_arm(self, closure, A0, B0, gho):
        """One step from the current (A, B, grads, state); per-pair sides in this gauge."""
        orig_step(self, closure)
        out = []
        for i, (A, B) in enumerate(self.pairs):
            dA = (A.detach() - A0[i]).double(); dB = (B.detach() - B0[i]).double()
            Ad, Bd = A0[i].double(), B0[i].double()
            gA, gB = gho[i]
            mA2 = ((Bd.T @ Bd) * (dA @ dA.T)).sum()
            mB2 = ((dB.T @ dB) * (Ad @ Ad.T)).sum()
            cross = torch.trace((Bd.T @ dB) @ (Ad @ dA.T))
            out.append(dict(mA=mA2.sqrt().item(), mB=mB2.sqrt().item(), cross=cross.item(),
                            gA_dA=(gA * dA).sum().item(), gB_dB=(gB * dB).sum().item(),
                            HA=(Bd, dA), HB=(dB, Ad)))
        return out

    def step_hook(self, closure=None):
        calls["n"] += 1
        pairs = self.pairs
        if calls["n"] == 1:          # independent minibatch: record, do not step
            calls["ho"] = [(A.grad.detach().double().clone(), B.grad.detach().double().clone())
                           for A, B in pairs]
            return None
        assert self.cw_no_diag_curv == (a.arm == "identity")
        for st in self.pair_state.values():
            for k in [k for k in st if k.startswith("v_sigma")]:
                del st[k]
        A0 = [A.detach().clone() for A, _ in pairs]; B0 = [B.detach().clone() for _, B in pairs]
        gA0 = [A.grad.detach().clone() for A, _ in pairs]; gB0 = [B.grad.detach().clone() for _, B in pairs]
        snap = clone_state(self.pair_state)
        old = run_arm(self, closure, A0, B0, calls["ho"])

        with torch.no_grad():
            for i, (A, B) in enumerate(pairs):
                A.copy_(A0[i]); B.copy_(B0[i]); A.grad.copy_(gA0[i]); B.grad.copy_(gB0[i])
        restore_state(self, snap)
        A1, B1, gho_bal = [], [], []
        with torch.no_grad():
            for i, (A, B) in enumerate(pairs):
                R, Rinv = gauge_R(A, B)
                st = self.pair_state[i]
                A.copy_((R @ A.double()).to(A.dtype)); B.copy_((B.double() @ Rinv).to(B.dtype))
                A.grad.copy_((Rinv.T @ A.grad.double()).to(A.grad.dtype))
                B.grad.copy_((B.grad.double() @ R.T).to(B.grad.dtype))
                st["m_A"].copy_((Rinv.T @ st["m_A"].double()).to(st["m_A"].dtype))
                st["m_B"].copy_((st["m_B"].double() @ R.T).to(st["m_B"].dtype))
                gA, gB = calls["ho"][i]
                gho_bal.append((Rinv.T @ gA, gB @ R.T))
                A1.append(A.detach().clone()); B1.append(B.detach().clone())
        bal = run_arm(self, closure, A1, B1, gho_bal)

        def cos_lr(X1, Y1, X2, Y2):
            ip = ((X1.T @ X2) * (Y1 @ Y2.T)).sum()
            n1 = ((X1.T @ X1) * (Y1 @ Y1.T)).sum().sqrt(); n2 = ((X2.T @ X2) * (Y2 @ Y2.T)).sum().sqrt()
            return (ip / (n1 * n2)).item()

        rows = []
        for i in range(len(pairs)):
            o, b = old[i], bal[i]
            rows.append(dict(
                pair=i, shape=[pairs[i][0].shape[1], pairs[i][1].shape[0]],
                cos_HA=cos_lr(o["HA"][0], o["HA"][1], b["HA"][0], b["HA"][1]),
                cos_HB=cos_lr(o["HB"][0], o["HB"][1], b["HB"][0], b["HB"][1]),
                old={k: o[k] for k in ("mA", "mB", "cross", "gA_dA", "gB_dB")},
                bal={k: b[k] for k in ("mA", "mB", "cross", "gA_dA", "gB_dB")}))

        def side_use(d, s):   # u_X = -<G_ho, H_X>/m_X
            return -d["g%s_d%s" % (s, s)] / max(d["m" + s], 1e-300)

        la, lu = [], []
        for r in rows:
            uA, uB = side_use(r["old"], "A"), side_use(r["old"], "B")
            if uA > 0 and uB > 0:
                la.append(math.log(r["old"]["mA"] / r["old"]["mB"])); lu.append(math.log(uA / uB))
        t = torch.tensor([la, lu], dtype=torch.float64)
        corr = torch.corrcoef(t)[0, 1].item() if t.shape[1] > 2 else float("nan")

        def whole(d):          # held-out first-order decrease and ||ΔW||_F of H_A + H_B
            dec = -(d["gA_dA"] + d["gB_dB"])
            nrm = math.sqrt(max(d["mA"] ** 2 + d["mB"] ** 2 + 2 * d["cross"], 0.0))
            return dec, nrm
        dec_old = sum(whole(r["old"])[0] for r in rows); n_old = math.sqrt(sum(whole(r["old"])[1] ** 2 for r in rows))
        dec_bal = sum(whole(r["bal"])[0] for r in rows); n_bal = math.sqrt(sum(whole(r["bal"])[1] ** 2 for r in rows))
        q = lambda v: [float(torch.quantile(torch.tensor(v, dtype=torch.float64), p)) for p in (0.1, 0.5, 0.9)]
        info = dict(
            ckpt=a.ckpt, arm=a.arm, step=step, n_pairs=len(rows),
            cos_HA_p10_p50_p90=q([r["cos_HA"] for r in rows]), cos_HB_p10_p50_p90=q([r["cos_HB"] for r in rows]),
            split_old_mA_over_mB_p10_p50_p90=q([r["old"]["mA"] / r["old"]["mB"] for r in rows]),
            split_bal_mA_over_mB_p10_p50_p90=q([r["bal"]["mA"] / r["bal"]["mB"] for r in rows]),
            use_ratio_uA_over_uB_p10_p50_p90=q([side_use(r["old"], "A") / side_use(r["old"], "B") for r in rows
                                               if side_use(r["old"], "B") != 0]),
            n_pairs_both_sides_descent=len(la), corr_log_split_vs_log_use=corr,
            heldout_decrease_per_unit_norm_old=dec_old / n_old, heldout_decrease_per_unit_norm_bal=dec_bal / n_bal,
            rows=rows)
        with open(a.out, "w") as fh:
            json.dump(info, fh)
        print(json.dumps({"event": "rebalance_ab_split_done", **{k: v for k, v in info.items() if k != "rows"}}), flush=True)
        os._exit(0)

    optim.CurvatureWhitenLoRA.step = step_hook
    sys.argv = ["train_lora.py"] + argv
    train.main()
    raise SystemExit("train.main returned before the second optimizer call")


if __name__ == "__main__":
    main()
