"""How much of PoLoRA's factor-step budget does the current magnitude rule use?

Resumes a checkpoint through the production entry point (train.main) for ONE
optimizer step and captures, per LoRA pair, the direction W_A (r x d_in) and
W_B (d_out x r) that CurvatureWhitenLoRA feeds to the rho/sigma_max rescale
(the `_smax_warm(W, grp, 'v_sigma_WA'|'v_sigma_WB')` call in step), together
with sigma_max(A), sigma_max(B) from the same step. Offline, per factor:

    current   dX = rho * W / s_1(W)                  (paper eq. ours-rho)
    hardcap   dX = hardcap_rho(tau * W), tau = lr/2  (singular values min(tau s_i, rho))

with rho = lr / (sigma_max(A) + sigma_max(B)). Both satisfy ||dX||_2 <= rho.
Reported: the singular-value spread s_i/s_1 of W, the fraction of modes the
hardcap clips, and ||dX_hardcap||_F / ||dX_current||_F (1 = no headroom).

Arms (--arm): own (the checkpoint's optimizer), diag (kl-diag-polar-lora on the
same state; the lowrank head is dropped), identity (diag + --cw_no_diag_curv,
i.e. P = Q = I, C_B = BᵀB, C_A = AAᵀ).
"""
import argparse
import json
import os
import shlex
import sys
import tempfile

import torch


def build_argv(ckpt, arm, scratch, micro_batch=None):
    cmd = json.load(open(os.path.join(ckpt, "meta.json")))["cfg_snapshot"]["command"]
    toks = shlex.split(cmd)[1:]  # drop "train_lora.py"
    step = int(json.load(open(os.path.join(ckpt, "meta.json")))["step"])
    drop_valued = {"--resume_from", "--checkpoint_dir", "--max_steps", "--eval_every",
                   "--checkpoint_every", "--checkpoint_keep_last"}
    drop_flag = {"--keep_checkpoints", "--compile"}
    out, i = [], 0
    while i < len(toks):
        t = toks[i]
        if t in drop_valued:
            i += 2; continue
        if t in drop_flag:
            i += 1; continue
        out.append(t); i += 1
    if micro_batch:  # same sequences per optimizer step, smaller forwards
        jb, ja = out.index("--batch_size"), out.index("--grad_accum_steps")
        total = int(out[jb + 1]) * int(out[ja + 1])
        assert total % micro_batch == 0, (total, micro_batch)
        out[jb + 1], out[ja + 1] = str(micro_batch), str(total // micro_batch)
    if arm in ("diag", "identity"):
        j = out.index("--optimizer"); out[j + 1] = "kl-diag-polar-lora"
    if arm == "identity":
        out.append("--cw_no_diag_curv")
    out += ["--resume_from", ckpt, "--checkpoint_dir", scratch,
            "--max_steps", str(step + 1), "--eval_every", "1000000",
            "--checkpoint_every", "1000000"]
    return out, step


def summarize(rec, lr):
    rows = []
    for g in rec:
        sA, sB = g["sA"], g["sB"]
        rho = (lr / (sA + sB)).unsqueeze(1)       # (N, 1)
        tau = lr / 2
        for side in ("A", "B"):
            s = g["sv_" + side]                    # (N, r) descending
            s1 = s[:, :1]
            cur_F = (rho * s / s1).norm(dim=1)
            cap = torch.minimum(tau * s, rho)
            cap_F = cap.norm(dim=1)
            ratio = s / s1
            for n in range(s.shape[0]):
                rows.append(dict(
                    shape=g["shape_" + side], side=side,
                    frob_ratio=(cap_F[n] / cur_F[n]).item(),
                    frac_clipped=(tau * s[n] > rho[n, 0]).float().mean().item(),
                    frac_lt_0p1=(ratio[n] < 0.1).float().mean().item(),
                    median_ratio=ratio[n].median().item(),
                    tau_s1_over_rho=(tau * s[n, 0] / rho[n, 0]).item(),
                ))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--arm", choices=["own", "diag", "identity"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--micro_batch", type=int, default=None)
    a = ap.parse_args()

    from lora_playground import optim, train
    scratch = tempfile.mkdtemp(prefix="maghead_")
    argv, step = build_argv(a.ckpt, a.arm, scratch, a.micro_batch)
    # Declare the source lineage so the resume guard accepts the load; nothing
    # is ever written back (the process exits after one step, before any save).
    from lora_playground.run_schema import CHECKPOINT_IDENTITY_ENV
    os.environ[CHECKPOINT_IDENTITY_ENV] = json.load(
        open(os.path.join(a.ckpt, "meta.json")))["checkpoint_identity"]
    lr = float(argv[argv.index("--lr") + 1])

    rec, cur = [], {}
    orig_smax = optim.CurvatureWhitenLoRA._smax_warm

    def smax_hook(self, M, states, key, n_warm=3):
        v = orig_smax(self, M, states, key, n_warm=n_warm)
        if key in ("v_sigma_A", "v_sigma_B"):
            cur[key] = v.detach().float().reshape(-1).cpu()
        elif key in ("v_sigma_WA", "v_sigma_WB"):
            side = key[-1]
            cur["sv_" + side] = torch.linalg.svdvals(M.detach().float()).cpu()
            cur["shape_" + side] = list(M.shape[1:])
            if side == "B":
                rec.append(dict(sA=cur["v_sigma_A"], sB=cur["v_sigma_B"],
                                sv_A=cur["sv_A"], sv_B=cur["sv_B"],
                                shape_A=cur["shape_A"], shape_B=cur["shape_B"]))
        return v

    orig_step = optim.CurvatureWhitenLoRA.step

    def step_hook(self, closure=None):
        out = orig_step(self, closure)
        assert rec, "no W_A/W_B captured: the rescale call site did not run"
        torch.save(dict(rec=rec, lr=lr, step=step, arm=a.arm, ckpt=a.ckpt),
                   os.path.splitext(a.out)[0] + ".pt")
        info = dict(ckpt=a.ckpt, arm=a.arm, step=step, lr=lr, argv=argv,
                    cw_no_diag_curv=bool(getattr(self, "cw_no_diag_curv", None)),
                    optimizer_class=type(self).__name__,
                    n_pairs=sum(g["sv_A"].shape[0] for g in rec),
                    rows=summarize(rec, lr))
        with open(a.out, "w") as fh:
            json.dump(info, fh)
        print(json.dumps({"event": "magnitude_headroom_done", "out": a.out,
                          "n_pairs": info["n_pairs"]}), flush=True)
        os._exit(0)

    optim.CurvatureWhitenLoRA._smax_warm = smax_hook
    optim.CurvatureWhitenLoRA.step = step_hook
    sys.argv = ["train_lora.py"] + argv
    train.main()
    raise SystemExit("train.main returned without an optimizer step")


if __name__ == "__main__":
    main()
