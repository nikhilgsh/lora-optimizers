"""One msign routine for the Nystrom recipe and DiMuon: accuracy and compiled timing of the Gram-space PolarExpress
variants (`optim._polar_express_gram_multi`, precision fp32 / bf16, 5 or 8 iterations) against DiMuon's vendored
`third_party.dimuon._polar_express` (fp16, 5 iterations), at Llama-3.2-1B r256 shapes.

Inputs (subcommand `dump`, once): from a recipe checkpoint loaded through the production optimizer
(`msign_recipe_vs_dimuon.ckpt_inputs`), per pair (224 factors in all)
  Z   the recipe's whitened momenta Z_A = M_A S_A, Z_B = S_Bᵀ M_B (what the recipe's msign sees), and
  C   DiMuon-style conditioned momenta C = diag(l) M diag(r), l, r = DiMuon's `_conditioner` of the same stored
      momentum M (no DiMuon B128 checkpoint survives; the conditioner is DiMuon's own).
Saved to --inputs (a .pt on shared storage).

`accuracy`: per factor, for every variant v: orthogonality residual ‖O Oᵀ − I‖_F/√r on the small side,
cos(O_v, O_ref) over the flattened factor, O_ref = the recipe's routine at fp32, 8 iterations (production today), and
cos_same_it = cos to the fp32 routine at v's own iteration count (the precision-only error).
Also the factor's κ(X Xᵀ) (from eigvalsh of the r x r Gram in fp32, diagnostic only) to list the worst-κ factors.
Each recipe variant is called as `_polar_pair` calls it (per optimizer shape group, A and B sides in one call, each
Frobenius-normalized); DiMuon's routine is called per equal-shape group as `Dimuon.step` calls it.

`timing`: each variant's whole-step set of calls (all 224 factors), torch.compile(dynamic=False) and dynamic=True,
CUDA events, synthetic Gaussian inputs (cost is shape-only), the same harness as msign_recipe_vs_dimuon.py.

Usage:
  python scripts/bench/msign_shared_routine.py dump --ckpt <ckpt_step562> --inputs <file.pt>
  python scripts/bench/msign_shared_routine.py accuracy --inputs <file.pt> --out results/msign_shared/acc.json
  python scripts/bench/msign_shared_routine.py timing --out results/msign_shared/timing.json
"""
import argparse
import json
import os
import subprocess
import sys

import torch

import lora_playground.optim as O
from lora_playground.third_party import dimuon as DM

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))     # bootstrap: sibling bench script, not a package
import msign_recipe_vs_dimuon as MB  # noqa: E402

# (name, routine, kwargs). "recipe" variants go through _polar_express_gram_multi; "dimuon" through DM._polar_express.
# "dimuon_gram": the shared routine called as DimuonGramMsign calls it (one msign_gram_shared call per equal-shape
# factor group).
VARIANTS = {
    "recipe_fp32_it8": ("recipe", dict(nsteps=8, precision="fp32")),
    "recipe_fp32_it5": ("recipe", dict(nsteps=5, precision="fp32")),
    "recipe_fp32_it6": ("recipe", dict(nsteps=6, precision="fp32")),
    "recipe_fp16_it5": ("recipe", dict(nsteps=5, precision="fp16")),
    "recipe_bf16_it5": ("recipe", dict(nsteps=5, precision="bf16")),
    "recipe_fp16_it6": ("recipe", dict(nsteps=6, precision="fp16")),
    "recipe_fp16_it8": ("recipe", dict(nsteps=8, precision="fp16")),
    "dimuon_gram_fp16_it5": ("dimuon_gram", dict(nsteps=5, precision="fp16")),
    "dimuon_fp16_it5": ("dimuon", dict(precision="fp16")),
}
SAME_IT_REF = {5: "recipe_fp32_it5", 6: "recipe_fp32_it6", 8: "recipe_fp32_it8"}


def make_run(kind, kw, fn=None):
    if kind == "recipe":
        f = fn or O._polar_express_gram_multi

        def run(groups):
            out = []
            for zA, zB in groups:
                Xs = [Z / (Z.flatten(1).norm(dim=1).view(-1, 1, 1) + 1e-7) for Z in (zA, zB)]
                out.append(f(Xs, dtype=torch.float32, **kw))
            return out
        return run
    if kind == "dimuon_gram":
        f = fn or O._polar_express_gram_multi

        def run(groups):
            return [f([z / (z.flatten(1).norm(dim=1).view(-1, 1, 1) + 1e-8)], dtype=torch.float32, **kw)[0]
                    for z in groups]
        return run
    f = fn or DM._polar_express

    def run(groups):
        return [f(z, kw["precision"]) for z in groups]
    return run


def per_factor(kind, outs, ix):
    """Map a variant's grouped outputs back to {(pair, side): matrix}."""
    d = {}
    if kind == "recipe":
        for (oA, oB), idxs in zip(outs, ix):
            for j, i in enumerate(idxs):
                d[(i, "A")], d[(i, "B")] = oA[j].float(), oB[j].float()
    else:
        for o, idxs in zip(outs, ix):
            for j, k in enumerate(idxs):
                d[(k // 2, "AB"[k % 2])] = o[j].float()
    return d


def orth_res(Z):
    G = Z @ Z.T if Z.shape[0] <= Z.shape[1] else Z.T @ Z
    return ((G - torch.eye(G.shape[0], device=G.device)).norm() / G.shape[0] ** 0.5).item()


def kappa(Z):
    G = Z @ Z.T if Z.shape[0] <= Z.shape[1] else Z.T @ Z
    ev = torch.linalg.eigvalsh(G)      # diagnostic only (κ of the factor's Gram), not optimizer code
    return (ev[-1] / ev[0].clamp_min(1e-30)).item(), ev[0].item() / ev[-1].item()


def dump(a):
    MA, MB_, ZA, ZB, labels = MB.ckpt_inputs(a.ckpt)
    CA, CB = [], []
    for mA, mB in zip(MA, MB_):
        for M, out in ((mA, CA), (mB, CB)):
            l = DM._conditioner(M[None], -1, 1e-4)[0]
            r = DM._conditioner(M[None], -2, 1e-4)[0]
            out.append(l[:, None] * M * r[None, :])
    torch.save(dict(ZA=[z.cpu() for z in ZA], ZB=[z.cpu() for z in ZB], CA=[c.cpu() for c in CA],
                    CB=[c.cpu() for c in CB], labels=labels, ckpt=a.ckpt), a.inputs)
    print(json.dumps(dict(event="dumped", n=len(ZA), path=a.inputs)), flush=True)


def accuracy(a):
    torch.backends.cuda.matmul.allow_tf32 = False
    D = torch.load(a.inputs)
    labels = D["labels"]
    res = dict(inputs=a.inputs, ckpt=D["ckpt"], gpu=torch.cuda.get_device_name(), torch=torch.__version__,
               git=subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip())
    names = a.variants.split(",") if a.variants else list(VARIANTS)
    for src in ("Z", "C"):
        As = [x.cuda() for x in D[src + "A"]]
        Bs = [x.cuda() for x in D[src + "B"]]
        rg, rix = MB.recipe_groups(As, Bs)
        dg, dix = MB.dimuon_groups(As, Bs)
        X = {}
        for i, (A, B) in enumerate(zip(As, Bs)):
            X[(i, "A")], X[(i, "B")] = A, B
        outs = {}
        for v in ["recipe_fp32_it8"] + [n for n in names if n != "recipe_fp32_it8"]:
            kind, kw = VARIANTS[v]
            o = make_run(kind, kw)(rg if kind == "recipe" else dg)
            outs[v] = per_factor("recipe" if kind == "recipe" else "dimuon", o, rix if kind == "recipe" else dix)
        ref = outs["recipe_fp32_it8"]
        rows = []
        for key in sorted(ref):
            i, sd = key
            k, inv = kappa(X[key])
            row = dict(pair=i, layer=labels[i][0], module=labels[i][1], side=sd, kappa_gram=k)
            for v, d in outs.items():
                Y = d[key]
                row[f"{v}/res"] = orth_res(Y)
                row[f"{v}/cos"] = ((Y * ref[key]).sum() / (Y.norm() * ref[key].norm())).item()
                same = SAME_IT_REF.get(VARIANTS[v][1].get("nsteps", 5))
                if same in outs:     # precision-only error: cos to the fp32 routine at the same iteration count
                    Z0 = outs[same][key]
                    row[f"{v}/cos_same_it"] = ((Y * Z0).sum() / (Y.norm() * Z0.norm())).item()
                row[f"{v}/finite"] = bool(torch.isfinite(Y).all())
            rows.append(row)
        summ = {}
        for v in outs:
            res_ = torch.tensor([r[f"{v}/res"] for r in rows])
            cs = torch.tensor([r[f"{v}/cos"] for r in rows])
            cs2 = torch.tensor([r.get(f"{v}/cos_same_it", float("nan")) for r in rows])
            summ[v] = dict(res_median=res_.median().item(), res_max=res_.max().item(),
                           cos_same_it_min=cs2.min().item(),
                           cos_min=cs.min().item(), cos_median=cs.median().item(),
                           n_cos_below_0999=int((cs < 0.999).sum()), n_res_above_1e2=int((res_ > 1e-2).sum()),
                           all_finite=all(r[f"{v}/finite"] for r in rows))
            print(json.dumps(dict(src=src, variant=v, **summ[v])), flush=True)
        worst = sorted(rows, key=lambda r: -r["kappa_gram"])[:8]
        res[src] = dict(summary=summ, rows=rows, worst_kappa=worst,
                        kappa_median=torch.tensor([r["kappa_gram"] for r in rows]).median().item(),
                        kappa_max=max(r["kappa_gram"] for r in rows))
        for r in worst:
            print(json.dumps(dict(src=src, worst_kappa=r["kappa_gram"], pair=r["pair"], side=r["side"],
                                  module=r["module"], layer=r["layer"],
                                  **{k: round(v, 6) for k, v in r.items() if "/" in k and not k.endswith("finite")})),
                  flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


def timing(a):
    torch.backends.cuda.matmul.allow_tf32 = False     # production default (train.py does not set it)
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(0)
    labels = [(L, m) for L in range(MB.LAYERS) for m in MB.MODS]
    As = [torch.randn(MB.R, MB.MODS[m][0], device=dev, generator=g) for _, m in labels]
    Bs = [torch.randn(MB.MODS[m][1], MB.R, device=dev, generator=g) for _, m in labels]
    rg, _ = MB.recipe_groups(As, Bs)
    dg, _ = MB.dimuon_groups(As, Bs)
    res = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__,
               git=subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
               timing={})
    names = a.variants.split(",") if a.variants else list(VARIANTS)
    for v in names:
        kind, kw = VARIANTS[v]
        base = DM._polar_express if kind == "dimuon" else O._polar_express_gram_multi
        for dyn in (False, True):
            torch._dynamo.reset()
            run = make_run(kind, kw, torch.compile(base, dynamic=dyn, fullgraph=False))
            r = MB.time_it(run, rg if kind == "recipe" else dg, a.warmup, a.iters)
            r["dynamic"] = dyn
            res["timing"][f"{v}/compile_dynamic={dyn}"] = r
            print(json.dumps({"cfg": f"{v}/compile_dynamic={dyn}", **r}), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dump", "accuracy", "timing"])
    ap.add_argument("--ckpt")
    ap.add_argument("--inputs")
    ap.add_argument("--out")
    ap.add_argument("--variants", default="")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--iters", type=int, default=100)
    a = ap.parse_args()
    dict(dump=dump, accuracy=accuracy, timing=timing)[a.cmd](a)


if __name__ == "__main__":
    main()
