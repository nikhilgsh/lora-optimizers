"""Does the mean merged-weight gradient carry the final-RMSNorm factor 1/rms(h_s) the way the noise does?
(scikb docs/notes_mean_energy.md §2 "Cheap measurement", docs/notes_snrw.md §4-5, branches M / M'.)

Per sequence, one forward and three backward passes at the merged adapter W0 + B A (PEFT scale alpha/r = 1 in the runs
this is used on). Notation:
  h_s      residual stream entering the final RMSNorm at target position s;  rms_s = sqrt(mean_j h_{s,j}^2)
  m_res    mean of rms_s^2 over target tokens (same quantity as top_curv.py's rms2)
  u1, v1   saved top singular pair of gbar for layer-1 down_proj (gbar_spectrum.py --vecs), sigma1 = u1^T gbar v1 > 0
  c_t      positional contribution u1^T (delta_t a_t^T) v1 = (u1.delta_t)(a_t.v1), t a layer-1 position,
           delta_t = d loss / d down_proj output, a_t = down_proj input
  S_k      u1^T G^(k) v1, with G^(k) the layer-1 down_proj gradient of sum_s rms_s^k loss_s  (k = 0, 1, 2; weights
           detached). The final norm and lm_head act per position, so weighting loss_s by w_s is exactly weighting
           loss token s's whole gradient contribution: S_1 / S_0 is the rms-weighted ("norm factor undone") top component.

Per rank (sums over all sequences):
  rho_exact_k = (sum S_k / sum S_0) / m_res^(k/2)       k = 1: top-direction Gamma of notes_mean_energy §2; k = 2: rho
  rho_pos_k   = (sum_t c_t rms_t^k / sum_t c_t) / m_res^(k/2)   positional attribution, t over target positions
  rho_noise   = (sum_t c_t^2 rms_t^2 / sum_t c_t^2) / m_res     noise-like control, t over target positions
  sigma1_hat  = sum S_0 / sum n_tok                     reconstruction of the saved sigma1
Branch read-out: rho_exact_2(256)/rho_exact_2(16) ~ 1 (like the noise control) under M; ~ m_res(16)/m_res(256) under M'.
SEs: delete-one-block jackknife over sequence blocks (same sequences at both ranks, so cross-rank ratios are paired).

Usage: python scripts/analysis/mean_rms_probe.py --adapters r16:<file>,r256:<file> --vecs r16:<pt>,r256:<pt> --out <json>
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import torch

LAYER = "model.layers.1.mlp.down_proj"
VEC_KEY = "base_model.model.model.layers.1.mlp.down_proj[default]"


def block_sums(rec):
    """Per-sequence scalar sums -> dict of float arrays. rec: list of per-sequence dicts with the keys below."""
    return {k: np.array([r[k] for r in rec], dtype=np.float64) for k in rec[0]}


def readout(s):
    """Ratios from summed per-sequence scalars s (dict of arrays or floats; arrays are summed)."""
    t = {k: float(np.sum(v)) for k, v in s.items()}
    m = t["rms2_tgt"] / t["n_tok"]
    return {
        "m_res": m,
        "sigma1_hat": t["S0"] / t["n_tok"],
        "rho_exact_1": t["S1"] / t["S0"] / math.sqrt(m),
        "rho_exact_2": t["S2"] / t["S0"] / m,
        "rho_pos_1": t["P1"] / t["P0"] / math.sqrt(m),
        "rho_pos_2": t["P2"] / t["P0"] / m,
        "rho_noise": t["Q2"] / t["Q0"] / m,
        "pos_all_vs_exact_S0": t["P0_all"] / t["S0"],
        "pos_tgt_share_S0": t["P0"] / t["S0"],
    }


def jackknife(per_seq, fn, n_blocks):
    """Delete-one-block jackknife of fn(sums) -> dict of floats. per_seq: dict of per-sequence arrays (aligned)."""
    n = len(next(iter(per_seq.values())))
    idx = np.array_split(np.arange(n), n_blocks)
    full = fn(per_seq)
    reps = []
    for b in idx:
        keep = np.setdiff1d(np.arange(n), b)
        reps.append(fn({k: v[keep] for k, v in per_seq.items()}))
    se = {}
    for k in full:
        x = np.array([r[k] for r in reps])
        se[k] = float(math.sqrt((n_blocks - 1) / n_blocks * np.sum((x - x.mean()) ** 2)))
    return full, se


def token_terms(delta_u, a_v, rms, tgt):
    """Positional sums from per-position (u1.delta_t), (a_t.v1), rms_t (all positions) and the target mask.
    P*/Q* sum over target positions only: non-target positions include BOS / attention-sink tokens whose rms is
    orders of magnitude above m_res and would dominate any rms-weighted sum. P0_all sums c_t over every position
    (equals S0 exactly)."""
    c = delta_u * a_v
    ct, rt = c[tgt], rms[tgt]
    return {"P0_all": c.sum().item(), "P0": ct.sum().item(), "P1": (ct * rt).sum().item(),
            "P2": (ct * rt.square()).sum().item(), "Q0": ct.square().sum().item(),
            "Q2": (ct.square() * rt.square()).sum().item(),
            "rms2_tgt": rt.square().sum().item(), "n_tok": int(tgt.sum().item())}, c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapters", required=True, help="tag:path,...")
    ap.add_argument("--vecs", required=True, help="tag:path,... (gbar_spectrum.py --vecs output)")
    ap.add_argument("--spectrum", default=None, help="tag:json,... gbar_spectrum.py output, for the saved sigma1")
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    ap.add_argument("--data_dir", default="data/openmath_instruct_2_2m_packed_seq2048_llama32")
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--n_seq", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_blocks", type=int, default=16)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from datasets import load_from_disk
    from torch.utils.data import DataLoader
    from transformers import AutoModelForCausalLM
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # sibling script, not a package: reuse its reader
    from projected_snr import load_factors  # noqa: E402
    from lora_playground.data import PackingCollator

    dev = torch.device("cuda"); t0 = time.time()
    torch.manual_seed(a.seed)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, attn_implementation="sdpa").to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    mods = dict(model.named_modules())
    ds = load_from_disk(os.path.join(a.data_dir, "train"))
    dl = DataLoader(ds, batch_size=1, shuffle=True, generator=torch.Generator().manual_seed(a.seed), drop_last=True,
                    collate_fn=PackingCollator(seq_length=a.seq, mask_dtype=torch.float32))
    it = iter(dl)
    seqs = [next(it) for _ in range(a.n_seq)]

    cap = {}
    dmod = mods[LAYER]

    def down_hook(mod, args, out):        # down_proj output becomes a leaf: backward stops at layer 1
        cap["a_v"] = (args[0][0].float() @ cap["v1"])            # (S,)
        y = out.detach().requires_grad_(True)
        cap["y"] = y
        return y

    def norm_pre(mod, args):
        cap["h"] = args[0]

    dmod.register_forward_hook(down_hook)
    model.model.norm.register_forward_pre_hook(norm_pre)

    adapters = dict(s.split(":", 1) for s in a.adapters.split(","))
    vecs = dict(s.split(":", 1) for s in a.vecs.split(","))
    spec = dict(s.split(":", 1) for s in a.spectrum.split(",")) if a.spectrum else {}
    base = None
    per_rank, tok_dump = {}, {}
    for tag, path in adapters.items():
        fac = load_factors(path, dev)
        if base is None:
            base = {n: mods[n].weight.data.clone() for n in fac}
        for n in fac:
            mods[n].weight.data.copy_(base[n] + fac[n][0] @ fac[n][1])
        r = next(iter(fac.values()))[1].shape[0]
        U, Vh = torch.load(vecs[tag], map_location="cpu", weights_only=False)[VEC_KEY]
        u1 = U[:, 0].to(dev).float(); cap["v1"] = Vh[0].to(dev).float()
        rec, toks = [], []
        for i, b in enumerate(seqs):
            c = {k: v.to(dev) for k, v in b.items()}
            labels = c.pop("labels")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                model.model(**c)
                h = cap["h"][0, :-1].float()                       # (S-1, d): position s predicts token s+1
                lb = labels[0, 1:]; tgt = lb != -100
                logits = model.lm_head(model.model.norm(cap["h"])[0, :-1][tgt]).float()
            ls = torch.nn.functional.cross_entropy(logits, lb[tgt], reduction="none")    # (n_tok,)
            rms = h.detach().square().mean(-1).sqrt()                                     # (S-1,)
            rt = rms[tgt]
            S = []
            dU = None
            for k in (0, 1, 2):
                w = rt.pow(k)
                g, = torch.autograd.grad((ls * w).sum(), cap["y"], retain_graph=k < 2)
                S.append((g[0].float() @ u1 * cap["a_v"]).sum().item())
                if k == 0:
                    dU = g[0].float() @ u1                                                  # (S,)
            # positional terms: layer-1 position t paired with rms at the same position (last position has no target)
            rms_full = torch.cat([rms, rms.new_zeros(1)])
            tgt_full = torch.cat([tgt, tgt.new_zeros(1)])
            row, ct = token_terms(dU, cap["a_v"], rms_full, tgt_full)
            row.update(S0=S[0], S1=S[1], S2=S[2], loss=ls.sum().item())
            rec.append(row)
            toks.append(np.stack([ct[:-1][tgt].cpu().numpy(), rt.cpu().numpy(), ls.detach().cpu().numpy()], 1))
            del logits, ls, h, cap["h"], cap["y"]
            if i == 0 or (i + 1) % 32 == 0:
                print(f"{tag}: seq {i + 1}/{a.n_seq} {time.time() - t0:.0f}s S0/n {S[0] / row['n_tok']:.4e} "
                      f"P0_all/S0 {row['P0_all'] / S[0]:.5f}", flush=True)
        ps = block_sums(rec)
        full, se = jackknife(ps, readout, a.n_blocks)
        saved = None
        if tag in spec:
            sj = json.load(open(spec[tag]))
            saved = [x for x in sj["per_matrix"] if x["name"] == VEC_KEY][0]["sv_top16"][0]
        per_rank[tag] = {"rank": r, "adapter": path, "vecs": vecs[tag], "saved_sigma1": saved, **full,
                         **{k + "_se": v for k, v in se.items()},
                         "train_loss": float(ps["loss"].sum() / ps["n_tok"].sum())}
        per_rank[tag]["_per_seq"] = ps
        tok_dump[tag] = np.concatenate(toks)
        print(tag, {k: (round(v, 5) if isinstance(v, float) else v) for k, v in per_rank[tag].items()
                    if not k.startswith("_")}, flush=True)

    tags = list(adapters)
    cross = {}
    if len(tags) == 2:
        lo, hi = tags
        P = {f"{t}.{k}": v for t in tags for k, v in per_rank[t]["_per_seq"].items()}

        def cfn(s):
            x = readout({k.split(".", 1)[1]: v for k, v in s.items() if k.startswith(lo + ".")})
            y = readout({k.split(".", 1)[1]: v for k, v in s.items() if k.startswith(hi + ".")})
            return {f"{q}_ratio": y[q] / x[q] for q in ("m_res", "rho_exact_1", "rho_exact_2", "rho_pos_1",
                                                         "rho_pos_2", "rho_noise", "sigma1_hat")}
        full, se = jackknife(P, cfn, a.n_blocks)
        cross = {"pair": f"{hi}/{lo}", **full, **{k + "_se": v for k, v in se.items()},
                 "M_prediction_rho_exact_2_ratio": 1.0,
                 "Mprime_prediction_rho_exact_2_ratio": 1.0 / full["m_res_ratio"]}
        print("cross", cross, flush=True)
    seq_dump = {f"{t}_seq_{k}": v for t in tags for k, v in per_rank[t].pop("_per_seq").items()}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    commit = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    res = {"command": " ".join(sys.argv), "args": vars(a), "git_commit": commit, "per_rank": per_rank,
           "cross": cross, "wall_s": time.time() - t0}
    json.dump(res, open(a.out, "w"), indent=1)
    np.savez_compressed(a.out.replace(".json", "_tokens.npz"), **{f"{t}_c_rms_loss": v for t, v in tok_dump.items()},
                        **seq_dump)
    print(f"MEAN_RMS_PROBE_OK {a.out} wall {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
