"""Why is the loss change per unit nuclear norm rank-free? Per-direction gradient and input variance in the input
subspace shared by progress P and floor displacement D (drained adapters, Qwen2.5-0.5B).

At BA_a (drained, lower rate) of one rank, per LoRA pair: V_X = top-k right singular vectors of X in {P, D},
k in {8, n_eff(X) rounded}; G = held-out loss gradient w.r.t. the adapted weight; Sigma_x = held-out input covariance.
  g_dir = ||G V||_F^2 / k   (gradient energy per input direction)
  x_dir = tr(V^T Sigma_x V) / k   (input variance per direction; normalized by tr(Sigma_x)/d_in)
Median over pairs. Rank-free g_dir and x_dir => rank-free per-direction progress rate and wall curvature.
Usage: python scripts/analysis/per_direction_physics.py --spec r:root:ta:tb --out results/real_river/physics_r{r}.json"""
import argparse, json, os, re
import numpy as np, torch
from datasets import load_from_disk
from safetensors.torch import load_file
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
from lora_playground.data import PadToMaxCollator


def merged(p, dev):
    sd = load_file(p)
    return {re.sub(r"^.*?base_model\.model\.", "", k[:-2]).replace("[default]", ""): sd[k[:-2] + ".B"].to(dev) @ sd[k].to(dev)
            for k in sd if k.endswith(".A")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--data_dir", default="data/openmath_instruct_2_2m_packed_seq2048_qwen25")
    ap.add_argument("--n_batches", type=int, default=12); ap.add_argument("--spec", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); dev = torch.device("cuda")
    r, root, ta, tb = a.spec.split(":"); r = int(r); f = root + "/task_{}_{}.safetensors"
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, attn_implementation="sdpa").to(dev).eval()
    model.gradient_checkpointing_enable()
    mods = dict(model.named_modules())
    for p in model.parameters():
        p.requires_grad_(False)
    Wa, Wb, Wp = merged(f.format(ta, "drained"), dev), merged(f.format(tb, "drained"), dev), merged(f.format(ta, "pre"), dev)
    for n, Dw in Wa.items():
        W = mods[n].weight; W.data.add_(Dw); W.requires_grad_(True)
    acc = {n: torch.zeros(mods[n].in_features, mods[n].in_features, device=dev) for n in Wa}; state = {"m": None, "ntok": 0}
    def hook(name):
        def h(mod, inp):
            x = inp[0][state["m"]].float().detach(); acc[name].addmm_(x.T, x)
        return h
    hs = [mods[n].register_forward_pre_hook(hook(n)) for n in Wa]
    ds = load_from_disk(os.path.join(a.data_dir, "eval"))
    dl = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=PadToMaxCollator(seq_length=2048, pad_token_id=tok.pad_token_id or tok.eos_token_id))
    cnt = 0
    for _, b in zip(range(a.n_batches), dl):
        b = {k: v.to(dev) for k, v in b.items()}; state["m"] = b["attention_mask"].bool(); state["ntok"] += int(state["m"].sum())
        lg = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits[:, :-1].float()
        lb = b["labels"][:, 1:]; m = lb != -100; cnt += int(m.sum())
        torch.nn.functional.cross_entropy(lg[m], lb[m], reduction="sum").backward()
    for h in hs:
        h.remove()
    out = {}
    with torch.no_grad():
        for X in ("P", "D"):
            rec = {}
            for n in Wa:
                M = (Wb[n] - Wa[n]) if X == "P" else (Wp[n] - Wa[n])
                _, S, Vh = torch.linalg.svd(M, full_matrices=False)
                neff = int(round((S.sum() ** 2 / S.square().sum()).item()))
                G = mods[n].weight.grad / cnt; Sx = acc[n] / state["ntok"]; xbar = Sx.diagonal().mean()
                for tag, k in (("k8", 8), ("kneff", max(1, min(neff, Vh.shape[0])))):
                    V = Vh[:k].T
                    rec.setdefault(tag, {"g_dir": [], "x_dir": [], "k": []})
                    rec[tag]["g_dir"].append(((G @ V).square().sum() / k).item())
                    rec[tag]["x_dir"].append(((V.T @ Sx @ V).diagonal().sum() / k / xbar).item()); rec[tag]["k"].append(k)
                Vr = torch.linalg.qr(torch.randn(Vh.shape[1], 8, device=dev))[0]          # random input directions: baseline
                rec.setdefault("rand8", {"g_dir": [], "x_dir": []})
                rec["rand8"]["g_dir"].append(((G @ Vr).square().sum() / 8).item()); rec["rand8"]["x_dir"].append(((Vr.T @ Sx @ Vr).diagonal().sum() / 8 / xbar).item())
            out[X] = {t: {kk: float(np.median(v)) for kk, v in d.items()} for t, d in rec.items()}
            print(f"r{r} {X}: " + " | ".join(f"{t}: g_dir {d['g_dir']:.3e} x_dir {d['x_dir']:.3g}" + (f" k {d['k']:.0f}" if 'k' in d else "") for t, d in out[X].items()), flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
