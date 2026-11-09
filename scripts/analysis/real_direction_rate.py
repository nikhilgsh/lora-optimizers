"""Per-direction progress rate on drained e9 adapters (test of how beta can be rank-free with high-dimensional progress).

For each rank, P = BA(lr_b) - BA(lr_a) per LoRA pair (drained adapters, alpha/r = 1), G = d(held-out loss)/dW at
W_base + BA(lr_a) for every adapted weight. Reported:
  - first-order gain  g1 = -sum_pairs <G, P>  against the measured gain L(a) - L(b)
  - per-direction rate: P = sum_i s_i u_i v_i^T; gain of direction i is s_i * rho_i with rho_i = -u_i^T G v_i.
    Fraction of g1 carried by P's top-k directions vs the fraction of ||P||_F^2 there (rate uniform in s => they track
    the nuclear-norm fraction, not the energy fraction).
  - cos(-G, P) (Frobenius, all pairs), ||P||_F, ||G restricted to the pairs||_F.
Usage: python scripts/analysis/real_direction_rate.py --out results/real_river/e9_direction_rate.json"""
import argparse, json, os, re
import torch
from datasets import load_from_disk
from safetensors.torch import load_file
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
from lora_playground.data import PadToMaxCollator

C = "/mnt/ceph/users/nghosh/lora_ckpt/e9_drained_adapters_qwen05/task_{}_drained.safetensors"
PAIRS = {16: (0, 1), 256: (2, 3)}


def merged(path, dev):
    sd = load_file(path)
    return {re.sub(r"^.*?base_model\.model\.", "", k[:-2]).replace("[default]", ""): sd[k[:-2] + ".B"].to(dev) @ sd[k].to(dev)
            for k in sd if k.endswith(".A")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--data_dir", default="data/openmath_instruct_2_2m_packed_seq2048_qwen25")
    ap.add_argument("--n_batches", type=int, default=24); ap.add_argument("--out", required=True)
    a = ap.parse_args(); dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32, attn_implementation="sdpa").to(dev)
    model.eval(); model.gradient_checkpointing_enable()
    mods = dict(model.named_modules())
    for p in model.parameters():
        p.requires_grad_(False)
    ds = load_from_disk(os.path.join(a.data_dir, "eval"))
    dl = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=PadToMaxCollator(seq_length=2048, pad_token_id=tok.pad_token_id or tok.eos_token_id))
    batches = [b for _, b in zip(range(a.n_batches), dl)]
    base = {}
    res = {}
    for r, (ia, ib) in PAIRS.items():
        Wa, Wb = merged(C.format(ia), dev), merged(C.format(ib), dev)
        for n, D in Wa.items():
            W = mods[n].weight
            if n not in base:
                base[n] = W.data.clone()
            W.data.copy_(base[n] + D); W.requires_grad_(True); W.grad = None
        tot, cnt = 0.0, 0
        for b in batches:
            b = {k: v.to(dev) for k, v in b.items()}
            lg = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits[:, :-1].float()
            lb = b["labels"][:, 1:]; m = lb != -100
            l = torch.nn.functional.cross_entropy(lg[m], lb[m], reduction="sum"); l.backward()
            tot += l.item(); cnt += int(m.sum())
        La = tot / cnt
        with torch.no_grad():
            for n in Wa:
                mods[n].weight.data.copy_(base[n] + Wb[n])
            tot, cnt = 0.0, 0
            for b in batches:
                b = {k: v.to(dev) for k, v in b.items()}
                lg = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits[:, :-1].float()
                lb = b["labels"][:, 1:]; m = lb != -100
                tot += torch.nn.functional.cross_entropy(lg[m], lb[m], reduction="sum").item(); cnt += int(m.sum())
            Lb = tot / cnt
            g1 = 0.0; pp = 0.0; gg = 0.0; ks = (1, 4, 16, 64)
            gain_k = {k: 0.0 for k in ks}; en_k = {k: 0.0 for k in ks}; nuc_k = {k: 0.0 for k in ks}; nuc = 0.0
            for n in Wa:
                G = mods[n].weight.grad / cnt; P = Wb[n] - Wa[n]
                U, S, Vh = torch.linalg.svd(P, full_matrices=False)
                rho = -(U.T @ G @ Vh.T).diagonal()                             # gradient along each direction of P
                gi = S * rho
                g1 += gi.sum().item(); pp += S.square().sum().item(); gg += G.square().sum().item(); nuc += S.sum().item()
                for k in ks:
                    gain_k[k] += gi[:k].sum().item(); en_k[k] += S[:k].square().sum().item(); nuc_k[k] += S[:k].sum().item()
            for n in Wa:
                mods[n].weight.grad = None; mods[n].weight.requires_grad_(False)
        res[r] = {"L_a": La, "L_b": Lb, "gain": La - Lb, "first_order_gain": g1, "P_fro": pp ** 0.5, "G_fro": gg ** 0.5,
                  "cos": g1 / (pp ** 0.5 * gg ** 0.5), "gain_frac_topk": {k: gain_k[k] / g1 for k in ks},
                  "energy_frac_topk": {k: en_k[k] / pp for k in ks}, "nuclear_frac_topk": {k: nuc_k[k] / nuc for k in ks}, "P_nuclear": nuc}
        print(f"r{r}: gain {La - Lb:+.5f} first-order {g1:+.5f} |P| {pp ** 0.5:.3f} |G| {gg ** 0.5:.4f} cos {res[r]['cos']:.4f} | "
              "top-k (1/4/16/64) gain frac " + " ".join(f"{res[r]['gain_frac_topk'][k]:.2f}" for k in ks)
              + " energy " + " ".join(f"{res[r]['energy_frac_topk'][k]:.2f}" for k in ks)
              + " nuclear " + " ".join(f"{res[r]['nuclear_frac_topk'][k]:.2f}" for k in ks), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
