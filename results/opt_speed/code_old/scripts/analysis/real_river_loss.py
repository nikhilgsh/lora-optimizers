"""Real-model river test by loss: is the progress a larger rate buys low-dimensional?

For adjacent-rate final adapters (same seed, 2000 steps; e7b_qwen05_adapters_r{16,256}), per LoRA pair
P = BA(lr_b) - BA(lr_a) (alpha/r = 1). Held-out loss of the base model with BA(lr_a) + P_k merged in every pair, where
P_k is P's rank-k truncation, against BA(lr_a) alone and BA(lr_a) + P (= BA(lr_b)). Progress fraction at k:
[L(a + P_k) - L(a)] / [L(b) - L(a)]. Same eval batches for every evaluation, so the differences are paired.
Usage: python scripts/analysis/real_river_loss.py --n_batches 16 --out results/real_river_loss.json"""
import argparse, json, os, re, time
import torch
from datasets import load_from_disk
from safetensors.torch import load_file
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
from lora_playground.data import PadToMaxCollator

ROOT = "/mnt/ceph/users/nghosh/lora_ckpt/e7b_qwen05_adapters_r{}/task_{}_final_adapter.safetensors"
LR = {16: [0.003, 0.006, 0.012, 0.048], 256: [0.0015, 0.003, 0.006, 0.024]}


def merged(r, i, dev, path=None):
    sd = load_file(path or ROOT.format(r, i)); out = {}
    for k in sd:
        if k.endswith(".A"):
            name = re.sub(r"^.*?base_model\.model\.", "", k[:-2]).replace("[default]", "")
            out[name] = sd[k[:-2] + ".B"].to(dev) @ sd[k].to(dev)                 # alpha/r = 1 (lora_alpha = lora_r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--data_dir", default="data/openmath_instruct_2_2m_packed_seq2048_qwen25")
    ap.add_argument("--n_batches", type=int, default=16); ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--ks", default="1,4,16,64"); ap.add_argument("--ranks", default="16,256"); ap.add_argument("--pairs", default="0-1,1-2"); ap.add_argument("--files", default=None, help="explicit adapter pair 'fa,fb' (overrides ranks/pairs)"); ap.add_argument("--tag", default=""); ap.add_argument("--out", required=True)
    a = ap.parse_args(); dev = torch.device("cuda"); ks = [int(k) for k in a.ks.split(",")]
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32, attn_implementation="sdpa").to(dev).eval()
    mods = dict(model.named_modules()); base = {}
    ds = load_from_disk(os.path.join(a.data_dir, "eval"))
    dl = DataLoader(ds, batch_size=a.batch_size, shuffle=False,
                    collate_fn=PadToMaxCollator(seq_length=2048, pad_token_id=tok.pad_token_id or tok.eos_token_id))
    batches = []
    for b in dl:
        if len(batches) >= a.n_batches:
            break
        batches.append({k: v.to(dev) for k, v in b.items()})

    @torch.no_grad()
    def loss_with(delta):
        for n, D in delta.items():
            W = mods[n].weight
            if n not in base:
                base[n] = W.data.clone()
            W.data.copy_(base[n] + D)
        tot, cnt = 0.0, 0
        for b in batches:
            out = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"])
            lg = out.logits[:, :-1].float(); lb = b["labels"][:, 1:]
            m = lb != -100
            tot += torch.nn.functional.cross_entropy(lg[m], lb[m], reduction="sum").item(); cnt += int(m.sum())
        return tot / cnt

    res = {"n_batches": a.n_batches, "pairs": []}
    jobs = [(r, None) for r in [int(x) for x in a.ranks.split(",")]] if not a.files else [(int(a.ranks), a.files.split(","))]
    for r, files in jobs:
        W = [merged(r, i, dev) for i in range(4)] if not files else [merged(r, 0, dev, f) for f in files]
        assert set(W[0]) <= set(mods), sorted(set(W[0]) - set(mods))[:3]
        for ia, ib in ([(0, 1)] if files else [tuple(int(v) for v in p.split("-")) for p in a.pairs.split(",")]):
            t0 = time.time()
            La, Lb = loss_with(W[ia]), loss_with(W[ib])
            rec = {"r": r, "tag": a.tag, "files": files, "lr_a": None if files else LR[r][ia], "lr_b": None if files else LR[r][ib], "L_a": La, "L_b": Lb, "frac": {}}
            svd = {n: torch.linalg.svd(W[ib][n] - W[ia][n], full_matrices=False) for n in W[ia]}
            for k in ks:
                d = {n: W[ia][n] + (U[:, :k] * S[:k]) @ Vh[:k] for n, (U, S, Vh) in svd.items()}
                Lk = loss_with(d); rec.setdefault("dL_k", {})[k] = Lk - La; rec["frac"][k] = (Lk - La) / (Lb - La)
            res["pairs"].append(rec)
            print(f"r{r} {a.tag or (str(LR[r][ia]) + '->' + str(LR[r][ib]))}: L_a {La:.5f} L_b {Lb:.5f} (dL {Lb - La:+.5f}) progress fraction "
                  + " ".join(f"k{k} dL {rec['dL_k'][k]:+.5f}" for k in ks) + f"  [{time.time() - t0:.0f}s]", flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
