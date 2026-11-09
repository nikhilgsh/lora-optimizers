"""Per-direction progress and floor on drained e9 adapters (Qwen2.5-0.5B): why beta and q rise together with rank.

At the drained lower-rate adapter BA_a of each rank, with P = BA_b,drained - BA_a,drained (progress) and
D = BA_a,pre - BA_a,drained (floor displacement):
 1. n_eff per layer = (||X||_* / ||X||_F)^2 for X in {P, D}; summed nuclear and Frobenius norms.
 2. floor per direction: loss cost of adding D's per-layer rank-k truncation, fraction of the full cost F, and F per
    unit nuclear norm ||D||_* (progress per unit ||P||_* was rank-free, results/real_river/e9_direction_rate.json).
 3. curvature along unit X split by transformer block: k_X = [L(W+hX) - 2L(W) + L(W-hX)]/h^2 for the full X and for
    X restricted to one block at a time; cross-block = full - sum over blocks.
Usage: python scripts/analysis/real_per_direction.py --out results/real_river/e9_per_direction.json"""
import argparse, json, os, re
import torch
from datasets import load_from_disk
from safetensors.torch import load_file
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
from lora_playground.data import PadToMaxCollator

C = "/mnt/ceph/users/nghosh/lora_ckpt/e9_drained_adapters_qwen05/task_{}_{}.safetensors"
PAIRS = {16: (0, 1), 256: (2, 3)}


def merged(path, dev):
    sd = load_file(path)
    return {re.sub(r"^.*?base_model\.model\.", "", k[:-2]).replace("[default]", ""): sd[k[:-2] + ".B"].to(dev) @ sd[k].to(dev)
            for k in sd if k.endswith(".A")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--data_dir", default="data/openmath_instruct_2_2m_packed_seq2048_qwen25")
    ap.add_argument("--n_batches", type=int, default=16); ap.add_argument("--h", type=float, default=0.5)
    ap.add_argument("--ranks", default="16,256"); ap.add_argument("--dirs", default="P,D"); ap.add_argument("--blocks", default="all", help="a-b block range for the split")
    ap.add_argument("--spec", default=None, help="rank:ckpt_root:task_a:task_b, overrides the e9 pairs")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(); dev = torch.device("cuda")
    global C
    if a.spec:
        sr, root, ta, tb = a.spec.split(":"); C = root + "/task_{}_{}.safetensors"; PAIRS[int(sr)] = (int(ta), int(tb)); a.ranks = sr
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, attn_implementation="sdpa").to(dev).eval()
    mods = dict(model.named_modules()); base = {}
    ds = load_from_disk(os.path.join(a.data_dir, "eval"))
    dl = DataLoader(ds, batch_size=4, shuffle=False, collate_fn=PadToMaxCollator(seq_length=2048, pad_token_id=tok.pad_token_id or tok.eos_token_id))
    batches = [{k: v.to(dev) for k, v in b.items()} for _, b in zip(range(a.n_batches), dl)]

    @torch.no_grad()
    def L(delta):
        for n, Dw in delta.items():
            W = mods[n].weight
            if n not in base:
                base[n] = W.data.clone()
            W.data.copy_(base[n] + Dw)
        tot, cnt = 0.0, 0
        for b in batches:
            lg = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits[:, :-1].float()
            lb = b["labels"][:, 1:]; m = lb != -100
            tot += torch.nn.functional.cross_entropy(lg[m], lb[m], reduction="sum").item(); cnt += int(m.sum())
        return tot / cnt

    res = {}
    for r, (ia, ib) in [(r, PAIRS[r]) for r in map(int, a.ranks.split(","))]:
        Wa, Wb, Wpre = merged(C.format(ia, "drained"), dev), merged(C.format(ib, "drained"), dev), merged(C.format(ia, "pre"), dev)
        X = {"P": {n: Wb[n] - Wa[n] for n in Wa}, "D": {n: Wpre[n] - Wa[n] for n in Wa}}
        L0 = L(Wa); rec = {"L0": L0}
        for name, Xd in [(d, X[d]) for d in a.dirs.split(",")]:
            sv = {n: torch.linalg.svdvals(v) for n, v in Xd.items()}
            neff = [(s.sum() ** 2 / s.square().sum()).item() for s in sv.values()]
            fro = sum(s.square().sum().item() for s in sv.values()) ** 0.5; nuc = sum(s.sum().item() for s in sv.values())
            out = {"n_eff_median": float(torch.tensor(neff).median()), "fro": fro, "nuclear": nuc,
                   "L_full": L({n: Wa[n] + Xd[n] for n in Wa}) - L0}
            if name == "D":                                                    # floor carried by top-k directions
                svd = {n: torch.linalg.svd(v, full_matrices=False) for n, v in Xd.items()}
                out["frac_topk"] = {}
                for k in (1, 4, 16, 64):
                    dk = {n: Wa[n] + (U[:, :k] * S[:k]) @ Vh[:k] for n, (U, S, Vh) in svd.items()}
                    out["frac_topk"][k] = (L(dk) - L0) / out["L_full"]
                out["nuc_frac_topk"] = {k: sum(s[:k].sum().item() for s in sv.values()) / nuc for k in (1, 4, 16, 64)}
            out["per_nuclear"] = out["L_full"] / nuc
            h = a.h; Lp = L({n: Wa[n] + h * Xd[n] for n in Wa}); Lm = L({n: Wa[n] - h * Xd[n] for n in Wa})
            k_full = (Lp - 2 * L0 + Lm) / (h * fro) ** 2
            blocks = sorted({int(re.search(r"layers\.(\d+)\.", n).group(1)) for n in Xd})
            if a.blocks != "all":
                lo, hi = map(int, a.blocks.split("-")); blocks = [b for b in blocks if lo <= b <= hi]
            k_blocks = []
            for bl in blocks:
                sel = {n for n in Xd if f"layers.{bl}." in n}
                Lp = L({n: Wa[n] + (h * Xd[n] if n in sel else 0) for n in Wa}); Lm = L({n: Wa[n] - (h * Xd[n] if n in sel else 0) for n in Wa})
                k_blocks.append((Lp - 2 * L0 + Lm) / (h * fro) ** 2)
            out.update(blocks=blocks, k_blocks=k_blocks, k_full=k_full, k_within=sum(k_blocks), k_cross=k_full - sum(k_blocks), cross_share=(k_full - sum(k_blocks)) / k_full)
            rec[name] = out
            print(f"r{r} {name}: n_eff {out['n_eff_median']:.1f} |X|_F {fro:.3f} |X|_* {nuc:.1f} dL {out['L_full']:+.5f} per-nuclear {out['per_nuclear']:+.3e} "
                  f"k {k_full:.4g} within {sum(k_blocks):.4g} cross-share {out['cross_share']:.2f}"
                  + (" | floor frac top-1/4/16/64 " + " ".join(f"{out['frac_topk'][k]:.2f}" for k in (1, 4, 16, 64))
                     + " nuclear frac " + " ".join(f"{out['nuc_frac_topk'][k]:.2f}" for k in (1, 4, 16, 64)) if name == "D" else ""), flush=True)
        res[r] = rec
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
