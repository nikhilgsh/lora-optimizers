"""Run lora_playground/snr_checks.py on the shared-S Llama mean-path statistics (scripts/analysis/mean_path_snr.py
outputs) with the factor weights lam_i read from the adapters the statistics were taken at.

Usage: python scripts/analysis/snr_consistency.py [--dir results/assumption_tests/llama_S0.036]
"""
import argparse
import json
import os

from safetensors.torch import load_file

from lora_playground import snr_checks


def lam_from_adapter(path):
    sd = load_file(path); out = {}
    for k in sd:
        if k.endswith(".A"):
            A, B = sd[k].float(), sd[k[:-2] + ".B"].float()
            name = k[:-2].split("base_model.model.")[-1].replace("[default]", "")
            out[name] = (B.square().sum() / B.shape[0] + A.square().sum() / A.shape[1]).item()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/assumption_tests/llama_S0.036")
    a = ap.parse_args()
    per_rank, ses = {}, {}
    for r in (16, 32, 64, 128, 256):
        f = os.path.join(a.dir, f"r{r}_ema1024.json")
        if not os.path.exists(f):
            continue
        d = json.load(open(f))
        lam = lam_from_adapter(d["args"]["adapter"])
        per_rank[r] = [dict(row, lam=lam[row["name"]]) for row in d["per_matrix"]]
        ses[r] = d["summary"]
    snr_checks.report(snr_checks.check_ranks(per_rank, ses))


if __name__ == "__main__":
    main()
