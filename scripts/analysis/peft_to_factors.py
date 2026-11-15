"""Convert PEFT adapter dirs (adapter_model.safetensors + adapter_config.json) to the {name}.A / {name}.B factor files
read by projected_snr.load_factors, with the PEFT scale alpha/r folded into B (load_factors merges W = W0 + B A).
Usage: python scripts/analysis/peft_to_factors.py <out.safetensors> <peft_adapter_dir>
"""
import json
import os
import sys

from safetensors.torch import load_file, save_file


def main():
    out, src = sys.argv[1], sys.argv[2]
    cfg = json.load(open(os.path.join(src, "adapter_config.json")))
    scale = cfg["lora_alpha"] / cfg["r"]
    sd = load_file(os.path.join(src, "adapter_model.safetensors"))
    res = {}
    for k, v in sd.items():
        if ".lora_A." in k:
            n = k.split(".lora_A.")[0]
            res[n + ".A"] = v.float().contiguous()
            res[n + ".B"] = (sd[k.replace(".lora_A.", ".lora_B.")].float() * scale).contiguous()
    assert len(res) == 2 * 112, len(res)
    save_file(res, out)
    print("wrote", out, "scale", scale)


if __name__ == "__main__":
    main()
