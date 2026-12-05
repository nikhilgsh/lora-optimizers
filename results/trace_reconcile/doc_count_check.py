"""Cheap read behind the (a) vs (b) tr(H·P) reconciliation (no GPU).

precond_sharpness._measure_mean models the step noise as Cov_step = T_seq / b_seq with b_seq = LORA_SHARP_BSEQ = 16,
T_seq from per-context gradients of train.py's held-out contexts. Those contexts are single eval DOCUMENTS
(PadToMaxCollator), while one B16 step holds 16 packed 2048-token train slots of several documents each. If documents
are independent, Cov_step is overestimated by D = docs per slot; P_eff ∝ (noise)^-1/2 (the DE gain is exactly
homogeneous of degree -1/2 in T), so tr(H P_eff) is low by √D and tr(P_eff Cov_step) high by √D.
Prints D under two independence models (documents; tokens) and the D implied by the logged traces.
"""
import json
import numpy as np
from datasets import load_from_disk

R = "/mnt/home/nghosh/lora/data/openmath_instruct_2_2m_packed_seq2048_llama32/"
e = load_from_disk(R + "eval").select(range(128))                      # train.py's eval_loader order (shuffle=False)
n = np.clip(np.array([min(len(x["input_ids"]), 2048) - x["prompt_len"] for x in e]) - 1, 1, None)
t = load_from_disk(R + "train").shuffle(seed=0).select(range(400))
dps = np.array([len(x["doc_lens"]) for x in t]).mean()
sup = np.array([sum(1 for y in x["labels"] if y != -100) for x in t]).mean()
fl = json.load(open("/mnt/home/nghosh/lora/results/floor_test/noise_floor/floor_summary.json"))["arms"]["cand"]["mom"]
b = {"trHP": 3992.0880443213973, "trPCov": 0.8647098840384598}          # results/gap_model/eos_h/lin_cand_lr0.12_s2000_h.out, step 2010
r_h, r_c = fl["trHP"][0] / b["trHP"], b["trPCov"] / fl["trPCov"]
out = {"eval_doc_sup_tokens_mean": float(n.mean()), "train_docs_per_slot": float(dps), "train_sup_tokens_per_slot": float(sup),
       "D_docs": float(dps), "D_tokens": float((1 / n).mean() * sup),
       "ratio_trHP_a_over_b": r_h, "ratio_trPCov_b_over_a": r_c,
       "implied_D": r_h * r_c, "implied_residual_scalar": (r_c / r_h) ** 0.5,
       "trHP_b_corrected_D_docs": b["trHP"] * dps ** 0.5}
print(json.dumps(out, indent=1))
json.dump(out, open("/mnt/home/nghosh/lora/results/trace_reconcile/doc_count_check.json", "w"), indent=1)
