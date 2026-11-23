import json, os, sys, time, torch
sys.path.insert(0, "/mnt/home/nghosh/lora/scripts/diag")
from damping_rescore import variants, safe_kl, MODS
from metric_vs_truth import used_dense
from mlp_wide_structure import load_acc, truth
from structure_kl import damp, logdet
OUTF = "/mnt/home/nghosh/lora/results/damping_rescore/calib_closed_1125_rest.jsonl"
done = set()
for f in ("/mnt/home/nghosh/lora/results/damping_rescore/closed_1125_partial.jsonl", OUTF):
    if os.path.exists(f):
        done |= {(r["layer"], r["module"], r["side"]) for r in map(json.loads, open(f))}
out = open(OUTF, "a")
dev = torch.device("cuda")
pays, meta = load_acc("/mnt/ceph/users/nghosh/dside_kl_fit/_step1125.pt,/mnt/ceph/users/nghosh/dside_kl_fit/b2__step1125.pt")
delta = meta["delta"]; print("delta", delta, "M", meta["M"], "done", len(done), flush=True)
pair = {(L, m): int(i) for i, (L, m) in meta["names"].items()}
for L in (3, 11):
    for m in MODS:
        for s in "AB":
            if (L, m, s) in done:
                continue
            t0 = time.time(); i = pair[(L, m)]
            Tt = damp(truth(pays, meta, i, s, dev), delta); ld = logdet(Tt)
            N = used_dense(*(None if x is None else x.to(dev).double() for x in pays[0]["used"][f"{i}|{s}"]))
            kl = {h: safe_kl(Tt, f(), ld) for h, f in variants(N, Tt.diagonal(), delta).items()}
            kl["diagT"] = safe_kl(Tt, torch.diag(Tt.diagonal()), ld)
            r = dict(layer=L, module=m, side=s, d=Tt.shape[0], kl=kl, sec=round(time.time() - t0, 1))
            out.write(json.dumps(r) + "\n"); out.flush(); print(json.dumps(r), flush=True)
            del Tt, N; torch.cuda.empty_cache()
