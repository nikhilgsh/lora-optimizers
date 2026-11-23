import json
R = "/mnt/home/nghosh/lora/results/damping_rescore/"
rows = [json.loads(l) for f in ("closed_1125_partial.jsonl", "calib_closed_1125_rest.jsonl") for l in open(R + f)]
old = {(x["layer"], x["module"], x["side"]): x for x in json.load(open("/mnt/home/nghosh/lora/results/dside_kl_fit/step1125.json"))["rows"]}
rk = json.load(open("/mnt/home/nghosh/lora/results/mlp_wide_structure/rank_curve.json"))["rows"]
LOSS = {"diag->nys": 0.0031, "k128->256": 0.0008, "k256->512": 0.0006}
out = {"per_side": rows, "layers": {}}
for L in (3, 11):
    xs = [x for x in rows if x["layer"] == L]
    assert len(xs) == 14, (L, len(xs))
    for x in xs:   # reproduction check against the original dside_kl_fit scoring
        o = old[(L, x["module"], x["side"])]
        assert abs(x["kl"]["as_is"] - o["kl_nys"]) < 1e-3 * o["kl_nys"] and abs(x["kl"]["diagT"] - o["kl_diagT"]) < 1e-3 * o["kl_diagT"]
    s = lambda f: sum(f(x) for x in xs)
    t = dict(diagT=s(lambda x: x["kl"]["diagT"]), nys_D_deployed=s(lambda x: old[(L, x["module"], x["side"])]["kl_nys_D"]))
    for h in ("as_is", "D", "R"):
        t["nys_" + h] = s(lambda x: x["kl"][h])
    t["nys_pick3"] = s(lambda x: min(x["kl"][h] for h in ("as_is", "D", "R")))
    t["nys_pickDR"] = s(lambda x: min(x["kl"][h] for h in ("D", "R")))
    t["picks"] = {f"{x['module']}{x['side']}": min(("as_is", "D", "R"), key=lambda h: x["kl"][h]) for x in xs}
    ys = [x for x in rk if x["layer"] == L]
    t["k128->256"] = sum(x["kl_rank"]["128"] - x["kl_rank"]["256"] for x in ys)
    t["k256->512"] = sum(x["kl_rank"]["256"] - x["kl_rank"]["512"] for x in ys)
    t["diag->nys_before"] = t["diagT"] - t["nys_as_is"]
    t["diag->nys_after_D"] = t["diagT"] - t["nys_D"]
    t["diag->nys_after_pick3"] = t["diagT"] - t["nys_pick3"]
    out["layers"][L] = t
m = lambda k: 0.5 * (out["layers"][3][k] + out["layers"][11][k])
cal = {}
for name, k in (("diag->nys before (oracle diag vs stored nys)", "diag->nys_before"),
                ("diag->nys after (oracle diag vs pick3 nys)", "diag->nys_after_pick3"),
                ("diag->nys after (oracle diag vs D-cal nys)", "diag->nys_after_D"),
                ("k128->256", "k128->256"), ("k256->512", "k256->512")):
    loss = LOSS["diag->nys" if "diag" in name else k]
    cal[name] = dict(nats=m(k), loss=loss, loss_per_nat=loss / m(k))
out["calibration"] = cal
b = [cal[n]["loss_per_nat"] for n in cal if "after" not in n]
a = [cal["diag->nys after (oracle diag vs pick3 nys)"]["loss_per_nat"], cal["k128->256"]["loss_per_nat"], cal["k256->512"]["loss_per_nat"]]
out["mean_loss_per_nat"] = dict(before=sum(b) / 3, after=sum(a) / 3,
                                pooled_before=sum(cal[n]["loss"] for n in cal if "after" not in n) / sum(cal[n]["nats"] for n in cal if "after" not in n))
json.dump(out, open(R + "calib_lossnat.json", "w"), indent=1)
for L, t in out["layers"].items():
    print(L, {k: (round(v) if isinstance(v, float) else v) for k, v in t.items() if k != "picks"})
    print("  picks", t["picks"])
for n, c in cal.items():
    print(f"{n:48s} nats {c['nats']:7.0f}  loss {c['loss']}  loss/nat {c['loss_per_nat']:.2e}")
print(out["mean_loss_per_nat"])
