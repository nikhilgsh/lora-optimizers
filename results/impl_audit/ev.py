import json, sys
R = "/mnt/home/nghosh/lora/results/dmm_short"
for t in sys.argv[1:]:
    ev = {}
    for line in open(f"{R}/{t}.out"):
        if not line.startswith("{"):
            continue
        try:
            d = json.loads(line)
        except Exception:
            continue
        ev.setdefault(d.get("event"), []).append(d)
    print("==", t, {k: len(v) for k, v in ev.items()})
    for k in ("train", "step", "eval", "optim_diagnostics", "basic_diagnostics"):
        if k in ev:
            for d in (ev[k][0], ev[k][-1]):
                print("  ", k, {x: (v if not isinstance(v, (dict, list)) else "...") for x, v in d.items()})
    if "track_oi" in ev:
        for d in ev["track_oi"]:
            print("   track_oi step", d.get("step"), {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()
                                                    if not isinstance(v, (dict, list)) and ("_med_d" in k or k in ("log_every", "start"))})
