import json, sys
R = "/mnt/home/nghosh/lora/results/dmm_short"
P = "/tmp/claude-2635/-mnt-home-nghosh-lora/ca266854-fe26-47f2-98fb-5225209d7045/scratchpad/af885_audit"
tags = sys.argv[1:] or ["coh_t3", "coh_t5", "coh_t6", "clean_polon", "coh_clean", "coh_t1", "coh_t2"]
c = {}
for t in tags:
    for line in open(f"{R}/{t}.out"):
        if line.startswith("{\"_cli_args\"") or (line.startswith("{") and "\"event\": \"config\"" in line):
            try:
                d = json.loads(line)
            except Exception:
                continue
            c[t] = d
            break
    else:
        print("no config", t)
SKIP = ("command", "_cli_args", "attempt_id", "checkpoint_identity")
for t, d in c.items():
    print("==", t, len(d), "commit", d.get("git_commit"), "dirty", d.get("execution_source_dirty"), d.get("git_dirty"))
    print("   ", d.get("command"))
base = c[tags[0]]
for t in c:
    if t == tags[0]:
        continue
    diff = {k: (base.get(k), c[t].get(k)) for k in set(base) | set(c[t]) if base.get(k) != c[t].get(k) and k not in SKIP}
    print("DIFF vs", tags[0], t, {k: v for k, v in diff.items() if len(str(v)) < 300})
json.dump(base, open(f"{P}/{tags[0]}.json", "w"), indent=1, sort_keys=True)
