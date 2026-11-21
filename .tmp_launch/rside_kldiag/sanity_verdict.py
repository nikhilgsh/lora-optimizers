"""Verdict for sanity.sh: os step-1 loss == prod step-1 loss; prod 10-step window means vs the reference run
(bsz_kldiag_lin0_llama32_openmath_r256_b128 task 1, lr 0.1 product); precond recorded in each arm's
optimizer_config; full config diff prod-smoke vs reference; s/step over steps 6-25."""
import json
import sys

O = sys.argv[1]
REF = "logs/bsz_kldiag_lin0_llama32_openmath_r256_b128/run_info/logs/log_1.out"
SKIP = {"command", "_cli_args", "attempt_id", "git_commit", "git_dirty", "git_status", "git_diff_sha",
        "git_untracked_files", "execution_source_sha", "execution_source_dirty", "execution_source_paths",
        "execution_env", "execution_env_sha", "checkpoint_dir", "resume_from", "checkpoint_identity",
        "checkpoint_keep_last", "checkpoint_every", "train_loss_every", "wandb_run_name", "run_id", "log_group",
        "_log_filename", "device"}


def parse(path):
    steps, cfg = {}, None
    for l in open(path, errors="ignore"):
        if not l.startswith("{"):
            continue
        try:
            d = json.loads(l)
        except ValueError:
            continue
        if d.get("event") == "train_step":
            steps[d["step"]] = (d["train_loss"], d["tokens"])
        elif d.get("event") == "config" and cfg is None:
            cfg = d
    return steps, cfg


prod, pc = parse(f"{O}/prod.out")
os_, oc = parse(f"{O}/os.out")
ref, rc = parse(REF)
print(f"logged steps: prod {len(prod)}, os {len(os_)}")
pp = (pc.get("optimizer_config") or {}).get("precond")
op = (oc.get("optimizer_config") or {}).get("precond")
print(f"optimizer_config.precond: prod={pp} os={op}")
s1 = prod.get(1, (None,))[0] == os_.get(1, (None,))[0] and 1 in prod
print(f"step 1: prod {prod.get(1)} os {os_.get(1)} bitwise equal: {s1}")
for t in range(1, 26):
    if t in prod and t in os_:
        print(f"  step {t}: prod {prod[t][0]:.6f}  os {os_[t][0]:.6f}")
wins = []
for w in (10, 20):
    rng = range(w - 9, w + 1)
    if all(t in prod for t in rng) and w in ref:
        tok = [prod[t][1] - (prod[t - 1][1] if t > 1 else 0) for t in rng]
        m = sum(prod[t][0] * k for t, k in zip(rng, tok)) / sum(tok)
        wins.append(abs(m - ref[w][0]) / ref[w][0])
        print(f"prod window ending {w}: {m:.6f}  ref {ref[w][0]:.6f}  rel d {(m - ref[w][0]) / ref[w][0]:+.2e}  "
              f"tokens {prod[w][1]} vs ref {ref[w][1]}")


def flat(d, pre=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, pre + k + "."))
        else:
            out[pre + k] = v
    return out


fp, fr = flat(pc), flat(rc)
diff = sorted(k for k in set(fp) | set(fr) if k.split(".")[-1] not in SKIP and fp.get(k, "<absent>") != fr.get(k, "<absent>"))
print(f"config diff prod-smoke vs reference ({len(diff)} keys):")
for k in diff:
    print(f"  {k}: smoke={fp.get(k, '<absent>')!r} ref={fr.get(k, '<absent>')!r}")
fo = flat(oc)
d2 = sorted(k for k in set(fp) | set(fo) if k.split(".")[-1] not in SKIP and fp.get(k) != fo.get(k))
print(f"config diff os vs prod smoke: {[(k, fp.get(k), fo.get(k)) for k in d2]}")
wt = json.load(open(f"{O}/walltimes.json"))
for a, d in wt.items():
    d = {int(k): v for k, v in d.items()}
    if 6 in d and 25 in d:
        print(f"{a}: {(d[25] - d[6]) / 19:.2f} s/step over steps 6-25")
ok = s1 and pp == "product" and op == "one-sided" and len(wins) == 2 and max(wins) < 0.02
print("VERDICT:", "PASS" if ok else "FAIL", "(config diff above must be reviewed by hand)")
