"""argv for train_lora.py reproducing logs/rebuttal_lin0_polora_llama32_openmath_r256 (task 1) at 40 steps, no
model compile, no eval, no checkpoints; prints one shell-quoted argv. Verified by re-parsing: every _cli_args field
equals the reparsed value except the listed overrides."""
import json, shlex, sys, argparse
from lora_playground.train import make_parser
src = "/mnt/home/nghosh/lora/logs/rebuttal_lin0_polora_llama32_openmath_r256/run_info/logs/log_1.out"
a = json.loads(open(src).readlines()[1])["_cli_args"]
over = dict(max_steps=40, eval_every=100000, optim_diagnostics_every=80, compile=False, checkpoint_dir=None,
            resume_from=None, lr_scheduler_type="constant", output_dir=sys.argv[1], step_compile=(sys.argv[2] == "1"))
p = make_parser()
argv = []
want = dict(a, **over)
for act in p._actions:
    d = act.dest
    if d not in want or not act.option_strings:
        continue
    v, dflt = want[d], act.default
    if v == dflt:
        continue
    opt = [o for o in act.option_strings if o.startswith("--") and not o.startswith("--no-")][0]
    if isinstance(act, argparse.BooleanOptionalAction):
        argv.append(opt if v else "--no-" + opt[2:])
    elif isinstance(act, argparse._StoreTrueAction):
        assert v is True, (d, v); argv.append(opt)
    elif isinstance(act, argparse._StoreFalseAction):
        assert v is False, (d, v); argv.append(opt)
    elif v is None:
        raise SystemExit(f"cannot pass None for {d} (default {dflt})")
    elif isinstance(v, list):
        argv += [opt] + [str(x) for x in v]
    else:
        argv += [opt, str(v)]
re = vars(p.parse_args(argv))
bad = {k: (want[k], re[k]) for k in want if k in re and re[k] != want[k] and str(re[k]) != str(want[k])}
missing = [k for k in a if k not in re]
assert not bad, bad
print(" ".join(shlex.quote(x) for x in argv))
print("missing_from_parser:", missing, file=sys.stderr)
