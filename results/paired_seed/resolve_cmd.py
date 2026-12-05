"""Resolve a seed-1 command from a long_pair checkpoint meta.json: drop checkpoint/resume flags, set --seed."""
import json, shlex, sys
meta, seed = sys.argv[1], sys.argv[2]
cmd = shlex.split(json.load(open(meta))["cfg_snapshot"]["command"])
assert cmd[0] == "train_lora.py", cmd[0]
cmd = cmd[1:]
drop = {"--checkpoint_dir", "--resume_from", "--checkpoint_keep_last", "--checkpoint_every", "--checkpoint_keep_fracs",
        "--halt_after_step", "--save_adapter_steps", "--save_adapter_dir"}
out, i, nseed = [], 0, 0
while i < len(cmd):
    if cmd[i] in drop:
        assert i + 1 < len(cmd) and not cmd[i + 1].startswith("--"), cmd[i]
        i += 2; continue
    if cmd[i] == "--seed":
        out += ["--seed", seed]; i += 2; nseed += 1; continue
    out.append(cmd[i]); i += 1
assert nseed == 1, f"--seed occurs {nseed} times"
assert not any(x.startswith("--checkpoint") or x.startswith("--resume") for x in out), out
print(" ".join(shlex.quote(x) for x in out))
