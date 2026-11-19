"""Render the wrapper's train_lora.py argv for a task line (python shimmed to print argv), parse it with
train.make_parser(), and diff the parsed namespace against the reference run's config `_cli_args`.

usage: python .tmp_launch/mfro_llm/argv_diff.py <reference log_0.out> <tasks file> [task index]
"""
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile

from lora_playground.train import make_parser

ref_log, tasks_file = sys.argv[1], sys.argv[2]
idx = int(sys.argv[3]) if len(sys.argv) > 3 else 0
ref = next(json.loads(l) for l in open(ref_log) if l.startswith("{") and '"event": "config"' in l)["_cli_args"]

line = [l for l in open(tasks_file) if l.strip()][idx]
# drop the log-rotation prefix and the redirects; keep the env assignments and the wrapper call
cmd = line.split("fi; done; ", 1)[1] if line.startswith("for f in") else line
cmd = re.sub(r"\s>\s.*$", "", cmd.strip())
with tempfile.TemporaryDirectory() as d:
    shim = os.path.join(d, "python")
    with open(shim, "w") as f:
        f.write('#!/bin/bash\nfor a in "$@"; do printf "%s\\0" "$a"; done\n')
    os.chmod(shim, 0o755)
    out = subprocess.run(["bash", "-c", cmd], env={**os.environ, "PATH": d + ":" + os.environ["PATH"]},
                         capture_output=True, check=True).stdout.decode()
argv = out.split("\0")[:-1]
assert argv[0] == "train_lora.py", argv[:3]
print("argv:", " ".join(shlex.quote(a) for a in argv[1:]))
new = vars(make_parser().parse_args(argv[1:]))
print("\nkey | reference | new")
for k in sorted(set(ref) | set(new)):
    a, b = ref.get(k, "<absent>"), new.get(k, "<absent>")
    if a != b:
        print(f"{k} | {a!r} | {b!r}")
