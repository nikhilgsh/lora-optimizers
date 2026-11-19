"""Run train_lora.py (argv from llm_argv.py) and timestamp each stdout line on arrival; report steady-state s/step
from the train_step events (--train_loss_every 10): (t(step 40) - t(step 20)) / 20, and the time to step 10."""
import json, subprocess, sys, time
arm, out = sys.argv[1], sys.argv[2]
argv = subprocess.check_output([sys.executable, "/mnt/home/nghosh/lora/.tmp_launch/stepcompile/llm_argv.py", "/tmp/x",
                                "1" if arm == "step_compile" else "0"], text=True).split()
argv = [a.strip("'") for a in argv] + ["--train_loss_every", "10"]
t0 = time.time()
p = subprocess.Popen([sys.executable, "train_lora.py"] + argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                     text=True, cwd="/mnt/home/nghosh/lora")
ts, first = {}, None
with open(f"/mnt/home/nghosh/lora/.tmp_launch/stepcompile/llm_{arm}.log", "w") as fh:
    for line in p.stdout:
        now = time.time() - t0
        fh.write(f"{now:9.2f} {line}")
        if line.startswith("{") and '"train_step"' in line:
            ts[json.loads(line)["step"]] = now
rc = p.wait()
rec = dict(arm=arm, rc=rc, t_step10=ts.get(10), t_step20=ts.get(20), t_step40=ts.get(40),
           s_per_step_20_40=(ts[40] - ts[20]) / 20 if 20 in ts and 40 in ts else None, argv=" ".join(argv))
print(json.dumps(rec))
open(out, "a").write(json.dumps(rec) + "\n")
