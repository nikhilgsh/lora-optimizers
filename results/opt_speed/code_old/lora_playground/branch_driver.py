"""In-process branched training from one trunk checkpoint.

A branch sweep (critical batch size by branched training, Merrill et al.,
arXiv 2505.23971: resume a trunk checkpoint at batch k x B and a retuned lr, train
a fixed token budget, compare held-out loss) used to start one
`train_lora.py --resume_from <trunk> --resume_override_lr` process per branch,
each paying a model load, a data setup and a torch.compile. This driver pays
them once per process and runs every branch it claims against the same
compiled model:

  setup (once)   train.py's own builders: resolve_device, load_datasets,
                 build_loaders, build_model; the trunk checkpoint is read into
                 host memory once (read_checkpoint(adapter_in_memory=True)).
  each branch    restore the RNG state the model build left (so the optimizer
                 is constructed under the same RNG state as in a fresh
                 process), build optimizer + scheduler at the branch lr
                 (build_optimizer_from_args / build_scheduler), apply a DEEP
                 COPY of the trunk (apply_checkpoint: adapter, stock optimizer
                 state, pair_state with PAIR_STATE_ALIASES, group_state,
                 scheduler), assert every restored tensor equals the trunk
                 (checkpoint_mismatches), override the lr exactly as
                 --resume_override_lr does (override_resumed_lr), reseed
                 seed + trunk_step and open a fresh train iterator (train.py's
                 non-replay resume rule), then train with grad accumulation
                 k x --grad_accum_steps (micro-batch shape unchanged, so the
                 compiled graph is reused) and evaluate with train.py's
                 `evaluate` on the same eval loader.

Each branch writes `<out_dir>/<name>.log` with the same JSON events a
train_lora.py branch writes (config, resume, resume_lr_override, train_step,
eval), so scripts/cbs2_readout.py reads it unchanged, and appends one line to
`<out_dir>/branch_results.jsonl`. Branches are claimed with
`mkdir <out_dir>/claims/<name>` so any number of driver processes (one per GPU,
on any number of allocations) can drain one task list.

The per-branch loop is train.py's core step (run_one_train_step, scheduler
step, train_step / eval events) without main()'s interleaved diagnostics; any
flag that would enable one of those is refused rather than silently ignored.
tests/test_branch_driver.py checks branches against separate train_lora.py
--resume_from processes.

Task file: one branch per line, either "K MULT" (cbs2 format; needs --base_lr
and --cbs_steps: lr = base_lr * sqrt(K) * MULT, branch steps = ceil(cbs_steps/K))
or a JSON object with "k" and any of "lr" | "mult", "steps", "name".
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import gc
import json
import math
import os
import shlex
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path

import torch
from transformers import set_seed

from .checkpoint import (
    apply_checkpoint,
    capture_rng_state,
    checkpoint_mismatches,
    read_checkpoint,
    restore_rng_state,
    tensor_fingerprint,
)
from .distributed import init_distributed
from .mfu import count_total_params, device_peak_tflops, flops_per_token_for_mode
from .run_schema import attempt_metadata
from .train import (
    _resume_lineage_event,
    build_config_event,
    build_loaders,
    build_model,
    build_optimizer_from_args,
    build_scheduler,
    check_single_pass,
    cuda_sync,
    evaluate,
    load_datasets,
    log_event,
    make_eval_payload,
    make_parser,
    override_resumed_lr,
    resolve_device,
    resolve_effective_optimizer,
)
from .training_kernel import run_one_train_step

RESULTS_FILE = "branch_results.jsonl"

# train.py flags whose non-default value enables behaviour this driver does not
# implement (loop diagnostics, probes, checkpoint I/O, other resume modes).
UNSUPPORTED_FLAGS = (
    "resume_from", "checkpoint_dir", "keep_checkpoints", "resume_debug_replay",
    "resume_replay_original_dataloader", "freeze_factorwise_slots", "global_batch_size",
    "wandb_project", "target_eval_loss", "profile_steps", "snapshot_steps", "merged_step_every",
    "loss_delta_probe_batches", "freeze_lora_A", "gauge_log_out", "optim_heldout_probe",
    "optim_small_slot_microbatch_probe", "weight_ema_betas", "bema", "save_adapter_steps",
    "save_final_adapter", "save_ema_adapter", "update_noise_draws", "product_line_out",
    "valley_probe_draws", "branch_curv_draws", "assumption_ema_mode", "assumption_probe_draws",
    "support_grad_microbatches", "activation_step_batches",
)


def make_driver_parser():
    p = make_parser()
    p.description = "In-process branched training from one trunk checkpoint (see module docstring)."
    g = p.add_argument_group("branch driver")
    g.add_argument("--trunk", required=True, help="Trunk checkpoint dir (ckpt_step<N>) or its parent.")
    g.add_argument("--tasks", required=True, help="Task file, one branch per line (see module docstring).")
    g.add_argument("--out_dir", required=True, help="Per-branch logs, branch_results.jsonl and claims/.")
    g.add_argument("--base_lr", type=str, default=None,
                   help="Trunk lr for 'K MULT' tasks, kept as typed (it appears in branch names).")
    g.add_argument("--cbs_steps", type=int, default=None,
                   help="Branch budget in trunk-batch steps: a k-branch trains ceil(cbs_steps / k) steps.")
    g.add_argument("--name_template", default="br_r{r}_lr{base_lr}_k{k}_m{mult}",
                   help="Branch name (log file stem, claim name); fields r, base_lr, k, mult.")
    g.add_argument("--claim", action=argparse.BooleanOptionalAction, default=True,
                   help="Claim each branch with mkdir <out_dir>/claims/<name> (skip claimed / done ones).")
    g.add_argument("--drain_max_sec", type=float, default=None,
                   help="Stop claiming new branches after this many seconds since process start.")
    return p


def check_supported(args, parser) -> None:
    bad = [f"--{k}" for k in UNSUPPORTED_FLAGS if getattr(args, k) != parser.get_default(k)]
    if bad:
        raise ValueError(f"branch_driver does not implement {bad}; run those through train_lora.py")
    if not args.resume_override_lr:
        raise ValueError("branch_driver needs --resume_override_lr: each branch sets its own lr on top of "
                         "the trunk state, as `train_lora.py --resume_from <trunk> --resume_override_lr` does")


def parse_tasks(path, args) -> list[dict]:
    tasks = []
    for raw in Path(path).read_text().splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("{"):
            d = json.loads(line)
        else:
            toks = line.split()
            d = {"k": int(toks[0]), "mult": toks[1] if len(toks) > 1 else "1"}
        k = int(d.get("k", 1))
        mult = str(d.get("mult", "1"))
        if "lr" in d:
            lr = float(d["lr"])
        else:
            if args.base_lr is None:
                raise ValueError(f"task {raw!r} gives no lr and --base_lr is unset")
            lr = float(args.base_lr) * k ** 0.5 * float(mult)
        if "steps" in d:
            steps = int(d["steps"])
        elif args.cbs_steps is not None:
            steps = -(-args.cbs_steps // k)
        else:
            raise ValueError(f"task {raw!r} gives no steps and --cbs_steps is unset")
        name = d.get("name") or args.name_template.format(r=args.lora_r, base_lr=args.base_lr, k=k, mult=mult)
        tasks.append({"name": name, "k": k, "mult": mult, "lr": lr, "steps": steps})
    names = [t["name"] for t in tasks]
    if len(set(names)) != len(names):
        raise ValueError("duplicate branch names in the task file")
    return tasks


# --------------------------------------------------------------------------- claims
def _me() -> tuple[str, str, int]:
    return os.environ.get("SLURM_JOB_ID") or "local", socket.gethostname(), os.getpid()


def _owner_alive(job: str, host: str, pid: int) -> bool:
    if job == "local" or job == _me()[0]:
        if host != socket.gethostname():
            return True                      # cannot see another host's pids: assume alive
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
    r = subprocess.run(["squeue", "-h", "-j", job], capture_output=True, text=True)
    return bool(r.stdout.strip())


def claim(out_dir: Path, name: str) -> bool:
    d = out_dir / "claims" / name
    d.parent.mkdir(parents=True, exist_ok=True)
    job, host, pid = _me()
    try:
        d.mkdir()
    except FileExistsError:
        if (d / "done").exists():
            return False
        for _ in range(10):                 # claimant may be mid-write
            if (d / "job").exists():
                break
            time.sleep(1)
        try:
            o_job, o_host, o_pid = (d / "job").read_text().split()
            alive = _owner_alive(o_job, o_host, int(o_pid))
        except (OSError, ValueError):
            alive = False
        if alive:
            return False
        print(f"# {name}: stale claim ({(d / 'job').read_text().strip() if (d / 'job').exists() else '?'}), "
              "taking over", file=sys.stderr, flush=True)
    (d / "job").write_text(f"{job} {host} {pid}\n")
    return True


def release(out_dir: Path, name: str) -> None:
    import shutil
    shutil.rmtree(out_dir / "claims" / name, ignore_errors=True)


# --------------------------------------------------------------------------- driver
class BranchDriver:
    """Holds the once-per-process state; `run_branch` runs one branch against it."""

    def __init__(self, args):
        t0 = time.perf_counter()
        self.args = args
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        set_seed(args.seed)
        _, world_size, local_rank = init_distributed()
        if world_size != 1:
            raise ValueError("branch_driver is single-process; run one driver per GPU")
        if args.debug_higham_residual:
            from lora_playground import utils as _utils
            _utils.HIGHAM_DEBUG["enabled"] = True
        self.device, self.use_bf16, dtype = resolve_device(args, 1, local_rank)
        tokenizer, self.train_dataset, self.eval_dataset, self.docs_per_slot_mean = load_datasets(args)
        self.train_loader, self.eval_loader, _ = build_loaders(
            args, self.train_dataset, self.eval_dataset, tokenizer,
            device=self.device, use_bf16=self.use_bf16, world_size=1, rank=0)
        t_data = time.perf_counter()
        self.peft, self.parsed_target_modules, self.svd_rank = build_model(
            args, device=self.device, dtype=dtype, world_size=1, local_rank=local_rank)
        self.bare_model, self.model = self.peft.bare_model, self.peft.train_model
        self.effective_optimizer, self.rank_constraint = resolve_effective_optimizer(args)
        # RNG state at the point train.py builds its optimizer; restored before every branch's build.
        self.rng_at_optimizer_build = capture_rng_state()
        t_model = time.perf_counter()
        self.trunk = read_checkpoint(args.trunk, adapter_in_memory=True)
        if self.trunk is None:
            raise FileNotFoundError(f"no usable checkpoint at {args.trunk}")
        self._check_trunk_optimizer()
        self.trunk_fingerprint = self._fingerprint()
        self.mfu_n_params = count_total_params(self.bare_model)
        self.mfu_peak_tflops = device_peak_tflops() if self.device.type == "cuda" else None
        self.mfu_fpt = flops_per_token_for_mode(args.training_mode, args.gradient_checkpointing)
        t1 = time.perf_counter()
        self.setup = {"data_sec": t_data - t0, "model_sec": t_model - t_data, "trunk_read_sec": t1 - t_model,
                      "setup_sec": t1 - t0}
        self.n_branches = 0

    def _check_trunk_optimizer(self):
        cmd = ((self.trunk["meta"].get("cfg_snapshot") or {}).get("command")) or ""
        toks = shlex.split(cmd)
        if "--optimizer" in toks:
            trunk_opt = toks[toks.index("--optimizer") + 1]
            if trunk_opt != self.args.optimizer:
                raise ValueError(f"trunk was trained with --optimizer {trunk_opt}, driver has {self.args.optimizer}")

    def _fingerprint(self):
        return str(tensor_fingerprint(self.trunk["payload"]) + tensor_fingerprint(self.trunk["adapter"]))

    def run_branch(self, task: dict, out_dir: Path) -> dict:
        args, device = self.args, self.device
        trunk_step = int(self.trunk["meta"]["step"])
        bargs = copy.copy(args)
        bargs.lr = task["lr"]
        bargs.grad_accum_steps = args.grad_accum_steps * task["k"]
        bargs.max_steps = trunk_step + task["steps"]
        bargs.resume_from = str(self.trunk["ckpt_dir"])
        check_single_pass(bargs, self.train_dataset, 1, self.docs_per_slot_mean)
        if self.n_branches and self._fingerprint() != self.trunk_fingerprint:
            raise RuntimeError("the in-memory trunk checkpoint changed since it was read")
        t_start = time.perf_counter()
        optimizer = scheduler = train_iter = None
        try:
            for p in self.bare_model.parameters():
                p.grad = None
            restore_rng_state(self.rng_at_optimizer_build)
            optimizer, svd_niter = build_optimizer_from_args(
                bargs, self.bare_model, self.effective_optimizer, self.peft.dense_targets, self.svd_rank)
            scheduler = build_scheduler(bargs, optimizer)
            attempt = attempt_metadata(attempt_id=f"local-{uuid.uuid4().hex}",
                                       checkpoint_identity=f"branch:{out_dir.resolve()}/{task['name']}")
            cfg = build_config_event(
                bargs, attempt=attempt, optimizer=optimizer, effective_optimizer=self.effective_optimizer,
                rank_constraint=self.rank_constraint, device=device, use_bf16=self.use_bf16,
                train_dataset=self.train_dataset, eval_dataset=self.eval_dataset, bare_model=self.bare_model,
                liger_applied=self.peft.liger_applied, dense_targets=self.peft.dense_targets,
                ucv_target_names=self.peft.ucv_target_names, parsed_target_modules=self.parsed_target_modules,
                svd_rank=self.svd_rank, svd_niter=svd_niter, world_size=1,
                docs_per_slot_mean=self.docs_per_slot_mean)
            cfg["branch"] = {**task, "trunk": str(self.trunk["ckpt_dir"]), "trunk_step": trunk_step,
                             "branch_index_in_process": self.n_branches, "driver": "lora_playground.branch_driver"}
            log_event(cfg)
            resume_state = apply_checkpoint(copy.deepcopy(self.trunk), bare_model=self.bare_model,
                                            optimizer=optimizer, scheduler=scheduler)
            bad = checkpoint_mismatches(self.trunk, bare_model=self.bare_model, optimizer=optimizer)
            if bad:
                raise RuntimeError(f"restored state differs from the trunk in {len(bad)} tensors: {bad[:5]}")
            log_event(_resume_lineage_event(attempt, resume_state, allow_checkpoint_fork=True))
            checkpoint_lrs = override_resumed_lr(optimizer, scheduler, bargs.lr)
            log_event({"event": "resume_lr_override", "step": trunk_step,
                       "checkpoint_lrs": checkpoint_lrs, "lr": bargs.lr})
            set_seed(args.seed + trunk_step)
            train_iter = iter(self.train_loader)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            restore_sec = time.perf_counter() - t_start

            start_step, start_tokens = trunk_step + 1, resume_state["total_tokens"]
            total_tokens, eval_elapsed, window_loss_sum, window_tokens = start_tokens, 0.0, 0.0, 0
            result = {"final_eval_loss": None, "eval_step": None, "aborted": None}
            first_step_sec = None
            cuda_sync()
            start = time.perf_counter()
            self.model.train()
            for step in range(start_step, bargs.max_steps + 1):
                step_loss, step_tokens, train_iter, norm_stats = run_one_train_step(
                    self.model, optimizer, train_iter, self.train_loader,
                    grad_accum_steps=bargs.grad_accum_steps, max_grad_norm=args.max_grad_norm, device=device)
                scheduler.step()
                if first_step_sec is None:
                    cuda_sync()
                    first_step_sec = time.perf_counter() - start
                _rb = getattr(optimizer, "_last_rebalance", None)
                if _rb is not None and _rb.get("step") == step:
                    log_event({"event": "rebalance", **_rb})
                _ss = getattr(optimizer, "_last_step_schedule", None)
                if _ss is not None and _ss.get("step") == step and step % 100 == 0:
                    log_event({"event": "step_schedule", **_ss})
                total_tokens += step_tokens
                window_loss_sum += step_loss
                window_tokens += step_tokens
                if args.train_loss_every > 0 and step % args.train_loss_every == 0:
                    log_event({"event": "train_step", "step": step,
                               "train_loss": window_loss_sum / max(window_tokens, 1),
                               "tokens": total_tokens, "lr": scheduler.get_last_lr()[0]})
                    if norm_stats:
                        log_event({"event": "train_norms", "step": step, **norm_stats})
                    window_loss_sum, window_tokens = 0.0, 0
                if step % args.eval_every == 0 or step == bargs.max_steps:
                    cuda_sync()
                    train_elapsed = time.perf_counter() - start - eval_elapsed
                    eval_start = time.perf_counter()
                    eval_loss = evaluate(self.model, self.eval_loader, device)
                    cuda_sync()
                    eval_sec = time.perf_counter() - eval_start
                    eval_elapsed += eval_sec
                    log_event(make_eval_payload(
                        step=step, start_step=start_step, step_loss=step_loss, step_tokens=step_tokens,
                        eval_loss=eval_loss, total_tokens=total_tokens, start_tokens=start_tokens,
                        train_elapsed=train_elapsed, eval_sec=eval_sec, resume_segment=resume_state["resume_segment"] + 1,
                        lr=scheduler.get_last_lr()[0], device=device, mfu_n_params=self.mfu_n_params,
                        mfu_peak_tflops=self.mfu_peak_tflops, mfu_flops_per_token_per_param=self.mfu_fpt))
                    result.update(final_eval_loss=eval_loss, eval_step=step)
                    if args.abort_on_nan_eval and not math.isfinite(eval_loss):
                        log_event({"event": "abort_on_nan_eval", "step": step, "eval_loss": eval_loss})
                        result["aborted"] = "nan_eval"
                        break
                    if (args.abort_on_eval_loss_above is not None and math.isfinite(eval_loss)
                            and eval_loss > args.abort_on_eval_loss_above):
                        log_event({"event": "abort_on_eval_loss_above", "step": step, "eval_loss": eval_loss,
                                   "threshold": args.abort_on_eval_loss_above})
                        result["aborted"] = "eval_loss_above"
                        break
            cuda_sync()
            wall = time.perf_counter() - t_start
            result.update(
                name=task["name"], k=task["k"], mult=task["mult"], lr=bargs.lr,
                grad_accum_steps=bargs.grad_accum_steps, batch_size=args.batch_size,
                start_step=start_step, max_steps=bargs.max_steps, trunk=str(self.trunk["ckpt_dir"]),
                branch_index_in_process=self.n_branches, restore_sec=restore_sec, first_step_sec=first_step_sec,
                train_sec=time.perf_counter() - start - eval_elapsed, eval_sec=eval_elapsed, wall_sec=wall,
                peak_memory_mb=(torch.cuda.max_memory_allocated() / 1024**2 if device.type == "cuda" else None),
                gpu=(torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"),
                job=_me()[0], host=socket.gethostname(), pid=os.getpid())
            return result
        finally:
            if optimizer is not None and hasattr(optimizer, "remove_hooks"):
                optimizer.remove_hooks()
            del optimizer, scheduler, train_iter
            for p in self.bare_model.parameters():
                p.grad = None
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            self.n_branches += 1


def main(argv=None):
    parser = make_driver_parser()
    args = parser.parse_args(argv)
    if args.lowrank_rank is None:        # train.py resolves k = r the same way
        args.lowrank_rank = args.lora_r
    check_supported(args, parser)
    tasks = parse_tasks(args.tasks, args)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_proc = time.perf_counter()
    drv = None
    for task in tasks:
        if args.drain_max_sec is not None and time.perf_counter() - t_proc > args.drain_max_sec:
            print(f"# drain time cap {args.drain_max_sec}s reached", file=sys.stderr, flush=True)
            break
        if (out_dir / "claims" / task["name"] / "done").exists():
            continue
        if args.claim and not claim(out_dir, task["name"]):
            continue
        if drv is None:                  # set up only once something is claimed
            drv = BranchDriver(args)
            print(json.dumps({"event": "branch_driver_setup", "job": _me()[0], "host": socket.gethostname(),
                              "pid": os.getpid(), "trunk": str(drv.trunk["ckpt_dir"]), **drv.setup}),
                  file=sys.stderr, flush=True)
        log_path = out_dir / f"{task['name']}.log"
        try:
            with open(log_path, "w") as fh, contextlib.redirect_stdout(fh):
                res = drv.run_branch(task, out_dir)
        except BaseException:
            if args.claim:
                release(out_dir, task["name"])
            raise
        res["setup"] = drv.setup if res["branch_index_in_process"] == 0 else None
        with open(out_dir / RESULTS_FILE, "a") as fh:
            fh.write(json.dumps(res, sort_keys=True) + "\n")
        if args.claim:
            (out_dir / "claims" / task["name"] / "done").write_text(f"{_me()[0]} {socket.gethostname()} "
                                                                   f"{time.strftime('%Y-%m-%dT%H:%M:%S')}\n")
        print(f"# {task['name']}: eval_loss {res['final_eval_loss']} wall {res['wall_sec']:.1f}s "
              f"(restore {res['restore_sec']:.1f}s, first step {res['first_step_sec']:.1f}s)",
              file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
