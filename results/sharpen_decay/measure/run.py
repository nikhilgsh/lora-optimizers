"""[sharpen_decay/measure/run.py] Shape of the curvature change through the lr decay (B16 lr-0.12 pair, steps 2000..9000).

Operator: the TRUE HESSIAN H (not Gauss-Newton) of the token-mean cross entropy on a fixed set of 16 training-split
packed rows, w.r.t. the merged weights W = W0 + B A of all 112 adapted modules (d = 973 M), built exactly as
results/t_vs_gn/sharp_merged.py builds it (its loader, contexts, forward; fp32 storage, TF32 matmuls). Set A = the
first 16 rows of the train split shuffled with seed 20261129, set B = the next 16 (disjoint). Same rows, start vector
and probes for every (arm, step).

Task kinds (one GPU each; claimed through O_EXCL lock files so the workers of one allocation share one queue):
  lzA / lzB : Lanczos with full reorthogonalisation (lanczos_fp16basis below) for --lz_m steps on set A / B, start
              rademacher(d, 0) (the start of sharp_merged.py). Top-k Ritz values, Lanczos residuals beta_last |s_m,i|,
              TRUE residuals |H y - theta y| for i in --check_idx, and the k Ritz vectors written to ceph as a
              (k, d) float16 .npy of sqrt(d) * y_i. Its tridiagonal is also SLQ probe "lz" (Gauss rule of the start
              vector; zᵀHz = d * alpha_0).  lzB only at --b_step (split-half floor).
  slqP      : SLQ probe P: nlalib.lanczos_lowmem from rademacher(d, 1000 + P) (sharp_merged.py's Hutchinson probes),
              --slq_m steps, set A; zᵀHz = d * alpha_0.
Why a custom Lanczos: the approved allocation (2 GPUs, 128 GB host) cannot hold two fp32 host bases (3.9 GB a row).
The basis is stored as float16 of sqrt(d) q_j (entries O(1), relative rounding 5e-4), its first rows on the GPU and the
rest on the host; the recurrence vectors (q, q_prev, w) stay fp32 and every reduction accumulates in fp64.
Points: raw2000 = long_pair/<arm>/ckpt_step2000 (the continuations resume from it); 3000..9000 =
sharpen_decay/<arm>/adapters/adapter_step*.safetensors (used once complete).
usage: python run.py worker --gpu_tag <i> --deadline <epoch s>  |  python run.py list
"""
import argparse
import importlib.util
import json
import math
import os
import socket
import time

import numpy as np
import torch
from scipy.linalg import eigh_tridiagonal
from transformers import AutoModelForCausalLM

# sharp_merged.py is a results script, not a package module: load it by path to reuse its loader/contexts/forward
_spec = importlib.util.spec_from_file_location("sharp_merged", "/mnt/home/nghosh/lora/results/t_vs_gn/sharp_merged.py")
sm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sm)
from nlalib.curvature import curvature_operator  # noqa: E402
from nlalib.lanczos import dot64, lanczos_lowmem, ritz_top  # noqa: E402
from nlalib.slq import rademacher  # noqa: E402

CK = "/mnt/ceph/users/nghosh/lora_ckpt"
ARMS = {"cand": "lin_cand_lr0.12", "l1": "lin_cand_l1_lr0.12"}
STEPS_RAW = (2000,)
STEPS_AD = (3000, 4500, 6000, 7500, 9000)
M = "/mnt/home/nghosh/lora/results/sharpen_decay/measure"
OUT = f"{M}/units"
LOCK = f"{M}/locks"
CEPH = f"{CK}/sharpen_decay/measure"
LOGS = "/mnt/home/nghosh/lora/results/sharpen_decay"
JOB = os.environ.get("SLURM_JOB_ID", "nojob")


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


# ----------------------------------------------------------------------------------------------------------- queue
def tasks(a):
    """Priority order: every Lanczos task (decay steps in order, then 2000), then the SLQ probes step by step."""
    out = []
    for s in list(STEPS_AD) + [2000]:
        for arm in ARMS:
            out.append((arm, s, "lzA"))
            if s == a.b_step:
                out.append((arm, s, "lzB"))
    for s in [2000] + list(STEPS_AD):
        for arm in ARMS:
            out += [(arm, s, f"slq{p}") for p in range(a.n_probes)]
    return out


def name(t):
    return f"{t[0]}_{t[1]}_{t[2]}"


def done(t):
    return os.path.exists(f"{OUT}/{name(t)}.json")


def adapter_path(arm, s):
    return f"{CK}/sharpen_decay/{ARMS[arm]}/adapters/adapter_step{s}.safetensors"


def available(t):
    arm, s, _ = t
    if s in STEPS_RAW:
        return True
    p = adapter_path(arm, s)
    # save_file writes in place (no rename): complete once unchanged for 2 min and the header lists all 224 factors
    if not os.path.exists(p) or time.time() - os.path.getmtime(p) < 120:
        return False
    try:
        from safetensors import safe_open
        with safe_open(p, "pt") as f:
            return len(list(f.keys())) == 224
    except Exception:
        return False


def live_claim(path):
    """A claim or slot lock counts only if this allocation wrote it (a timed-out allocation leaves stale ones)."""
    try:
        with open(path) as fh:
            return fh.read().split()[0] == JOB
    except (FileNotFoundError, IndexError):
        return False


def claim(path):
    if os.path.exists(path) and not live_claim(path):
        try:
            os.replace(path, path + f".stale{time.time():.0f}")
        except FileNotFoundError:
            pass
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, f"{JOB} {socket.gethostname()} {os.getpid()} {time.time()}\n".encode())
    os.close(fd)
    return True


# --------------------------------------------------------------------------------------------------------- Lanczos
class Fp16Basis:
    """Rows sqrt(d) q_j in float16: the first n_gpu on the GPU, the rest on the host (pageable). Products with the
    basis run on the GPU in column chunks with fp64 accumulation."""

    def __init__(self, m, d, n_gpu, dev, chunk=1 << 24):
        self.d, self.dev, self.chunk, self.k = d, dev, chunk, 0
        self.s = math.sqrt(d)
        self.ng = min(m, n_gpu)
        self.G = torch.empty(self.ng, d, dtype=torch.float16, device=dev)
        self.H = torch.empty(m - self.ng, d, dtype=torch.float16) if m > self.ng else None

    def append(self, q):
        x = q * self.s
        amax = x.abs().max().item()
        assert amax < 6e4, f"basis row overflows float16: max |sqrt(d) q| = {amax}"
        if self.k < self.ng:
            self.G[self.k].copy_(x)
        else:
            self.H[self.k - self.ng].copy_(x.cpu())
        self.k += 1
        return amax

    def _blocks(self, a, b):
        """[(rows on dev, offset)] for columns a:b of every stored row."""
        out = []
        kg = min(self.k, self.ng)
        if kg:
            out.append((self.G[:kg, a:b], 0))
        if self.k > self.ng:
            out.append((self.H[:self.k - self.ng, a:b].to(self.dev, non_blocking=False), self.ng))
        return out

    def coef(self, w):
        """c_j = q_jᵀ w (fp64)."""
        c = torch.zeros(self.k, dtype=torch.float64, device=self.dev)
        for a in range(0, self.d, self.chunk):
            b = min(self.d, a + self.chunk)
            wa = w[a:b].double()
            for blk, o in self._blocks(a, b):
                c[o:o + blk.shape[0]] += blk.double() @ wa
        return c / self.s

    def sub(self, w, c):
        """w -= sum_j c_j q_j."""
        cf = (c / self.s).float()
        for a in range(0, self.d, self.chunk):
            b = min(self.d, a + self.chunk)
            for blk, o in self._blocks(a, b):
                w[a:b] -= blk.float().T @ cf[o:o + blk.shape[0]]

    def combine(self, C):
        """Y = Cᵀ Q for C (k_basis, n) -> generator over column chunks of (n, chunk) fp32 on dev."""
        Ct = torch.as_tensor(np.ascontiguousarray(C.T), dtype=torch.float32, device=self.dev) / self.s
        for a in range(0, self.d, self.chunk):
            b = min(self.d, a + self.chunk)
            y = torch.zeros(Ct.shape[0], b - a, dtype=torch.float32, device=self.dev)
            for blk, o in self._blocks(a, b):
                y += Ct[:, o:o + blk.shape[0]] @ blk.float()
            yield a, b, y


def lanczos_fp16basis(product, v0, m, n_gpu, dev):
    """Lanczos with full reorthogonalisation (classical Gram-Schmidt, repeated once when the norm drops below
    0.7 x, as nlalib.lanczos_full) against an Fp16Basis. Recurrence vectors fp32 on dev, reductions fp64."""
    d = v0.numel()
    Q = Fp16Basis(m, d, n_gpu, dev)
    q = v0.to(dev, torch.float32)
    q /= math.sqrt(dot64(q, q))
    qprev, bprev = None, 0.
    alpha, beta, amax = [], [], 0.
    t = time.time()
    for j in range(m):
        amax = max(amax, Q.append(q))
        w = product(q).clone()
        a = dot64(q, w)
        alpha.append(a)
        w -= a * q
        if qprev is not None:
            w -= bprev * qprev
        b0 = math.sqrt(dot64(w, w))
        b = b0
        for _ in range(2):
            Q.sub(w, Q.coef(w))
            b = math.sqrt(dot64(w, w))
            if b > 0.7 * b0:
                break
            b0 = b
        if (j + 1) % 4 == 0 or j < 2:
            log(f"  lanczos step {j + 1}/{m}: alpha {a:.6f} beta {b:.6f} ({(time.time() - t) / (j + 1):.2f} s/step)")
        if j + 1 == m or b < 1e-10 * max(abs(x) for x in alpha):
            break
        beta.append(b)
        qprev, bprev = q, b
        q = w / b
        del w
    return dict(alpha=np.asarray(alpha), beta=np.asarray(beta), beta_last=b, Q=Q, basis_absmax=amax,
                seconds=time.time() - t)


# ---------------------------------------------------------------------------------------------------------- worker
def load_factors(arm, s):
    if s in STEPS_RAW:
        fac, step, _ = sm.ckpt_factors(f"{CK}/long_pair/{ARMS[arm]}/ckpt_step{s}")
        assert step == s, (step, s)
        return fac, dict(source=f"long_pair/{ARMS[arm]}/ckpt_step{s}", step=step)
    return sm.iter_factors(adapter_path(arm, s)), dict(source=adapter_path(arm, s), step=s)


class Worker:
    def __init__(self, a):
        self.a = a
        self.dev = torch.device("cuda")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        t0 = time.time()
        self.model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32,
                                                          attn_implementation="sdpa").to(self.dev).eval()
        self.mods = dict(self.model.named_modules())
        self.names = [sm.mod_name(L, m) for L in range(16) for m in sm.ALL]
        self.W0 = {n: self.mods[n].weight.detach().clone().cpu() for n in self.names}
        self.sets = sm.contexts(a.data_dir, 16, a.data_seed, 0, self.dev)
        self.cur = None
        log(f"worker {a.gpu_tag} ready on {socket.gethostname()} {torch.cuda.get_device_name()}: sets "
            f"{[s['n_tok'] for s in self.sets]} supervised tokens ({time.time() - t0:.0f} s)")

    def merge(self, arm, s):
        if self.cur == (arm, s):
            return self.prov
        fac, self.prov = load_factors(arm, s)
        assert len(fac) == 112 and set(fac) == set(self.names), (len(fac), sorted(set(self.names) - set(fac))[:3])
        with torch.no_grad():
            for n in self.names:
                B, A = fac[n]
                self.mods[n].weight.data.copy_(self.W0[n].to(self.dev)).add_(B.to(self.dev) @ A.to(self.dev))
        self.cur = (arm, s)
        return self.prov

    def op(self, si):
        st = self.sets[si]
        o = curvature_operator("hessian", self.model, st["x"], st["y"], chunk=1, autocast=None,
                               params=[n + ".weight" for n in self.names], forward=sm.forward, mask=st["mask"])
        o.slots = None
        return o

    def run(self, t):
        arm, s, kind = t
        a, dev = self.a, self.dev
        tu = time.time()
        prov = self.merge(arm, s)
        si = 1 if kind == "lzB" else 0
        op = self.op(si)
        d = op.d
        prod = lambda q: op.matvec_into_grad(q)   # noqa: E731  (a view of the .grad buffer: callers clone)
        res = dict(arm=arm, run=ARMS[arm], step=s, kind=kind, set="AB"[si], rows=self.sets[si]["rows"],
                   n_tok=self.sets[si]["n_tok"], d=d, provenance=prov, operator="hessian (true, not GN)", tf32=True,
                   data_seed=a.data_seed, host=socket.gethostname(), job=JOB, gpu=torch.cuda.get_device_name())
        if kind.startswith("lz"):
            torch.cuda.empty_cache()
            if a.gpu_rows < 0:          # rows that fit beside the HVP peak: probe one product, read the free memory
                torch.cuda.reset_peak_memory_stats()
                prod(rademacher(d, 0, dev, torch.float32))
                peak = torch.cuda.max_memory_allocated()
                tot = torch.cuda.get_device_properties(0).total_memory
                n_gpu = max(0, int((tot - peak - 3 * 4 * d - (6 << 30)) // (2 * d)))
                res["hvp_peak_gib"] = peak / 2**30
            else:
                n_gpu = a.gpu_rows
            res["basis_rows_on_gpu"] = n_gpu
            log(f"{name(t)}: {n_gpu} basis rows on the GPU, {max(0, a.lz_m - n_gpu)} on the host")
            lz = lanczos_fp16basis(prod, rademacher(d, 0, dev, torch.float32), a.lz_m, n_gpu, dev)
            al, be, Q = lz["alpha"], lz["beta"], lz["Q"]
            th, W, resid = ritz_top(al, be, a.k, lz["beta_last"])
            th_all, U = eigh_tridiagonal(al, be[:len(al) - 1])
            th_m4 = np.sort(eigh_tridiagonal(al[:len(al) - 4], be[:len(al) - 5])[0])[::-1][:a.k]
            res.update(lz_m=len(al), ritz=th.tolist(), resid=resid.tolist(), rel_resid=(resid / np.abs(th)).tolist(),
                       ritz_at_m_minus_4=th_m4.tolist(), alpha=al.tolist(), beta=be.tolist(),
                       beta_last=float(lz["beta_last"]), basis_absmax=lz["basis_absmax"],
                       lanczos_seconds=lz["seconds"], quad=float(d) * float(al[0]), slq_nodes=th_all.tolist(),
                       slq_weights=(U[0] ** 2).tolist())
            log(f"{name(t)}: ritz {np.array2string(th, precision=4)}; lanczos rel resid max "
                f"{np.max(resid / np.abs(th)):.2e}; {lz['seconds']:.0f} s")
            # Ritz vectors -> ceph, (k, d) float16 of sqrt(d) y_i, streamed by column chunk
            os.makedirs(f"{CEPH}/{arm}", exist_ok=True)
            vp = f"{CEPH}/{arm}/ritzvec_{s}_{kind}.npy"
            Y = np.lib.format.open_memmap(vp + ".tmp.npy", mode="w+", dtype=np.float16, shape=(a.k, d))
            nrm = torch.zeros(a.k, dtype=torch.float64, device=dev)
            t1 = time.time()
            for c0, c1, y in Q.combine(W):
                nrm += (y.double() ** 2).sum(1)
                Y[:, c0:c1] = (y * math.sqrt(d)).half().cpu().numpy()
            Y.flush()
            del Y
            os.replace(vp + ".tmp.npy", vp)
            res.update(ritz_vectors=vp, ritz_vectors_layout="(k, d) float16 of sqrt(d) * y_i",
                       ritz_vector_norms=nrm.sqrt().tolist(), ritz_write_seconds=time.time() - t1)
            # true residuals |H y - theta y| / |theta| for a few Ritz vectors (fp32 y from the basis)
            tr = {}
            for i in a.check_idx:
                i0 = i - 1
                if i0 >= len(th):
                    continue
                y = torch.empty(d, dtype=torch.float32, device=dev)
                for c0, c1, yc in Q.combine(W[:, i0:i0 + 1]):
                    y[c0:c1] = yc[0]
                y /= math.sqrt(dot64(y, y))
                hy = prod(y).clone()
                ray = dot64(y, hy)
                hy -= th[i0] * y
                tr[str(i)] = dict(theta=float(th[i0]), rayleigh=ray, true_rel_resid=math.sqrt(dot64(hy, hy)) / abs(th[i0]))
                del y, hy
            res["true_resid"] = tr
            log(f"{name(t)}: true residuals {tr}")
            del Q, lz
        else:
            p = int(kind[3:])
            z = rademacher(d, 1000 + p, dev, torch.float32)
            lz = lanczos_lowmem(lambda j, q: prod(q), z, a.slq_m, log=log, log_every=5)
            al, be = lz["alpha"], lz["beta"]
            nodes, U = eigh_tridiagonal(al, be[:len(al) - 1])
            res.update(probe=p, probe_seed=1000 + p, slq_m=len(al), alpha=al.tolist(), beta=be.tolist(),
                       quad=float(d) * float(al[0]), slq_nodes=nodes.tolist(), slq_weights=(U[0] ** 2).tolist(),
                       lanczos_seconds=lz["seconds"])
            log(f"{name(t)}: zHz {res['quad']:.6g}, top node {nodes.max():.5g}")
            del z
        del op
        torch.cuda.empty_cache()
        res["seconds"] = time.time() - tu
        js = json.dumps(res, indent=1)
        for dd in (OUT, f"{CEPH}/{arm}/units"):
            os.makedirs(dd, exist_ok=True)
            with open(f"{dd}/{name(t)}.json.tmp", "w") as fh:
                fh.write(js)
            os.replace(f"{dd}/{name(t)}.json.tmp", f"{dd}/{name(t)}.json")
        log(f"DONE {name(t)} in {res['seconds']:.0f} s")


def logs_stale(minutes):
    return all(time.time() - os.path.getmtime(f"{LOGS}/{r}.out") > 60 * minutes for r in ARMS.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("worker", "list"))
    ap.add_argument("--gpu_tag", default="0")
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    ap.add_argument("--data_dir", default="/mnt/home/nghosh/lora/data/openmath_instruct_2_2m_packed_seq2048_llama32")
    ap.add_argument("--data_seed", type=int, default=20261129)
    ap.add_argument("--lz_m", type=int, default=32)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--gpu_rows", type=int, default=-1, help="basis rows on the GPU (-1: as many as fit)")
    ap.add_argument("--check_idx", default="1,10,20")
    ap.add_argument("--b_step", type=int, default=6000)
    ap.add_argument("--n_probes", type=int, default=3)
    ap.add_argument("--slq_m", type=int, default=20)
    ap.add_argument("--lz_slots", type=int, default=1)
    ap.add_argument("--deadline", type=float, default=0, help="epoch s: claim nothing that could run past it")
    ap.add_argument("--only", default=None, help="comma list of task names (smoke)")
    a = ap.parse_args()
    a.check_idx = [int(x) for x in a.check_idx.split(",") if x]
    os.makedirs(LOCK, exist_ok=True)
    T = tasks(a)
    if a.only:
        T = [t for t in T if name(t) in a.only.split(",")]
    if a.mode == "list":
        for t in T:
            print(name(t), "done" if done(t) else ("avail" if available(t) else "wait"))
        return
    w = Worker(a)
    idle_since = time.time()
    while True:
        todo = [t for t in T if not done(t)]
        if not todo:
            log("all tasks done")
            return
        ran = False
        for t in todo:
            if live_claim(f"{LOCK}/{name(t)}.claim") or not available(t):
                continue
            need = 22 * 60 if t[2].startswith("lz") else 10 * 60
            if a.deadline and time.time() + need > a.deadline:
                continue
            slot = None
            if t[2].startswith("lz"):        # host RAM: one fp16 host basis (~50 GB) at a time in 128 GB
                slot = next((p for p in (f"{LOCK}/lzslot{i}.lock" for i in range(a.lz_slots)) if claim(p)), None)
                if slot is None:
                    continue
            if not claim(f"{LOCK}/{name(t)}.claim"):
                if slot:
                    os.unlink(slot)
                continue
            try:
                w.run(t)
            finally:
                if slot:
                    os.unlink(slot)
            ran = True
            break
        if ran:
            idle_since = time.time()
            continue
        if a.deadline and time.time() + 10 * 60 > a.deadline:
            log(f"deadline: exiting with {len(todo)} tasks left")
            return
        if time.time() - idle_since > 45 * 60 and logs_stale(20):
            log(f"no task available for 45 min and arm logs stale: exiting with {len(todo)} tasks left")
            return
        time.sleep(60)


if __name__ == "__main__":
    main()
