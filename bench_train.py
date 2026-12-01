"""Benchmark the training pipeline: data generation and network fitting, with GPU utilisation sampled from
nvidia-smi, plus candidate speedups for the fit. Does not overwrite any weights.

python bench_train.py
"""
import os
import subprocess
import threading
import time
import numpy as np
import torch

from common import OUT
from train import CloudNet


class GpuMonitor:
    """Samples GPU utilisation and memory every 0.2 s while active."""
    def __init__(self):
        self.samples, self._stop = [], threading.Event()

    def __enter__(self):
        def run():
            while not self._stop.is_set():
                o = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,power.draw",
                                    "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
                try:
                    self.samples.append([float(v) for v in o.strip().split(",")])
                except ValueError:
                    pass
                time.sleep(0.2)
        self.t = threading.Thread(target=run, daemon=True); self.t.start(); return self

    def __exit__(self, *a):
        self._stop.set(); self.t.join()

    def summary(self):
        s = np.array(self.samples)
        return f"GPU util {s[:, 0].mean():.0f}% (max {s[:, 0].max():.0f}%), memory {s[:, 1].max() / 1024:.1f} GB, power {s[:, 2].mean():.0f} W"


d = np.load(os.path.join(OUT, "train_data.npz"))
X, Y = d["X"].astype(np.float32), d["Y"][:, :3].astype(np.float32)
dev = "cuda"
idx = np.random.default_rng(0).permutation(len(X)); nval = len(X) // 20
Xt, Yt = torch.tensor(X[idx[nval:]], device=dev), torch.tensor(Y[idx[nval:]], device=dev)
Xv, Yv = torch.tensor(X[idx[:nval]], device=dev), torch.tensor(Y[idx[:nval]], device=dev)
mean, scale = X.mean(0), 1 / (X.std(0) + 1e-6)
w = 1.0 / Yt.mean(0)


def make():
    torch.manual_seed(0)
    return CloudNet(mean.astype(np.float32), scale.astype(np.float32), Y.mean(0).astype(np.float32)).to(dev)


def val(net):
    with torch.no_grad():
        return (((net(Xv) - Yv) ** 2) * w).mean().item()


def run_plain(iters, bs, fused=False):
    net = make()
    opt = torch.optim.Adam(net.parameters(), lr=3e-3, fused=fused)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=iters, pct_start=0.05)
    n = len(Xt)
    torch.cuda.synchronize(); t = time.time()
    for it in range(iters):
        b = torch.randint(0, n, (bs,), device=dev)
        loss = (((net(Xt[b]) - Yt[b]) ** 2) * w).mean()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    torch.cuda.synchronize()
    return time.time() - t, val(net)


def run_graph(iters, bs):
    """Whole training step (sample batch, forward, backward, Adam) captured once as a CUDA graph and replayed.
    The one-cycle learning rate lives in a GPU tensor that is updated in place each step."""
    net = make()
    lr = torch.tensor(3e-3, device=dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr, capturable=True)
    n = len(Xt)
    sched_lr = torch.optim.lr_scheduler.OneCycleLR(torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=3e-3),
                                                   max_lr=3e-3, total_steps=iters, pct_start=0.05)
    lrs = []
    for _ in range(iters):
        lrs.append(sched_lr.get_last_lr()[0]); sched_lr.optimizer.step(); sched_lr.step()
    lrs = torch.tensor(lrs, device=dev)

    def step():
        b = torch.randint(0, n, (bs,), device=dev)
        loss = (((net(Xt[b]) - Yt[b]) ** 2) * w).mean()
        opt.zero_grad(set_to_none=False); loss.backward(); opt.step()
        return loss

    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):                      # warm-up outside the graph (allocates Adam state)
        for _ in range(3):
            step()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        step()
    net2 = make(); net.load_state_dict(net2.state_dict())   # restart from the same init for a fair comparison
    for st in opt.state.values():
        for v in st.values():
            v.zero_()
    torch.cuda.synchronize(); t = time.time()
    for it in range(iters):
        lr.copy_(lrs[it]); g.replay()
    torch.cuda.synchronize()
    return time.time() - t, val(net)


print(f"data: {X.shape[0]:,} samples x {X.shape[1]} inputs -> 3 outputs, {X.nbytes / 1e6:.0f} MB on the GPU")
net = make()
nparams = sum(p.numel() for p in net.parameters())
print(f"model: {X.shape[1]}->16->16->3, {nparams} trainable parameters (+{2 * X.shape[1]} normalisation), "
      f"{4 * (nparams + 2 * X.shape[1] + 3) / 1024:.1f} KB exported; "
      f"{X.shape[1] * 16 + 256 + 48} multiply-adds per evaluation")
print(f"GPU: {torch.cuda.get_device_name(0)}, torch {torch.__version__}")
print()

ITERS = int(os.environ.get("BENCH_ITERS", 60000))
rows = []
with GpuMonitor() as m:
    t, v = run_plain(ITERS, 4096)
rows.append(("current: Adam, batch 4096", ITERS, t, v, m.summary()))
with GpuMonitor() as m:
    t, v = run_plain(ITERS, 4096, fused=True)
rows.append(("fused Adam, batch 4096", ITERS, t, v, m.summary()))
with GpuMonitor() as m:
    t, v = run_graph(ITERS, 4096)
rows.append(("CUDA graph, batch 4096", ITERS, t, v, m.summary()))
for bs, it in ((16384, ITERS // 4), (65536, ITERS // 16)):
    with GpuMonitor() as m:
        t, v = run_graph(it, bs)
    rows.append((f"CUDA graph, batch {bs}", it, t, v, m.summary()))
with GpuMonitor() as m:
    t, v = run_graph(ITERS // 4, 65536)
rows.append(("CUDA graph, batch 65536", ITERS // 4, t, v, m.summary()))
for name, it, t, v, s in rows:
    print(f"{name:28s} {it:6d} iters  {t:6.1f} s  ({it / t:7.0f} it/s)  val loss {v:.4f}   {s}")

# data generation: a 1/16 slice of the usual 1M rays x 1024 paths
import gen_data
from common import Scene
import cloud
scene = Scene(cloud.SHAPE)
with GpuMonitor() as m:
    t0 = time.time()
    gen_data.generate(scene, 65536, 1024, seed=99)
    tg = time.time() - t0
print(f"\ndata generation, 65,536 rays x 1024 paths: {tg:.1f} s  ({m.summary()}); x16 for the full set")
