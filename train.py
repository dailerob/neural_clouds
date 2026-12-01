"""Fit the 13 (or 14) -> 16 -> 16 -> 3 squared-ReLU network to the path-traced targets.

Targets are fitted raw (no cube root etc. -- see the article's 'never transform the thing you predict').
"""
import os
import sys
import numpy as np
import torch
import torch.nn as nn

from common import OUT


class CloudNet(nn.Module):
    def __init__(self, mean, scale, out_init):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(mean))
        self.register_buffer("scale", torch.as_tensor(scale))
        self.l0 = nn.Linear(len(mean), 16)
        self.l1 = nn.Linear(16, 16)
        self.l2 = nn.Linear(16, 3)
        for l in (self.l0, self.l1, self.l2):
            nn.init.normal_(l.weight, 0, 0.6 / np.sqrt(l.in_features))
            nn.init.constant_(l.bias, 0.1)
        with torch.no_grad():
            self.l2.bias.copy_(torch.as_tensor(np.sqrt(out_init)))

    @staticmethod
    def act(x):
        return torch.relu(x) ** 2

    def forward(self, x, tau_ext=None):
        x = (x - self.mean) * self.scale
        h = self.act(self.l0(x))
        h = self.act(self.l1(h))
        y = self.l2(h)
        y = y * y
        if tau_ext is not None and self.gate != "none":     # occluder gate on multiply scattered sunlight
            g = torch.exp(-tau_ext) if self.gate == "exp" else 1.0 / (1.0 + self.gate_k() * tau_ext)
            y = torch.cat([y[:, :1] * g[:, None], y[:, 1:]], 1)
        return y

    gate = "none"

    def gate_k(self):
        return torch.nn.functional.softplus(self.gate_kraw)


def export(net, clamp):
    """Flatten in the layout kernels.net_eval expects."""
    parts = [net.mean, net.scale,
             net.l0.weight.reshape(-1), net.l0.bias,
             net.l1.weight.reshape(-1), net.l1.bias,
             net.l2.weight.reshape(-1), net.l2.bias,
             torch.as_tensor(clamp, device=net.mean.device)]
    return torch.cat([p.detach().float().reshape(-1) for p in parts]).cpu().numpy()


def corr(a, b):
    a = a - a.mean(0)
    b = b - b.mean(0)
    return (a * b).sum(0) / (a.norm(dim=0) * b.norm(dim=0) + 1e-12)


def train(X, Y, iters=40000, bs=4096, lr=3e-3, seed=0, log=True, split=False, E=None, gate="none", dark_c=None, dark_ref="target"):
    """E: external optical depth per sample (gate input). gate: none | exp | diffuse (k learned,
    initialised at the two-stream value 0.75 (1 - g))."""
    torch.manual_seed(seed)
    dev = "cuda"
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    nval = len(X) // 20
    va, tr = idx[:nval], idx[nval:]
    Xt = torch.as_tensor(X[tr], device=dev)
    Yt = torch.as_tensor(Y[tr], device=dev)
    Xv = torch.as_tensor(X[va], device=dev)
    Yv = torch.as_tensor(Y[va], device=dev)
    Et = torch.as_tensor(E[tr], device=dev) if E is not None else None
    Ev = torch.as_tensor(E[va], device=dev) if E is not None else None
    mean = X[tr].mean(0).astype(np.float32)
    scale = (1.0 / (X[tr].std(0) + 1e-6)).astype(np.float32)
    net = CloudNet(mean, scale, Y[tr].mean(0).astype(np.float32))
    net.gate = gate
    if gate == "diffuse":
        net.gate_kraw = torch.nn.Parameter(torch.tensor(float(np.log(np.expm1(0.75 * (1 - 0.8))))))
    net = net.to(dev)
    w = 1.0 / Yt.var(0)                 # equalise the three outputs in the loss
    if split:
        # With single scattering split out, the targets span a small range, so plain squared error
        # works: each output scaled by its mean. (Tested: weighting by 1/(prediction + eps) to favour
        # faint values was worse looking into the sun; the split alone removed the dips.)
        w = 1.0 / Yt.mean(0)
    # dark_c: per-sample weight 1 / (target + dark_c * mean) instead of 1 / mean, so faint samples (the shadowed
    # side, lit only by many-times scattered light) count more. dark_c -> infinity is the plain loss above,
    # dark_c -> 0 is fully relative error. Normalised so the average weight is the same as before.
    # dark_ref "target": the weight uses the sample's own (Monte Carlo, noisy) target -> biased low, because
    # samples whose noise came out low get more weight. "net": it uses the prediction of a first network
    # trained with the plain loss (smooth, independent of each sample's noise) -> no such bias.
    Wt = Wv = None
    if dark_c is not None:
        m = Yt.mean(0)
        if dark_ref == "net":
            base = train(X, Y, iters, bs, lr, seed, False, split, E, gate)
            with torch.no_grad():
                pr = lambda Xa, Ea: torch.cat([base(Xa[i:i + 65536], Ea[i:i + 65536] if Ea is not None else None)
                                               for i in range(0, len(Xa), 65536)])
                Rt, Rv = pr(Xt, Et), pr(Xv, Ev)
        else:
            Rt, Rv = Yt, Yv
        chans = [int(c) for c in os.environ.get("DARK_CH", "0,1,2").split(",")]   # which outputs get it
        def dark_w(R):
            q = 1.0 / (R.clamp_min(0) + dark_c * m)
            q = q / q.mean(0)
            for c in range(q.shape[1]):
                if c not in chans:
                    q[:, c] = 1.0
            return q / m
        Wt, Wv = dark_w(Rt), dark_w(Rv)
    # The whole step (sample a batch, forward, backward, Adam) is captured once as a CUDA graph and replayed:
    # a network this small is limited by launching tiny kernels from Python, not by the GPU
    # (bench_train.py: 93 s -> 8 s for 60k steps, same validation loss). The one-cycle learning rate is
    # precomputed and written into a GPU tensor before each replay.
    lr_t = torch.tensor(lr, device=dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr_t, capturable=True)
    dummy = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(dummy, max_lr=lr, total_steps=iters, pct_start=0.05)
    lrs = []
    for _ in range(iters):
        lrs.append(sched.get_last_lr()[0]); dummy.step(); sched.step()
    lrs = torch.tensor(lrs, device=dev)
    n = len(Xt)
    loss_buf = torch.zeros((), device=dev)

    def step():
        b = torch.randint(0, n, (bs,), device=dev)
        loss = (((net(Xt[b], Et[b] if Et is not None else None) - Yt[b]) ** 2) * (Wt[b] if Wt is not None else w)).mean()
        opt.zero_grad(set_to_none=False)
        loss.backward()
        opt.step()
        loss_buf.copy_(loss.detach())

    init = {k: v.clone() for k, v in net.state_dict().items()}
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):                 # warm-up outside the graph: allocates grads and Adam state
        for _ in range(3):
            step()
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    net.load_state_dict(init)                  # start training from the original initialisation
    for st in opt.state.values():
        for v in st.values():
            v.zero_()
    loss = loss_buf
    for it in range(iters):
        lr_t.copy_(lrs[it])
        graph.replay()
        if log and (it % 5000 == 0 or it == iters - 1):
            with torch.no_grad():
                pv = net(Xv, Ev)
                vl = (((pv - Yv) ** 2) * (Wv if Wv is not None else w)).mean().item()
                c = corr(pv, Yv).cpu().numpy()
                ratio = (pv.mean(0) / Yv.mean(0)).cpu().numpy()
            print(f"it {it:6d} train {loss.item():.4f} val {vl:.4f} corr sun/sky/gnd {c.round(3)} "
                  f"mean ratio {ratio.round(3)}", flush=True)
    return net


if __name__ == "__main__":
    import json
    d = np.load(os.path.join(OUT, "train_data.npz"))
    X, Y = d["X"].astype(np.float32), d["Y"].astype(np.float32)
    # 13 = the article's inputs; 14 adds the optical depth along the ray to the sun (column 13).
    ni = int(os.environ.get("NINPUTS", min(14, X.shape[1])))
    E = X[:, 14].copy() if X.shape[1] > 14 else None       # external optical depth (gate input)
    gate = os.environ.get("GATE", "none") if E is not None else "none"
    X = X[:, :ni].copy()
    meta = {"inputs": ni}
    if "sun_march_n" in d:   # thin march (current); older data used the 384 m region march
        meta.update(sun_march="thin", sun_march_n=int(d["sun_march_n"]), sun_march_m=int(d["sun_march_m"]))
    if Y.shape[1] == 4:
        # targets: sun multiple-scatter, sky, ground. Single scatter (albedo * phase * transmittance)
        # is computed exactly-ish at render time with a short march toward the sun.
        meta.update(single_scatter="march")
        Y = Y[:, :3].copy()
    print("samples", X.shape)
    net = train(X, Y, iters=int(sys.argv[1]) if len(sys.argv) > 1 else 40000,
                split=meta.get("single_scatter") == "march", E=E, gate=gate,
                seed=int(os.environ.get("SEED", 0)),
                dark_c=float(os.environ["DARK_C"]) if os.environ.get("DARK_C") else None,
                dark_ref=os.environ.get("DARK_REF", "target"))
    if os.environ.get("DARK_C"):
        meta["loss_dark_c"] = float(os.environ["DARK_C"]); meta["loss_dark_ref"] = os.environ.get("DARK_REF", "target"); meta["loss_dark_channels"] = os.environ.get("DARK_CH", "0,1,2")
    if gate != "none":
        meta["sun_gate"] = gate
        meta["gate_gap_m"] = float(d["gate_gap_m"]) if "gate_gap_m" in d else 15.0
        if gate == "diffuse":
            meta["gate_k"] = float(net.gate_k())
        print("gate", gate, meta.get("gate_k", ""))
    clamp = Y.max(0) * 1.5
    W = export(net, clamp)
    name = os.environ.get("SAVE_AS")      # e.g. SAVE_AS=weights_dark03 -> out/diag/tau/weights_dark03.npy
    base = os.path.join(OUT, "diag", "tau", name) if name else os.path.join(OUT, "weights")
    np.save(base + ".npy", W)
    with open(base + "_meta.json", "w") as f:
        json.dump(meta, f, indent=1)
    if not name:
        torch.save(net.state_dict(), os.path.join(OUT, "net.pt"))
    print("exported", W.shape, "floats")
