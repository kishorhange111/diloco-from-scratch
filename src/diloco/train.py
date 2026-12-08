"""DiLoCo vs synchronous data parallelism on real gloo workers, at equal tokens.

    python -m diloco.train --world 4 --steps 800 --methods ddp diloco-H50 localsgd-H50

Method specs:

* ``ddp``: all-reduce gradients every step, then AdamW (the synchronous baseline).
* ``solo``: no communication at all. Each worker trains alone and worker 0 is evaluated.
  This is what the extra workers are worth if they never talk.
* ``diloco-H<h>``: AdamW inner steps, outer Nesterov (lr 0.7, momentum 0.9) every h steps.
* ``localsgd-H<h>``: the same, with outer lr 1 and no momentum, i.e. parameter averaging.
* suffix ``-F<f>``: Streaming DiLoCo with f fragments on staggered schedules.
* suffix ``-q<b>``: pseudo-gradients quantized to b bits before averaging.
* ``--inner sgd``: plain SGD inner steps (used by the test that DiLoCo with H = 1 and
  outer lr 1 is exactly synchronous SGD).

Every method sees the same tokens: W workers × ``--bs`` sequences × ``--steps`` steps.
The evaluated model is θ_global (for ``solo``, worker 0's replica). At the end every
fragment does one last sync, so the final model is the average of all workers.

Quantized outer messages are *simulated*: each worker quantizes its Δᵢ and the
dequantized values are all-reduced in fp32. Bytes are counted at b bits per element,
which is what a real implementation that gathers the b-bit messages would send per worker.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import tempfile
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from . import data, outer
from .model import GPT


def parse(name: str) -> dict:
    if name in ("ddp", "solo"):
        return {"kind": name, "H": 1, "F": 1, "bits": 32}
    m = re.fullmatch(r"(diloco|localsgd)-H(\d+)(?:-F(\d+))?(?:-q(\d+))?", name)
    if not m:
        raise ValueError(f"unknown method {name!r}")
    kind, H, F, b = m.groups()
    return {"kind": kind, "H": int(H), "F": int(F or 1), "bits": int(b or 32)}


def lr_at(step, steps, lr, warmup):
    if step < warmup:
        return lr * (step + 1) / warmup
    t = (step - warmup) / max(1, steps - warmup)
    return lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t)))


@torch.no_grad()
def evaluate(model, val, a, n=48):
    model.eval()
    g = torch.Generator().manual_seed(1234)
    tot = sum(model(*data.batch(val, 16, a.ctx, g)).item() for _ in range(n // 16))
    model.train()
    return tot / (n // 16)


def all_reduce_mean(t: torch.Tensor, world: int) -> None:
    if world > 1:
        dist.all_reduce(t)
        t /= world


class Trainer:
    """One worker's state: replica, inner optimizer, global copy, outer optimizer."""

    def __init__(self, a, method: dict, rank: int):
        self.a, self.m, self.rank = a, method, rank
        torch.manual_seed(a.seed)
        self.model = GPT(d=a.d, layers=a.layers, heads=a.heads, ctx=a.ctx)
        self.params = list(self.model.parameters())
        if a.inner == "adamw":
            self.opt = torch.optim.AdamW(self.params, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)
        else:
            self.opt = torch.optim.SGD(self.params, lr=a.lr)
        self.glob = [p.detach().clone() for p in self.params]
        if method["kind"] == "localsgd":
            self.outer = outer.Nesterov(lr=1.0, momentum=0.0)
        else:
            self.outer = outer.Nesterov(lr=a.outer_lr, momentum=a.outer_momentum)
        self.frags = outer.fragments([p.numel() for p in self.params], method["F"])
        self.bytes = 0
        self.syncs = 0
        self.peak = 0

    def inner_step(self, x, y, step):
        loss = self.model(x, y)
        self.opt.zero_grad(set_to_none=False)
        loss.backward()
        if self.m["kind"] == "ddp":
            flat = torch.cat([p.grad.reshape(-1) for p in self.params])
            all_reduce_mean(flat, self.a.world)
            self.bytes += 4 * flat.numel()
            self.peak = max(self.peak, 4 * flat.numel())
            self.syncs += 1
            i = 0
            for p in self.params:
                p.grad.copy_(flat[i : i + p.numel()].view_as(p))
                i += p.numel()
        if self.a.clip > 0:
            torch.nn.utils.clip_grad_norm_(self.params, self.a.clip)
        for g in self.opt.param_groups:
            g["lr"] = lr_at(step, self.a.steps, self.a.lr, self.a.warmup)
        self.opt.step()
        return loss.item()

    @torch.no_grad()
    def sync(self, frag: list[int]) -> None:
        """Outer step on one fragment: average pseudo-gradients, update θ_global, reset."""
        deltas = [outer.quantize(self.glob[i] - self.params[i], self.m["bits"]) for i in frag]
        flat = torch.cat([d.reshape(-1) for d in deltas])
        all_reduce_mean(flat, self.a.world)
        nb = outer.quantized_bytes(flat.numel(), self.m["bits"])
        self.bytes += nb
        self.peak = max(self.peak, nb)
        self.syncs += 1
        off = 0
        for i in frag:
            n = self.glob[i].numel()
            self.outer.step(i, self.glob[i], flat[off : off + n].view_as(self.glob[i]))
            self.params[i].copy_(self.glob[i])
            off += n

    def after_step(self, step: int) -> None:
        if self.m["kind"] in ("diloco", "localsgd"):
            for f, frag in enumerate(self.frags):
                if outer.sync_due(step, self.m["H"], self.m["F"], f):
                    self.sync(frag)

    def finish(self) -> None:
        """Final sync of every fragment that moved since its last sync."""
        if self.m["kind"] in ("diloco", "localsgd"):
            for f, frag in enumerate(self.frags):
                if not outer.sync_due(self.a.steps, self.m["H"], self.m["F"], f):
                    self.sync(frag)

    def eval_model(self) -> GPT:
        if self.m["kind"] in ("diloco", "localsgd"):
            m = GPT(d=self.a.d, layers=self.a.layers, heads=self.a.heads, ctx=self.a.ctx)
            with torch.no_grad():
                for p, g in zip(m.parameters(), self.glob, strict=True):
                    p.copy_(g)
            return m
        return self.model


def worker(rank, a, name, store, out_path):
    torch.set_num_threads(a.threads)
    if a.world > 1:
        dist.init_process_group(
            "gloo", init_method="file:///" + store.replace("\\", "/"), rank=rank, world_size=a.world
        )
    m = parse(name)
    t = Trainer(a, m, rank)  # solo never communicates: only ddp and the outer step do
    train, val, info = data.load(a.max_bytes)
    gen = torch.Generator().manual_seed(a.seed * 100 + rank + 1)
    curve, losses = [], []
    t0 = time.time()
    for step in range(1, a.steps + 1):
        losses.append(t.inner_step(*data.batch(train, a.bs, a.ctx, gen), step - 1))
        t.after_step(step)
        if rank == 0 and (step % a.eval_every == 0) and step < a.steps:
            v = evaluate(t.eval_model(), val, a)
            curve.append({"step": step, "train": sum(losses[-a.eval_every :]) / a.eval_every,
                          "val": v})  # fmt: skip
            print(f"[{name}] step {step} val {v:.4f}", flush=True)
    t.finish()
    final = evaluate(t.eval_model(), val, a) if rank == 0 else None
    # every replica of θ_global must agree (for solo, replicas differ by design)
    cs = torch.tensor([sum(g.double().sum().item() for g in t.glob)], dtype=torch.float64)
    if m["kind"] == "ddp":
        cs = torch.tensor([sum(p.double().sum().item() for p in t.params)], dtype=torch.float64)
    sums = [cs]
    if a.world > 1:
        sums = [torch.empty_like(cs) for _ in range(a.world)]
        dist.all_gather(sums, cs)
    if rank == 0:
        curve.append({"step": a.steps, "train": sum(losses[-a.eval_every :]) / a.eval_every,
                      "val": final})  # fmt: skip
        print(f"[{name}] step {a.steps} val {final:.4f}", flush=True)
        n = sum(p.numel() for p in t.params)
        sums = [s.item() for s in sums]
        res = {
            "method": name,
            **m,
            "world": a.world,
            "n_params": n,
            "steps": a.steps,
            "final_val": final,
            "curve": curve,
            "syncs": t.syncs,
            "bytes_per_worker": t.bytes,
            "peak_message_bytes": t.peak,
            "ddp_bytes_per_worker": 4 * n * a.steps,
            "seconds": time.time() - t0,
            "replica_spread": max(sums) - min(sums),
            "corpus": info,
            "config": {k: v for k, v in vars(a).items() if k != "methods"},
        }
        with open(out_path, "w") as f:
            json.dump(res, f, indent=1)
    if a.world > 1:
        dist.destroy_process_group()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=["ddp", "diloco-H50"])
    ap.add_argument("--world", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--ctx", type=int, default=128)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--inner", choices=["adamw", "sgd"], default="adamw")
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--clip", type=float, default=1.0, help="0 disables")
    ap.add_argument("--outer-lr", type=float, default=0.7)
    ap.add_argument("--outer-momentum", type=float, default=0.9)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--max-bytes", type=int, default=12_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/run")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    for name in a.methods:
        parse(name)
        path = os.path.join(a.out, f"{name}.json")
        if os.path.exists(path):
            print(f"[{name}] done, skipping", flush=True)
            continue
        store = tempfile.mktemp(prefix="diloco_")
        t = time.time()
        if a.world == 1:
            worker(0, a, name, store, path)
        else:
            mp.spawn(worker, args=(a, name, store, path), nprocs=a.world)
        print(f"[{name}] finished in {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
