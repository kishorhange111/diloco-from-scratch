"""All W workers in one process on one device, for longer runs on a single GPU.

    python -m diloco.sim --world 4 --steps 4000 --methods diloco-H50 localsgd-H50 ddp

This applies the same math as :mod:`diloco.train`, with the all-reduce replaced by a mean
over in-process replicas. Each replica keeps its own AdamW state and data stream, exactly
as a worker would. The real-collective path is what the gloo tests check; this module
exists only so that one GPU can run thousands of outer steps. Supports ``ddp``,
``diloco-H<h>`` and ``localsgd-H<h>`` (no fragments, fp32 messages). Every finished run is
appended to ``<out>/results.jsonl`` immediately.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch

from . import data, outer
from .model import GPT
from .train import lr_at, parse


@torch.no_grad()
def evaluate(model, val, ctx, dev, n=48):
    model.eval()
    g = torch.Generator().manual_seed(1234)
    tot = 0.0
    for _ in range(n // 16):
        x, y = data.batch(val, 16, ctx, g)
        tot += model(x.to(dev), y.to(dev)).item()
    model.train()
    return tot / (n // 16)


def run(name: str, a, train, val, dev, return_params: bool = False) -> dict:
    m = parse(name)
    assert m["F"] == 1 and m["bits"] == 32 and m["kind"] in ("ddp", "diloco", "localsgd")
    W = a.world
    models, opts, gens = [], [], []
    for r in range(W):
        torch.manual_seed(a.seed)
        md = GPT(d=a.d, layers=a.layers, heads=a.heads, ctx=a.ctx).to(dev)
        models.append(md)
        opts.append(
            torch.optim.AdamW(md.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)
        )
        gens.append(torch.Generator().manual_seed(a.seed * 100 + r + 1))
    params = [list(md.parameters()) for md in models]
    glob = [p.detach().clone() for p in params[0]]
    if m["kind"] == "localsgd":
        out_opt = outer.Nesterov(lr=1.0, momentum=0.0)
    else:
        out_opt = outer.Nesterov(lr=a.outer_lr, momentum=a.outer_momentum)
    curve, syncs, t0 = [], 0, time.time()
    for step in range(1, a.steps + 1):
        lr = lr_at(step - 1, a.steps, a.lr, a.warmup)
        for r in range(W):
            x, y = data.batch(train, a.bs, a.ctx, gens[r])
            loss = models[r](x.to(dev), y.to(dev))
            opts[r].zero_grad(set_to_none=False)
            loss.backward()
        if m["kind"] == "ddp":
            with torch.no_grad():
                for i in range(len(glob)):
                    g = torch.stack([params[r][i].grad for r in range(W)]).mean(0)
                    for r in range(W):
                        params[r][i].grad.copy_(g)
            syncs += 1
        for r in range(W):
            if a.clip > 0:
                torch.nn.utils.clip_grad_norm_(params[r], a.clip)
            for gr in opts[r].param_groups:
                gr["lr"] = lr
            opts[r].step()
        if m["kind"] != "ddp" and (step % m["H"] == 0 or step == a.steps):
            with torch.no_grad():
                for i in range(len(glob)):
                    delta = torch.stack([glob[i] - params[r][i] for r in range(W)]).mean(0)
                    out_opt.step(i, glob[i], delta)
                    for r in range(W):
                        params[r][i].copy_(glob[i])
            syncs += 1
        if step % a.eval_every == 0 or step == a.steps:
            ev = models[0]
            if m["kind"] != "ddp" and step % m["H"] != 0 and step != a.steps:
                ev = GPT(d=a.d, layers=a.layers, heads=a.heads, ctx=a.ctx).to(dev)
                with torch.no_grad():
                    for p, g in zip(ev.parameters(), glob, strict=True):
                        p.copy_(g)
            v = evaluate(ev, val, a.ctx, dev)
            curve.append({"step": step, "val": v})
            print(f"[{name}] step {step} val {v:.4f} ({time.time() - t0:.0f}s)", flush=True)
    if return_params:
        return {"glob": glob if m["kind"] != "ddp" else [p.detach() for p in params[0]]}
    return {"method": name, **m, "world": W, "steps": a.steps, "final_val": curve[-1]["val"],
            "curve": curve, "syncs": syncs, "seconds": time.time() - t0,
            "device": torch.cuda.get_device_name() if dev == "cuda" else "cpu",
            "config": {k: v for k, v in vars(a).items() if k != "methods"}}  # fmt: skip


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=["diloco-H50", "localsgd-H50"])
    ap.add_argument("--world", type=int, default=4)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--ctx", type=int, default=128)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--outer-lr", type=float, default=0.7)
    ap.add_argument("--outer-momentum", type=float, default=0.9)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--max-bytes", type=int, default=12_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/sim")
    a = ap.parse_args(argv)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "results.jsonl")
    done = set()
    if os.path.exists(path):
        done = {json.loads(line)["method"] for line in open(path)}
    train, val, info = data.load(a.max_bytes)
    for name in a.methods:
        if name in done:
            continue
        res = run(name, a, train, val, dev)
        res["corpus"] = info
        with open(path, "a") as f:
            f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
