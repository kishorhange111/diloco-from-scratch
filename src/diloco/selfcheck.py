"""Two-worker check on real gloo collectives (used by the tests): run each method for a
few steps from the same start and save θ_global, so the test can compare workers and
methods."""

from __future__ import annotations

import argparse

import torch
import torch.distributed as dist

from . import data
from .train import Trainer, parse

METHODS = ["ddp", "localsgd-H1", "diloco-H3", "diloco-H4-F2-q4"]


def run(rank: int, world: int, store: str, out: str) -> None:
    dist.init_process_group(
        "gloo", init_method="file:///" + store.replace("\\", "/"), rank=rank, world_size=world
    )
    train, _, _ = data.load(300_000)
    res = {}
    for name in METHODS:
        inner = "sgd" if name in ("ddp", "localsgd-H1") else "adamw"
        a = argparse.Namespace(world=world, d=32, layers=1, heads=2, ctx=32, seed=0, lr=0.1,
                               warmup=1, steps=8, inner=inner, outer_lr=0.7,
                               outer_momentum=0.9, clip=0.0)  # fmt: skip
        t = Trainer(a, parse(name), rank)
        gen = torch.Generator().manual_seed(rank + 1)
        for step in range(1, a.steps + 1):
            t.inner_step(*data.batch(train, 4, a.ctx, gen), step - 1)
            t.after_step(step)
        t.finish()
        res[name] = [p.detach().clone() for p in (t.params if name == "ddp" else t.glob)]
    torch.save(res, f"{out}/rank{rank}.pt")
    dist.destroy_process_group()
