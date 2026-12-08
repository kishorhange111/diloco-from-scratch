"""Training text that needs no download: the Python standard library's own source.

Files are read in sorted order (test packages and site-packages excluded), concatenated
as bytes, and split by file: every 20th file goes to validation. The exact bytes depend
on the Python build, so ``corpus_info`` records the version and size with each run.
"""

from __future__ import annotations

import os
import sys
import sysconfig

import numpy as np
import torch


def stdlib_files() -> list[str]:
    root = sysconfig.get_paths()["stdlib"]
    out = []
    for d, dirs, files in os.walk(root):
        dirs[:] = sorted(x for x in dirs if x not in ("test", "tests", "site-packages", "idlelib"))
        out += [os.path.join(d, f) for f in sorted(files) if f.endswith(".py")]
    return sorted(out)


def load(max_bytes: int = 12_000_000) -> tuple[np.ndarray, np.ndarray, dict]:
    tr, va, n = [], [], 0
    for i, f in enumerate(stdlib_files()):
        with open(f, "rb") as fh:
            b = fh.read()
        (va if i % 20 == 0 else tr).append(b)
        n += len(b)
        if n >= max_bytes:
            break
    train = np.frombuffer(b"\n".join(tr), dtype=np.uint8)
    val = np.frombuffer(b"\n".join(va), dtype=np.uint8)
    info = {"python": sys.version.split()[0], "train_bytes": len(train), "val_bytes": len(val)}
    return train, val, info


def batch(data: np.ndarray, bs: int, ctx: int, gen: torch.Generator):
    ix = torch.randint(0, len(data) - ctx - 1, (bs,), generator=gen)
    x = torch.stack([torch.from_numpy(data[i : i + ctx].astype(np.int64)) for i in ix.tolist()])
    y = torch.stack(
        [torch.from_numpy(data[i + 1 : i + 1 + ctx].astype(np.int64)) for i in ix.tolist()]
    )
    return x, y
