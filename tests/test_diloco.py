import json
import os
import tempfile

import pytest
import torch
import torch.multiprocessing as mp

from diloco import outer, selfcheck
from diloco.train import main, parse

DEFAULT_THREADS = torch.get_num_threads()  # what spawned gloo workers use


def test_parse_specs():
    assert parse("ddp")["kind"] == "ddp"
    assert parse("diloco-H50") == {"kind": "diloco", "H": 50, "F": 1, "bits": 32}
    assert parse("diloco-H50-F4-q4") == {"kind": "diloco", "H": 50, "F": 4, "bits": 4}
    assert parse("localsgd-H10")["kind"] == "localsgd"
    with pytest.raises(ValueError):
        parse("diloco")


@pytest.mark.parametrize("F", [1, 2, 3, 4, 7])
def test_fragments_partition_contiguously_and_balance(F):
    sizes = [100, 5, 100, 5, 100, 5, 100, 5, 100, 5, 100, 5, 50]
    g = outer.fragments(sizes, F)
    flat = [i for grp in g for i in grp]
    assert flat == list(range(len(sizes)))  # contiguous, in order, each exactly once
    assert all(grp for grp in g)
    loads = [sum(sizes[i] for i in grp) for grp in g]
    assert max(loads) <= sum(sizes) / F + max(sizes)


@pytest.mark.parametrize("H,F", [(10, 1), (50, 4), (12, 3), (8, 8)])
def test_every_fragment_syncs_once_per_H_on_staggered_steps(H, F):
    T = 10 * H
    for f in range(F):
        steps = [t for t in range(1, T + 1) if outer.sync_due(t, H, F, f)]
        assert all(b - a == H for a, b in zip(steps, steps[1:], strict=False))
        assert len(steps) in (9, 10)
        assert steps[0] == (f * H // F or H)
    # at most one fragment syncs per step when F <= H: the peak message is 1/F of the model
    for t in range(1, T + 1):
        assert sum(outer.sync_due(t, H, F, f) for f in range(F)) <= 1


def test_nesterov_matches_torch_sgd():
    torch.manual_seed(0)
    th = torch.randn(10)
    ref = th.clone().requires_grad_()
    sgd = torch.optim.SGD([ref], lr=0.7, momentum=0.9, nesterov=True)
    o = outer.Nesterov(lr=0.7, momentum=0.9)
    for _ in range(5):
        d = torch.randn(10)
        o.step(0, th, d)
        ref.grad = d.clone()
        sgd.step()
    assert torch.allclose(th, ref.detach(), atol=1e-6)


def test_outer_lr1_no_momentum_is_parameter_averaging():
    g = torch.zeros(5)
    locals_ = [torch.randn(5) for _ in range(4)]
    delta = torch.stack([g - x for x in locals_]).mean(0)
    outer.Nesterov(lr=1.0, momentum=0.0).step(0, g, delta)
    assert torch.allclose(g, torch.stack(locals_).mean(0), atol=1e-6)


@pytest.mark.parametrize("bits", [4, 8])
def test_quantize_error_and_bytes(bits):
    t = torch.randn(1000)
    q = outer.quantize(t, bits)
    step = t.abs().max() / (2 ** (bits - 1) - 1)
    assert (q - t).abs().max() <= step / 2 + 1e-6
    assert len(torch.unique(q)) <= 2**bits - 1
    assert outer.quantized_bytes(1000, bits) == 1000 * bits // 8 + 4
    assert torch.equal(outer.quantize(t, 32), t)


@pytest.fixture(scope="module")
def two_workers():
    out = tempfile.mkdtemp()
    mp.spawn(selfcheck.run, args=(2, tempfile.mktemp(), out), nprocs=2)
    return [torch.load(f"{out}/rank{r}.pt") for r in range(2)]


def test_diloco_H1_outer_lr1_with_sgd_inner_equals_synchronous_sgd(two_workers):
    """Without clipping (which DDP applies to the mean, Local SGD to each worker),
    averaging parameters after one plain-SGD step = averaging gradients: DiLoCo's H = 1,
    η = 1, μ = 0 corner is exactly data parallelism."""
    r = two_workers[0]
    for a, b in zip(r["localsgd-H1"], r["ddp"], strict=True):
        assert torch.allclose(a, b, atol=1e-6)


@pytest.mark.parametrize("name", ["ddp", "localsgd-H1", "diloco-H3", "diloco-H4-F2-q4"])
def test_global_params_identical_on_every_worker(two_workers, name):
    for a, b in zip(two_workers[0][name], two_workers[1][name], strict=True):
        assert torch.equal(a, b)


def test_end_to_end_run_reports(tmp_path):
    args = "--world 1 --steps 6 --eval-every 3 --max-bytes 300000 --d 32 --layers 1"
    main([*args.split(), "--methods", "diloco-H3-F2", "--out", str(tmp_path)])
    r = json.load(open(os.path.join(tmp_path, "diloco-H3-F2.json")))
    # fragment 0 syncs at 3, 6; fragment 1 at 1, 4 and once more at the end
    assert r["syncs"] == 5 and len(r["curve"]) == 2
    assert r["peak_message_bytes"] < 4 * r["n_params"]


def test_simulator_matches_gloo_workers(two_workers):
    """The single-process simulator reproduces the real two-worker gloo run of DiLoCo
    (AdamW inner steps, H = 3, outer Nesterov) to float precision."""
    import argparse

    from diloco import data
    from diloco.sim import run

    torch.set_num_threads(DEFAULT_THREADS)  # an earlier in-process run sets 2; AdamW
    # amplifies reduction-order differences in near-zero gradients
    train, val, _ = data.load(300_000)
    cfg = dict(world=2, d=32, layers=1, heads=2, ctx=32, seed=0, lr=0.1, warmup=1, steps=8)
    cfg.update(bs=4, outer_lr=0.7, outer_momentum=0.9, eval_every=100, clip=0.0)
    sim = run("diloco-H3", argparse.Namespace(**cfg), train, val, "cpu", return_params=True)
    for a, b in zip(sim["glob"], two_workers[0]["diloco-H3"], strict=True):
        assert torch.allclose(a, b, atol=1e-5), (a - b).abs().max().item()
