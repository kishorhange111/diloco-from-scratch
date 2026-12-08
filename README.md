# diloco-from-scratch

[![CI](https://github.com/kishorhange111/diloco-from-scratch/actions/workflows/ci.yml/badge.svg)](https://github.com/kishorhange111/diloco-from-scratch/actions/workflows/ci.yml)

Low-communication distributed training, built from scratch on real `torch.distributed` (gloo) workers: **DiLoCo** (Douillard et al. 2023), **Local SGD / FedAvg** and **Streaming DiLoCo** (Douillard et al. 2025), each compared against synchronous data parallelism at an equal token budget.

## The algorithm

Every worker runs H inner AdamW steps on its own data with no communication. Then it computes a pseudo-gradient, Δᵢ = θ_global − θᵢ, which is how far its replica moved, with the sign of a gradient. One all-reduce averages Δ. An outer Nesterov step updates the global parameters (lr 0.7, momentum 0.9), and every replica restarts from them:

    m ← μ m + Δ̄,    θ_global ← θ_global − η (Δ̄ + μ m)

Inner optimizer states stay local and are never sent. Communication falls by a factor of H.

Two corner cases fall out of the formula, and the tests check both:
- **η = 1, μ = 0 is plain parameter averaging** (Local SGD).
- **H = 1 with plain-SGD inner steps is exactly synchronous data parallelism**, because averaging parameters after one SGD step is averaging gradients. The test runs both methods on two gloo workers and checks that the parameters match. It turns gradient clipping off, since DDP clips the mean gradient while Local SGD clips each worker's.

**Streaming DiLoCo** (`-F<f>`) splits the model into f contiguous fragments. Fragment k syncs at steps ≡ k·H/f (mod H), so each fragment still syncs once per H steps, but at most one fragment is on the wire at a time. **Outer quantization** (`-q<b>`) sends Δᵢ at b bits per element with one abs-max scale per message.

## Experiment

The model is a 0.88M-parameter byte-level GPT (4 layers, d = 128, context 128). The text is the CPython 3.13 standard library, 10.3 MB train and 0.45 MB validation, split by file; it needs no download. There are **4 gloo workers**, each with 16 sequences per step, and 800 inner steps (6.6M tokens in total, identical for every method). The inner optimizer is AdamW (lr 3e-3, warmup 100, cosine). `solo` is the same 4 workers never communicating, with worker 0 evaluated: what the extra workers are worth without talking. After every run, θ_global was **bit-identical on all 4 workers**.

```
python -m diloco.train --world 4 --steps 800 --out results/gpt-stdlib-w4 \
    --methods ddp diloco-H50 localsgd-H50 diloco-H10 diloco-H100 diloco-H50-F4 diloco-H50-q4 solo
```

## Results

| method | val loss | syncs | MB sent per worker | vs DDP | peak message |
|---|---|---|---|---|---|
| DDP (sync every step) | **1.250** | 800 | 2801 | 1× | 3.5 MB |
| DiLoCo H = 10 | 1.379 | 80 | 280 | 10× less | 3.5 MB |
| DiLoCo H = 50 | 1.530 | 16 | 56 | 50× less | 3.5 MB |
| DiLoCo H = 50, 4-bit Δ | 1.530 | 16 | **7.0** | **400× less** | 0.44 MB |
| Streaming DiLoCo H = 50, 4 fragments | 1.531 | 67 | 58.5 | 48× less | 0.99 MB |
| Local SGD H = 50 (η = 1, μ = 0) | 1.532 | 16 | 56 | 50× less | 3.5 MB |
| DiLoCo H = 100 | 1.567 | 8 | 28 | 100× less | 3.5 MB |
| solo (no communication) | 1.593 | 0 | 0 | — | — |

Validation loss every 100 steps:

| method | 100 | 200 | 300 | 400 | 500 | 600 | 700 | 800 |
|---|---|---|---|---|---|---|---|---|
| ddp | 2.31 | 1.97 | 1.68 | 1.52 | 1.41 | 1.33 | 1.28 | 1.25 |
| diloco-H10 | 2.39 | 2.14 | 1.96 | 1.78 | 1.65 | 1.51 | 1.43 | 1.38 |
| diloco-H50 | 2.42 | 2.16 | 2.01 | 1.85 | 1.71 | 1.61 | 1.56 | 1.53 |
| diloco-H50-q4 | 2.42 | 2.17 | 2.01 | 1.85 | 1.71 | 1.61 | 1.56 | 1.53 |
| diloco-H50-F4 | 2.42 | 2.18 | 2.02 | 1.85 | 1.71 | 1.62 | 1.56 | 1.53 |
| localsgd-H50 | 2.36 | 2.13 | 1.94 | 1.79 | 1.68 | 1.60 | 1.56 | 1.53 |
| diloco-H100 | 2.39 | 2.21 | 2.09 | 1.95 | 1.78 | 1.66 | 1.60 | 1.57 |
| solo | 2.41 | 2.20 | 2.03 | 1.90 | 1.76 | 1.68 | 1.62 | 1.59 |

**What the measurements show**

- **Communication falls exactly by H, and quality degrades smoothly with it.** At equal tokens, DDP reaches 1.250. DiLoCo reaches 1.379 at H = 10, 1.530 at H = 50 and 1.567 at H = 100. Every DiLoCo setting beats `solo` (1.593), so the workers help even when they talk 100× less. At this scale most of DDP's advantage is gone by H = 50.
- **4-bit pseudo-gradients cost nothing measurable.** At H = 50 the loss is 1.530 at both 32 and 4 bits, so the payload falls 8× for free: 400× less traffic than DDP. A plausible reason, not tested here: each pseudo-gradient sums 50 steps, so it has a large signal relative to its rounding error.
- **Streaming fragments cut the peak, not the total.** Four fragments leave quality unchanged (1.531) and cut the largest single message from 3.5 MB to 0.99 MB, 3.5× rather than 4× because the embedding and head matrices make the fragments uneven. That peak is what a link must absorb at once, and what can overlap with compute.
- **Outer Nesterov did not beat plain averaging here.** At H = 50, DiLoCo (η 0.7, μ 0.9) and Local SGD reach 1.530 vs 1.532, with only 16 outer steps. The longer run below gives each method up to 80 outer steps.

**Limits.** Each configuration ran once with one seed, on a 0.88M-parameter model for 800 inner steps, so there are at most 80 outer steps. The DiLoCo paper's claims (matching DDP at H = 500) are for 60M–400M-parameter models over many thousands of steps. This run reproduces the mechanics and the trade-off curve, not that claim. The outer hyperparameters are the paper's and were not tuned. Communication is reported in bytes, not wall time, because all 4 workers share one machine.

## Longer horizon on a GPU (4,000 steps)

`python -m diloco.sim` runs all W workers in one process on one device, with the all-reduce replaced by a mean over in-process replicas. A test checks that it reproduces the real two-worker gloo run of DiLoCo to 1e-5. This run used a Tesla T4 with the same model, data and 4 workers as above, for 4,000 inner steps (33M tokens). Raw rows are in `results/sim-t4-4000/`.

| method | outer steps | val loss at 1000 / 2000 / 3000 / 4000 |
|---|---|---|
| DDP | — (4000 syncs) | 1.49 / 1.26 / 1.15 / **1.121** |
| DiLoCo H = 50 | 80 | 1.61 / 1.42 / 1.32 / **1.230** |
| Local SGD H = 50 | 80 | 1.67 / 1.45 / 1.33 / 1.301 |
| Local SGD H = 200 | 20 | 1.70 / 1.45 / 1.32 / 1.267 |
| DiLoCo H = 200 | 20 | 1.80 / 1.53 / 1.43 / 1.361 |

- **The gap to DDP narrows with training.** DiLoCo at H = 50 trails DDP by 0.28 at 800 steps and by 0.11 at 4,000 steps, while sending 50× less.
- **Outer momentum helps only with enough outer steps.** With 80 outer steps (H = 50), DiLoCo's Nesterov outer step beats plain averaging, 1.230 vs 1.301, and leads it at every checkpoint after step 500, where both read 1.98. With 20 outer steps (H = 200) it is *worse*, 1.361 vs 1.267. A plausible reason, not tested here: with so few steps, the momentum buffer carries pseudo-gradients from parameters that have since moved a long way. The outer learning rate and momentum were not tuned per H.
- **Noise level.** The validation estimate uses 48 fixed windows, and single checkpoints move by about ±0.03 (DiLoCo H = 50 reads 1.32 at both 2,500 and 3,000 steps). Gaps under ~0.05 are not reliable. The 0.07 and 0.09 outer-optimizer gaps are larger than that, but each rests on one seed.

## Tests

`pytest -q` runs 21 CPU tests, including two-process gloo checks:
- **DiLoCo with H = 1, η = 1, μ = 0 and SGD inner steps equals synchronous SGD** to 1e-6;
- θ_global is bit-identical on every worker for DDP, Local SGD, DiLoCo, and Streaming DiLoCo with 4-bit Δ;
- the outer Nesterov step matches `torch.optim.SGD(nesterov=True)`; η = 1, μ = 0 equals parameter averaging;
- fragments partition the model contiguously and roughly evenly; every fragment syncs exactly once per H steps on its own offset, with at most one fragment per step;
- the single-process simulator reproduces the two-worker gloo run of DiLoCo to 1e-5;
- 4-bit quantization error stays within half a step, with the right byte count;
- an end-to-end run counts the syncs it should (two rounds per fragment, plus one final sync of the fragment that moved since).

```
pip install -e ".[dev]" && pytest -q
```
