# Discrete-Text-Representations

BPE tokenization followed by VQ-VAE and residual VQ-VAE reconstruction in
PyTorch. This learning-by-building project studies how discrete codebook
capacity, code usage and representation cost affect recovery of real text
tokens. It provides a baseline for later NCM research, not an NCM implementation.

The original model implementations and methodology are preserved. Repository
organization changes imports, paths and entry points; it does not change the
encoder, decoder, quantization objective or optimization schedule.
[`docs/REVIEW.md`](docs/REVIEW.md) distinguishes correctness checks from
experimental limitations.

Standalone BPE development lives in
[BPE-Tokenizer](https://github.com/mamadoufoune6-spec/BPE-Tokenizer).
This repository includes the same tokenizer implementation and JSON so it can
run independently. The earlier
[autoregressive Transformer](https://github.com/mamadoufoune6-spec/BPE-Autoregressive-Transformer)
is a separate project.

## Architecture and motivation

```text
UTF-8 text -> byte-level BPE -> token IDs X [B,T]
   -> Embedding(V,D) -> Linear(D,H) -> GELU -> Linear(H,D)
   -> LayerNorm(D, affine=False) -> z_e [B,T,D]
   -> VQ or M residual VQ stages -> integer codes [B,T,M]
   -> quantized vectors [B,T,D]
   -> Linear(D,H) -> GELU -> Linear(H,V) -> logits [B,T,V]
```

Defaults: V=32,000, D=256, H=512, K=512 entries per codebook and M in {1,2,3}.
The encoder/decoder operate **independently on each token**. There is no
contextual attention, positional encoding, latent prior or autoregressive
decoder. Sequence length 128 controls batching and sequence metrics, not a
receptive field. Targets are input IDs X, not next-token-shifted targets.

BPE supplies reusable variable-length byte fragments. Quantization then maps
each token embedding to learned discrete indices. The experiment asks how well
those indices preserve token identity and how much code capacity is used.

## Mathematical foundations

The BPE stage repeatedly merges the most frequent adjacent pair, counting
occurrences with pre-token frequency weights. Its full derivation and the
custom/native alphabet distinction are documented in the standalone repository.

For encoder output z_e and codebook E, vector quantization chooses

$$k^*=\arg\min_k\|z_e-e_k\|_2^2,\qquad z_q=e_{k^*}.$$

The implementation uses `torch.cdist` for nearest-neighbor selection. With
stop-gradient sg, the straight-through estimator is

$$z_{ST}=z_e+\operatorname{sg}(z_q-z_e).$$

Its forward value is quantized; its reconstruction gradient to z_e is the
identity. Each stage contributes

$$\mathcal L_{VQ}=\|\operatorname{sg}(z_e)-z_q\|_2^2
  +\beta\|z_e-\operatorname{sg}(z_q)\|_2^2,$$

implemented as mean squared errors over batch, time and embedding dimensions.
The first term updates selected codebook vectors; the second commits encoder
outputs to them. Codebooks are initialized with Gaussian standard deviation 0.2;
beta=0.25. There is no EMA update or dead-code replacement.

Residual VQ uses independent stage codebooks:

$$r_0=z_e,\quad q_m=Q_m(r_{m-1}),\quad
  r_m=r_{m-1}-\operatorname{sg}(q_m),\quad
  z_q=\sum_{m=1}^M\operatorname{sg}(q_m).$$

One global straight-through estimator supplies the decoder gradient. Stage
losses are **summed**, not averaged:

$$\mathcal L=\operatorname{CE}(\mathrm{decoder}(z_{ST}),X)
    +\sum_{m=1}^{M}\mathcal L_{VQ,m}.$$

Therefore changing M changes representational capacity, parameter count and
aggregate commitment pressure. This experiment does not isolate capacity alone.
One-stage RVQ matches the original VQ-VAE forward and gradients under matched
weights; analytical checks cover this equivalence and gradient routing.

## Structure

```text
src/bpe_tokenizer.py, train_bpe.py   Python BPE and native training option
src/fast_tokeniser.py               Original native WikiText trainer
src/corpus.py, tokenization.py      Pinned data and saved-tokenizer loading
src/quantiser.py, vqvae.py          Single-stage model
src/residual_quantiser.py, rvqvae.py Residual quantizer and model
src/train_vqvae.py                  Controlled training/validation pipeline
src/vqvae_checks.py                 Analytical checks
src/vqvae_diagnostics.py            Loss, gradient, residual and usage metrics
learning/                          Exact original BPE and VQ learning files
artifacts/                         Shared existing BPE tokenizer JSON
tools/                             Data preparation, reporting and run verification
results/pilot/, results/full/      Recorded metrics, audits and figures
tests/, docs/                      Checks, review and provenance
```

## Installation and data

Tested with Python 3.12 and PyTorch 2.11.0; historical runs used CUDA 12.8 on
an NVIDIA RTX 4080 SUPER (16 GB).

```sh
python -m venv .venv
# Activate: Windows PowerShell .\.venv\Scripts\Activate.ps1
# Activate: Linux/macOS source .venv/bin/activate
python -m pip install -r requirements.txt
```

For the recorded CUDA build, install Torch from its CUDA wheel index first:

```sh
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

The tokenizer is already included. Prepare the corpus explicitly:

```sh
python tools/prepare_data.py
```

This downloads official WikiText-2 raw train/validation data if absent, pinned
to revision `b08601e04326c79dfdd32d625aee71d232d685c3` of `Salesforce/wikitext`.
It does not request the test split; the dataset builder may materialize its
additional cache files. Training and evaluation never load the test split.
Data/cache files are excluded from Git. Set `TEXT_REPRESENTATIONS_CACHE` to
reuse a compatible external datasets cache. Training requires prepared Arrow
files and will fail clearly rather than silently downloading.

## Usage and verification

Unit and analytical tests need no corpus download or GPU:

```sh
python -m unittest discover -s tests -v
```

A short end-to-end run with the original model dimensions:

```sh
python src/train_vqvae.py --train-tokens 1024 --validation-tokens 512 --epochs 1 --device cpu
```

Use `--device cuda` on a compatible GPU. This is a pipeline check, not a useful
trained model. `--smoke-only` runs full-shape forward/backward checks without
optimizer training. Each invocation creates a new timestamped `runs/vqvae/`
directory; existing historical outputs remain untouched.

Reproduce the full experimental configuration, subject to your compute budget:

```sh
python src/train_vqvae.py --train-tokens 0 --validation-tokens 0 --epochs 3 --stages 1 2 3 --device cuda --max-seconds 870
```

The historical full run took 609.4 seconds; hardware and package differences
can change runtime/results. The cap is checked between work units, not enforced
as a hard process timeout. Outputs include configurations, source/tokenizer
snapshots, hashes, events, per-step diagnostics, frozen epoch evaluations,
tuple frequencies and validation-CE-selected checkpoints. Checkpoints are local
run products, not included in this repository.

For a newly completed full run directory:

```sh
python tools/audit_vqvae.py runs/vqvae/<run-id>
python tools/verify_vqvae.py runs/vqvae/<run-id>
```

The checkpoint verifier currently requires CUDA and local checkpoints/logs;
unit tests and training support CPU. It checks strict loading, metric
reproduction and decoder predictions from code indices alone. It cannot be
run on the curated historical result directories, which omit checkpoints.

Plot either recorded metrics or a new completed run:

```sh
python -m pip install -r requirements-plots.txt
python tools/report_vqvae.py results/full
```

Reporting rewrites report/figure outputs at the supplied destination. Existing
PNG, PDF and SVG plots are included, so plotting dependencies are optional.
BPE training uses `src/train_bpe.py`; see its `--help` and the companion repository.

## Recorded results

These existing single-seed runs were completed on **9 December 2026**, before
repository separation. All selected checkpoints are epoch 3, chosen by lowest
frozen validation reconstruction CE. Reconstruction perplexity is exp(CE);
it is not autoregressive language-model perplexity.

| Codebooks | Pilot validation CE | Pilot token accuracy | Full validation CE | Full token accuracy | Nominal bits/token |
|---:|---:|---:|---:|---:|---:|
| 1 | 7.4391 | 12.96% | 4.8846 | 33.80% | 9 |
| 2 | 6.5421 | 24.31% | 1.9843 | 63.10% | 18 |
| 3 | 6.1506 | 31.37% | 0.6419 | 87.04% | 27 |

The pilot used 99,968 training / 19,968 validation tokens and 294 optimizer
steps per model. Full data used 2,290,432 / 246,912 tokens and 6,711 steps per
model. Complete non-overlapping 128-token windows were retained; trailing
omissions are recorded. The saved BPE was fit on training text only.

Controls: same encoder/decoder initialization, matched codebook prefixes,
identical epoch batch permutations, AdamW at 1e-4 with weight decay 0.01,
batch size 8, beta 0.25, three epochs and seed 42. End-of-epoch train/validation
metrics use frozen weights; online metrics use pre-update forwards/backwards.
Pilot and full runs differ in both data exposure and optimizer-step count.

![Full-data reconstruction curves](results/full/figures/loss_accuracy.png)

See [`results/README.md`](results/README.md),
[full report](results/full/report.md), [pilot report](results/pilot/report.md)
and [machine-readable comparison](results/full/comparison.csv).
Recorded checkpoint verification reproduced selected metrics and found zero
prediction disagreements when decoding from integer indices alone.

## Interpretation and limitations

- Full-data active-code counts were [38], [59,122], and [56,120,156] out of
  512 per stage. Utilization remains concentrated despite stable encoder RMS.
- Single-stage accuracy 33.80% is below the 58.37% validation coverage of the
  512 most frequent training types. Its decoder produced only 37 distinct types.
- Exact 128-token sequence reconstruction was **0% for all three models**.
  All had 0% accuracy on unseen token types; full validation had 98 such
  occurrences. High average token accuracy does not imply lossless recovery.
- This is non-contextual token reconstruction, with no evidence of semantic
  understanding, generative performance or semantic compression.
- M codebooks give at most K^M index combinations, not guaranteed distinct or
  reachable vectors. Nominal storage is M log2(K): 9/18/27 bits versus 15
  fixed-width bits for a 32,000-way BPE ID. Two/three stages cost more nominal
  bits than the original IDs, despite better reconstruction.
- Joint assignment entropies (4.304/8.947/10.360 bits) are plug-in estimates,
  not achieved compressed sizes. No bit packing or entropy coder exists;
  codebook/model overhead is excluded.
- One seed, no confidence intervals, no held-out test evaluation, and no
  controlled loss-weighting or architecture ablation. Results are exploratory.

![Representation cost](results/full/figures/representation_cost.png)

The mathematical components provide a checked baseline. Better code use,
rate-versus-reconstruction evaluation and repeated-seed experiments remain
open work. EMA, code revival, multiscale quantization, contextual encoders and
NCM generation were not added during repository preparation.
