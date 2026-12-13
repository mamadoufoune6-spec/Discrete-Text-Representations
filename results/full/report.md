# Real-data VQ-VAE / RVQ-VAE comparison

Scope: full official train/validation splits; seed 42; test split not loaded.

## Implementation and mathematical checks

The existing `quantiser.py`, `vqvae.py`, `residual_quantisaer.py`, and `rvqvae.py` were preserved. The new trainer reuses the saved BPE tokenizer, cached corpus loader, and the existing RVQVAE implementation. One-stage RVQ was verified equivalent to VQVAE in forward outputs and gradients under matched parameters.
Nearest-neighbour selection, VQ straight-through identity, stopped-gradient loss routing, detached RVQ residuals, and a single global STE passed analytical checks. Gaussian codebooks and non-affine encoder LayerNorm are unchanged.
The old VQ demo logs pre-update loss alongside post-update encoder RMS. This report instead separates online pre-update forward/backward metrics from fixed-weight end-of-epoch train and validation diagnostics. Validation gradient norms are null because evaluation performs no backward pass.

## Settings and controls

```json
{
  "train_tokens": 0,
  "validation_tokens": 0,
  "epochs": 3,
  "stages": [
    1,
    2,
    3
  ],
  "embedding_dim": 256,
  "hidden_dim": 512,
  "codebook_size": 512,
  "beta": 0.25,
  "lr": 0.0001,
  "weight_decay": 0.01,
  "batch_size": 8,
  "sequence_length": 128,
  "seed": 42,
  "device": "cuda",
  "smoke_only": false,
  "max_seconds": 870.0
}
```

Vocabulary: 32000; train tokens: 2,290,432; validation tokens: 246,912.
Omitted incomplete-window tokens: train 107, validation 60.
Targets are X, not shifted Y. Encoder and decoder initial weights are identical across arms. Independent per-stage Gaussian generators make codebook prefixes identical across M; shuffle permutations are precomputed with a separate generator and shared across arms. AdamW settings and token/step budgets are identical. No gradient clipping, loss averaging, EMA, dead-code revival, contextual layers, or other stabilizers were silently added.
The quantization objective remains a **sum** across stages, so increasing M increases the aggregate commitment penalty as well as representational capacity. This comparison does not isolate those two effects.

## CE-selected checkpoint results

| M | Epoch | Parameters | Nominal bits/token | Train CE | Val CE | Recon. perplexity | Token accuracy | Exact 128-token sequence accuracy |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 25,133,568 | 9 | 4.7788 | 4.8846 | 132.23 | 33.80% | 0.00% |
| 2 | 3 | 25,264,640 | 18 | 1.9426 | 1.9843 | 7.27 | 63.10% | 0.00% |
| 3 | 3 | 25,395,712 | 27 | 0.6141 | 0.6419 | 1.90 | 87.04% | 0.00% |

**Reconstruction perplexity is not autoregressive language-model perplexity.** The model receives the same token it is asked to reconstruct.

![Loss and reconstruction accuracy](figures/loss_accuracy.png)

## Frequency reference and seen/unseen performance

Training pilot/full split contains 30,459 token types. The 512 most frequent training types cover **58.37%** of validation occurrences. The oracle top-K validation coverage is 60.39%; this is diagnostic only and is not used in training.
Unseen-in-training validation occurrence fraction: **0.04%**. A deterministic non-contextual single-codebook decoder can output at most K token types, so perfect reconstruction of the entire vocabulary is impossible at K=512.

The existing BPE tokenizer was trained on the official training split. Seen/unseen here refers to token IDs observed by the autoencoder within its configured training budget, not to whether BPE had previously encountered the text.

| M | Seen-token accuracy | Unseen-token accuracy | Unseen CE |
|---:|---:|---:|---:|
| 1 | 33.82% | 0.00% | 19.6399 |
| 2 | 63.12% | 0.00% | 31.7704 |
| 3 | 87.07% | 0.00% | 39.3187 |

## Codebooks and residual approximation

| M | Stage | Codebook loss | Raw commitment | Active/K | Unused | Entropy bits | Assignment perplexity | Residual MSE before → after |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0.5911 | 0.5911 | 38/512 | 92.6% | 4.304 | 19.75 | 0.9996 → 0.5911 |
| 2 | 1 | 0.5175 | 0.5175 | 59/512 | 88.5% | 4.654 | 25.18 | 0.9997 → 0.5175 |
| 2 | 2 | 0.3229 | 0.3229 | 122/512 | 76.2% | 5.928 | 60.87 | 0.5175 → 0.3229 |
| 3 | 1 | 0.4765 | 0.4765 | 56/512 | 89.1% | 4.888 | 29.60 | 0.9998 → 0.4765 |
| 3 | 2 | 0.2800 | 0.2800 | 120/512 | 76.6% | 5.266 | 38.47 | 0.4765 → 0.2800 |
| 3 | 3 | 0.2037 | 0.2037 | 156/512 | 69.5% | 6.179 | 72.46 | 0.2800 → 0.2037 |

Raw commitment and codebook losses have the same MSE value but different gradient routing. The commitment term is multiplied by beta in the objective. Active entries alone can conceal concentrated assignments; entropy, perplexity, and all frequency counts are retained in epoch JSON files. Tuple frequencies are in the per-epoch CSV files.

![Code utilization](figures/codebook_utilization.png)

![Residual errors and encoder RMS](figures/residuals_latents.png)

## Representation cost

| M | Maximum tuples | Observed validation tuples | Nominal bits | Marginal entropy sum | Joint entropy |
|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 38 | 9 | 4.304 | 4.304 |
| 2 | 262,144 | 2,017 | 18 | 10.582 | 8.947 |
| 3 | 134,217,728 | 14,716 | 27 | 16.332 | 10.360 |

## Latent scale, gradients, and compute

| M | Encoder RMS | Codebook RMS by stage | Selected-vector RMS by stage | Final quantized RMS |
|---:|---:|---|---|---:|
| 1 | 0.99982 | [0.2266] | [0.4405] | 0.44046 |
| 2 | 0.99987 | [0.2339, 0.2436] | [0.5181, 0.3904] | 0.75889 |
| 3 | 0.99990 | [0.2385, 0.2338, 0.2253] | [0.5342, 0.3954, 0.268] | 0.91652 |
- M=1: pure instrumented training 126.90s, 54,148 tokens/s, peak allocated training GPU memory 824.9 MiB. Mean pre-update batch gradient norms in the selected epoch: `{"encoder": 4.0337841084454285, "decoder": 1.0386387553127632, "codebook_0": 0.014606493611386646}`. Validation gradient norms are not computed.
- M=2: pure instrumented training 134.32s, 51,157 tokens/s, peak allocated training GPU memory 829.4 MiB. Mean pre-update batch gradient norms in the selected epoch: `{"encoder": 3.1197622862574135, "decoder": 1.375287691823169, "codebook_0": 0.012708176076029181, "codebook_1": 0.0041165217506596435}`. Validation gradient norms are not computed.
- M=3: pure instrumented training 142.72s, 48,146 tokens/s, peak allocated training GPU memory 833.9 MiB. Mean pre-update batch gradient norms in the selected epoch: `{"encoder": 2.6040001847566, "decoder": 1.620117199436916, "codebook_0": 0.009936887216760502, "codebook_1": 0.004487832282929214, "codebook_2": 0.002914419303101537}`. Validation gradient norms are not computed.

## Compression interpretation

Original token IDs need 15 fixed-width bits; training token empirical entropy is 10.662 bits. K^M is an upper bound on index combinations, not proof of reachable or distinct vectors. Two/three codebooks cost 18/27 nominal bits, exceeding the original 15-bit IDs.
No entropy coder or packed bitstream is implemented. Plug-in entropies are finite-sample estimates (joint entropy is especially biased with sparse tuples), not achieved rates. Model/codebook weights and metadata overhead are excluded from nominal bits. Improved reconstruction therefore does not establish improved compression.

![Reconstruction versus representation cost](figures/representation_cost.png)

## Stability, interpretation, and next step

- M=1: final encoder RMS 0.99982; selected assignment perplexities [19.75]; residual-increasing stages none at selected checkpoint; elapsed 183.32s. Per-step finite-gradient guards remained enabled.
- M=2: final encoder RMS 0.99987; selected assignment perplexities [25.18, 60.87]; residual-increasing stages none at selected checkpoint; elapsed 197.72s. Per-step finite-gradient guards remained enabled.
- M=3: final encoder RMS 0.99990; selected assignment perplexities [29.6, 38.47, 72.46]; residual-increasing stages none at selected checkpoint; elapsed 217.77s. Per-step finite-gradient guards remained enabled.

Adding codebooks improved selected reconstruction CE relative to M=1: **True**. Read the measured accuracy and loss together; the 512-type bottleneck makes a single-stage accuracy ceiling intrinsic, while unused codes and highly skewed assignment distributions expose additional optimization limitations.
This remains a token-position-wise lookup/quantization/reconstruction model. It establishes neither contextual language modeling nor semantic understanding or semantic compression.
Do not introduce MS-RVQ as an assumed fix for poor code utilization. The forward/backward mechanics and logging are checked, but balanced usage, representation cost, and reconstruction fidelity remain empirical limitations. A multiscale extension should be a separate controlled experiment after choosing a clearly documented baseline.
Total instrumented run time: 609.35s. Training duration, tokens/s, peak allocated GPU memory, encoder/decoder/codebook gradient norms, all RMS values, and complete stage metrics are preserved in the epoch/step files. Frozen validation is token-weighted; exact-sequence accuracy is sequence-weighted.
Single seed; pilot prefixes may be topic-biased. Norm stability alone is insufficient evidence against orientation/codebook collapse. The user-provided 16-token synthetic results were background motivation, not independently reproduced measurements in this report.

## Reproduction and artifacts

`config.json`, `data.json`, `initialization.json`, and `batch_orders.json` record settings and controls. `source/`, `requirements.txt`, and `tokenizer.json` capture provenance. `mathematical_checks.json` and `smoke_checks.json` record checks. Each `rvq_M/` holds its CE-selected checkpoint, epoch JSON, online step JSONL, and frozen tuple frequencies. `comparison.csv` and `epochs.csv` provide flat exports. PNG/PDF/SVG figures are in `figures/`.
The original learning files and autoregressive baseline were not edited. No GitHub push was performed.

References: [VQ-VAE](https://arxiv.org/abs/1711.00937), [SoundStream/RVQ](https://arxiv.org/abs/2107.03312).

## Saved-checkpoint and indices-only verification

All CE-selected checkpoints were reloaded strictly and reproduced the recorded full evaluation metrics. The decoder was also run on vectors reconstructed only by indexing the saved codebooks; no encoder values were supplied to that decoding path.

| M | Indices-only CE | Indices-only accuracy | Prediction disagreements | Decoded token types |
|---:|---:|---:|---:|---:|
| 1 | 4.884554 | 33.80% | 0 | 37 |
| 2 | 1.984282 | 63.10% | 0 | 1723 |
| 3 | 0.641910 | 87.04% | 0 | 10450 |

STE-versus-lookup latent rounding errors are retained in checkpoint_verification.json. This verifies index-based reconstruction, not a packed or entropy-coded compression scheme.

## Decision

The full-data comparison is a reproducible reference for subsequent work. Keep the three-stage model as the stronger reconstruction baseline and the single-stage model as a bottleneck/optimization control. Do not claim a compression win: 18/27 nominal bits exceed 15, exact-sequence reconstruction is imperfect, and usage remains highly skewed. Before MS-RVQ, explicitly address or accept these limitations; loss averaging, commitment weighting, EMA or dead-code handling should each be separate documented ablations rather than silent fixes.
