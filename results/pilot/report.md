# Real-data VQ-VAE / RVQ-VAE comparison

Scope: contiguous-prefix pilot; seed 42; test split not loaded.

## Implementation and mathematical checks

The existing `quantiser.py`, `vqvae.py`, `residual_quantisaer.py`, and `rvqvae.py` were preserved. The new trainer reuses the saved BPE tokenizer, cached corpus loader, and the existing RVQVAE implementation. One-stage RVQ was verified equivalent to VQVAE in forward outputs and gradients under matched parameters.
Nearest-neighbour selection, VQ straight-through identity, stopped-gradient loss routing, detached RVQ residuals, and a single global STE passed analytical checks. Gaussian codebooks and non-affine encoder LayerNorm are unchanged.
The old VQ demo logs pre-update loss alongside post-update encoder RMS. This report instead separates online pre-update forward/backward metrics from fixed-weight end-of-epoch train and validation diagnostics. Validation gradient norms are null because evaluation performs no backward pass.

## Settings and controls

```json
{
  "train_tokens": 100000,
  "validation_tokens": 20000,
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
  "smoke_only": false
}
```

Vocabulary: 32000; train tokens: 99,968; validation tokens: 19,968.
Omitted incomplete-window tokens: train 32, validation 32.
Targets are X, not shifted Y. Encoder and decoder initial weights are identical across arms. Independent per-stage Gaussian generators make codebook prefixes identical across M; shuffle permutations are precomputed with a separate generator and shared across arms. AdamW settings and token/step budgets are identical. No gradient clipping, loss averaging, EMA, dead-code revival, contextual layers, or other stabilizers were silently added.
The quantization objective remains a **sum** across stages, so increasing M increases the aggregate commitment penalty as well as representational capacity. This comparison does not isolate those two effects.

## CE-selected checkpoint results

| M | Epoch | Parameters | Nominal bits/token | Train CE | Val CE | Recon. perplexity | Token accuracy | Exact 128-token sequence accuracy |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 25,133,568 | 9 | 6.9839 | 7.4391 | 1701.29 | 12.96% | 0.00% |
| 2 | 3 | 25,264,640 | 18 | 5.9265 | 6.5421 | 693.71 | 24.31% | 0.00% |
| 3 | 3 | 25,395,712 | 27 | 5.4547 | 6.1506 | 468.98 | 31.37% | 0.00% |

**Reconstruction perplexity is not autoregressive language-model perplexity.** The model receives the same token it is asked to reconstruct.

![Loss and reconstruction accuracy](figures/loss_accuracy.png)

## Frequency reference and seen/unseen performance

Training pilot/full split contains 11,977 token types. The 512 most frequent training types cover **55.75%** of validation occurrences. The oracle top-K validation coverage is 68.60%; this is diagnostic only and is not used in training.
Unseen-in-training validation occurrence fraction: **9.53%**. A deterministic non-contextual single-codebook decoder can output at most K token types, so perfect reconstruction of the entire vocabulary is impossible at K=512.

The existing BPE tokenizer was trained on the official training split. Seen/unseen here refers to token IDs observed by the autoencoder within its configured training budget, not to whether BPE had previously encountered the text.

| M | Seen-token accuracy | Unseen-token accuracy | Unseen CE |
|---:|---:|---:|---:|
| 1 | 14.33% | 0.00% | 12.4749 |
| 2 | 26.87% | 0.00% | 13.1829 |
| 3 | 34.67% | 0.00% | 13.3768 |

## Codebooks and residual approximation

| M | Stage | Codebook loss | Raw commitment | Active/K | Unused | Entropy bits | Assignment perplexity | Residual MSE before → after |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0.8495 | 0.8495 | 96/512 | 81.2% | 2.439 | 5.42 | 0.9993 → 0.8495 |
| 2 | 1 | 0.8892 | 0.8892 | 198/512 | 61.3% | 3.537 | 11.61 | 0.9997 → 0.8892 |
| 2 | 2 | 0.7683 | 0.7683 | 247/512 | 51.8% | 3.384 | 10.44 | 0.8892 → 0.7683 |
| 3 | 1 | 0.8787 | 0.8787 | 165/512 | 67.8% | 3.520 | 11.47 | 0.9997 → 0.8787 |
| 3 | 2 | 0.7908 | 0.7908 | 324/512 | 36.7% | 3.946 | 15.41 | 0.8787 → 0.7908 |
| 3 | 3 | 0.7023 | 0.7023 | 379/512 | 26.0% | 5.624 | 49.32 | 0.7908 → 0.7023 |

Raw commitment and codebook losses have the same MSE value but different gradient routing. The commitment term is multiplied by beta in the objective. Active entries alone can conceal concentrated assignments; entropy, perplexity, and all frequency counts are retained in epoch JSON files. Tuple frequencies are in the per-epoch CSV files.

![Code utilization](figures/codebook_utilization.png)

![Residual errors and encoder RMS](figures/residuals_latents.png)

## Representation cost

| M | Maximum tuples | Observed validation tuples | Nominal bits | Marginal entropy sum | Joint entropy |
|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 96 | 9 | 2.439 | 2.439 |
| 2 | 262,144 | 912 | 18 | 6.921 | 6.142 |
| 3 | 134,217,728 | 3,031 | 27 | 13.090 | 8.934 |

## Latent scale, gradients, and compute

| M | Encoder RMS | Codebook RMS by stage | Selected-vector RMS by stage | Final quantized RMS |
|---:|---:|---|---|---:|
| 1 | 0.99967 | [0.2003] | [0.2145] | 0.21447 |
| 2 | 0.99984 | [0.2003, 0.2002] | [0.2092, 0.2095] | 0.31004 |
| 3 | 0.99986 | [0.2003, 0.2001, 0.1997] | [0.1999, 0.211, 0.2029] | 0.37765 |
- M=1: pure instrumented training 4.01s, 74,796 tokens/s, peak allocated training GPU memory 824.9 MiB. Mean pre-update batch gradient norms in the selected epoch: `{"encoder": 1.7467385469650736, "decoder": 0.5738344146889083, "codebook_0": 0.042975553406440485}`. Validation gradient norms are not computed.
- M=2: pure instrumented training 5.98s, 50,137 tokens/s, peak allocated training GPU memory 829.4 MiB. Mean pre-update batch gradient norms in the selected epoch: `{"encoder": 1.4068325028127553, "decoder": 0.618505808771873, "codebook_0": 0.03290898584741719, "codebook_1": 0.027769977797050864}`. Validation gradient norms are not computed.
- M=3: pure instrumented training 5.29s, 56,745 tokens/s, peak allocated training GPU memory 833.9 MiB. Mean pre-update batch gradient norms in the selected epoch: `{"encoder": 1.023245948309801, "decoder": 0.596435004959301, "codebook_0": 0.023177150237773145, "codebook_1": 0.0272954596700717, "codebook_2": 0.014088106151594192}`. Validation gradient norms are not computed.

## Compression interpretation

Original token IDs need 15 fixed-width bits; training token empirical entropy is 10.185 bits. K^M is an upper bound on index combinations, not proof of reachable or distinct vectors. Two/three codebooks cost 18/27 nominal bits, exceeding the original 15-bit IDs.
No entropy coder or packed bitstream is implemented. Plug-in entropies are finite-sample estimates (joint entropy is especially biased with sparse tuples), not achieved rates. Model/codebook weights and metadata overhead are excluded from nominal bits. Improved reconstruction therefore does not establish improved compression.

![Reconstruction versus representation cost](figures/representation_cost.png)

## Stability, interpretation, and next step

- M=1: final encoder RMS 0.99967; selected assignment perplexities [5.42]; residual-increasing stages none at selected checkpoint; elapsed 6.93s. Per-step finite-gradient guards remained enabled.
- M=2: final encoder RMS 0.99984; selected assignment perplexities [11.61, 10.44]; residual-increasing stages none at selected checkpoint; elapsed 9.88s. Per-step finite-gradient guards remained enabled.
- M=3: final encoder RMS 0.99986; selected assignment perplexities [11.47, 15.41, 49.32]; residual-increasing stages none at selected checkpoint; elapsed 8.81s. Per-step finite-gradient guards remained enabled.

Adding codebooks improved selected reconstruction CE relative to M=1: **True**. Read the measured accuracy and loss together; the 512-type bottleneck makes a single-stage accuracy ceiling intrinsic, while unused codes and highly skewed assignment distributions expose additional optimization limitations.
This remains a token-position-wise lookup/quantization/reconstruction model. It establishes neither contextual language modeling nor semantic understanding or semantic compression.
Do not introduce MS-RVQ as an assumed fix for poor code utilization. The forward/backward mechanics and logging are checked, but balanced usage, representation cost, and reconstruction fidelity remain empirical limitations. A multiscale extension should be a separate controlled experiment after choosing a clearly documented baseline.
Total instrumented run time: 35.73s. Training duration, tokens/s, peak allocated GPU memory, encoder/decoder/codebook gradient norms, all RMS values, and complete stage metrics are preserved in the epoch/step files. Frozen validation is token-weighted; exact-sequence accuracy is sequence-weighted.
Single seed; pilot prefixes may be topic-biased. Norm stability alone is insufficient evidence against orientation/codebook collapse. The user-provided 16-token synthetic results were background motivation, not independently reproduced measurements in this report.

## Reproduction and artifacts

`config.json`, `data.json`, `initialization.json`, and `batch_orders.json` record settings and controls. `source/`, `requirements.txt`, and `tokenizer.json` capture provenance. `mathematical_checks.json` and `smoke_checks.json` record checks. Each `rvq_M/` holds its CE-selected checkpoint, epoch JSON, online step JSONL, and frozen tuple frequencies. `comparison.csv` and `epochs.csv` provide flat exports. PNG/PDF/SVG figures are in `figures/`.
The original learning files and autoregressive baseline were not edited. No GitHub push was performed.

References: [VQ-VAE](https://arxiv.org/abs/1711.00937), [SoundStream/RVQ](https://arxiv.org/abs/2107.03312).

## Saved-checkpoint and indices-only verification

All CE-selected checkpoints were reloaded strictly and reproduced the recorded full evaluation metrics. The decoder was also run on vectors reconstructed only by indexing the saved codebooks; no encoder values were supplied to that decoding path.

| M | Indices-only CE | Indices-only accuracy | Prediction disagreements | Decoded token types |
|---:|---:|---:|---:|---:|
| 1 | 7.439143 | 12.96% | 0 | 17 |
| 2 | 6.542059 | 24.31% | 0 | 21 |
| 3 | 6.150552 | 31.37% | 0 | 30 |

STE-versus-lookup latent rounding errors are retained in checkpoint_verification.json. This verifies index-based reconstruction, not a packed or entropy-coded compression scheme.

## Decision

The pilot was followed by a separately approved, controlled full-data run. See the companion full-data report for the stronger baseline.
