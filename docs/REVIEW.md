# Implementation review and packaging changes

## Confirmed correctness on targeted checks

Nearest-code selection, loss stop-gradient routing, single global RVQ STE,
detached residuals and one-stage forward/gradient equivalence are covered by
`vqvae_checks.verify_math`. Reconstruction targets are X. No next-token shift
is used by the reconstruction trainer. The decoder can reconstruct its input
vectors using integer indices and codebook lookups alone.

## Confirmed limitations

1. The original `learning/original_vqvae/vqvae.py` toy demonstration steps the
   optimizer before computing its displayed encoder RMS. This mixes pre-update
   logits/loss with post-update RMS. The learning copy is preserved. The
   controlled trainer already uses consistent pre-update and frozen metrics.
2. Quantization losses are summed across stages. More stages therefore also
   increase encoder commitment pressure. Comparing stages alone does not
   identify the effect of capacity independently of objective weighting.
3. The models are deterministic per-token MLPs with no context. Codebook
   underutilization, unseen-type failure and zero exact-sequence accuracy
   materially limit interpretation. Reconstruction accuracy is not generation.
4. The legacy BPE script loads data on import and has an observed-byte alphabet.
   The import-safe packaged API avoids loading side effects and retains its
   existing missing-byte rejection. See the standalone repository review.

## Packaging changes, without architectural changes

- Exact originals are retained under `learning/`, with SHA-256 provenance.
- `residual_quantisaer.py` becomes `residual_quantiser.py` in runnable code;
  imports and new-run source-snapshot lists follow that spelling. Original
  byte-exact source/hash records remain in the historical results.
- `tokenization.py` loads the same saved tokenizer, removing an unrelated
  autoregressive Dataset import. Model inputs and IDs do not change.
- New output directories live under ignored `runs/`; historical metrics are
  curated under `results/`. Data loading accepts an external cache location.
- Explicit data preparation accommodates Arrow-cache layout differences.
- BPE state is scoped to a training call; pair counting, tie policy and merge
  order are checked against the archived learning functions.

No EMA, dead-code revival, loss averaging, weight tying, contextual network,
special-token policy change or training-schedule change was introduced.
Historical checkpoint paths in JSON describe omitted local artifacts. Large
weights, corpus/cache contents, personal paths and environment dumps are not
distributed. New runs record their own source hashes.

The checkpoint verification utility assumes CUDA; the models, mathematical
tests and training CLI support CPU. This is documented rather than silently
broadening the original utility. Existing scientific limitations are retained.
