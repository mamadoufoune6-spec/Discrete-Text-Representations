# Recorded experiments, 9 December 2026

`pilot/` and `full/` contain existing results, not new measurements from the
repository reorganization. Each includes the complete epoch summaries,
selected-model comparison, settings, data hashes, initialization/order hashes,
mathematical checks, control audits, checkpoint-verification records and plots.
`report.md` in each directory is the historical detailed report.

The original model files used for these experiments are preserved byte for
byte in `learning/original_vqvae/`. Their historical source hashes are retained
in the run configurations. The runnable copy only normalizes the residual
quantizer filename/import; new runs record their own source hashes.

Large checkpoints, per-step logs, raw tuple tables, environment dumps, corpus
cache and redundant tokenizer copies are excluded. Historical checkpoint paths
in JSON describe original artifacts and are not download links. Therefore the
published results can be inspected and replotted, but the historical checkpoint
verification cannot be rerun from this repository alone. Retraining creates
fresh checkpoints and detailed logs under ignored `runs/`.

These are single-seed reconstruction experiments, not next-token language
modeling evaluations. No held-out test results were measured.
