# Verification — 13 December 2026

Verified with Python 3.12.10, tokenizers 0.23.3, datasets 5.2.0 and PyTorch
2.11.0+cu128, using the existing RTX 4080 SUPER and cached WikiText Arrow files.
No dependencies were installed, duplicate dataset downloaded or long experiment run.

Commands run from the repository root, with `TEXT_REPRESENTATIONS_CACHE` pointing
to the existing compatible datasets cache:

```sh
python -m unittest discover -s tests -v
python src/train_vqvae.py --train-tokens 1024 --validation-tokens 512 --epochs 1 --device cuda --max-seconds 120
python tools/audit_vqvae.py runs/vqvae/<verification-run>
python tools/verify_vqvae.py runs/vqvae/<verification-run>
python tools/report_vqvae.py runs/vqvae/<verification-run>
```

All six tests passed, including seven analytical quantizer checks, original BPE
equivalence, code-only decoder equality and a tiny optimizer step. The actual
training pipeline completed all three stage counts at original dimensions in
15.3 seconds. Shape checks, finite gradients, optimizer updates, checkpoint saving,
control audit and strict checkpoint reloading passed. Index-only decoding had
zero prediction disagreements for all models. Reporting generated PNG/PDF/SVG.

This tiny run is only a pipeline check; it is not included as a scientific result.
Its local artifacts are ignored by Git. Historical pilot/full numbers were not
retrained. Their existing checkpoint verification records are included as historical
evidence; the large historical checkpoints are excluded.

The model ASTs match the originals after the residual import spelling is normalized.
Archived learning files match original bytes and historical model hashes. The
included BPE artifact matches both historical runs' recorded tokenizer hash. Local
Markdown links and source syntax were also checked.
See [verification.json](verification.json) for the portable verification record.
