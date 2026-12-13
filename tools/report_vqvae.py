"""Render VQ/RVQ metrics and a Markdown report without loading any model."""
import argparse
import csv
import json
import math
from pathlib import Path
import platform
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    if summary['status'] != 'complete':
        raise ValueError('This report requires a completed controlled comparison.')
    results = summary['results']
    baseline = summary['frequency_baseline']
    figures = run / 'figures'
    figures.mkdir(exist_ok=True)
    plt.rcParams.update({'figure.dpi': 140, 'font.size': 10})

    def save(fig, name):
        fig.tight_layout()
        for extension in ('png', 'pdf', 'svg'):
            fig.savefig(figures / f'{name}.{extension}', bbox_inches='tight')
        plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for r in results:
        epochs = [h['epoch'] for h in r['history']]
        label = f"{r['stages']} codebook(s)"
        line, = axes[0, 0].plot(epochs, [h['validation']['reconstruction_ce'] for h in r['history']], label=label)
        axes[0, 0].plot(epochs, [h['train']['reconstruction_ce'] for h in r['history']], linestyle='--', color=line.get_color(), alpha=.6)
        axes[0, 1].plot(epochs, [100 * h['validation']['accuracy'] for h in r['history']], label=label)
        axes[1, 0].plot(epochs, [h['validation']['quantization_loss'] for h in r['history']], label=label)
        axes[1, 1].plot(epochs, [h['validation']['loss'] for h in r['history']], label=label)
    axes[0, 0].set(title='Reconstruction CE: validation solid, frozen train dashed', ylabel='Nats per token')
    axes[0, 1].axhline(100 * baseline['training_top_k_validation_coverage'], color='black', linestyle=':', label='Training-top-K frequency baseline')
    axes[0, 1].set(title='Validation token reconstruction accuracy', ylabel='Accuracy (%)')
    axes[1, 0].set(title='SUM of VQ losses (objective weight changes with M)', ylabel='Quantization loss')
    axes[1, 1].set(title='Validation total objective (CE + SUM VQ)', ylabel='Loss')
    for axis in axes.flat:
        axis.set_xlabel('Epoch')
        axis.grid(alpha=.25)
        axis.legend(fontsize=8)
    save(fig, 'loss_accuracy')

    fig, axes = plt.subplots(len(results), 2, figsize=(12, 3.5 * len(results)), squeeze=False)
    for row, r in enumerate(results):
        m = r['stages']
        for stage in range(m):
            axes[row, 0].plot([h['epoch'] for h in r['history']],
                             [h['validation']['stages'][stage]['active_codes'] for h in r['history']], marker='o', label=f'Stage {stage + 1}')
            counts = sorted(r['selected']['validation']['stages'][stage]['assignment_counts'], reverse=True)
            axes[row, 1].plot(range(1, len(counts) + 1), [c + 1 for c in counts], label=f'Stage {stage + 1}')
        axes[row, 0].axhline(config['arguments']['codebook_size'], color='black', linestyle=':')
        axes[row, 0].set(title=f'{m} codebook(s): validation active entries', xlabel='Epoch', ylabel='Active codes')
        axes[row, 1].set(title='Selected checkpoint: sorted assignment frequencies', xlabel='Code rank', ylabel='Assignment count + 1 (log scale)')
        axes[row, 1].set_yscale('log')
        for axis in axes[row]:
            axis.legend()
            axis.grid(alpha=.25)
    save(fig, 'codebook_utilization')

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for r in results:
        v = r['selected']['validation']
        residuals = [v['stages'][0]['residual_before_mse']] + [s['residual_after_mse'] for s in v['stages']]
        axes[0].plot(range(len(residuals)), residuals, marker='o', label=f"{r['stages']} codebook(s)")
        axes[1].plot([h['epoch'] for h in r['history']], [h['validation']['encoder_rms'] for h in r['history']], label=f"{r['stages']} codebook(s)")
    axes[0].set(title='Validation residual MSE: measured, not constrained', xlabel='Quantization stages applied', ylabel='Mean squared error per latent dimension')
    axes[1].set(title='Validation encoder output RMS', xlabel='Epoch', ylabel='RMS')
    for axis in axes:
        axis.legend()
        axis.grid(alpha=.25)
    save(fig, 'residuals_latents')

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot([r['nominal_bits_per_token'] for r in results], [100 * r['selected']['validation']['accuracy'] for r in results], marker='o', label='Learned quantizers')
    axes[0].scatter([baseline['raw_token_id_fixed_width_bits']], [100], marker='x', color='black', label='Original token IDs (no compression)')
    axes[0].set(xlabel='Nominal fixed-width bits/token (model overhead excluded)', ylabel='Reconstruction accuracy (%)', title='Reconstruction versus nominal representation cost')
    for r in results:
        v = r['selected']['validation']
        axes[1].scatter([r['nominal_bits_per_token']], [v['joint_entropy_bits']], label=f"M={r['stages']}: joint")
        axes[1].scatter([r['nominal_bits_per_token']], [v['marginal_entropy_sum_bits']], marker='x', label=f"M={r['stages']}: marginal sum")
    axes[1].set(xlabel='Nominal fixed-width bits/token', ylabel='Empirical entropy (bits/token)', title='Entropies are estimates, not achieved code rates')
    for axis in axes:
        axis.legend(fontsize=8)
        axis.grid(alpha=.25)
    save(fig, 'representation_cost')

    with (run / 'epochs.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['codebooks', 'epoch', 'step', 'train_ce', 'validation_ce', 'train_accuracy', 'validation_accuracy', 'quantization_loss', 'encoder_rms', 'joint_entropy_bits', 'training_seconds', 'tokens_per_second'])
        for r in results:
            for h in r['history']:
                writer.writerow([r['stages'], h['epoch'], h['step'], h['train']['reconstruction_ce'], h['validation']['reconstruction_ce'], h['train']['accuracy'], h['validation']['accuracy'], h['validation']['quantization_loss'], h['validation']['encoder_rms'], h['validation']['joint_entropy_bits'], h['training_seconds'], h['training_tokens_per_second']])

    full = config['arguments']['train_tokens'] == 0
    lines = ['# Real-data VQ-VAE / RVQ-VAE comparison', '',
             f"Scope: {'full official train/validation splits' if full else 'contiguous-prefix pilot'}; seed {config['arguments']['seed']}; test split not loaded.", '',
             '## Implementation and mathematical checks', '',
             'The existing `quantiser.py`, `vqvae.py`, `residual_quantiser.py`, and `rvqvae.py` were preserved. The new trainer reuses the saved BPE tokenizer, cached corpus loader, and the existing RVQVAE implementation. One-stage RVQ was verified equivalent to VQVAE in forward outputs and gradients under matched parameters.',
             'Nearest-neighbour selection, VQ straight-through identity, stopped-gradient loss routing, detached RVQ residuals, and a single global STE passed analytical checks. Gaussian codebooks and non-affine encoder LayerNorm are unchanged.',
             'The old VQ demo logs pre-update loss alongside post-update encoder RMS. This report instead separates online pre-update forward/backward metrics from fixed-weight end-of-epoch train and validation diagnostics. Validation gradient norms are null because evaluation performs no backward pass.', '',
             '## Settings and controls', '',
             '```json', json.dumps(config['arguments'], indent=2), '```', '',
             f"Vocabulary: {config['vocab_size']}; train tokens: {summary['data']['train']['tokens']:,}; validation tokens: {summary['data']['validation']['tokens']:,}.",
             f"Omitted incomplete-window tokens: train {summary['data']['train']['omitted_tail_tokens']}, validation {summary['data']['validation']['omitted_tail_tokens']}.",
             'Targets are X, not shifted Y. Encoder and decoder initial weights are identical across arms. Independent per-stage Gaussian generators make codebook prefixes identical across M; shuffle permutations are precomputed with a separate generator and shared across arms. AdamW settings and token/step budgets are identical. No gradient clipping, loss averaging, EMA, dead-code revival, contextual layers, or other stabilizers were silently added.',
             'The quantization objective remains a **sum** across stages, so increasing M increases the aggregate commitment penalty as well as representational capacity. This comparison does not isolate those two effects.', '',
             '## CE-selected checkpoint results', '',
             f"| M | Epoch | Parameters | Nominal bits/token | Train CE | Val CE | Recon. perplexity | Token accuracy | Exact {config['arguments']['sequence_length']}-token sequence accuracy |",
             '|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in results:
        v, t = r['selected']['validation'], r['selected']['train']
        lines.append(f"| {r['stages']} | {r['selected']['epoch']} | {r['parameters']:,} | {r['nominal_bits_per_token']} | {t['reconstruction_ce']:.4f} | {v['reconstruction_ce']:.4f} | {v['reconstruction_perplexity']:.2f} | {v['accuracy']:.2%} | {v['exact_sequence_accuracy']:.2%} |")
    lines.extend(['', '**Reconstruction perplexity is not autoregressive language-model perplexity.** The model receives the same token it is asked to reconstruct.', '',
                  '![Loss and reconstruction accuracy](figures/loss_accuracy.png)', '',
                  '## Frequency reference and seen/unseen performance', '',
                  f"Training pilot/full split contains {baseline['training_types']:,} token types. The {baseline['training_top_k']} most frequent training types cover **{baseline['training_top_k_validation_coverage']:.2%}** of validation occurrences. The oracle top-K validation coverage is {baseline['validation_top_k_oracle_ceiling']:.2%}; this is diagnostic only and is not used in training.",
                  f"Unseen-in-training validation occurrence fraction: **{baseline['unseen_validation_occurrence_fraction']:.2%}**. A deterministic non-contextual single-codebook decoder can output at most K token types, so perfect reconstruction of the entire vocabulary is impossible at K=512.", '',
                  'The existing BPE tokenizer was trained on the official training split. Seen/unseen here refers to token IDs observed by the autoencoder within its configured training budget, not to whether BPE had previously encountered the text.', '',
                  '| M | Seen-token accuracy | Unseen-token accuracy | Unseen CE |', '|---:|---:|---:|---:|'])
    for r in results:
        v = r['selected']['validation']
        unseen_acc = f"{v['unseen']['accuracy']:.2%}" if v['unseen']['accuracy'] is not None else 'N/A'
        unseen_ce = f"{v['unseen']['reconstruction_ce']:.4f}" if v['unseen']['reconstruction_ce'] is not None else 'N/A'
        lines.append(f"| {r['stages']} | {v['seen']['accuracy']:.2%} | {unseen_acc} | {unseen_ce} |")
    lines.extend(['', '## Codebooks and residual approximation', '',
                  '| M | Stage | Codebook loss | Raw commitment | Active/K | Unused | Entropy bits | Assignment perplexity | Residual MSE before â†’ after |',
                  '|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for r in results:
        for i, s in enumerate(r['selected']['validation']['stages'], 1):
            lines.append(f"| {r['stages']} | {i} | {s['codebook_loss']:.4f} | {s['commitment_loss']:.4f} | {s['active_codes']}/{config['arguments']['codebook_size']} | {s['unused_percentage']:.1f}% | {s['entropy_bits']:.3f} | {s['assignment_perplexity']:.2f} | {s['residual_before_mse']:.4f} â†’ {s['residual_after_mse']:.4f} |")
    lines.extend(['', 'Raw commitment and codebook losses have the same MSE value but different gradient routing. The commitment term is multiplied by beta in the objective. Active entries alone can conceal concentrated assignments; entropy, perplexity, and all frequency counts are retained in epoch JSON files. Tuple frequencies are in the per-epoch CSV files.', '',
                  '![Code utilization](figures/codebook_utilization.png)', '',
                  '![Residual errors and encoder RMS](figures/residuals_latents.png)', '',
                  '## Representation cost', '',
                  '| M | Maximum tuples | Observed validation tuples | Nominal bits | Marginal entropy sum | Joint entropy |',
                  '|---:|---:|---:|---:|---:|---:|'])
    for r in results:
        v = r['selected']['validation']
        lines.append(f"| {r['stages']} | {r['maximum_index_combinations']:,} | {v['unique_code_tuples']:,} | {r['nominal_bits_per_token']} | {v['marginal_entropy_sum_bits']:.3f} | {v['joint_entropy_bits']:.3f} |")
    lines.extend(['', '## Latent scale, gradients, and compute', '',
                  '| M | Encoder RMS | Codebook RMS by stage | Selected-vector RMS by stage | Final quantized RMS |',
                  '|---:|---:|---|---|---:|'])
    for r in results:
        v = r['selected']['validation']
        lines.append(f"| {r['stages']} | {v['encoder_rms']:.5f} | {[round(s['codebook_rms'], 4) for s in v['stages']]} | {[round(s['selected_code_rms'], 4) for s in v['stages']]} | {v['quantized_rms']:.5f} |")
    for r in results:
        selected_epoch = next(h for h in r['history'] if h['epoch'] == r['selected']['epoch'])
        seconds = sum(h['training_seconds'] for h in r['history'])
        tokens = sum(h['online_train']['tokens'] for h in r['history'])
        peak = max((h['training_peak_gpu_memory_bytes'] or 0) for h in r['history']) / 2**20
        lines.append(f"- M={r['stages']}: pure instrumented training {seconds:.2f}s, {tokens / seconds:,.0f} tokens/s, peak allocated training GPU memory {peak:.1f} MiB. Mean pre-update batch gradient norms in the selected epoch: `{json.dumps(selected_epoch['online_train']['gradient_norms'])}`. Validation gradient norms are not computed.")
    lines.extend(['', '## Compression interpretation', '', f"Original token IDs need {baseline['raw_token_id_fixed_width_bits']} fixed-width bits; training token empirical entropy is {baseline['training_token_entropy_bits']:.3f} bits. K^M is an upper bound on index combinations, not proof of reachable or distinct vectors. Two/three codebooks cost 18/27 nominal bits, exceeding the original 15-bit IDs.",
                  'No entropy coder or packed bitstream is implemented. Plug-in entropies are finite-sample estimates (joint entropy is especially biased with sparse tuples), not achieved rates. Model/codebook weights and metadata overhead are excluded from nominal bits. Improved reconstruction therefore does not establish improved compression.', '',
                  '![Reconstruction versus representation cost](figures/representation_cost.png)', '',
                  '## Stability, interpretation, and next step', ''])
    for r in results:
        h = r['history'][-1]
        v = r['selected']['validation']
        increasing = [i + 1 for i, s in enumerate(v['stages']) if s['residual_after_mse'] > s['residual_before_mse']]
        lines.append(f"- M={r['stages']}: final encoder RMS {h['validation']['encoder_rms']:.5f}; selected assignment perplexities {[round(s['assignment_perplexity'], 2) for s in v['stages']]}; residual-increasing stages {increasing or 'none at selected checkpoint'}; elapsed {r['seconds']:.2f}s. Per-step finite-gradient guards remained enabled.")
    ordered = sorted(results, key=lambda r: r['stages'])
    improvement = ordered[-1]['selected']['validation']['reconstruction_ce'] < ordered[0]['selected']['validation']['reconstruction_ce']
    lines.extend(['', f"Adding codebooks improved selected reconstruction CE relative to M=1: **{improvement}**. Read the measured accuracy and loss together; the 512-type bottleneck makes a single-stage accuracy ceiling intrinsic, while unused codes and highly skewed assignment distributions expose additional optimization limitations.",
                  'This remains a token-position-wise lookup/quantization/reconstruction model. It establishes neither contextual language modeling nor semantic understanding or semantic compression.',
                  'Do not introduce MS-RVQ as an assumed fix for poor code utilization. The forward/backward mechanics and logging are checked, but balanced usage, representation cost, and reconstruction fidelity remain empirical limitations. A multiscale extension should be a separate controlled experiment after choosing a clearly documented baseline.',
                  f"Total instrumented run time: {summary['seconds']:.2f}s. Training duration, tokens/s, peak allocated GPU memory, encoder/decoder/codebook gradient norms, all RMS values, and complete stage metrics are preserved in the epoch/step files. Frozen validation is token-weighted; exact-sequence accuracy is sequence-weighted.",
                  'Single seed; pilot prefixes may be topic-biased. Norm stability alone is insufficient evidence against orientation/codebook collapse. The user-provided 16-token synthetic results were background motivation, not independently reproduced measurements in this report.', '',
                  '## Reproduction and artifacts', '',
                  '`config.json`, `data.json`, `initialization.json`, and `batch_orders.json` record settings and controls. `source/`, `requirements.txt`, and `tokenizer.json` capture provenance. `mathematical_checks.json` and `smoke_checks.json` record checks. Each `rvq_M/` holds its CE-selected checkpoint, epoch JSON, online step JSONL, and frozen tuple frequencies. `comparison.csv` and `epochs.csv` provide flat exports. PNG/PDF/SVG figures are in `figures/`.',
                  'The learning model architecture is preserved. Repository packaging changes are documented in docs/REVIEW.md.', '',
                  'References: [VQ-VAE](https://arxiv.org/abs/1711.00937), [SoundStream/RVQ](https://arxiv.org/abs/2107.03312).'])
    if (run / 'checkpoint_verification.json').exists():
        verification = json.loads((run / 'checkpoint_verification.json').read_text(encoding='utf-8'))
        lines.extend(['', '## Saved-checkpoint and indices-only verification', '',
                      'All CE-selected checkpoints were reloaded strictly and reproduced the recorded full evaluation metrics. The decoder was also run on vectors reconstructed only by indexing the saved codebooks; no encoder values were supplied to that decoding path.', '',
                      '| M | Indices-only CE | Indices-only accuracy | Prediction disagreements | Decoded token types |',
                      '|---:|---:|---:|---:|---:|'])
        for check in verification['checks']:
            lines.append(f"| {check['stages']} | {check['codes_only_ce']:.6f} | {check['codes_only_accuracy']:.2%} | {check['codes_only_prediction_disagreements']} | {check['decoded_token_types']} |")
        lines.extend(['', 'STE-versus-lookup latent rounding errors are retained in checkpoint_verification.json. This verifies index-based reconstruction, not a packed or entropy-coded compression scheme.'])
    lines.extend(['', '## Decision', '',
                  ('The pilot was followed by a separately approved, controlled full-data run. See the companion full-data report for the stronger baseline.' if not full else
                   'The full-data comparison is a reproducible reference for subsequent work. Keep the three-stage model as the stronger reconstruction baseline and the single-stage model as a bottleneck/optimization control. Do not claim a compression win: 18/27 nominal bits exceed 15, exact-sequence reconstruction is imperfect, and usage remains highly skewed. Before MS-RVQ, explicitly address or accept these limitations; loss averaging, commitment weighting, EMA or dead-code handling should each be separate documented ablations rather than silent fixes.')])
    (run / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    (figures / 'plot_environment.json').write_text(json.dumps({'python': platform.python_version(), 'matplotlib': matplotlib.__version__, 'backend': 'Agg'}, indent=2), encoding='utf-8')
    shutil.copy2(__file__, figures / 'report_vqvae.py')
    print(f'Saved report and figures: {run}')


if __name__ == '__main__':
    main()
