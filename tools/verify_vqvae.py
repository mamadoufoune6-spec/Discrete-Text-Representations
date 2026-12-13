"""Reload CE-selected models and verify reconstruction from discrete indices alone."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tokenizers import Tokenizer

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'src'))
from corpus import DATASET_PATH, load_split
from rvqvae import RVQVAE
from train_vqvae import evaluate
from vqvae_diagnostics import Capture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    summary = json.loads((run / 'summary.json').read_text(encoding='utf-8'))
    config = json.loads((run / 'config.json').read_text(encoding='utf-8'))
    assert summary['status'] == 'complete'
    assert DATASET_PATH.with_name('wikitext-validation.arrow').exists()
    text = '\n'.join(load_split('validation')['text'])
    assert hashlib.sha256(text.encode()).hexdigest() == summary['data']['validation']['text_sha256']
    train_counts = []
    with (run / 'training_token_frequencies.csv').open(newline='', encoding='utf-8') as handle:
        for row in csv.DictReader(handle):
            assert int(row['token_id']) == len(train_counts)
            train_counts.append(int(row['count']))
    counts = torch.tensor(train_counts, device='cuda')
    checks = []
    for result in summary['results']:
        selected = result['selected']
        saved = torch.load(run / selected['checkpoint'], map_location='cpu', weights_only=True)
        for name in ('quantiser.py', 'vqvae.py', 'residual_quantiser.py', 'rvqvae.py'):
            assert hashlib.sha256((PROJECT / 'src' / name).read_bytes()).hexdigest() == saved['source_hashes'][name]
        tokenizer = Tokenizer.from_str(saved['tokenizer_json'])
        n = summary['data']['validation']['tokens']
        window_ids = torch.tensor(tokenizer.encode(text).ids[:n], dtype=torch.long)
        assert hashlib.sha256(window_ids.numpy().tobytes()).hexdigest() == summary['data']['validation']['selected_ids_sha256']
        windows = window_ids.reshape(-1, saved['arguments']['sequence_length'])
        settings = argparse.Namespace(**saved['arguments'])
        model = RVQVAE(**saved['model_config']).cuda().eval()
        model.load_state_dict(saved['model_state_dict'], strict=True)
        capture = Capture(model)
        reproduced, metrics = evaluate(model, capture, windows, counts, settings, torch.device('cuda'))
        assert abs(reproduced['reconstruction_ce'] - selected['validation']['reconstruction_ce']) < 1e-5
        assert abs(reproduced['accuracy'] - selected['validation']['accuracy']) <= 1 / n
        code_loss, code_correct, disagreements, max_latent_error = 0.0, 0, 0, 0.0
        decoded_types = set()
        with torch.no_grad():
            for x in DataLoader(windows, batch_size=settings.batch_size, shuffle=False):
                x = x.cuda()
                logits, indices, _ = model(x)
                # Decoder receives only vectors reconstructed from integer indices.
                decoded_vectors = sum(stage.codebook(indices[..., i]) for i, stage in enumerate(model.quantizer.quantizers))
                max_latent_error = max(max_latent_error, (capture.z_q - decoded_vectors).abs().max().item())
                code_logits = model.decoder(decoded_vectors)
                code_predictions = code_logits.argmax(-1)
                code_loss += F.cross_entropy(code_logits.reshape(-1, code_logits.size(-1)), x.reshape(-1), reduction='sum').item()
                code_correct += code_predictions.eq(x).sum().item()
                disagreements += code_predictions.ne(logits.argmax(-1)).sum().item()
                decoded_types.update(code_predictions.cpu().unique().tolist())
        assert abs(code_loss / n - reproduced['reconstruction_ce']) < 1e-4
        if result['stages'] == 1:
            assert len(decoded_types) <= settings.codebook_size
        record = {'stages': result['stages'], 'passed': True,
                  'reproduced_ce': reproduced['reconstruction_ce'], 'reproduced_accuracy': reproduced['accuracy'],
                  'codes_only_ce': code_loss / n, 'codes_only_accuracy': code_correct / n,
                  'codes_only_prediction_disagreements': disagreements,
                  'max_ste_vs_lookup_latent_abs_error': max_latent_error,
                  'decoded_token_types': len(decoded_types)}
        checks.append(record)
        print(json.dumps(record), flush=True)
        capture.close()
        del model, saved, capture, logits, code_logits, metrics
    with (run / 'checkpoint_verification.json').open('x', encoding='utf-8') as handle:
        json.dump({'checks': checks, 'test_evaluated': False}, handle, indent=2)


if __name__ == '__main__':
    main()
