"""Audit controlled budgets, frozen assignment distributions, and source preservation."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path, nargs='+')
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    for run in args.runs:
        config = json.loads((run / 'config.json').read_text())
        summary = json.loads((run / 'summary.json').read_text())
        initial = json.loads((run / 'initialization.json').read_text())
        orders = json.loads((run / 'batch_orders.json').read_text())['epoch_order_sha256']
        assert summary['status'] == 'complete' and summary['test_evaluated'] is False
        assert all(summary['mathematical_checks'].values())
        assert len({v['encoder_sha256'] for v in initial.values()}) == 1
        assert len({v['decoder_sha256'] for v in initial.values()}) == 1
        for stage in range(max(int(k) for k in initial)):
            assert len({v['codebooks_sha256'][stage] for k, v in initial.items() if int(k) > stage}) == 1
        for name in ('quantiser.py', 'vqvae.py', 'residual_quantiser.py', 'rvqvae.py'):
            assert hashlib.sha256((project / 'src' / name).read_bytes()).hexdigest() == config['source_hashes'][name]
        arms = []
        for result in summary['results']:
            arm = run / f"rvq_{result['stages']}"
            expected_steps = math.ceil(summary['data']['train']['sequences'] / config['arguments']['batch_size']) * config['arguments']['epochs']
            steps = 0
            with (arm / 'steps.jsonl').open() as handle:
                for line in handle:
                    step = json.loads(line)
                    steps += 1
                    assert step['step'] == steps and step['phase'] == 'pre_update_forward_backward'
                    assert all(math.isfinite(v) for v in [step['loss'], *step['gradient_norms']])
            assert steps == expected_steps
            assert result['selected']['validation']['reconstruction_ce'] == min(h['validation']['reconstruction_ce'] for h in result['history'])
            for history in result['history']:
                assert history['batch_order_sha256'] == orders[history['epoch'] - 1]
                assert history['online_train']['tokens'] == summary['data']['train']['tokens']
                for split in ('train', 'validation'):
                    measured = history[split]
                    assert measured['tokens'] == summary['data'][split]['tokens']
                    assert measured['seen']['tokens'] + measured['unseen']['tokens'] == measured['tokens']
                    assert measured['gradient_norms'] is None
                    assert math.isclose(measured['loss'], measured['reconstruction_ce'] + measured['quantization_loss'], rel_tol=1e-5)
                    for stage in measured['stages']:
                        counts = stage['assignment_counts']
                        assert sum(counts) == measured['tokens']
                        assert sum(c > 0 for c in counts) == stage['active_codes']
                    with (arm / f"{split}-epoch-{history['epoch']:03d}-tuples.csv").open(newline='') as handle:
                        rows = list(csv.DictReader(handle))
                    assert len(rows) == measured['unique_code_tuples']
                    assert sum(int(r['count']) for r in rows) == measured['tokens']
            arms.append({'stages': result['stages'], 'steps': steps,
                         'training_target_tokens': sum(h['online_train']['tokens'] for h in result['history']), 'passed': True})
        record = {'source_files_preserved': True, 'shared_initialization_and_stage_prefixes': True,
                  'identical_batch_orders': True, 'ce_checkpoint_selection': True,
                  'weighted_metrics_and_frequency_totals': True, 'all_step_losses_and_gradients_finite': True,
                  'test_evaluated': False, 'arms': arms}
        (run / 'controls_audit.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
        print(f'PASS: {run}')


if __name__ == '__main__':
    main()
