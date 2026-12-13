"""Controlled token-reconstruction study of the existing VQ/RVQ autoencoders."""
import argparse
import copy
import csv
from datetime import datetime, timezone
import hashlib
from importlib.metadata import distributions
import json
import math
from pathlib import Path
import platform
import shutil
import sys
from time import perf_counter
import traceback

import torch
from torch.utils.data import DataLoader

from corpus import DATASET_PATH, load_split
from tokenization import tokenizer, tokenizer_path
from rvqvae import RVQVAE
from vqvae_checks import verify_math
from vqvae_diagnostics import Capture, Metrics, observe, gradient_norm, entropy


PROJECT = Path(__file__).resolve().parents[1]


def save_json(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)


def state_hash(module):
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def distribution_export(directory, name, metrics):
    with (directory / f"{name}-tuples.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([f"code_{i}" for i in range(len(metrics.assignments))] + ["count"])
        for codes, count in sorted(metrics.tuples.items()):
            writer.writerow([*codes, count])


def evaluate(model, capture, windows, counts, args, device):
    model.eval()
    metrics = Metrics(model.quantizer.num_quantizers, args.codebook_size)
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    with torch.no_grad():
        for x in DataLoader(windows, batch_size=args.batch_size, shuffle=False):
            x = x.to(device)
            logits, indices, loss = model(x)
            metrics.add(observe(capture, x, logits, indices, loss, counts))
    if device.type == "cuda":
        torch.cuda.synchronize()
    result = metrics.summary()
    result.update(seconds=perf_counter() - started, phase="frozen_end_of_epoch",
                  peak_gpu_memory_bytes=torch.cuda.max_memory_allocated() if device.type == "cuda" else None)
    return result, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-tokens", type=int, default=100000, help="0 uses the full official training split")
    parser.add_argument("--validation-tokens", type=int, default=20000, help="0 uses the full official validation split")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--stages", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--embedding-dim", type=int, default=256)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--codebook-size", type=int, default=512)
    parser.add_argument("--beta", type=float, default=.25)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=.01)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--sequence-length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--max-seconds", type=float, default=0, help="0 disables the wall-time guard")
    args = parser.parse_args()
    if min(args.epochs, args.embedding_dim, args.hidden_dim, args.codebook_size,
           args.batch_size, args.sequence_length, *args.stages) <= 0:
        parser.error("Counts and dimensions must be positive.")
    if min(args.train_tokens, args.validation_tokens, args.beta, args.weight_decay, args.max_seconds) < 0 or args.lr <= 0:
        parser.error("Invalid token budget, loss coefficient, or optimizer setting.")
    if len(set(args.stages)) != len(args.stages):
        parser.error("Stage counts must be unique.")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    device = torch.device(args.device)
    run = PROJECT / "runs" / "vqvae" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run.mkdir(parents=True, exist_ok=False)
    started = perf_counter()

    def event(kind, **details):
        record = {"time_utc": datetime.now(timezone.utc).isoformat(),
                  "elapsed_seconds": round(perf_counter() - started, 3), "event": kind, **details}
        with (run / "events.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=True, allow_nan=False) + "\n")
        print(json.dumps(record, ensure_ascii=True, allow_nan=False), flush=True)

    sources = ["quantiser.py", "vqvae.py", "residual_quantiser.py", "rvqvae.py",
               "train_vqvae.py", "vqvae_checks.py", "vqvae_diagnostics.py", "corpus.py", "tokenization.py"]
    (run / "source").mkdir()
    hashes = {}
    for name in sources:
        source = PROJECT / "src" / name
        hashes[name] = hashlib.sha256(source.read_bytes()).hexdigest()
        shutil.copy2(source, run / "source" / name)
    with (run / "tokenizer.json").open("x", encoding="utf-8") as handle:
        handle.write(tokenizer.to_str(pretty=True))
    with (run / "requirements.txt").open("x", encoding="utf-8") as handle:
        handle.write('\n'.join(sorted(f"{d.metadata['Name']}=={d.version}" for d in distributions())) + '\n')
    config = {"arguments": vars(args), "vocab_size": tokenizer.get_vocab_size(), "source_hashes": hashes,
              "tokenizer_sha256": hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
              "python": platform.python_version(), "torch": torch.__version__, "precision": "float32/highest",
              "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
              "optimizer": {"name": "AdamW", "lr": args.lr, "weight_decay": args.weight_decay,
                            "betas": [.9, .999], "eps": 1e-8, "gradient_clipping": None},
              "objective": "CE(logits, X) + SUM_m(codebook_m + beta * commitment_m)",
              "data_selection": "contiguous prefixes; complete non-overlapping windows, original tokens as targets",
              "selection": "lowest frozen validation reconstruction CE",
              "initialization_seed": args.seed, "shuffle_seed": args.seed + 1,
              "codebook_seeds": [args.seed + 1000 + i for i in range(max(args.stages))],
              "initialization": "original non-affine LayerNorm; codebooks N(0, .2^2)",
              "test_policy": "not loaded or evaluated"}
    save_json(run / "config.json", config)
    event("run_started", directory=str(run), arguments=vars(args), device=str(device))

    try:
        math_checks = verify_math()
        save_json(run / "mathematical_checks.json", math_checks)
        event("mathematical_checks_passed", checks=math_checks)
        windows, data_info = {}, {}
        for split, cap in (("train", args.train_tokens), ("validation", args.validation_tokens)):
            # This task should reuse the existing Arrow cache, not initiate a download.
            if not DATASET_PATH.with_name(f"wikitext-{split}.arrow").exists():
                raise FileNotFoundError("Expected existing WikiText cache is absent; no dataset downloaded.")
            text = '\n'.join(load_split(split)['text'])
            ids = torch.tensor(tokenizer.encode(text).ids, dtype=torch.long)
            limited = ids[:cap] if cap else ids
            usable = len(limited) // args.sequence_length * args.sequence_length
            if not usable:
                raise ValueError("Split is too short for a reconstruction window.")
            windows[split] = limited[:usable].reshape(-1, args.sequence_length)
            data_info[split] = {"full_tokens": len(ids), "requested_token_cap": cap,
                                "tokens": usable, "omitted_tail_tokens": len(limited) - usable,
                                "sequences": len(windows[split]),
                                "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                                "selected_ids_sha256": hashlib.sha256(windows[split].numpy().tobytes()).hexdigest()}
        save_json(run / "data.json", data_info)
        train_counts = torch.bincount(windows['train'].reshape(-1), minlength=config['vocab_size'])
        validation_ids = windows['validation'].reshape(-1)
        top = torch.argsort(train_counts, descending=True, stable=True)[:args.codebook_size]
        covered = torch.zeros(config['vocab_size'], dtype=torch.bool)
        covered[top] = True
        oracle = torch.bincount(validation_ids, minlength=config['vocab_size']).topk(args.codebook_size).values.sum().item() / len(validation_ids)
        baseline = {"training_types": train_counts.count_nonzero().item(),
                    "training_top_k": args.codebook_size, "top_training_token_ids": top.tolist(),
                    "training_top_k_validation_coverage": covered[validation_ids].float().mean().item(),
                    "validation_top_k_oracle_ceiling": oracle,
                    "unseen_validation_occurrence_fraction": (train_counts[validation_ids] == 0).float().mean().item(),
                    "training_token_entropy_bits": entropy(train_counts.tolist()),
                    "raw_token_id_fixed_width_bits": math.ceil(math.log2(config['vocab_size'])),
                    "note": "Training-top-K coverage is a frequency baseline; validation oracle top-K is the actual deterministic single-codebook accuracy ceiling on this split."}
        save_json(run / "frequency_baseline.json", baseline)
        with (run / "training_token_frequencies.csv").open("x", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["token_id", "count"])
            writer.writerows(enumerate(train_counts.tolist()))
        shuffle = torch.Generator().manual_seed(args.seed + 1)
        orders = [torch.randperm(len(windows['train']), generator=shuffle) for _ in range(args.epochs)]
        order_hashes = [hashlib.sha256(order.numpy().tobytes()).hexdigest() for order in orders]
        save_json(run / "batch_orders.json", {"seed": args.seed + 1, "epoch_order_sha256": order_hashes})

        # Shared encoder/decoder states, independent reproducible stage codebooks.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(args.seed)
            base = RVQVAE(vocab_size=config['vocab_size'], embedding_dim=args.embedding_dim,
                          hidden_dim=args.hidden_dim, num_embeddings=args.codebook_size, num_quantizers=1, beta=args.beta)
            encoder_state, decoder_state = copy.deepcopy(base.encoder.state_dict()), copy.deepcopy(base.decoder.state_dict())
            del base
        models, initialization = {}, {}
        for m in args.stages:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(args.seed)
                model = RVQVAE(vocab_size=config['vocab_size'], embedding_dim=args.embedding_dim,
                               hidden_dim=args.hidden_dim, num_embeddings=args.codebook_size, num_quantizers=m, beta=args.beta)
                model.encoder.load_state_dict(encoder_state)
                model.decoder.load_state_dict(decoder_state)
                with torch.no_grad():
                    for i, stage in enumerate(model.quantizer.quantizers):
                        rng = torch.Generator().manual_seed(args.seed + 1000 + i)
                        stage.codebook.weight.normal_(mean=0, std=.2, generator=rng)
            initialization[str(m)] = {"encoder_sha256": state_hash(model.encoder), "decoder_sha256": state_hash(model.decoder),
                                       "codebooks_sha256": [state_hash(s) for s in model.quantizer.quantizers]}
            models[m] = model
        assert len({r['encoder_sha256'] for r in initialization.values()}) == 1
        assert len({r['decoder_sha256'] for r in initialization.values()}) == 1
        save_json(run / "initialization.json", initialization)
        del encoder_state, decoder_state
        counts_device = train_counts.to(device)
        smoke_results = {}
        for m, model in models.items():
            model.to(device)
            capture = Capture(model)
            x = windows['train'][:args.batch_size].to(device)
            logits, indices, loss = model(x)
            assert logits.shape == (*x.shape, config['vocab_size'])
            assert indices.shape == (*x.shape, m)
            observation = observe(capture, x, logits, indices, loss, counts_device)
            loss.backward()
            norms = {"encoder": gradient_norm(model.encoder), "decoder": gradient_norm(model.decoder),
                     "codebooks": [gradient_norm(s) for s in model.quantizer.quantizers]}
            assert all(v > 0 for v in [norms['encoder'], norms['decoder'], *norms['codebooks']])
            smoke_results[str(m)] = {"loss": loss.item(), "shape": list(logits.shape), "gradient_norms": norms, "passed": True}
            capture.close()
            model.zero_grad(set_to_none=True)
            model.cpu()
            del logits, loss, observation, capture
        save_json(run / "smoke_checks.json", smoke_results)
        event("all_smoke_checks_passed", stages=args.stages)
        if args.smoke_only:
            save_json(run / "summary.json", {"status": "smoke_only", "smoke": smoke_results, "seconds": perf_counter() - started})
            return

        results = []
        for m in args.stages:
            arm = run / f"rvq_{m}"
            arm.mkdir()
            model = models.pop(m).to(device)
            capture = Capture(model)
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(.9, .999), eps=1e-8)
            arm_started, step, best_ce = perf_counter(), 0, float('inf')
            history, selected = [], None
            event("arm_started", stages=m, parameters=sum(p.numel() for p in model.parameters()))
            with (arm / "steps.jsonl").open("x", encoding="utf-8") as log:
                for epoch, order in enumerate(orders, 1):
                    online = Metrics(m, args.codebook_size, track_tuples=False)
                    model.train()
                    if device.type == 'cuda':
                        torch.cuda.reset_peak_memory_stats()
                        torch.cuda.synchronize()
                    epoch_started = perf_counter()
                    for x in DataLoader(windows['train'][order], batch_size=args.batch_size, shuffle=False):
                        x = x.to(device)
                        optimizer.zero_grad(set_to_none=True)
                        logits, indices, loss = model(x)
                        observation = observe(capture, x, logits, indices, loss, counts_device)
                        online.add(observation)
                        loss.backward()
                        norms = [gradient_norm(model.encoder), gradient_norm(model.decoder),
                                 *[gradient_norm(s) for s in model.quantizer.quantizers]]
                        online.gradients(norms[0], norms[1], norms[2:])
                        step += 1
                        record = {k: v for k, v in observation.items() if k != 'indices'}
                        record.update(epoch=epoch, step=step, gradient_norms=norms, phase="pre_update_forward_backward")
                        log.write(json.dumps(record, allow_nan=False) + '\n')
                        optimizer.step()
                        if args.max_seconds and perf_counter() - started >= args.max_seconds:
                            with (arm / 'time_limit.pt').open('xb') as handle:
                                torch.save({'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(),
                                            'stage_count': m, 'epoch': epoch, 'step': step, 'arguments': vars(args)}, handle)
                            save_json(arm / 'time_limit.json', {'step': step, 'epoch': epoch,
                                                               'online_partial_epoch': online.summary()})
                            raise TimeoutError('Time guard reached. Partial state saved; this is not a completed controlled comparison.')
                        if step % 25 == 0:
                            log.flush()
                            event('progress', stages=m, epoch=epoch, step=step,
                                  reconstruction_ce=observation['reconstruction_ce'], accuracy=observation['accuracy'])
                    if device.type == 'cuda':
                        torch.cuda.synchronize()
                    train_seconds = perf_counter() - epoch_started
                    peak = torch.cuda.max_memory_allocated() if device.type == 'cuda' else None
                    train, train_metrics = evaluate(model, capture, windows['train'], counts_device, args, device)
                    validation, validation_metrics = evaluate(model, capture, windows['validation'], counts_device, args, device)
                    row = {"epoch": epoch, "step": step, "online_train": online.summary(),
                           "train": train, "validation": validation, "training_seconds": train_seconds,
                           "training_tokens_per_second": online.tokens / train_seconds, "training_peak_gpu_memory_bytes": peak,
                           "batch_order_sha256": order_hashes[epoch - 1]}
                    save_json(arm / f"epoch-{epoch:03d}.json", row)
                    distribution_export(arm, f"train-epoch-{epoch:03d}", train_metrics)
                    distribution_export(arm, f"validation-epoch-{epoch:03d}", validation_metrics)
                    history.append(row)
                    event('epoch_completed', stages=m, epoch=epoch, step=step,
                          train_ce=train['reconstruction_ce'], validation_ce=validation['reconstruction_ce'],
                          validation_accuracy=validation['accuracy'], active_codes=[s['active_codes'] for s in validation['stages']],
                          encoder_rms=validation['encoder_rms'], training_seconds=train_seconds)
                    if validation['reconstruction_ce'] < best_ce:
                        best_ce = validation['reconstruction_ce']
                        selected = {"epoch": epoch, "train": train, "validation": validation, "checkpoint": f"rvq_{m}/best.pt"}
                        temporary = arm / "best.pending.pt"
                        with temporary.open('xb') as handle:
                            torch.save({"model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                                        "model_config": {"vocab_size": config['vocab_size'], "embedding_dim": args.embedding_dim,
                                                         "hidden_dim": args.hidden_dim, "num_embeddings": args.codebook_size,
                                                         "num_quantizers": m, "beta": args.beta},
                                        "epoch": epoch, "step": step, "validation": validation,
                                        "arguments": vars(args), "tokenizer_json": tokenizer.to_str(),
                                        "source_hashes": hashes, "data": data_info}, handle)
                        temporary.replace(arm / 'best.pt')
            result = {"stages": m, "parameters": sum(p.numel() for p in model.parameters()),
                      "nominal_bits_per_token": m * math.ceil(math.log2(args.codebook_size)),
                      "maximum_index_combinations": args.codebook_size ** m,
                      "selected": selected, "history": history, "seconds": perf_counter() - arm_started}
            results.append(result)
            save_json(arm / "summary.json", result)
            capture.close()
            model.cpu()
            del model, optimizer, capture, online, train_metrics, validation_metrics, logits, loss, observation
        summary = {"status": "complete", "results": results, "frequency_baseline": baseline,
                   "data": data_info, "mathematical_checks": math_checks, "test_evaluated": False,
                   "seconds": perf_counter() - started}
        save_json(run / "summary.json", summary)
        with (run / "comparison.csv").open('x', newline='', encoding='utf-8') as handle:
            writer = csv.writer(handle)
            writer.writerow(['codebooks', 'epoch', 'parameters', 'nominal_bits', 'validation_ce', 'reconstruction_perplexity',
                             'accuracy', 'exact_sequence_accuracy', 'joint_entropy_bits', 'unseen_accuracy'])
            for r in results:
                v = r['selected']['validation']
                writer.writerow([r['stages'], r['selected']['epoch'], r['parameters'], r['nominal_bits_per_token'],
                                 v['reconstruction_ce'], v['reconstruction_perplexity'], v['accuracy'],
                                 v['exact_sequence_accuracy'], v['joint_entropy_bits'], v['unseen']['accuracy']])
        for name in ('quantiser.py', 'vqvae.py', 'residual_quantiser.py', 'rvqvae.py'):
            assert hashes[name] == hashlib.sha256((PROJECT / 'src' / name).read_bytes()).hexdigest()
        event('run_completed', seconds=summary['seconds'], directory=str(run))
    except BaseException as error:
        (run / 'traceback.txt').write_text(traceback.format_exc(), encoding='utf-8')
        event('run_failed', error_type=type(error).__name__, error=ascii(str(error)))
        raise


if __name__ == '__main__':
    main()
