"""Train and save a byte-level BPE tokenizer using Hugging Face's trainer."""

import argparse
from pathlib import Path
from time import perf_counter

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from corpus import DATASET_PATH, load_split


PROJECT_DIR = Path(__file__).resolve().parent.parent


def encoder(text, tokenizer):
    """Convert text to a list of token IDs using the trained tokenizer."""
    return tokenizer.encode(text).ids


def decoder(token_ids, tokenizer):
    """Convert a list of token IDs back to text."""
    return tokenizer.decode(token_ids, skip_special_tokens=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vocab-size", type=int, default=1000)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.vocab_size < 256:
        parser.error("Byte-level BPE needs at least 256 vocabulary entries.")

    output_path = args.output or (
        PROJECT_DIR / "artifacts" / f"tokenizer_fast_{args.vocab_size}.json"
    )
    if output_path.exists():
        parser.error(f"Output already exists; choose another --output: {output_path}")

    started = perf_counter()
    dataset = load_split("train")
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=False, use_regex=True
    )
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        min_frequency=1,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )

    def batches():
        for batch in dataset.iter(batch_size=1000):
            yield batch["text"]

    training_started = perf_counter()
    tokenizer.train_from_iterator(batches(), trainer=trainer, length=len(dataset))
    training_seconds = perf_counter() - training_started

    # This dictionary maps token strings to the IDs used by the model.
    token_to_id = tokenizer.get_vocab()
    for sample in ("Hello, world!", "  spaces\nand tabs\t", "caf\u00e9 \U0001f600"):
        if decoder(encoder(sample, tokenizer), tokenizer) != sample:
            raise RuntimeError(f"Encode/decode round-trip failed: {ascii(sample)}")

    # The JSON includes model.vocab, ordered model.merges, and pipeline settings.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as handle:
        handle.write(tokenizer.to_str(pretty=True))

    print(f"Vocabulary entries: {len(token_to_id)}")
    print(f"Training seconds: {training_seconds:.3f}")
    print(f"Total seconds (excluding Python imports): {perf_counter() - started:.3f}")
    print("Encode/decode checks: PASS")
    print(f"Saved tokenizer: {ascii(str(output_path))}")
    return tokenizer, token_to_id


if __name__ == "__main__":
    tokenizer, token_to_id = main()
