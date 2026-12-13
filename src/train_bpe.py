"""Train the original Python BPE or the existing native HF alternative."""
import argparse
from pathlib import Path
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from bpe_tokenizer import train_python


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--text', type=Path, help='UTF-8 local text file')
    source.add_argument('--wikitext', action='store_true', help='Load pinned official training split; downloads if absent')
    parser.add_argument('--backend', choices=('python', 'native'), default='python')
    parser.add_argument('--vocab-size', type=int, default=200)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists; choose a new path.')
    if args.vocab_size <= 0 or (args.backend == 'native' and args.vocab_size < 256):
        parser.error('Vocabulary must be positive; native byte-level training requires at least 256 entries.')
    if args.wikitext:
        from corpus import load_split
        dataset = load_split('train')
        texts = (row['text'] for row in dataset)
    else:
        texts = args.text.read_text(encoding='utf-8').splitlines(keepends=True)
    if args.backend == 'python':
        tokenizer, _, _ = train_python(texts, args.vocab_size)
    else:
        tokenizer = Tokenizer(models.BPE())
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
        tokenizer.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(vocab_size=args.vocab_size, min_frequency=1,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=True)
        tokenizer.train_from_iterator(texts, trainer=trainer)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as handle:
        handle.write(tokenizer.to_str(pretty=True))
    print(f'Saved {tokenizer.get_vocab_size()} entries to {args.output}')


if __name__ == '__main__':
    main()
