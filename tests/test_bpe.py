import ast
from collections import defaultdict
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from tokenizers import Tokenizer, pre_tokenizers

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from bpe_tokenizer import train_python, encoder, decoder


class BPEChecks(unittest.TestCase):
    def test_original_algorithm_equivalence(self):
        # Extract functions without executing the original import-time data load.
        tree = ast.parse((ROOT / 'learning/tokeniser.py').read_text())
        tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                     and n.name in ('compute_pairs', 'merge_pair', 'main')]
        for texts in (['banana banana', 'bandana'], ['aaaa aaa abab abc'],
                      ['ab cd ef gh', 'gh ef cd ab']):
            freq = defaultdict(int)
            pre = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
            for text in texts:
                for word, _ in pre.pre_tokenize_str(text):
                    freq[word] += 1
            env = dict(defaultdict=defaultdict, word_freq=freq,
                       splits={w: list(w) for w in freq},
                       alphabet=sorted({c for w in freq for c in w}))
            exec(compile(tree, 'original-learning-functions', 'exec'), env)
            with redirect_stdout(io.StringIO()):
                vocab, merges = env['main']()
            tokenizer, actual_vocab, actual_merges = train_python(texts, 200)
            self.assertEqual(vocab, actual_vocab)
            self.assertEqual(merges, actual_merges)
            for text in texts:
                self.assertEqual(decoder(encoder(text, tokenizer), tokenizer), text)

    def test_weighted_counts_and_nonoverlapping_merges(self):
        tokenizer, vocabulary, merges = train_python(['aaaa'] * 5 + ['bc'], 4)
        self.assertEqual(merges, [('a', 'a')])
        self.assertEqual(encoder('aaaa', tokenizer), [vocabulary.index('aa')] * 2)

    def test_unseen_bytes_and_serialization(self):
        tokenizer, _, _ = train_python(['banana bandana'], 20)
        with self.assertRaises(ValueError):
            encoder('\U0001f600', tokenizer)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'tokenizer.json'
            tokenizer.save(str(path))
            loaded = Tokenizer.from_file(str(path))
            self.assertEqual(encoder('banana', loaded), encoder('banana', tokenizer))
            self.assertEqual(decoder(encoder('banana', loaded), loaded), 'banana')

    def test_saved_native_artifact(self):
        tokenizer = Tokenizer.from_file(str(ROOT / 'artifacts/tokenizer_fast_32000.json'))
        self.assertEqual(tokenizer.get_vocab_size(), 32000)
        for text in ('Hello, world!', '  spaces\nand tabs\t', 'caf\u00e9 \U0001f600', ''):
            self.assertEqual(decoder(encoder(text, tokenizer), tokenizer), text)


if __name__ == '__main__':
    unittest.main()
