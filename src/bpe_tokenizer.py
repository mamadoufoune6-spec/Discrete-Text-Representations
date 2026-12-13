"""Import-safe packaging of the original greedy BPE learning algorithm.

Only data/state plumbing changes: pair counting, tie selection and merge
order follow learning/tokeniser.py. No dataset is loaded on import.
"""
from collections import defaultdict
from tokenizers import Tokenizer, decoders, models, pre_tokenizers


def train_python(texts, vocab_size=200):
    pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    word_freq = defaultdict(int)
    for text in texts:
        for word, _ in pre_tokenizer.pre_tokenize_str(text):
            word_freq[word] += 1
    alphabet = sorted({char for word in word_freq for char in word})
    if not alphabet:
        raise ValueError('Training text must be nonempty.')
    if vocab_size < len(alphabet):
        raise ValueError('Vocabulary size is smaller than the observed alphabet.')
    splits = {word: list(word) for word in word_freq}
    vocabulary = alphabet.copy()
    merges = []
    while len(vocabulary) < vocab_size:
        pairs = defaultdict(int)
        for word, freq in word_freq.items():
            split = splits[word]
            for i in range(len(split) - 1):
                pairs[(split[i], split[i + 1])] += freq
        if not pairs:
            break
        best_pair = max(pairs, key=pairs.get)
        # Preserve the learning implementation's last-tied-pair policy.
        for pair, freq in pairs.items():
            if freq == pairs[best_pair]:
                best_pair = pair
        a, b = best_pair
        for word in word_freq:
            split = splits[word]
            if len(split) == 1:
                continue
            i = 0
            while i < len(split) - 1:
                if split[i] == a and split[i + 1] == b:
                    split = split[:i] + [a + b] + split[i + 2:]
                else:
                    i += 1
            splits[word] = split
        merges.append(best_pair)
        vocabulary.append(a + b)
    tokenizer = Tokenizer(models.BPE(
        vocab={token: i for i, token in enumerate(vocabulary)}, merges=merges))
    tokenizer.pre_tokenizer = pre_tokenizer
    tokenizer.decoder = decoders.ByteLevel()
    return tokenizer, vocabulary, merges


def encoder(text, tokenizer):
    """Reject unseen bytes rather than silently dropping input characters."""
    vocabulary = tokenizer.get_vocab()
    for word, _ in tokenizer.pre_tokenizer.pre_tokenize_str(text):
        if any(char not in vocabulary for char in word):
            raise ValueError('Input contains bytes missing from the training alphabet.')
    return tokenizer.encode(text).ids


def decoder(token_ids, tokenizer):
    return tokenizer.decode(token_ids, skip_special_tokens=False)
