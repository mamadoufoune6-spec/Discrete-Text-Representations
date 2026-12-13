import torch
import torch.nn as nn
import torch.optim as optim
from corpus import load_split
import tokenizers
""" We are making a BPE tokenizer from scratch. We will use the wikitext-2 dataset from huggingface datasets. The dataset is already downloaded and cached in the .cache/huggingface/datasets directory. We will use the pre_tokenizer from the tokenizers library to split the text into words. We will then compute the frequency of each word and the frequency of each pair of characters in the words. We will then merge the most frequent pair of characters into a new character and repeat this process until we have a desired vocabulary size. We will then save the tokenizer to a file so that we can use it later.

"""
dataset = load_split("train")
text = "\n".join(dataset["text"])
sorted_text = sorted(list(set(text)))

from tokenizers.pre_tokenizers import ByteLevel

tokenizers.pre_tokenizer = ByteLevel(
    add_prefix_space=False,
    use_regex=True
)

from collections import defaultdict
word_freq = defaultdict(int)
for text in dataset["text"]:
    word_with_offsets = tokenizers.pre_tokenizer.pre_tokenize_str(text)
    words_which_new = [word for word, offset in word_with_offsets]
    for word in words_which_new:
        word_freq[word] += 1
print(f"Number of unique words: {len(word_freq)}")

alphabet = []
for word in word_freq.keys():
    for char in word:
        if char not in alphabet:
            alphabet.append(char)
alphabet = sorted(alphabet)
print(f"Size of vocabulary: {len(alphabet)}")

splits = {word: [char for char in word] for word in word_freq.keys()}
def compute_pairs(word_freq):
    pairs = defaultdict(int)
    for word, freq in word_freq.items():
        split = splits[word]
        for i in range(len(split) - 1):
            pair = (split[i], split[i + 1])
            pairs[pair] += freq
    return pairs
def merge_pair(a, b, splits):
    for word in word_freq:
        split = splits[word]
        if len(split) == 1:
            continue

        i = 0
        while i < len(split) - 1:
            if split[i] == a and split[i + 1] == b:
                split = split[:i] + [a + b] + split[i + 2 :]
            else:
                i += 1
        splits[word] = split
    return splits
def main():
    VOCAB_SIZE = 200
    vocabulary = alphabet.copy()
    merges = []
    while len(vocabulary) < VOCAB_SIZE:
        pairs = compute_pairs(word_freq)
        if not pairs:
            break
        best_pair = max(pairs, key=pairs.get)
        for pair, freq in pairs.items():
            if freq == pairs[best_pair]:
                best_pair = pair
                max_freq = freq
        print(f"Pair: {ascii(best_pair)}, Frequency: {pairs[best_pair]}")
        merge_pair(best_pair[0], best_pair[1], splits)
        merges.append(best_pair)
        new_token = best_pair[0] + best_pair[1]
        vocabulary.append(new_token)
    return vocabulary, merges


def build_tokenizer(vocabulary, merges):
    token_to_id = {token: i for i, token in enumerate(vocabulary)}
    tokenizer = tokenizers.Tokenizer(
        tokenizers.models.BPE(vocab=token_to_id, merges=merges)
    )
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False, use_regex=True)
    tokenizer.decoder = tokenizers.decoders.ByteLevel()
    return tokenizer


def encoder(text, tokenizer):
    """Return token IDs, rejecting bytes absent from the learned alphabet."""
    vocabulary = tokenizer.get_vocab()
    for word, _ in tokenizer.pre_tokenizer.pre_tokenize_str(text):
        if any(char not in vocabulary for char in word):
            raise ValueError(
                "Input contains bytes missing from the training alphabet. "
                "Use all 256 ByteLevel symbols to support arbitrary text."
            )
    return tokenizer.encode(text).ids


def decoder(token_ids, tokenizer):
    """Convert a list of token IDs back to text."""
    return tokenizer.decode(token_ids, skip_special_tokens=False)


if __name__ == "__main__":
    vocabulary, merges = main()
    tokenizer = build_tokenizer(vocabulary, merges)
