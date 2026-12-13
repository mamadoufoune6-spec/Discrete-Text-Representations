# Saved BPE vocabulary

`tokenizer_fast_32000.json` is the existing native Hugging Face byte-level
BPE tokenizer trained on the official WikiText-2 raw training split.
Requested and actual vocabulary size: 32,000. It includes vocabulary,
ordered merges, pre-tokenizer settings and byte-level decoder.
No corpus text or model checkpoint is bundled.

Dataset: `Salesforce/wikitext`, configuration `wikitext-2-raw-v1`,
revision `b08601e04326c79dfdd32d625aee71d232d685c3`.
Settings: `add_prefix_space=False`, `use_regex=True`, minimum frequency 1,
all 256 ByteLevel symbols as the initial alphabet, no special tokens.

SHA-256: `77f11532fb39f143b7b2bf340503bb1dfe9c77056385458dc6bf5237bfc93042`.
The same artifact is distributed in both repositories for standalone usage.
The data is downloaded separately through Hugging Face and remains subject
to its upstream dataset terms.
