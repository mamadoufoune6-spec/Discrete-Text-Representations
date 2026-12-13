"""Load the shared saved BPE tokenizer; no AR dataset import is needed."""
from pathlib import Path
from tokenizers import Tokenizer

tokenizer_path = Path(__file__).resolve().parents[1] / 'artifacts/tokenizer_fast_32000.json'
tokenizer = Tokenizer.from_file(str(tokenizer_path))
