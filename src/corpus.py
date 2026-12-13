"""Load the pinned WikiText-2 splits, downloading only when absent locally."""

from pathlib import Path
import os

from datasets import Dataset, load_dataset


PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
CACHE_DIR = Path(os.environ.get("TEXT_REPRESENTATIONS_CACHE", PROJECT_DIR / ".cache" / "huggingface" / "datasets"))
DATASET_PATH = CACHE_DIR / "Salesforce___wikitext" / "wikitext-2-raw-v1" / "0.0.0" / DATASET_REVISION / "wikitext-train.arrow"


def load_split(split):
    if split not in ("train", "validation", "test"):
        raise ValueError("Expected train, validation, or test.")
    cached = DATASET_PATH.with_name(f"wikitext-{split}.arrow")
    if cached.exists():
        return Dataset.from_file(str(cached))
    return load_dataset(
        "Salesforce/wikitext", "wikitext-2-raw-v1", split=split,
        revision=DATASET_REVISION, cache_dir=str(CACHE_DIR),
    )
