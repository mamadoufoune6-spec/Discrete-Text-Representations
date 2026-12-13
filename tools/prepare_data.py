"""Explicitly prepare the pinned train/validation Arrow cache for training."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from corpus import DATASET_PATH, load_split

if __name__ == '__main__':
    for split in ('train', 'validation'):
        data = load_split(split)
        path = DATASET_PATH.with_name(f'wikitext-{split}.arrow')
        if not path.exists():
            # Dataset package cache layouts can differ. Write a portable
            # Arrow view at the location the original trainer expects.
            from datasets.arrow_writer import ArrowWriter
            path.parent.mkdir(parents=True, exist_ok=True)
            with ArrowWriter(path=str(path), features=data.features) as writer:
                for batch in data.iter(batch_size=1000):
                    writer.write_batch(batch)
                writer.finalize()
        print(f'{split}: {len(data)} rows cached')
