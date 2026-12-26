import random
import json
from pathlib import Path
from src.dataset_src.M3FDDataset import M3FDDataset

dataset = M3FDDataset()
random.Random(42).shuffle(dataset.image_ids)

train_amount = int(len(dataset.image_ids) * 0.7)
validation_amount = int(len(dataset.image_ids) * 0.15)
test_amount = int(len(dataset.image_ids) * 0.15)

date = {
    "train" : dataset.image_ids[ : train_amount],
    "test" : dataset.image_ids[train_amount : train_amount + test_amount],
    "val" : dataset.image_ids[train_amount + test_amount : ],
}

output_path = Path.cwd() / "split_dataset.json"

with open(output_path, "w", encoding="utf-8") as file:
    json.dump(date, file, indent=4, ensure_ascii=False)
