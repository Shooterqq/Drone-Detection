import json
from pathlib import Path
from collections import Counter

from src.dataset_src.M3FDDataset import M3FDDataset

dataset = M3FDDataset()

class_counts = Counter()
images_per_class = Counter()
total_objects = 0

for idx in range(len(dataset)):
    sample = dataset[idx]

    classes_in_image = set()

    for obj in sample["objects"]:
        class_name = obj["class"]

        class_counts[class_name] += 1
        total_objects += 1

        classes_in_image.add(class_name)

    for class_name in classes_in_image:
        images_per_class[class_name] += 1

stats = {
    "number_of_images": len(dataset),
    "total_objects": total_objects,
    "objects_per_class": dict(class_counts),
    "images_per_class": dict(images_per_class)
}

output_path = Path.cwd() / "dataset_stats.json"

with open(output_path, "w", encoding="utf-8") as file:
    json.dump(stats, file, indent=4, ensure_ascii=False)

print(f"Statistics saved to: {output_path}")
