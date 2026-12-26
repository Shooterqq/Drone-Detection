
from collections import Counter
from pathlib import Path
import json

from src.dataset_src.M3FDDataset import M3FDDataset


dataset = M3FDDataset()

errors = []
class_counts = Counter()

for idx in range(len(dataset)):
    sample = dataset[idx]

    height, width = sample["rgb"].shape[:2]
    image_id = dataset.image_ids[idx]

    for obj in sample["objects"]:
        class_name = obj["class"]
        xmin, ymin, xmax, ymax = obj["bbox"]

        class_counts[class_name] += 1

        if xmin < 0 or ymin < 0 or xmax > width or ymax > height:
            errors.append({
                "image_id": image_id,
                "class": class_name,
                "error": "Bounding box outside image",
                "bbox": obj["bbox"]
            })

        if xmax <= xmin or ymax <= ymin:
            errors.append({
                "image_id": image_id,
                "class": class_name,
                "error": "Invalid bounding box dimensions",
                "bbox": obj["bbox"]
            })


report = {
    "number_of_images": len(dataset),
    "number_of_objects": sum(class_counts.values()),
    "number_of_errors": len(errors),
    "errors": errors
}

output_path = Path.cwd() / "dataset_validation.json"

with open(output_path, "w", encoding="utf-8") as file:
    json.dump(report, file, indent=4, ensure_ascii=False)

print(f"Validation report saved to: {output_path}")
print(f"Images checked: {len(dataset)}")
print(f"Objects checked: {sum(class_counts.values())}")
print(f"Errors found: {len(errors)}")
