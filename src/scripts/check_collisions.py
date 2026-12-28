from collections import Counter

from src.dataset_src.M3FDDataset import M3FDDataset
from src.models.TargetEncoder import TargetEncoder


dataset = M3FDDataset(split="train")
encoder = TargetEncoder()

total_objects = 0
total_collisions = 0

for sample in dataset:
    boxes = sample["target"]["boxes"]

    occupied_cells = set()

    for box in boxes:
        grid_x, grid_y, *_ = encoder.encode_box(box)

        cell = (grid_x, grid_y)

        if cell in occupied_cells:
            total_collisions += 1
        else:
            occupied_cells.add(cell)

        total_objects += 1


print("Total objects:", total_objects)
print("Collisions:", total_collisions)
print("Collision percentage:", total_collisions / total_objects * 100)