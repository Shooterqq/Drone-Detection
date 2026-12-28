from pathlib import Path
import cv2
import xml.etree.ElementTree as ET
import torch
import json

class M3FDDataset:
    def __init__(self, split = "train"):
        self.labels_id = {
            "Bus" : 0,
            "Car" : 1,
            "Lamp" : 2,
            "Motorcycle" : 3,
            "People" : 4,
            "Truck" : 5
        }

        project_root = Path(__file__).resolve().parents[1]

        split_dataset = project_root / "scripts" / "split_dataset.json"

        project_root = Path(__file__).resolve().parents[2]
        self.dataset_path = project_root / "dataset" / "M3FD_Detection"

        self.rgb_dir = self.dataset_path / "Vis"
        self.ir_dir = self.dataset_path / "Ir"
        self.annotation_dir = self.dataset_path / "Annotation"

        with open(split_dataset, "r", encoding="utf-8") as file:
            split_dataset = json.load(file)
            self.image_ids = split_dataset[split]

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        image_id = self.image_ids[idx]

        rgb_path = self.rgb_dir / f"{image_id}.png"
        ir_path = self.ir_dir / f"{image_id}.png"
        annotation_path = self.annotation_dir / f"{image_id}.xml"

        rgb_image = cv2.imread(str(rgb_path))
        rgb_image = cv2.cvtColor(rgb_image, cv2.COLOR_BGR2RGB)
        rgb_image = torch.from_numpy(rgb_image)
        rgb_image = rgb_image.permute(2, 0, 1).float() / 255.0

        ir_image = cv2.imread(str(ir_path), cv2.IMREAD_GRAYSCALE)
        ir_image = torch.from_numpy(ir_image)
        ir_image = ir_image.float() / 255.0
        ir_image = ir_image.unsqueeze(0)

        tree = ET.parse(annotation_path)
        root = tree.getroot()

        boxes_tensor = []
        labels_tensor = []

        for obj in root.findall("object"):
            class_name = obj.find("name").text
            if class_name not in self.labels_id:
                print(f"Not recognized element {class_name}")
                continue
            bbox = obj.find("bndbox")

            boxes_tensor.append([
                    int(bbox.find("xmin").text),
                    int(bbox.find("ymin").text),
                    int(bbox.find("xmax").text),
                    int(bbox.find("ymax").text)
                ])

            labels_tensor.append(self.labels_id[class_name])

        boxes_tensor = torch.tensor(boxes_tensor, dtype=torch.float32)
        labels_tensor = torch.tensor(labels_tensor, dtype=torch.int64)

        return {
            "rgb": rgb_image,
            "ir": ir_image,
            "target": {
                "boxes" : boxes_tensor,
                "labels" : labels_tensor
            }
        }
