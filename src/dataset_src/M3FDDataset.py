
from pathlib import Path
import cv2
import torch
import json
import xml.etree.ElementTree as ET


class M3FDDataset:

    def __init__(self, split="train"):

        self.labels_id = {
            "Bus": 0,
            "Car": 1,
            "Lamp": 2,
            "Motorcycle": 3,
            "People": 4,
            "Truck": 5
        }

        # Docelowy rozmiar obrazu
        self.image_width = 1024
        self.image_height = 768

        project_root = Path(__file__).resolve().parents[1]

        split_dataset = project_root / "scripts" / "split_dataset.json"

        project_root = Path(__file__).resolve().parents[2]
        self.dataset_path = project_root / "dataset" / "M3FD_Detection"

        self.rgb_dir = self.dataset_path / "Vis"
        self.ir_dir = self.dataset_path / "Ir"
        self.annotation_dir = self.dataset_path / "Annotation"

        with open(split_dataset, "r", encoding="utf-8") as file:
            split_data = json.load(file)
            self.image_ids = split_data[split]

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):

        image_id = self.image_ids[idx]

        rgb_path = self.rgb_dir / f"{image_id}.png"
        ir_path = self.ir_dir / f"{image_id}.png"
        annotation_path = self.annotation_dir / f"{image_id}.xml"

        # Wczytanie obrazów
        rgb_image = cv2.imread(str(rgb_path))

        if rgb_image is None:
            raise FileNotFoundError(f"Nie znaleziono obrazu RGB: {rgb_path}")

        rgb_image = cv2.cvtColor(rgb_image, cv2.COLOR_BGR2RGB)

        ir_image = cv2.imread(
            str(ir_path),
            cv2.IMREAD_GRAYSCALE
        )

        if ir_image is None:
            raise FileNotFoundError(f"Nie znaleziono obrazu IR: {ir_path}")

        # Odczyt oryginalnych wymiarów
        original_height, original_width = rgb_image.shape[:2]

        # Sprawdzenie zgodności RGB i IR
        if ir_image.shape[:2] != (original_height, original_width):
            raise ValueError(
                f"Niezgodne wymiary RGB i IR dla {image_id}: "
                f"RGB={rgb_image.shape[:2]}, IR={ir_image.shape[:2]}"
            )

        # Sprawdzenie, czy obraz mieści się w docelowym rozmiarze
        if original_width > self.image_width or original_height > self.image_height:
            raise ValueError(
                f"Obraz {image_id} jest większy niż docelowy padding: "
                f"{original_width}x{original_height}"
            )

        # Obliczenie paddingu
        padding_right = self.image_width - original_width
        padding_bottom = self.image_height - original_height

        # Padding RGB
        rgb_image = cv2.copyMakeBorder(
            rgb_image,
            0,
            padding_bottom,
            0,
            padding_right,
            cv2.BORDER_CONSTANT,
            value=(0, 0, 0)
        )

        # Padding IR
        ir_image = cv2.copyMakeBorder(
            ir_image,
            0,
            padding_bottom,
            0,
            padding_right,
            cv2.BORDER_CONSTANT,
            value=0
        )

        # Konwersja RGB do tensora
        rgb_image = torch.from_numpy(rgb_image)
        rgb_image = rgb_image.permute(2, 0, 1).float() / 255.0

        # Konwersja IR do tensora
        ir_image = torch.from_numpy(ir_image)
        ir_image = ir_image.float() / 255.0
        ir_image = ir_image.unsqueeze(0)

        # Wczytanie anotacji
        tree = ET.parse(annotation_path)
        root = tree.getroot()

        boxes = []
        labels = []

        for obj in root.findall("object"):

            class_name = obj.find("name").text

            if class_name not in self.labels_id:
                continue

            bbox = obj.find("bndbox")

            xmin = float(bbox.find("xmin").text)
            ymin = float(bbox.find("ymin").text)
            xmax = float(bbox.find("xmax").text)
            ymax = float(bbox.find("ymax").text)

            # Współrzędne pozostają bez zmian
            boxes.append([xmin, ymin, xmax, ymax])
            labels.append(self.labels_id[class_name])

        boxes_tensor = torch.tensor(
            boxes,
            dtype=torch.float32
        ).reshape(-1, 4)

        labels_tensor = torch.tensor(
            labels,
            dtype=torch.int64
        )

        return {
            "rgb": rgb_image,
            "ir": ir_image,
            "target": {
                "boxes": boxes_tensor,
                "labels": labels_tensor
            }
        }
