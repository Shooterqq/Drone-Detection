from pathlib import Path
import cv2
import xml.etree.ElementTree as ET

class M3FDDataset:
    def __init__(self):
        project_root = Path(__file__).resolve().parents[2]
        dataset_path = project_root / "dataset" / "M3FD_Detection"
        self.dataset_path = Path(dataset_path)

        self.rgb_dir = self.dataset_path / "Vis"
        self.ir_dir = self.dataset_path / "Ir"
        self.annotation_dir = self.dataset_path / "Annotation"

        self.image_ids = sorted(file.stem for file in self.rgb_dir.glob("*.png"))

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        image_id = self.image_ids[idx]

        rgb_path = self.rgb_dir / f"{image_id}.png"
        ir_path = self.ir_dir / f"{image_id}.png"
        annotation_path = self.annotation_dir / f"{image_id}.xml"

        rgb_image = cv2.imread(str(rgb_path))
        ir_image = cv2.imread(str(ir_path), cv2.IMREAD_GRAYSCALE)

        tree = ET.parse(annotation_path)
        root = tree.getroot()

        objects = []

        for obj in root.findall("object"):
            class_name = obj.find("name").text
            bbox = obj.find("bndbox")

            objects.append({
                "class": class_name,
                "bbox": [
                    int(bbox.find("xmin").text),
                    int(bbox.find("ymin").text),
                    int(bbox.find("xmax").text),
                    int(bbox.find("ymax").text)
                ]
            })

        return {
            "rgb": rgb_image,
            "ir": ir_image,
            "objects": objects
        }


