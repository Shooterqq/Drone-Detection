
import torch
import cv2

from pathlib import Path
from src.dataset_src.M3FDDataset import M3FDDataset
from src.models.DetectionModel import DetectionModel
from src.models.PredictionDecoder import PredictionDecoder


CLASSES = {
    0: "Bus",
    1: "Car",
    2: "Lamp",
    3: "Motorcycle",
    4: "People",
    5: "Truck"
}


def test_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # Ścieżka do projektu i checkpointu
    project_root = Path(__file__).resolve().parents[2]
    checkpoint_path = project_root / "checkpoints" / "model_epoch_10.pth"

    # Wczytanie zbioru testowego
    dataset = M3FDDataset(split="test")

    # Utworzenie architektury modelu
    model = DetectionModel().to(device)

    # Wczytanie wytrenowanych wag
    model.load_state_dict(
        torch.load(checkpoint_path, map_location=device)
    )

    model.eval()

    decoder = PredictionDecoder()

    # Testujemy jeden obraz
    sample = dataset[12]

    rgb = sample["rgb"].unsqueeze(0).to(device)
    ir = sample["ir"].unsqueeze(0).to(device)

    with torch.no_grad():
        predictions = model(rgb, ir)

    detections = decoder.decode(predictions)[0]

    # Przygotowanie obrazu RGB do wyświetlenia
    image = sample["rgb"].permute(1, 2, 0).cpu().numpy()
    image = (image * 255).clip(0, 255).astype("uint8")
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    # Rysowanie wykrytych obiektów
    boxes = detections["boxes"].cpu().numpy()
    labels = detections["labels"].cpu().numpy()
    scores = detections["scores"].cpu().numpy()

    print("Liczba wykrytych obiektów:", len(boxes))

    for box, label, score in zip(boxes, labels, scores):
        xmin, ymin, xmax, ymax = map(int, box)

        class_name = CLASSES[int(label)]
        confidence = float(score)

        cv2.rectangle(
            image,
            (xmin, ymin),
            (xmax, ymax),
            (0, 255, 0),
            2
        )

        text = f"{class_name}: {confidence:.2f}"

        cv2.putText(
            image,
            text,
            (xmin, max(ymin - 5, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2
        )

    cv2.imshow("Drone Detection", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    test_model()
