
import re
from pathlib import Path

import cv2
import torch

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


def find_latest_checkpoint(checkpoint_dir):

    if not checkpoint_dir.exists():
        raise FileNotFoundError(
            f"Nie znaleziono katalogu: {checkpoint_dir}"
        )

    checkpoints = list(
        checkpoint_dir.glob("model_epoch_5.pth")
    )

    if not checkpoints:
        raise FileNotFoundError(
            f"Nie znaleziono checkpointów w: {checkpoint_dir}"
        )

    def get_epoch(path):
        match = re.search(
            r"model_epoch_(\d+)\.pth",
            path.name
        )
        return int(match.group(1)) if match else -1

    return max(checkpoints, key=get_epoch)


def run_inference():

    # Urządzenie
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    # Katalog główny projektu
    project_root = Path(__file__).resolve().parents[2]

    # Katalog nowych checkpointów
    checkpoint_dir = project_root / "checkpoints"

    checkpoint_path = find_latest_checkpoint(
        checkpoint_dir
    )

    print("Checkpoint:", checkpoint_path)

    # Dataset testowy
    dataset = M3FDDataset(split="test")

    print("Liczba obrazów:", len(dataset))

    # Wybór obrazu
    image_index = 12

    if image_index < 0 or image_index >= len(dataset):
        raise IndexError(
            f"Nieprawidłowy indeks obrazu: {image_index}"
        )

    # Pobranie próbki
    sample = dataset[image_index]

    # Nazwa obrazu zgodnie z Twoim M3FDDataset
    image_id = dataset.image_ids[image_index]

    print("Testowany obraz:", image_id)

    # Model
    model = DetectionModel().to(device)

    # Wczytanie checkpointu
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    try:
        model.load_state_dict(checkpoint)
    except RuntimeError as error:
        raise RuntimeError(
            "Checkpoint nie pasuje do aktualnej architektury.\n"
            "Wytrenuj ponownie model po zmianach w FeatureExtractor "
            "i Fusion. Nie używaj starych wag."
        ) from error

    model.eval()

    print("Model załadowany poprawnie.")

    # Dekoder
    decoder = PredictionDecoder()

    # Przygotowanie RGB i IR
    rgb = sample["rgb"].unsqueeze(0).to(device)
    ir = sample["ir"].unsqueeze(0).to(device)

    # Predykcja
    with torch.no_grad():

        predictions = model(rgb, ir)

        detections = decoder.decode(predictions)[0]

    # Przygotowanie obrazu RGB
    image = (
        sample["rgb"]
        .permute(1, 2, 0)
        .cpu()
        .numpy()
    )

    image = (
        image * 255
    ).clip(0, 255).astype("uint8")

    image = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2BGR
    )

    height, width = image.shape[:2]

    # Wyniki detekcji
    boxes = detections["boxes"].cpu().numpy()
    labels = detections["labels"].cpu().numpy()
    scores = detections["scores"].cpu().numpy()

    print("Liczba wykrytych obiektów:", len(boxes))

    # Rysowanie ramek
    for box, label, score in zip(
        boxes,
        labels,
        scores
    ):

        xmin, ymin, xmax, ymax = map(int, box)

        # Ograniczenie ramek do wymiarów obrazu
        xmin = max(0, min(xmin, width - 1))
        ymin = max(0, min(ymin, height - 1))
        xmax = max(0, min(xmax, width - 1))
        ymax = max(0, min(ymax, height - 1))

        if xmax <= xmin or ymax <= ymin:
            continue

        class_name = CLASSES.get(
            int(label),
            "Unknown"
        )

        confidence = float(score)

        text = f"{class_name}: {confidence:.2f}"

        cv2.rectangle(
            image,
            (xmin, ymin),
            (xmax, ymax),
            (0, 255, 0),
            2
        )

        cv2.putText(
            image,
            text,
            (xmin, max(ymin - 5, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2
        )

    # Wyświetlenie obrazu
    cv2.imshow(
        f"Drone Detection - {image_id}",
        image
    )

    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_inference()
