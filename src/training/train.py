
import torch
from torch.utils.data import DataLoader
from pathlib import Path

from src.dataset_src.M3FDDataset import M3FDDataset
from src.dataset_src.collate import collate_fn
from src.models.DetectionModel import DetectionModel
from src.models.TargetEncoder import TargetEncoder
from src.models.DetectionLoss import DetectionLoss


def train():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    # Dataset
    train_dataset = M3FDDataset(split="train")

    train_loader = DataLoader(
        train_dataset,
        batch_size=2,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=8,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=8
    )

    # Model
    model = DetectionModel().to(device)

    # Loss
    criterion = DetectionLoss().to(device)

    # Optimizer
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    encoder = TargetEncoder()

    epochs = 5

    # Checkpoint directory
    project_root = Path(__file__).resolve().parents[2]
    checkpoint_dir = project_root / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)

    # Training
    for epoch in range(epochs):

        model.train()

        epoch_loss = 0.0

        for batch_idx, batch in enumerate(train_loader):

            rgb = batch["rgb"].to(device, non_blocking=True)
            ir = batch["ir"].to(device, non_blocking=True)

            encoded_targets = []

            for target in batch["target"]:
                encoded_targets.append(encoder.encode(target))

            targets = torch.stack(encoded_targets).to(
                device,
                non_blocking=True
            )

            optimizer.zero_grad()

            predictions = model(rgb, ir)

            losses = criterion(predictions, targets)

            total_loss = losses["total_loss"]

            total_loss.backward()

            optimizer.step()

            epoch_loss += total_loss.item()

            if batch_idx % 100 == 0:
                print(
                    f"Epoch [{epoch + 1}/{epochs}] "
                    f"Batch [{batch_idx}/{len(train_loader)}] "
                    f"Loss: {total_loss.item():.4f}"
                )

        average_loss = epoch_loss / len(train_loader)

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Average Loss: {average_loss:.4f}"
        )

        torch.save(
            model.state_dict(),
            checkpoint_dir / f"model_epoch_{epoch + 1}.pth"
        )

    print("Training finished!")


if __name__ == "__main__":
    train()
