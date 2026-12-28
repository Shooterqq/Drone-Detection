import torch

from src.dataset_src.M3FDDataset import M3FDDataset
from src.dataset_src.collate import collate_fn
from src.models.DetectionModel import DetectionModel
from src.models.TargetEncoder import TargetEncoder
from src.models.DetectionLoss import DetectionLoss

from torch.utils.data import DataLoader


# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Device:", device)


# Dataset
dataset = M3FDDataset(split="train")

loader = DataLoader(
    dataset,
    batch_size=2,
    shuffle=True,
    collate_fn=collate_fn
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

# Target encoder
encoder = TargetEncoder()


# Get batch
batch = next(iter(loader))

rgb = batch["rgb"].to(device)
ir = batch["ir"].to(device)


# Encode targets
encoded_targets = []

for target in batch["target"]:
    encoded_targets.append(encoder.encode(target))

targets = torch.stack(encoded_targets).to(device)


# Forward
predictions = model(rgb, ir)


# Calculate loss
losses = criterion(predictions, targets)

print("Total loss:", losses["total_loss"].item())
print("Box loss:", losses["box_loss"].item())
print("Objectness loss:", losses["objectness_loss"].item())
print("Classification loss:", losses["classification_loss"].item())


# Backpropagation
optimizer.zero_grad()

losses["total_loss"].backward()

optimizer.step()


print("Backpropagation successful!")
print("GPU memory:", torch.cuda.memory_allocated() / 1024**2, "MB")