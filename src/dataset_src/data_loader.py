from torch.utils.data import DataLoader
from src.dataset_src.M3FDDataset import M3FDDataset
from src.dataset_src.collate import collate_fn

train_dataset = M3FDDataset(split="train")

train_loader = DataLoader(
    train_dataset,
    batch_size=2,
    shuffle=True,
    collate_fn=collate_fn
)

batch = next(iter(train_loader))

print(batch["rgb"].shape)
print(batch["ir"].shape)
print(len(batch["target"]))