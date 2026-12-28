
import torch


def collate_fn(batch):

    rgb_batch = torch.stack([
        item["rgb"] for item in batch
    ])

    ir_batch = torch.stack([
        item["ir"] for item in batch
    ])

    targets = [
        item["target"] for item in batch
    ]

    return {
        "rgb": rgb_batch,
        "ir": ir_batch,
        "target": targets
    }
