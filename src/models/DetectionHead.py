import torch.nn as nn


class DetectionHead(nn.Module):
    def __init__(self, in_channels, num_classes):
        super().__init__()

        self.head = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.Conv2d(64, num_classes + 5, kernel_size=1)
        )

    def forward(self, x):
        return self.head(x)