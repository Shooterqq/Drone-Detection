
import torch.nn as nn


class FeatureExtractor(nn.Module):

    def __init__(self, in_channels):
        super().__init__()

        self.features = nn.Sequential(

            # Layer 1: podstawowe cechy obrazu
            nn.Conv2d(
                in_channels, 16,
                kernel_size=3,
                stride=2,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),

            # Layer 2: rozwinięcie reprezentacji
            nn.Conv2d(
                16, 32,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            # Layer 3: redukcja rozdzielczości
            nn.Conv2d(
                32, 32,
                kernel_size=3,
                stride=2,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            # Layer 4: bardziej złożone cechy
            nn.Conv2d(
                32, 64,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            # Layer 5: kolejny downsampling
            nn.Conv2d(
                64, 64,
                kernel_size=3,
                stride=2,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            # Layer 6: końcowa ekstrakcja cech
            nn.Conv2d(
                64, 64,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.features(x)
