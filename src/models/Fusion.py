
import torch
import torch.nn as nn


class Fusion(nn.Module):

    def __init__(self, in_channels=64):
        super().__init__()

        # Łączymy cechy RGB i IR na potrzeby mechanizmu uwagi
        self.attention = nn.Sequential(
            nn.Conv2d(in_channels * 2, 32, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 2, kernel_size=1)
        )

        self.softmax = nn.Softmax(dim=1)

    def forward(self, rgb_features, ir_features):

        # Połączenie cech obu modalności
        combined = torch.cat(
            (rgb_features, ir_features),
            dim=1
        )

        # Wyznaczenie wag RGB i IR dla każdej lokalizacji
        attention_weights = self.attention(combined)
        attention_weights = self.softmax(attention_weights)

        rgb_weight = attention_weights[:, 0:1, :, :]
        ir_weight = attention_weights[:, 1:2, :, :]

        # Ważona fuzja
        rgb_weighted = rgb_features * rgb_weight
        ir_weighted = ir_features * ir_weight

        # Zachowujemy 128 kanałów wyjściowych
        fused_features = torch.cat(
            (rgb_weighted, ir_weighted),
            dim=1
        )

        return fused_features
