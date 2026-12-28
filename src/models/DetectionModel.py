
import torch.nn as nn

from src.models.FeatureExtractor import FeatureExtractor
from src.models.Fusion import Fusion
from src.models.DetectionHead import DetectionHead


class DetectionModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.rgb_extractor = FeatureExtractor(in_channels=3)
        self.ir_extractor = FeatureExtractor(in_channels=1)

        self.fusion = Fusion(in_channels=64)

        self.detection_head = DetectionHead(
            in_channels=128,
            num_classes=6
        )

    def forward(self, rgb, ir):

        rgb_features = self.rgb_extractor(rgb)
        ir_features = self.ir_extractor(ir)

        fused_features = self.fusion(
            rgb_features,
            ir_features
        )

        predictions = self.detection_head(fused_features)

        return predictions
