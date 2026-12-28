import torch
from src.models.DetectionModel import DetectionModel

model = DetectionModel()

rgb = torch.rand(2, 3, 768, 1024)
ir = torch.rand(2, 1, 768, 1024)

output = model(rgb, ir)

print(output.shape)