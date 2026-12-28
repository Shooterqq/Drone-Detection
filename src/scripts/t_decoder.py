
import torch

from src.models.DetectionModel import DetectionModel
from src.models.PredictionDecoder import PredictionDecoder


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = DetectionModel().to(device)
model.eval()

decoder = PredictionDecoder()

rgb = torch.rand(1, 3, 768, 1024).to(device)
ir = torch.rand(1, 1, 768, 1024).to(device)

with torch.no_grad():
    predictions = model(rgb, ir)
    detections = decoder.decode(predictions)

print("Number of detections:", len(detections[0]["boxes"]))
print("Boxes:", detections[0]["boxes"])
print("Labels:", detections[0]["labels"])
print("Scores:", detections[0]["scores"])
