
import torch
import torch.nn as nn


class DetectionLoss(nn.Module):
    def __init__(self):
        super().__init__()

        self.box_weight = 5.0
        self.iou_weight = 2.0
        self.objectness_weight = 1.0
        self.classification_weight = 1.0

        self.box_loss = nn.SmoothL1Loss()

        self.objectness_loss = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([10.0])
        )

        self.classification_loss = nn.CrossEntropyLoss()

        self.grid_width = 128
        self.grid_height = 96

    def calculate_iou(self, predicted_boxes, true_boxes, grid_x, grid_y):

        # Convert offsets to normalized image coordinates
        pred_cx = (grid_x + predicted_boxes[:, 0]) / self.grid_width
        pred_cy = (grid_y + predicted_boxes[:, 1]) / self.grid_height

        true_cx = (grid_x + true_boxes[:, 0]) / self.grid_width
        true_cy = (grid_y + true_boxes[:, 1]) / self.grid_height

        pred_w = predicted_boxes[:, 2]
        pred_h = predicted_boxes[:, 3]

        true_w = true_boxes[:, 2]
        true_h = true_boxes[:, 3]

        # Convert center coordinates to corners
        pred_xmin = pred_cx - pred_w / 2
        pred_ymin = pred_cy - pred_h / 2
        pred_xmax = pred_cx + pred_w / 2
        pred_ymax = pred_cy + pred_h / 2

        true_xmin = true_cx - true_w / 2
        true_ymin = true_cy - true_h / 2
        true_xmax = true_cx + true_w / 2
        true_ymax = true_cy + true_h / 2

        # Intersection
        intersection_w = torch.clamp(
            torch.minimum(pred_xmax, true_xmax)
            - torch.maximum(pred_xmin, true_xmin),
            min=0
        )

        intersection_h = torch.clamp(
            torch.minimum(pred_ymax, true_ymax)
            - torch.maximum(pred_ymin, true_ymin),
            min=0
        )

        intersection = intersection_w * intersection_h

        # Union
        pred_area = pred_w * pred_h
        true_area = true_w * true_h

        union = pred_area + true_area - intersection

        iou = intersection / (union + 1e-7)

        return iou

    def forward(self, predictions, targets):

        # Positive cells
        positive_mask = targets[:, 0] == 1

        # Predicted bounding boxes
        predicted_boxes = torch.sigmoid(predictions[:, 0:4])
        predicted_boxes = predicted_boxes.permute(0, 2, 3, 1)

        # Ground truth bounding boxes
        true_boxes = targets[:, 1:5]
        true_boxes = true_boxes.permute(0, 2, 3, 1)

        # Objectness
        predicted_objectness = predictions[:, 4]
        true_objectness = targets[:, 0]

        # Classes
        predicted_classes = predictions[:, 5:11]
        predicted_classes = predicted_classes.permute(0, 2, 3, 1)

        true_classes = targets[:, 5].long()

        if positive_mask.any():

            # Get positive predictions and targets
            pred_positive_boxes = predicted_boxes[positive_mask]
            true_positive_boxes = true_boxes[positive_mask]

            # Get grid coordinates of positive cells
            batch_indices, grid_y, grid_x = torch.where(positive_mask)

            # Box loss
            box_loss = self.box_loss(
                pred_positive_boxes,
                true_positive_boxes
            )

            # IoU loss
            iou = self.calculate_iou(
                pred_positive_boxes,
                true_positive_boxes,
                grid_x.float(),
                grid_y.float()
            )

            iou_loss = (1 - iou).mean()

            # Classification loss
            classification_loss = self.classification_loss(
                predicted_classes[positive_mask],
                true_classes[positive_mask]
            )

        else:

            box_loss = predictions.sum() * 0
            iou_loss = predictions.sum() * 0
            classification_loss = predictions.sum() * 0

        # Objectness loss
        objectness_loss = self.objectness_loss(
            predicted_objectness,
            true_objectness
        )

        # Total loss
        total_loss = (
            self.box_weight * box_loss
            + self.iou_weight * iou_loss
            + self.objectness_weight * objectness_loss
            + self.classification_weight * classification_loss
        )

        return {
            "total_loss": total_loss,
            "box_loss": box_loss,
            "iou_loss": iou_loss,
            "objectness_loss": objectness_loss,
            "classification_loss": classification_loss
        }
