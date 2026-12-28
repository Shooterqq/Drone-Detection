
import torch


class PredictionDecoder:
    def __init__(self):
        self.cell_size = 8
        self.image_width = 1024
        self.image_height = 768
        self.confidence_threshold = 0.25

    def decode(self, predictions):
        batch_size = predictions.shape[0]

        decoded_batch = []

        for batch_idx in range(batch_size):

            prediction = predictions[batch_idx]

            # Objectness
            objectness = torch.sigmoid(prediction[4])

            # Filter cells
            mask = objectness > self.confidence_threshold

            grid_y, grid_x = torch.where(mask)

            # Bounding boxes
            x_offset = torch.sigmoid(prediction[0, grid_y, grid_x])
            y_offset = torch.sigmoid(prediction[1, grid_y, grid_x])

            width = torch.sigmoid(prediction[2, grid_y, grid_x])
            height = torch.sigmoid(prediction[3, grid_y, grid_x])

            # Convert grid coordinates to image coordinates
            center_x = (grid_x + x_offset) * self.cell_size
            center_y = (grid_y + y_offset) * self.cell_size

            box_width = width * self.image_width
            box_height = height * self.image_height

            xmin = center_x - box_width / 2
            ymin = center_y - box_height / 2
            xmax = center_x + box_width / 2
            ymax = center_y + box_height / 2

            boxes = torch.stack(
                [xmin, ymin, xmax, ymax],
                dim=1
            )

            # Classes
            class_logits = prediction[5:11, grid_y, grid_x].T

            class_probabilities = torch.softmax(class_logits, dim=1)

            class_confidence, class_ids = torch.max(
                class_probabilities,
                dim=1
            )

            # Final confidence
            confidence = objectness[grid_y, grid_x] * class_confidence

            # Filter by final confidence
            final_mask = confidence > self.confidence_threshold

            boxes = boxes[final_mask]
            class_ids = class_ids[final_mask]
            confidence = confidence[final_mask]

            # Clip boxes to image boundaries
            boxes[:, 0].clamp_(0, self.image_width)
            boxes[:, 1].clamp_(0, self.image_height)
            boxes[:, 2].clamp_(0, self.image_width)
            boxes[:, 3].clamp_(0, self.image_height)

            decoded_batch.append({
                "boxes": boxes,
                "labels": class_ids,
                "scores": confidence
            })

        return decoded_batch
