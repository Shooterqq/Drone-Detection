import torch


class TargetEncoder:
    def __init__(self):
        self.grid_width = 128
        self.grid_height = 96
        self.cell_size = 8

        self.num_classes = 6
        self.target_channels = 6

    def encode_box(self, box):
        xmin, ymin, xmax, ymax = box

        cx = (xmin + xmax) / 2
        cy = (ymin + ymax) / 2

        grid_x = int(cx / self.cell_size)
        grid_y = int(cy / self.cell_size)

        x_offset = (cx % self.cell_size) / self.cell_size
        y_offset = (cy % self.cell_size) / self.cell_size

        width = (xmax - xmin) / 1024
        height = (ymax - ymin) / 768

        return grid_x, grid_y, x_offset, y_offset, width, height

    def encode(self, target):
        encoded_target = torch.zeros(
            self.target_channels,
            self.grid_height,
            self.grid_width
        )

        boxes = target["boxes"]
        labels = target["labels"]

        for box, label in zip(boxes, labels):

            grid_x, grid_y, x_offset, y_offset, width, height = (
                self.encode_box(box)
            )

            encoded_target[0, grid_y, grid_x] = 1.0

            encoded_target[1, grid_y, grid_x] = x_offset
            encoded_target[2, grid_y, grid_x] = y_offset
            encoded_target[3, grid_y, grid_x] = width
            encoded_target[4, grid_y, grid_x] = height

            encoded_target[5, grid_y, grid_x] = label

        return encoded_target