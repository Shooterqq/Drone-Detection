from PyQt6.QtWidgets import (
    QMainWindow,
    QLabel,
    QHBoxLayout,
    QVBoxLayout,
    QWidget,
)

from src.dataset_src.M3FDDataset import M3FDDataset
from .BottomButtons import BottomButtons
from .ImagePanel import ImagePanel

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("RGB-IR Vehicle Detection")
        self.resize(1000, 700)

        self.label = QLabel("RGB-IR Vehicle Detection")

        images_label = QHBoxLayout()
        self.rgb_panel = ImagePanel("RGB")
        self.ir_panel = ImagePanel("IR")

        self.buttons = BottomButtons()
        images_label.addWidget(self.rgb_panel)
        images_label.addWidget(self.ir_panel)

        self.buttons.previous_clicked.connect(self.previous_image)
        self.buttons.next_clicked.connect(self.next_image)

        layout = QVBoxLayout()
        layout.addWidget(self.label)
        layout.addLayout(images_label)
        layout.addWidget(self.buttons)

        central_widget = QWidget()
        central_widget.setLayout(layout)

        self.setCentralWidget(central_widget)

        self.dataset = M3FDDataset()

    def previous_image(self):
        print("Previous clicked")

        dataset = M3FDDataset()
        sample = dataset[0]

        print("RGB:", sample["rgb"].shape)
        print("IR:", sample["ir"].shape)
        print("Objects:", sample["objects"])

    def next_image(self):
        print("Next clicked")
        next_btn = self.buttons.next_clicked.emit()