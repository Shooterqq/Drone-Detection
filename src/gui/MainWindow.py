from PyQt6.QtWidgets import (
    QMainWindow,
    QLabel,
    QHBoxLayout,
    QVBoxLayout,
    QWidget,
)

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

        layout = QVBoxLayout()
        layout.addWidget(self.label)
        layout.addLayout(images_label)
        layout.addWidget(self.buttons)

        central_widget = QWidget()
        central_widget.setLayout(layout)

        self.setCentralWidget(central_widget)