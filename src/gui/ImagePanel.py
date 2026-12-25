from PyQt6.QtWidgets import (
    QMainWindow,
    QLabel,
    QPushButton,
    QHBoxLayout,
    QVBoxLayout,
    QWidget,
    QFileDialog
)

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QPixmap

class ImagePanel(QWidget):
    def __init__(self, image_type, /):
        super().__init__()

        self.original_pixmap = None
        self.scaled_pixmap = None
        self.image_type = image_type
        self.image_label = QLabel(f"{self.image_type} image")
        self.image_label.setMinimumSize(400, 300)
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        # self.image_label.setScaledContents(True)

        self.button = QPushButton(f"Load {self.image_type} Image")
        self.button.clicked.connect(self.on_button_clicked)

        layout = QVBoxLayout()
        layout.addWidget(self.image_label)
        layout.addWidget(self.button)

        self.setLayout(layout)

    def on_button_clicked(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            f"Select {self.image_type} image",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp)"
        )

        if not file_path:
            return

        pixmap = QPixmap(file_path)

        if pixmap.isNull():
            self.button.setText("Failed to load image")
            return

        self.original_pixmap = pixmap
        self.image_label.setPixmap(pixmap)

        self.update_image()

    def update_image(self):
        if self.original_pixmap:
            self.scaled_pixmap = self.original_pixmap.scaled(self.image_label.size(),
                                                               Qt.AspectRatioMode.KeepAspectRatio,
                                                               Qt.TransformationMode.SmoothTransformation)
            self.image_label.setPixmap(self.scaled_pixmap)

    def resizeEvent(self, event):
        self.update_image()
        super().resizeEvent(event)