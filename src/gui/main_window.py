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

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("RGB-IR Vehicle Detection")
        self.resize(1000, 700)

        self.label = QLabel("RGB-IR Vehicle Detection")

        self.button_rgb = QPushButton("Load RGB Image")
        self.button_rgb.clicked.connect(
            lambda: self.on_button_clicked(self.rgb_label)
        )
        self.button_ir = QPushButton("Load IR Image")
        self.button_ir.clicked.connect(
            lambda: self.on_button_clicked(self.ir_label)
        )

        self.rgb_label = QLabel("RGB image")
        self.rgb_label.setMinimumSize(400, 300)
        self.rgb_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.rgb_label.setScaledContents(True)

        self.ir_label = QLabel("IR image")
        self.ir_label.setMinimumSize(400, 300)
        self.ir_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.ir_label.setScaledContents(True)

        images_layout = QHBoxLayout()
        images_layout.addWidget(self.rgb_label)
        images_layout.addWidget(self.ir_label)

        buttons_layout = QHBoxLayout()
        buttons_layout.addWidget(self.button_rgb)
        buttons_layout.addWidget(self.button_ir)

        layout = QVBoxLayout()
        layout.addWidget(self.label)
        layout.addLayout(images_layout)
        layout.addLayout(buttons_layout)

        central_widget = QWidget()
        central_widget.setLayout(layout)

        self.setCentralWidget(central_widget)

    def on_button_clicked(self, image_label):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select RGB image",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp)"
        )

        if not file_path:
            return

        pixmap = QPixmap(file_path)

        if pixmap.isNull():
            image_label.setText("Failed to load image")
            return

        image_label.setPixmap(pixmap)