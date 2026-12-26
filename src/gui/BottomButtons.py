from PyQt6.QtWidgets import (
    QWidget,
    QPushButton,
    QHBoxLayout,
)

from PyQt6.QtCore import pyqtSignal

class BottomButtons(QWidget):
    previous_clicked = pyqtSignal()
    next_clicked = pyqtSignal()

    def __init__(self):
        super().__init__()

        self.previous_btn = QPushButton("Previous")
        self.next_btn = QPushButton("Next")

        layout = QHBoxLayout()
        layout.addWidget(self.previous_btn)
        layout.addWidget(self.next_btn)

        self.setLayout(layout)

        self.previous_btn.clicked.connect(self.previous_clicked.emit)
        self.next_btn.clicked.connect(self.next_clicked.emit)