from PyQt6.QtWidgets import (
    QPushButton,
    QHBoxLayout,
    QWidget,
)

class BottomButtons(QWidget):
    def __init__(self):
        super().__init__()

        self.previous_btn = QPushButton("Previous")
        self.next_btn = QPushButton("Next")

        layout = QHBoxLayout()
        layout.addWidget(self.previous_btn)
        layout.addWidget(self.next_btn)

        self.setLayout(layout)