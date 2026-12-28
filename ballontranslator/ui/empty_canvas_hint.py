from qtpy.QtCore import Qt, Signal
from qtpy.QtWidgets import QGraphicsView, QLabel, QPushButton, QVBoxLayout, QWidget

from .icon_rendering import render_svg_pixmap
from .misc import themed_icon_path


class EmptyCanvasHint(QWidget):
    """Tell the user how to start while no project is open."""

    open_requested = Signal()
    recent_requested = Signal()

    ICON_SIZE = 72

    def __init__(self, view: QGraphicsView) -> None:
        super().__init__(view)
        self.setObjectName('EmptyCanvasHint')
        self.icon_label = QLabel(self)
        title = QLabel(self.tr('No comic is open'), self)
        title.setObjectName('EmptyCanvasTitle')
        text = QLabel(self.tr('Drop a folder of images here, or choose one.'), self)
        text.setObjectName('EmptyCanvasText')
        self.open_button = QPushButton(self.tr('Open folder'), self)
        self.open_button.setObjectName('EmptyCanvasOpenButton')
        self.open_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.open_button.clicked.connect(self.open_requested)

        layout = QVBoxLayout(self)
        layout.setSpacing(0)
        for widget, spacing in (
            (self.icon_label, 14),
            (title, 6),
            (text, 20),
            (self.open_button, 0),
        ):
            layout.addWidget(widget, 0, Qt.AlignmentFlag.AlignHCenter)
            layout.addSpacing(spacing)
        self.recent_button = QPushButton(self.tr('Recent comics'), self)
        self.recent_button.setObjectName('EmptyCanvasRecentButton')
        self.recent_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.recent_button.clicked.connect(self.recent_requested)
        layout.addSpacing(8)
        layout.addWidget(self.recent_button, 0, Qt.AlignmentFlag.AlignHCenter)
        view.view_resized.connect(self.recenter)

    def refresh_icon(self) -> None:
        self.icon_label.setPixmap(render_svg_pixmap(
            themed_icon_path('empty_pages.svg'),
            self.ICON_SIZE,
            self.ICON_SIZE,
            self.devicePixelRatioF(),
        ))

    def recenter(self) -> None:
        self.adjustSize()
        rect = self.rect()
        rect.moveCenter(self.parentWidget().rect().center())
        self.move(rect.topLeft())

    def showEvent(self, event) -> None:
        self.refresh_icon()
        self.recenter()
        super().showEvent(event)
