import os.path as osp
from typing import List

from qtpy.QtCore import Qt, Signal
from qtpy.QtGui import QFontMetrics
from qtpy.QtWidgets import QGraphicsView, QLabel, QPushButton, QVBoxLayout, QWidget

from .icon_rendering import render_svg_pixmap
from .misc import themed_icon_path


class EmptyCanvasHint(QWidget):
    """Tell the user how to start while no project is open."""

    open_requested = Signal()
    recent_requested = Signal(str)

    ICON_SIZE = 72
    MAX_RECENT = 5
    RECENT_WIDTH = 380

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
        self.recent_title = QLabel(self.tr('Recently opened'), self)
        self.recent_title.setObjectName('EmptyCanvasRecentTitle')
        layout.addSpacing(26)
        layout.addWidget(self.recent_title, 0, Qt.AlignmentFlag.AlignHCenter)
        layout.addSpacing(6)
        self.recent_buttons = [QPushButton(self) for _ in range(self.MAX_RECENT)]
        for button in self.recent_buttons:
            button.setObjectName('EmptyCanvasRecentButton')
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.setFixedWidth(self.RECENT_WIDTH)
            button.clicked.connect(self._on_recent_clicked)
            layout.addWidget(button, 0, Qt.AlignmentFlag.AlignHCenter)
        self.set_recent([])
        view.view_resized.connect(self.recenter)

    def set_recent(self, paths: List[str]) -> None:
        paths = paths[:self.MAX_RECENT]
        self.recent_title.setVisible(bool(paths))
        for button in self.recent_buttons[len(paths):]:
            button.hide()
        for button, path in zip(self.recent_buttons, paths):
            # A project file is recognized by the comic folder that holds it.
            folder = osp.dirname(path) if path.lower().endswith('.json') else path
            name = osp.basename(osp.normpath(folder)) or path
            button.setText(QFontMetrics(button.font()).elidedText(
                name, Qt.TextElideMode.ElideMiddle, self.RECENT_WIDTH - 40,
            ))
            button.setToolTip(path)
            button.setAccessibleName(name)
            button.setProperty('project_path', path)
            button.show()
        self.recenter()

    def _on_recent_clicked(self) -> None:
        self.recent_requested.emit(self.sender().property('project_path'))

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
