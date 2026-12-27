from typing import Callable, Optional

from qtpy.QtCore import Qt, QTimer
from qtpy.QtWidgets import QFrame, QGraphicsView, QHBoxLayout, QLabel, QPushButton


class CanvasToast(QFrame):
    """Short, self-dismissing feedback at the bottom of the canvas.

    A new message replaces the previous one, so callers never have to queue or
    clear anything.
    """

    DURATION_MS = 2600
    ACTION_DURATION_MS = 9000
    BOTTOM_MARGIN = 28

    def __init__(self, view: QGraphicsView) -> None:
        super().__init__(view)
        self.setObjectName('CanvasToast')
        self.label = QLabel(self)
        self.label.setObjectName('CanvasToastText')
        self.action_button = QPushButton(self)
        self.action_button.setObjectName('CanvasToastAction')
        self.action_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.action_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.action_button.clicked.connect(self._on_action)
        self._action: Optional[Callable[[], None]] = None
        layout = QHBoxLayout(self)
        layout.setContentsMargins(16, 9, 16, 9)
        layout.setSpacing(12)
        layout.addWidget(self.label)
        layout.addWidget(self.action_button)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.hide)
        view.view_resized.connect(self.reposition)
        self.hide()

    def show_message(
        self,
        text: str,
        action_text: str = '',
        action: Optional[Callable[[], None]] = None,
    ) -> None:
        self.label.setText(text)
        self._action = action
        self.action_button.setText(action_text)
        self.action_button.setVisible(action is not None)
        # Plain messages must never swallow a click meant for the page.
        self.setAttribute(
            Qt.WidgetAttribute.WA_TransparentForMouseEvents, action is None,
        )
        self.show()
        self.reposition()
        self.raise_()
        self._timer.start(
            self.DURATION_MS if action is None else self.ACTION_DURATION_MS
        )

    def reposition(self) -> None:
        if self.isHidden():
            return
        self.adjustSize()
        view = self.parentWidget()
        self.move(
            (view.width() - self.width()) // 2,
            view.height() - self.height() - self.BOTTOM_MARGIN,
        )

    def _on_action(self) -> None:
        action = self._action
        self.hide()
        if action is not None:
            action()
