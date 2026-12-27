from typing import Optional

from qtpy.QtCore import QSize, Qt
from qtpy.QtGui import QIcon, QPaintEvent
from qtpy.QtWidgets import (
    QStyle,
    QStyleOptionToolButton,
    QStylePainter,
    QToolButton,
    QWidget,
)

from .icon_rendering import render_svg_pixmap
from .misc import themed_icon_path


class ThemedIconButton(QToolButton):
    """Icon button whose icon is resolved while painting to follow the theme."""

    ICON_SIZE = 18
    ACTIVE_SUFFIX = '_active'
    BUTTON_STYLE = Qt.ToolButtonStyle.ToolButtonIconOnly

    def __init__(self, icon_name: str, text: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._icon_name = icon_name
        self.setText(text)
        self.setToolTip(text)
        self.setAccessibleName(text)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

    def initStyleOption(self, option: QStyleOptionToolButton) -> None:
        super().initStyleOption(option)
        name = self._icon_name + (self.ACTIVE_SUFFIX if self.isChecked() else '')
        option.icon = QIcon(render_svg_pixmap(
            themed_icon_path(name + '.svg'),
            self.ICON_SIZE,
            self.ICON_SIZE,
            self.devicePixelRatioF(),
        ))
        option.iconSize = QSize(self.ICON_SIZE, self.ICON_SIZE)
        option.toolButtonStyle = self.BUTTON_STYLE

    def paintEvent(self, event: QPaintEvent) -> None:
        option = QStyleOptionToolButton()
        self.initStyleOption(option)
        painter = QStylePainter(self)
        painter.drawComplexControl(
            QStyle.ComplexControl.CC_ToolButton, option
        )
        painter.end()
