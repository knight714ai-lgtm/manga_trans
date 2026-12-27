from qtpy.QtGui import QColor
from qtpy.QtWidgets import QWidget

from ballontranslator.utils.config import pcfg
from ballontranslator.utils import shared


def isDarkTheme():
    return pcfg.darkmode

def themeColor():
    return QColor(*shared.ACCENT_COLOR)

def borderColor():
    return QColor(*shared.BORDER_COLOR)

def widgetBackgroundColor():
    return QColor(*shared.WIDGET_BACKGROUND_COLOR)


def setStyleProperty(widget: QWidget, name: str, value: bool) -> None:
    """Set a property used by stylesheet selectors and restyle the widget."""
    if widget.property(name) == value:
        return
    widget.setProperty(name, value)
    style = widget.style()
    style.unpolish(widget)
    style.polish(widget)
