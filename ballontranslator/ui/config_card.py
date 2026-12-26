"""Titled cards and aligned rows shared by the settings pages."""

from __future__ import annotations

from qtpy.QtCore import Qt
from qtpy.QtGui import QMouseEvent
from qtpy.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from ballontranslator.utils.shared import CONFIG_CONTROL_WIDTH

from .custom_widget import ConfigComboBox


class ConfigRow(QWidget):
    """A label with an optional description on the left and its control on the right.

    Set ``stacked`` to give a wide control its own line. When the row has a
    ``toggle``, a click anywhere on the row flips it.

    >>> ConfigRow.__name__
    'ConfigRow'
    """

    def __init__(
        self,
        name: str,
        control: QWidget | None = None,
        description: str = '',
        stacked: bool = False,
        toggle: QCheckBox | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName('ConfigRow')
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.toggle = toggle
        layout = QVBoxLayout(self) if stacked else QHBoxLayout(self)
        layout.setContentsMargins(0, 9, 0, 9)
        layout.setSpacing(8 if stacked else 16)
        text_layout = QVBoxLayout()
        text_layout.setSpacing(3)
        self.name_label = QLabel(name, self)
        self.name_label.setObjectName('ConfigRowName')
        self.name_label.setWordWrap(True)
        text_layout.addWidget(self.name_label)
        self.description_label = None
        if description:
            self.description_label = QLabel(description, self)
            self.description_label.setObjectName('ConfigRowDescription')
            self.description_label.setWordWrap(True)
            text_layout.addWidget(self.description_label)
        layout.addLayout(text_layout, 1)
        if control is not None:
            layout.addWidget(control)
            if control.toolTip():
                self.name_label.setToolTip(control.toolTip())

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self.toggle is None or event.button() != Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self.toggle is None or event.button() != Qt.MouseButton.LeftButton:
            super().mouseReleaseEvent(event)
        elif self.rect().contains(event.pos()):
            # QAbstractButton.click() ignores disabled buttons.
            self.toggle.click()


class ConfigCard(QFrame):
    """A rounded group of settings rows separated by thin lines.

    >>> ConfigCard.__name__
    'ConfigCard'
    """

    def __init__(self, parent: QWidget | None = None, *, nested: bool = False) -> None:
        super().__init__(parent)
        # Nested cards only group rows, for example to show and hide them together.
        self.setObjectName('ConfigCardGroup' if nested else 'ConfigCard')
        self._nested = nested
        self.vlayout = QVBoxLayout(self)
        self.vlayout.setContentsMargins(*((0, 0, 0, 0) if nested else (16, 4, 16, 4)))
        self.vlayout.setSpacing(0)

    def addRow(
        self,
        name: str,
        control: QWidget | None = None,
        description: str = '',
        stacked: bool = False,
        toggle: QCheckBox | None = None,
    ) -> ConfigRow:
        row = ConfigRow(name, control, description, stacked, toggle, self)
        row.setProperty('divided', self._nested or self.vlayout.count() > 0)
        self.vlayout.addWidget(row)
        return row

    def addSwitch(self, name: str, description: str = '', tooltip: str = '') -> QCheckBox:
        switch = config_switch(name, tooltip or description)
        self.addRow(name, switch, description, toggle=switch)
        return switch

    def addCombobox(self, name: str, options: list[str], description: str = '') -> ConfigComboBox:
        combobox = config_combobox(options, scroll_widget=self)
        combobox.setFixedWidth(CONFIG_CONTROL_WIDTH)
        self.addRow(name, combobox, description)
        return combobox


def config_switch(name: str, tooltip: str = '') -> QCheckBox:
    """Create an unlabelled checkbox that settings pages draw as a switch."""
    switch = QCheckBox()
    switch.setObjectName('ConfigSwitch')
    switch.setAccessibleName(name)
    switch.setToolTip(tooltip)
    return switch


def config_combobox(options: list[str], scroll_widget: QWidget) -> ConfigComboBox:
    combobox = ConfigComboBox(fix_size=False, scrollWidget=scroll_widget)
    combobox.addItems(options)
    return combobox
