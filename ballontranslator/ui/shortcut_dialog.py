from typing import List, Tuple

from qtpy.QtCore import QSize, Qt
from qtpy.QtGui import QKeySequence
from qtpy.QtWidgets import (
    QDialog, QFrame, QGridLayout, QHBoxLayout, QLabel, QScrollArea, QVBoxLayout,
    QWidget,
)

from .framelesswindow import DialogCloseButton, OutsideClickFramelessMixin

ShortcutRow = Tuple[str, str]
ShortcutSection = Tuple[str, List[ShortcutRow]]


def _standard_key(key: QKeySequence.StandardKey) -> str:
    """Return the platform's primary keys for a standard action.

    >>> _standard_key(QKeySequence.StandardKey.Copy)
    'Ctrl+C'
    """
    return QKeySequence(key).toString(QKeySequence.SequenceFormat.NativeText)


class ShortcutDialog(OutsideClickFramelessMixin, QDialog):
    """Read-only overview of keyboard shortcuts and canvas mouse gestures.

    The bindings live in MainWindow, TitleBar, LeftBar and Canvas; update the
    matching row here when changing one of them.
    """

    def __init__(self, parent: QWidget = None) -> None:
        super().__init__(
            parent,
            Qt.WindowType.Dialog | Qt.WindowType.FramelessWindowHint,
        )
        self.setObjectName('ShortcutDialog')
        self.setWindowTitle(self.tr('Keyboard Shortcuts'))
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)

        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(5, 5, 5, 5)
        surface = QFrame(self)
        surface.setObjectName('ShortcutSurface')
        root_layout.addWidget(surface)
        layout = QVBoxLayout(surface)
        layout.setContentsMargins(22, 16, 12, 18)
        layout.setSpacing(10)

        self.title_bar = QWidget(surface)
        self.title_bar.setObjectName('ShortcutTitleBar')
        title_layout = QHBoxLayout(self.title_bar)
        title_layout.setContentsMargins(0, 0, 10, 0)
        title_label = QLabel(self.tr('Keyboard Shortcuts'), self.title_bar)
        title_label.setObjectName('ShortcutTitle')
        title_layout.addWidget(title_label)
        title_layout.addStretch()
        self.close_button = DialogCloseButton(self.title_bar)
        self.close_button.clicked.connect(self.hide)
        title_layout.addWidget(self.close_button)
        layout.addWidget(self.title_bar)

        content = QWidget()
        content.setObjectName('ShortcutContent')
        columns = QHBoxLayout(content)
        columns.setContentsMargins(0, 0, 10, 0)
        columns.setSpacing(28)
        for sections in self._columns():
            column = QVBoxLayout()
            column.setSpacing(18)
            for title, rows in sections:
                column.addLayout(self._section_layout(title, rows, content))
            column.addStretch()
            columns.addLayout(column, 1)

        scroll_area = QScrollArea(surface)
        scroll_area.setObjectName('ShortcutScrollArea')
        scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        scroll_area.setWidgetResizable(True)
        scroll_area.setWidget(content)
        layout.addWidget(scroll_area)
        # Large enough to avoid scrolling unless the screen is smaller.
        self.resize(
            QSize(1200, 690).boundedTo(self.screen().availableGeometry().size())
        )

    @staticmethod
    def _section_layout(
        title: str, rows: List[ShortcutRow], parent: QWidget,
    ) -> QGridLayout:
        grid = QGridLayout()
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(7)
        grid.setColumnStretch(1, 1)
        title_label = QLabel(title, parent)
        title_label.setObjectName('ShortcutSectionTitle')
        grid.addWidget(title_label, 0, 0, 1, 2)
        for row, (keys, description) in enumerate(rows, 1):
            key_label = QLabel(keys, parent)
            key_label.setObjectName('ShortcutKey')
            key_label.setMinimumWidth(110)
            description_label = QLabel(description, parent)
            description_label.setObjectName('ShortcutDescription')
            description_label.setWordWrap(True)
            grid.addWidget(key_label, row, 0, Qt.AlignmentFlag.AlignVCenter)
            grid.addWidget(description_label, row, 1)
        return grid

    def _columns(self) -> List[List[ShortcutSection]]:
        key = QKeySequence.StandardKey
        general = [
            ('F5', self.tr('Open the run window')),
            (_standard_key(key.Open), self.tr('Open folder')),
            (_standard_key(key.Save), self.tr('Save project')),
            (_standard_key(key.Undo), self.tr('Undo')),
            (_standard_key(key.Redo), self.tr('Redo')),
            ('Ctrl+F', self.tr('Search this page')),
            ('Ctrl+G', self.tr('Search all pages')),
            ('Ctrl+Shift+M', self.tr('Region merge tool')),
            ('Ctrl+Shift+P', self.tr('Photoshop Bridge')),
            ('F1', self.tr('Show this list')),
            ('Esc', self.tr('Cancel or finish the current action')),
        ]
        pages = [
            ('A / PgUp', self.tr('Previous page')),
            ('D / PgDown', self.tr('Next page')),
            ('O', self.tr('Switch between the original image and the result')),
            ('T', self.tr('Text editing mode')),
            ('P', self.tr('Drawing mode')),
            (
                f'{_standard_key(key.ZoomIn)} / {_standard_key(key.ZoomOut)}',
                self.tr('Zoom in or out'),
            ),
            (self.tr('Ctrl+Mouse wheel'), self.tr('Zoom in or out')),
            (
                self.tr('Mouse wheel'),
                self.tr('Previous or next page, or scroll when zoomed in'),
            ),
            (self.tr('Mouse side buttons'), self.tr('Previous or next page')),
            (self.tr('Middle-button drag'), self.tr('Move the view')),
        ]
        drawing = [
            ('H', self.tr('Hand tool')),
            ('J', self.tr('Inpaint brush')),
            ('B', self.tr('Pen')),
            ('R', self.tr('Rectangle tool')),
            ('Space', self.tr('Inpaint the selected rectangle')),
            ('Ctrl+D', self.tr('Discard the current selection')),
            (self.tr('Right-button drag'), self.tr('Erase')),
            (self.tr('Alt+Left-button drag'), self.tr('Change the brush size')),
            (
                self.tr('Shift+Click'),
                self.tr('Draw a straight line from the last point'),
            ),
        ]
        text_boxes = [
            ('W', self.tr('Turn text box creation on or off')),
            (
                self.tr('Right-button drag'),
                self.tr('Create a text box, or select several when creation is off'),
            ),
            (_standard_key(key.SelectAll), self.tr('Select all text boxes')),
            (
                self.tr('Alt+Arrow keys'),
                self.tr('Go to the previous or next text box'),
            ),
            (
                'PgUp / PgDown',
                self.tr('Go to the previous or next text box while typing'),
            ),
            (self.tr('Arrow keys'), self.tr('Nudge the selected text boxes')),
            ('G', self.tr('Move the selected text boxes with the mouse')),
            ('S', self.tr('Scale the selected text box with the mouse')),
            ('X / Y', self.tr('Lock to one axis while moving or scaling')),
            ('N', self.tr('Show or hide text box numbers')),
            (
                f'{_standard_key(key.Copy)} / {_standard_key(key.Paste)}',
                self.tr('Copy or paste text boxes'),
            ),
            (
                'Ctrl+Shift+C / Ctrl+Shift+V',
                self.tr('Copy or paste source text'),
            ),
            ('Ctrl+D', self.tr('Delete text boxes')),
            (
                f'{_standard_key(key.Delete)} / Ctrl+Shift+D',
                self.tr('Delete text boxes and restore the original image there'),
            ),
        ]
        selected_text = [
            ('Ctrl+Shift+O', self.tr('Run OCR again')),
            ('Ctrl+Shift+T', self.tr('Translate again')),
            ('Ctrl+Shift+I', self.tr('Inpaint again')),
            ('Ctrl+Shift+L', self.tr('Auto layout')),
            (_standard_key(key.Bold), self.tr('Bold')),
            (_standard_key(key.Italic), self.tr('Italic')),
            (_standard_key(key.Underline), self.tr('Underline')),
            ('Ctrl+Q', self.tr('Capitalize')),
            ('1 - 9 / 0', self.tr('Apply text style 1 to 9, or 10')),
        ]
        return [
            [
                (self.tr('General'), general),
                (self.tr('Pages and view'), pages),
            ],
            [(self.tr('Text boxes'), text_boxes)],
            [
                (self.tr('Selected text boxes'), selected_text),
                (self.tr('Drawing mode'), drawing),
            ],
        ]
