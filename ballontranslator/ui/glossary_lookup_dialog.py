import os
import re
from typing import Callable, List, Optional

import requests
from qtpy.QtCore import Qt, QThread
from qtpy.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ballontranslator.modules.context.glossary import (
    GlossaryEntry,
    GlossaryError,
    save_text_glossary,
)
from ballontranslator.modules.context.glossary_lookup import (
    WIKIPEDIA,
    GlossaryWork,
    fetch_character_names,
    is_ambiguous_name,
    search_works,
    work_url,
)
from ballontranslator.utils import shared
from ballontranslator.utils.logger import logger as LOGGER

from .framelesswindow import DialogCloseButton, OutsideClickFramelessMixin


GLOSSARY_DIR = os.path.join(shared.PROGRAM_PATH, 'config', 'glossaries')


class _LookupThread(QThread):
    """Run one lookup and keep its result until ``finished`` is handled.

    The application owns the thread, so closing the dialog during a slow
    request neither blocks nor destroys a running thread.
    """

    def __init__(self, lookup: Callable[[], object]) -> None:
        app = QApplication.instance()
        super().__init__(app)
        self._lookup = lookup
        self.result: object = None
        self.failed = False
        self.finished.connect(self.deleteLater)
        app.aboutToQuit.connect(self.wait)

    def run(self) -> None:
        try:
            self.result = self._lookup()
        except (requests.RequestException, ValueError, LookupError) as error:
            LOGGER.warning('Character name lookup failed: %s', error)
            self.failed = True


class GlossaryLookupDialog(OutsideClickFramelessMixin, QDialog):
    """Find a work's character names online, review them, and save a glossary.

    ``saved_path`` holds the new file after the dialog is accepted.

    >>> GlossaryLookupDialog.__name__
    'GlossaryLookupDialog'
    """

    def __init__(self, traditional: bool, parent: Optional[QWidget] = None) -> None:
        super().__init__(
            parent,
            Qt.WindowType.Dialog | Qt.WindowType.FramelessWindowHint,
        )
        self._traditional = traditional
        self._thread: Optional[_LookupThread] = None
        self._work: Optional[GlossaryWork] = None
        self.saved_path = ''
        self.setObjectName('GlossaryLookupDialog')
        self.setWindowTitle(self.tr('Get Character Names Online'))
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)

        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(5, 5, 5, 5)
        surface = QFrame(self)
        surface.setObjectName('GlossaryLookupSurface')
        root_layout.addWidget(surface)
        layout = QVBoxLayout(surface)
        layout.setContentsMargins(22, 16, 22, 18)
        layout.setSpacing(10)

        self.title_bar = QWidget(surface)
        self.title_bar.setObjectName('GlossaryLookupTitleBar')
        title_layout = QHBoxLayout(self.title_bar)
        title_layout.setContentsMargins(0, 0, 0, 0)
        title_label = QLabel(self.windowTitle(), self.title_bar)
        title_label.setObjectName('GlossaryLookupTitle')
        title_layout.addWidget(title_label)
        title_layout.addStretch()
        self.close_button = DialogCloseButton(self.title_bar)
        self.close_button.clicked.connect(self.reject)
        title_layout.addWidget(self.close_button)
        layout.addWidget(self.title_bar)

        search_layout = QHBoxLayout()
        search_layout.setSpacing(8)
        self.query_edit = QLineEdit(surface)
        self.query_edit.setObjectName('GlossaryLookupSearch')
        self.query_edit.setPlaceholderText(
            self.tr('Title of the original work, for example 鬼滅の刃')
        )
        self.query_edit.returnPressed.connect(self._search)
        search_layout.addWidget(self.query_edit, 1)
        self.search_button = self._button(self.tr('Search'), surface)
        self.search_button.clicked.connect(self._search)
        search_layout.addWidget(self.search_button)
        layout.addLayout(search_layout)

        self.work_list = QListWidget(surface)
        self.work_list.setObjectName('GlossaryLookupWorkList')
        self.work_list.setFixedHeight(150)
        self.work_list.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.work_list.itemClicked.connect(self._fetch_names)
        self.work_list.itemActivated.connect(self._fetch_names)
        layout.addWidget(self.work_list)

        self.status_label = QLabel(surface)
        self.status_label.setObjectName('GlossaryLookupStatus')
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        self.name_table = QTableWidget(0, 2, surface)
        self.name_table.setObjectName('GlossaryLookupNameTable')
        self.name_table.setHorizontalHeaderLabels(
            [self.tr('Original name'), self.tr('Translated name')]
        )
        # The built-in header resolves its style before it can be named.
        header = QHeaderView(Qt.Orientation.Horizontal, self.name_table)
        header.setObjectName('GlossaryLookupNameHeader')
        self.name_table.setHorizontalHeader(header)
        header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        header.setHighlightSections(False)
        self.name_table.verticalHeader().hide()
        self.name_table.setShowGrid(False)
        self.name_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        layout.addWidget(self.name_table, 1)

        footer_layout = QHBoxLayout()
        footer_layout.setSpacing(8)
        self.add_button = self._button(self.tr('Add a name'), surface)
        self.add_button.clicked.connect(self._add_blank_name)
        footer_layout.addWidget(self.add_button)
        footer_layout.addStretch()
        self.save_button = self._button(self.tr('Save and use'), surface)
        self.save_button.setObjectName('GlossaryLookupPrimaryButton')
        self.save_button.clicked.connect(self._save)
        footer_layout.addWidget(self.save_button)
        layout.addLayout(footer_layout)

        self._set_busy(False)
        self._set_status(self.tr(
            'Only the title you type is sent. Works best for well-known series.'
        ))
        self.resize(560, 660)

    @staticmethod
    def _button(text: str, parent: QWidget) -> QPushButton:
        button = QPushButton(text, parent)
        button.setObjectName('GlossaryLookupSecondaryButton')
        # Enter belongs to the search field and the table editor.
        button.setAutoDefault(False)
        return button

    def _dismiss_transient_window(self) -> None:
        self.reject()

    def _preserve_on_outside_click(self) -> bool:
        # A stray click must not discard reviewed names.
        return True

    def _set_status(self, text: str) -> None:
        self.status_label.setText(text)

    def _set_busy(self, busy: bool) -> None:
        self.search_button.setEnabled(not busy)
        self.work_list.setEnabled(not busy)
        has_work = not busy and self._work is not None
        self.add_button.setEnabled(has_work)
        self.save_button.setEnabled(has_work)

    def _start(
        self,
        lookup: Callable[[], object],
        on_finished: Callable[[], None],
    ) -> None:
        self._thread = _LookupThread(lookup)
        self._thread.finished.connect(on_finished)
        self._set_busy(True)
        self._thread.start()

    def _take_result(self) -> Optional[object]:
        """Release the finished thread and return its result, None on failure."""
        thread, self._thread = self._thread, None
        self._set_busy(False)
        if thread.failed:
            self._set_status(self.tr(
                'The site did not answer. Try again later or choose another result.'
            ))
            return None
        return thread.result

    def _search(self) -> None:
        query = self.query_edit.text().strip()
        if not query or self._thread is not None:
            return
        traditional = self._traditional
        self.work_list.clear()
        self._set_status(self.tr('Searching...'))
        self._start(
            lambda: search_works(query, traditional),
            self._show_works,
        )

    def _show_works(self) -> None:
        result = self._take_result()
        if result is None:
            return
        works, failed = result
        for work in works:
            item = QListWidgetItem(
                f'{work.title}　·　{self._source_name(work.source)}'
            )
            item.setData(Qt.ItemDataRole.UserRole, work)
            self.work_list.addItem(item)
        if works:
            status = self.tr('Click the matching work to get its character names.')
        else:
            status = self.tr(
                'No matching work was found. Try the Japanese or Chinese title.'
            )
        if failed:
            status += ' ' + self.tr('{sources} did not answer.').format(
                sources=', '.join(map(self._source_name, failed))
            )
        self._set_status(status)

    def _source_name(self, source: str) -> str:
        return self.tr('Wikipedia') if source == WIKIPEDIA else source

    def _fetch_names(self, item: QListWidgetItem) -> None:
        if self._thread is not None:
            return
        work = item.data(Qt.ItemDataRole.UserRole)
        traditional = self._traditional
        self._work = work
        self.name_table.setRowCount(0)
        self._set_status(self.tr('Getting character names...'))
        self._start(
            lambda: fetch_character_names(work, traditional),
            self._show_names,
        )

    def _show_names(self) -> None:
        entries = self._take_result()
        if entries is None:
            return
        if not entries:
            self._set_status(self.tr(
                'This page has no character names that can be read. '
                'Choose another result, such as one from Bangumi.'
            ))
            return
        self.name_table.setRowCount(len(entries))
        for row, entry in enumerate(entries):
            self._set_row(row, entry, not is_ambiguous_name(entry.source))
        self._set_status(self.tr(
            '{count} names found. Only ticked names are saved. Very short names '
            'start unticked because they also match ordinary words. '
            'Double-click a name to correct it.'
        ).format(count=len(entries)))

    def _set_row(self, row: int, entry: GlossaryEntry, checked: bool) -> None:
        source_item = QTableWidgetItem(entry.source)
        source_item.setFlags(
            source_item.flags() | Qt.ItemFlag.ItemIsUserCheckable
        )
        source_item.setCheckState(
            Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
        )
        self.name_table.setItem(row, 0, source_item)
        self.name_table.setItem(row, 1, QTableWidgetItem(entry.translation))

    def _add_blank_name(self) -> None:
        row = self.name_table.rowCount()
        self.name_table.insertRow(row)
        self._set_row(row, GlossaryEntry('', ''), True)
        self.name_table.scrollToBottom()
        self.name_table.setCurrentCell(row, 0)
        self.name_table.editItem(self.name_table.item(row, 0))

    def _checked_entries(self) -> List[GlossaryEntry]:
        entries = []
        for row in range(self.name_table.rowCount()):
            source_item = self.name_table.item(row, 0)
            source = source_item.text().strip()
            translation = self.name_table.item(row, 1).text().strip()
            if (
                source_item.checkState() == Qt.CheckState.Checked
                and source
                and translation
            ):
                entries.append(GlossaryEntry(source, translation))
        return entries

    def _save(self) -> None:
        entries = self._checked_entries()
        if not entries:
            self._set_status(self.tr('Tick at least one name first.'))
            return
        translations = {}
        for entry in entries:
            known = translations.setdefault(
                entry.source.casefold(), entry.translation
            )
            if known != entry.translation:
                self._set_status(self.tr(
                    '"{name}" has two translations: {first} and {second}. Keep one.'
                ).format(
                    name=entry.source, first=known, second=entry.translation
                ))
                return
        os.makedirs(GLOSSARY_DIR, exist_ok=True)
        file_name = re.sub(r'[\\/:*?"<>|]+', ' ', self._work.title).strip(' .')
        path, _ = QFileDialog.getSaveFileName(
            self,
            self.tr('Save Glossary'),
            os.path.join(GLOSSARY_DIR, f'{file_name}.txt'),
            self.tr('Glossary Files (*.txt)'),
        )
        if not path:
            return
        try:
            save_text_glossary(path, entries, work_url(self._work))
        except GlossaryError as error:
            LOGGER.warning('%s', error)
            self._set_status(self.tr('The glossary could not be saved here.'))
            return
        self.saved_path = path
        self.accept()
