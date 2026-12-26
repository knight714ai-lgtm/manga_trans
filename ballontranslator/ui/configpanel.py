import os
import sys
from typing import List, Optional

from qtpy.QtWidgets import (
    QApplication, QPushButton, QLayout, QGridLayout, QHBoxLayout, QVBoxLayout,
    QTreeView, QWidget, QLabel, QSizePolicy,
    QSplitter, QScrollArea, QLineEdit, QStackedWidget, QMessageBox,
    QListWidget, QSpinBox, QProgressDialog, QFileDialog, QListWidgetItem,
    QDialog, QAbstractItemView, QButtonGroup, QRadioButton,
    QFrame,
)
from qtpy.QtCore import Qt, Signal, QSize, QItemSelection, QSignalBlocker, QTimer
from qtpy.QtGui import QStandardItem, QStandardItemModel, QMouseEvent, QIntValidator, QValidator, QFocusEvent

from .config_card import ConfigCard, config_combobox, config_switch
from .custom_widget import ScrollBar, Widget
from ballontranslator.utils import shared
from ballontranslator.utils.config import OCRTextPostprocess, pcfg
from ballontranslator.utils.version import APP_VERSION
from ballontranslator.utils.network_mirrors import (
    HUGGINGFACE_MIRROR_OPTIONS,
    PYPI_MIRROR_OPTIONS,
    display_options,
    mirror_from_display,
    mirror_to_display,
)
from ballontranslator.utils.shared import (
    CONFIG_CONTENT_MARGIN,
    CONFIG_CONTENT_MAX_WIDTH,
    CONFIG_CONTROL_WIDTH,
    CONFIG_FONTSIZE_TABLE,
    LEGACY_FONTS,
    ON_MACOS,
    ON_WINDOWS,
    PROGRAM_PATH,
    TITLEBAR_HEIGHT,
)
from ballontranslator.utils.logger import logger as LOGGER
from ballontranslator.modules.lazy_registry import probe_torch_package
from .llm_profile_widgets import LLMProfilesWidget
from .codex_settings import CodexSettingsPanel
from .framelesswindow import (
    DialogCloseButton,
    FramelessWindow,
    OutsideClickFramelessMixin,
)
from ballontranslator.ui.spellcheck import DICTIONARY_URLS, SpellCheckManager, DictionaryManagerDialog, DictDownloadThread


LAYOUT_SET_MINIMUM_SIZE = getattr(getattr(QLayout, 'SizeConstraint', QLayout), 'SetMinimumSize')
SECTION_ALIASES = {
    'startup': 'application',
    'save': 'application',
    'modules': 'pipeline',
}
PRESERVE_ACTIVE_WIDGET_CLASS_NAMES = {
    'FontExcludeDialog',
    'FrameLessMessageBox',
    'ImgtransProgressMessageBox',
    'KeywordSubWidget',
    'MessageBox',
    'ProgressMessageBox',
    'TorchInstallHelperDialog',
}

class CustomIntValidator(QIntValidator):

    def __init__(self, bottom: int, top: int, ndigits: int = None, parent = None):
        super().__init__(bottom=bottom, top=top, parent=parent)
        self.ndigits = ndigits

    def validate(self, s: str, pos: int) -> object:
        if not s.isnumeric():
            if s != '':
                return (QValidator.State.Invalid, s, pos)
            else:
                return (QValidator.State.Intermediate, s, pos)
            
        s_ori = s
        d = int(s)
        s = str(d)
        if len(s) != len(s_ori):
            pos -= len(s_ori) - len(s)
        if len(s) > self.ndigits:
            ndel = len(s) - self.ndigits
            s = s[ndel:]
            pos -= ndel
        else:
            if d > self.top():
                if s[-1] == '0':
                    d = self.top()
                else:
                    d = d % self.top()
            d = max(d, self.bottom())
            s = str(d)
        return (QValidator.State.Acceptable, s, pos)


class PercentageLineEdit(QLineEdit):

    finish_edited = Signal(str)

    def __init__(self, default_value: str = '100', parent=None) -> None:
        super().__init__(default_value, parent=parent)
        validator = CustomIntValidator(0, 101, 3)
        self.setValidator(validator)
        self.textEdited.connect(self.on_text_edited)
        self._edited = False

    def on_text_edited(self):
        self._edited = True

    def focusOutEvent(self, e: QFocusEvent) -> None:
        if self._edited:
            text = self.text()
            if not text.isnumeric():
                text = '100'
                self.setText(text)
            self.finish_edited.emit(text)

        return super().focusOutEvent(e)


class FontExcludeDialog(OutsideClickFramelessMixin, QDialog):
    """Dialog for selecting which fonts to exclude from the font list."""

    def __init__(self, parent: QWidget = None) -> None:
        window_type = getattr(Qt, 'WindowType', Qt)
        super().__init__(
            parent,
            window_type.Dialog | window_type.FramelessWindowHint,
        )
        self.setObjectName('FontExcludeDialog')
        self.setWindowTitle(self.tr("Font Exclusion"))
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setMinimumSize(640, 440)
        self.resize(760, 540)
        widget_attribute = getattr(Qt, 'WidgetAttribute', Qt)
        self.setAttribute(widget_attribute.WA_TranslucentBackground)
        self.setAttribute(widget_attribute.WA_DeleteOnClose)

        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(5, 5, 5, 5)

        surface = QFrame(self)
        surface.setObjectName('FontExcludeSurface')
        root_layout.addWidget(surface)

        layout = QVBoxLayout(surface)
        layout.setContentsMargins(22, 16, 22, 18)
        layout.setSpacing(14)

        self.title_bar = QWidget(surface)
        self.title_bar.setObjectName('FontExcludeTitleBar')
        title_layout = QHBoxLayout(self.title_bar)
        title_layout.setContentsMargins(0, 0, 0, 0)
        self.title_label = QLabel(self.tr('Font Exclusion'), self.title_bar)
        self.title_label.setObjectName('FontExcludeTitle')
        title_layout.addWidget(self.title_label)
        title_layout.addStretch()
        self.close_button = DialogCloseButton(self.title_bar)
        self.close_button.clicked.connect(self.reject)
        title_layout.addWidget(self.close_button)
        layout.addWidget(self.title_bar)

        # Search bar
        self.search_edit = QLineEdit(surface)
        self.search_edit.setObjectName('FontExcludeSearch')
        self.search_edit.setPlaceholderText(self.tr("Filter Fonts"))
        self.search_edit.textChanged.connect(self._filter_lists)
        layout.addWidget(self.search_edit)

        # Side-by-side list widgets
        lists_layout = QHBoxLayout()

        # Available fonts list
        left_layout = QVBoxLayout()
        left_layout.setSpacing(6)
        available_title = QLabel(self.tr("Available Fonts"), surface)
        available_title.setObjectName('FontExcludeListTitle')
        left_layout.addWidget(available_title)
        self.available_list = QListWidget(surface)
        self.available_list.setObjectName('FontExcludeAvailableList')
        self._configure_font_list(self.available_list)
        left_layout.addWidget(self.available_list)
        lists_layout.addLayout(left_layout)

        # Center buttons
        btn_layout = QVBoxLayout()
        btn_layout.setSpacing(8)
        btn_layout.addStretch()
        self.hide_btn = QPushButton(">", surface)
        self.hide_btn.setObjectName('FontExcludeMoveButton')
        self.hide_btn.setFixedWidth(34)
        self.hide_btn.setToolTip(self.tr("Hide selected fonts"))
        self.hide_btn.clicked.connect(self._hide_fonts)
        btn_layout.addWidget(self.hide_btn)
        self.show_btn = QPushButton("<", surface)
        self.show_btn.setObjectName('FontExcludeMoveButton')
        self.show_btn.setFixedWidth(34)
        self.show_btn.setToolTip(self.tr("Show selected fonts"))
        self.show_btn.clicked.connect(self._show_fonts)
        btn_layout.addWidget(self.show_btn)
        btn_layout.addStretch()
        lists_layout.addLayout(btn_layout)

        # Excluded fonts list
        right_layout = QVBoxLayout()
        right_layout.setSpacing(6)
        excluded_title = QLabel(self.tr("Hidden Fonts"), surface)
        excluded_title.setObjectName('FontExcludeListTitle')
        right_layout.addWidget(excluded_title)
        self.excluded_list = QListWidget(surface)
        self.excluded_list.setObjectName('FontExcludeHiddenList')
        self._configure_font_list(self.excluded_list)
        right_layout.addWidget(self.excluded_list)
        lists_layout.addLayout(right_layout)

        layout.addLayout(lists_layout)

        action_layout = QHBoxLayout()
        action_layout.setContentsMargins(0, 4, 0, 0)
        action_layout.setSpacing(8)

        self.legacy_btn = QPushButton(
            self.tr("Hide Legacy Fonts"),
            surface,
        )
        self.legacy_btn.setObjectName('FontExcludeLegacyButton')
        self.legacy_btn.clicked.connect(self._on_add_legacy_fonts)
        action_layout.addWidget(self.legacy_btn)
        action_layout.addStretch()

        self.cancel_button = QPushButton(self.tr('Cancel'), surface)
        self.cancel_button.setObjectName('FontExcludeSecondaryButton')
        self.cancel_button.clicked.connect(self.reject)
        action_layout.addWidget(self.cancel_button)
        self.ok_button = QPushButton(self.tr('OK'), surface)
        self.ok_button.setObjectName('FontExcludePrimaryButton')
        self.ok_button.setDefault(True)
        self.ok_button.clicked.connect(self.accept)
        action_layout.addWidget(self.ok_button)
        layout.addLayout(action_layout)

        # Populate lists
        self._populate_lists()

    @staticmethod
    def _configure_font_list(list_widget: QListWidget) -> None:
        list_widget.setUniformItemSizes(True)
        list_widget.setSelectionMode(
            QAbstractItemView.SelectionMode.ExtendedSelection
        )

    def _add_font_item(self, list_widget: QListWidget, font_name: str) -> None:
        """Add a font name to a list widget.

        Legacy fonts get a "[Legacy]" suffix. The original font name is stored
        in ``Qt.UserRole``.
        """
        is_legacy = font_name in LEGACY_FONTS
        display = f"{font_name} [{self.tr('Legacy')}]" if is_legacy else font_name
        item = QListWidgetItem(display)
        item.setData(Qt.ItemDataRole.UserRole, font_name)
        list_widget.addItem(item)

    def _dismiss_transient_window(self) -> None:
        self.reject()

    @staticmethod
    def _real_name(item: QListWidgetItem) -> str:
        """Return the original font name stored in UserRole."""
        name = item.data(Qt.ItemDataRole.UserRole)
        return name if name else item.text()

    def _populate_lists(self) -> None:
        self.available_list.clear()
        self.excluded_list.clear()

        for font in shared.get_filtered_font_list(shared.FONT_FAMILIES, pcfg.excluded_fonts):
            self._add_font_item(self.available_list, font)

        for font in sorted(pcfg.excluded_fonts, key=str.casefold):
            self._add_font_item(self.excluded_list, font)

    def _filter_lists(self) -> None:
        text = self.search_edit.text().casefold()
        for list_widget in (self.available_list, self.excluded_list):
            for i in range(list_widget.count()):
                item = list_widget.item(i)
                hidden = bool(text) and text not in self._real_name(item).casefold()
                if item.isHidden() != hidden:
                    item.setHidden(hidden)
                if hidden:
                    item.setSelected(False)

    def _move_selected(
        self,
        source: QListWidget,
        target: QListWidget,
    ) -> None:
        for item in source.selectedItems():
            if not item.isHidden():
                target.addItem(source.takeItem(source.row(item)))
        target.sortItems(Qt.SortOrder.AscendingOrder)
        self._filter_lists()

    def _hide_fonts(self) -> None:
        self._move_selected(self.available_list, self.excluded_list)

    def _show_fonts(self) -> None:
        self._move_selected(self.excluded_list, self.available_list)

    def _on_add_legacy_fonts(self) -> None:
        """Detect legacy Windows fonts and add them to the hidden list automatically."""
        # Fonts that exist on this system AND are legacy
        exist_legacy = shared.FONT_FAMILIES & LEGACY_FONTS
        already_excluded = {
            self._real_name(self.excluded_list.item(i))
            for i in range(self.excluded_list.count())
        }
        to_add = sorted(exist_legacy - already_excluded)

        if not to_add:
            QMessageBox.information(
                self,
                self.tr("Legacy Fonts"),
                self.tr("No additional legacy fonts detected on this system."),
            )
            return

        for font_name in to_add:
            for i in range(self.available_list.count()):
                if self._real_name(self.available_list.item(i)) == font_name:
                    self.excluded_list.addItem(self.available_list.takeItem(i))
                    break
            else:
                self._add_font_item(self.excluded_list, font_name)

        self.excluded_list.sortItems(Qt.SortOrder.AscendingOrder)
        self._filter_lists()

        QMessageBox.information(
            self,
            self.tr("Legacy Fonts"),
            self.tr(
                "Added {count} legacy font(s) to the hidden list:\n\n{fonts}"
            ).replace("{count}", str(len(to_add))).replace("{fonts}", "\n".join(to_add)),
        )

    def get_excluded_fonts(self) -> List[str]:
        return sorted(
            {
                self._real_name(self.excluded_list.item(i))
                for i in range(self.excluded_list.count())
            },
            key=str.casefold,
        )


class ConfigBlock(Widget):
    """One settings page: a heading followed by titled cards.

    >>> issubclass(ConfigBlock, QWidget)
    True
    """

    def __init__(self, title: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.vlayout = QVBoxLayout(self)
        self.vlayout.setContentsMargins(0, 0, 0, 0)
        self.vlayout.setSpacing(0)
        self.setMaximumWidth(CONFIG_CONTENT_MAX_WIDTH)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        title_label = QLabel(title, self)
        title_label.setObjectName('ConfigPageTitle')
        self.vlayout.addWidget(title_label)
        self.body_layout = QVBoxLayout()
        self.body_layout.setSpacing(0)
        self.vlayout.addLayout(self.body_layout)
        # Wrapped descriptions make the size hint too tall; keep the slack below the cards.
        self.vlayout.addStretch(1)

    def addCard(self, title: str = '') -> ConfigCard:
        self.body_layout.addSpacing(18 if title else 14)
        if title:
            title_label = QLabel(title, self)
            title_label.setObjectName('ConfigCardTitle')
            self.body_layout.addWidget(title_label)
            self.body_layout.addSpacing(6)
        card = ConfigCard(self)
        self.body_layout.addWidget(card)
        return card

    def addPanel(self, panel: QWidget) -> None:
        """Add a page body that lays out its own cards."""
        self.body_layout.addSpacing(14)
        self.body_layout.addWidget(panel)


class ConfigContent(QStackedWidget):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.setObjectName('ConfigContent')
        self.config_block_list: List[ConfigBlock] = []
        self.setContentsMargins(0, 0, 0, 0)
        self.section_index = {}
        self._pending_scroll_target = None
        self._scroll_timer = QTimer(self)
        self._scroll_timer.setSingleShot(True)
        self._scroll_timer.timeout.connect(self._on_scroll_timer_timeout)

    def addConfigBlock(self, block: ConfigBlock, section_key: str):
        scroll_area = QScrollArea()
        scroll_area.setObjectName('ConfigContentScrollArea')
        scroll_area.viewport().setObjectName('ConfigContentViewport')
        fadeout_scrollbar = section_key != 'llm_profile'
        scroll_area.scrollbar_v = ScrollBar(Qt.Orientation.Vertical, scroll_area, fadeout=fadeout_scrollbar, hover_style=True)
        scroll_area.scrollbar_h = ScrollBar(Qt.Orientation.Horizontal, scroll_area, fadeout=fadeout_scrollbar, hover_style=True)
        scroll_area.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        scroll_area.setWidgetResizable(True)
        scroll_area.setContentsMargins(0, 0, 0, 0)
        scroll_content = Widget()
        scroll_content.setObjectName('ConfigContentScrollContent')
        scroll_content.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
        scroll_layout = QHBoxLayout(scroll_content)
        scroll_layout.setSizeConstraint(LAYOUT_SET_MINIMUM_SIZE)
        scroll_layout.setContentsMargins(
            CONFIG_CONTENT_MARGIN,
            CONFIG_CONTENT_MARGIN - 4,
            CONFIG_CONTENT_MARGIN,
            CONFIG_CONTENT_MARGIN,
        )
        # The page fills narrow windows; the spacer only takes what its maximum width leaves.
        scroll_layout.addWidget(block, 1000)
        scroll_layout.addStretch(1)
        scroll_area.setWidget(scroll_content)
        self.addWidget(scroll_area)
        self.section_index[section_key] = self.count() - 1
        self.config_block_list.append(block)

    def showSection(self, section_key: str):
        index = self.section_index.get(section_key)
        if index is not None:
            self.setCurrentIndex(index)

    def _on_scroll_timer_timeout(self) -> None:
        target = self._pending_scroll_target
        self._pending_scroll_target = None
        if target is None:
            return
        scroll_area, widget = target
        try:
            scroll_content = scroll_area.widget()
            if scroll_content is None:
                return
            top = widget.mapTo(scroll_content, widget.rect().topLeft()).y()
            scroll_area.verticalScrollBar().setValue(max(0, top - 12))
        except RuntimeError:
            pass

    def scrollWidgetToTop(self, section_key: str, widget: QWidget):
        index = self.section_index.get(section_key)
        if index is None:
            return
        scroll_area = self.widget(index)
        self._pending_scroll_target = (scroll_area, widget)
        self._scroll_timer.start(0)

    def wheelEvent(self, event) -> None:
        widget = self.currentWidget()
        if widget is not None:
            return widget.wheelEvent(event)
        return super().wheelEvent(event)


class TableItem(QStandardItem):
    def __init__(self, text, fontsize, section_key: str = None):
        super().__init__()
        font = self.font()
        font.setPixelSize(fontsize)
        self.setFont(font)
        self.setText(text)
        self.setEditable(False)
        if section_key is not None:
            self.setData(section_key, Qt.ItemDataRole.UserRole)

    def setBold(self, bold: bool):
        font = self.font()
        font.setBold(bold)
        self.setFont(font)


class TreeModel(QStandardItemModel):
    # https://stackoverflow.com/questions/32229314/pyqt-how-can-i-set-row-heights-of-qtreeview
    def data(self, index, role):
        if not index.isValid():
            return None
        if role == Qt.ItemDataRole.SizeHintRole:
            size = QSize()
            item = self.itemFromIndex(index)
            extra_height = 26 if item.hasChildren() else 20
            size.setHeight(item.font().pixelSize() + extra_height)
            return size
        else:
            return super().data(index, role)


class ConfigTable(QTreeView):
    section_pressed = Signal(str)
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        treeModel = TreeModel()
        self.setModel(treeModel)
        self.selected: TableItem = None
        self.setHeaderHidden(True)
        self.setMinimumWidth(180)
        self.setMaximumWidth(240)
        self.setIndentation(0)
        self.setRootIsDecorated(False)
        self.setItemsExpandable(False)
        self.section_items = {}

    def addHeader(self, header: str) -> TableItem:
        rootNode = self.model().invisibleRootItem()
        ti = TableItem(header, CONFIG_FONTSIZE_TABLE - 1)
        ti.setSelectable(False)
        ti.setTextAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom)
        rootNode.appendRow(ti)
        return ti

    def addSection(self, parent: TableItem, text: str, section_key: str) -> TableItem:
        item = TableItem(text, CONFIG_FONTSIZE_TABLE, section_key)
        parent.appendRow(item)
        self.section_items[section_key] = item
        return item

    def selectionChanged(self, selected: QItemSelection, deselected: QItemSelection) -> None:
        sel = selected.indexes()
        model = self.model()

        self.selected = model.itemFromIndex(sel[0]) \
            if len(sel) > 0 else None
        for i in deselected.indexes():
            self.model().itemFromIndex(i).setBold(False)
        
        index = self.currentIndex()
        if index.isValid():
            self.model().itemFromIndex(index).setBold(True)
            section_key = self.model().itemFromIndex(index).data(Qt.ItemDataRole.UserRole)
            if section_key is not None:
                self.section_pressed.emit(section_key)
        super().selectionChanged(selected, deselected)

    def setCurrentSection(self, section_key: str):
        item = self.section_items.get(section_key)
        if item is not None and self.currentIndex() != item.index():
            self.setCurrentIndex(item.index())

    def mousePressEvent(self, event: QMouseEvent) -> None:
        super().mousePressEvent(event)
        if self.selected is not None:
            section_key = self.selected.data(Qt.ItemDataRole.UserRole)
            if section_key is not None:
                self.section_pressed.emit(section_key)


class ConfigPanel(OutsideClickFramelessMixin, FramelessWindow):
    """Non-modal frameless settings window.

    >>> issubclass(ConfigPanel, FramelessWindow)
    True
    """

    save_config = Signal()
    restart_requested = Signal()
    unload_models = Signal()
    prepare_selected_modules = Signal()
    reinstall_torch = Signal()
    check_update = Signal()
    reload_textstyle = Signal(bool)
    font_list_changed = Signal(bool)
    compact_vertical_punctuation_changed = Signal(bool)
    apply_auto_tate_chu_yoko_requested = Signal()
    show_pre_MT_keyword_window = Signal()
    show_MT_keyword_window = Signal()
    show_OCR_keyword_window = Signal()

    dictionary_urls = DICTIONARY_URLS


    def __init__(self, parent: QWidget = None) -> None:
        window_type = getattr(Qt, 'WindowType', Qt)
        # Establish the owned top-level type before frameless initialization.
        super().__init__(parent, window_type.Dialog)
        self.font_exclude_dialog: Optional[FontExcludeDialog] = None
        self.active_download_thread: Optional[DictDownloadThread] = None
        self.setObjectName("ConfigPanel")
        # QNSWindow composites a transparent outer inset as an opaque black band.
        opaque_frame = ON_WINDOWS or ON_MACOS
        self.setProperty('opaqueFrame', opaque_frame)
        self.setProperty('nativeFrame', ON_WINDOWS)
        self.setWindowTitle(self.tr('Settings'))
        self.setWindowModality(Qt.WindowModality.NonModal)
        widget_attribute = getattr(Qt, 'WidgetAttribute', Qt)
        if not opaque_frame:
            self.setAttribute(widget_attribute.WA_TranslucentBackground)
        self.setAttribute(widget_attribute.WA_StyledBackground)
        if ON_MACOS:
            self.windowEffect.removeShadowEffect(self.winId())
        self.resize(900, 720)
        self.setMinimumSize(760, 520)
        self.configTable = ConfigTable()
        self.configTable.section_pressed.connect(self.showSection)
        self.configContent = ConfigContent()
        moduleTableItem = self.configTable.addHeader(self.tr('Modules'))
        generalTableItem = self.configTable.addHeader(self.tr('General'))
        
        label_pipeline = self.tr('Pipeline')
        label_llm_profile = self.tr('LLM Profile')
        label_application = self.tr('Application')
        label_typesetting = self.tr('Typesetting')
        label_spellcheck = self.tr('Spell Checker')

        pipelineConfigPanel = self.addConfigBlock(label_pipeline, moduleTableItem, 'pipeline')
        llmProfileConfigPanel = self.addConfigBlock(label_llm_profile, moduleTableItem, 'llm_profile')
        codexConfigPanel = self.addConfigBlock(self.tr('Codex'), moduleTableItem, 'codex')
        applicationConfigPanel = self.addConfigBlock(label_application, generalTableItem, 'application')
        typesettingConfigPanel = self.addConfigBlock(label_typesetting, generalTableItem, 'typesetting')
        spellcheckConfigPanel = self.addConfigBlock(label_spellcheck, generalTableItem, 'spellcheck')

        self._setup_pipeline_page(pipelineConfigPanel)
        self.llm_profiles_panel = LLMProfilesWidget(scrollWidget=self)
        llmProfileConfigPanel.addPanel(self.llm_profiles_panel)
        self.codex_panel = CodexSettingsPanel(scrollWidget=self)
        codexConfigPanel.addPanel(self.codex_panel)
        self._setup_application_page(applicationConfigPanel)
        self._setup_typesetting_page(typesettingConfigPanel)
        self._setup_spellcheck_page(spellcheckConfigPanel)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self.configTable)
        splitter.addWidget(self.configContent)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([190, self.width() - 190])

        root_layout = QVBoxLayout(self)
        margin = 0 if opaque_frame else 5
        root_layout.setContentsMargins(margin, margin, margin, margin)

        surface = QFrame(self)
        surface.setObjectName('ConfigPanelSurface')
        root_layout.addWidget(surface)

        window_layout = QVBoxLayout(surface)
        window_layout.setSpacing(0)
        window_layout.setContentsMargins(6, 0, 6, 6)

        self.title_bar = QWidget(surface)
        self.title_bar.setObjectName('ConfigPanelTitleBar')
        self.title_bar.setFixedHeight(TITLEBAR_HEIGHT)
        title_layout = QGridLayout(self.title_bar)
        title_layout.setContentsMargins(6, 1, 6, 1)
        title_layout.setSpacing(0)
        title_layout.setColumnMinimumWidth(0, 46)
        title_layout.setColumnStretch(1, 1)

        self.title_label = QLabel(self.tr('Settings'), self.title_bar)
        self.title_label.setObjectName('ConfigPanelTitle')
        self.title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title_layout.addWidget(self.title_label, 0, 1)

        self.close_button = QPushButton(self.title_bar)
        self.close_button.setObjectName('closeBtn')
        self.close_button.setToolTip(self.tr('Close'))
        self.close_button.setAccessibleName(self.tr('Close'))
        self.close_button.clicked.connect(self.hide)
        title_layout.addWidget(self.close_button, 0, 2)

        window_layout.addWidget(self.title_bar)
        window_layout.addWidget(splitter, 1)

        self.configTable.expandAll()
        self.showSection('application')

    def _setup_pipeline_page(self, page: ConfigBlock) -> None:
        card = page.addCard()
        self.reinstall_torch_btn = QPushButton()
        self.reinstall_torch_btn.clicked.connect(self.reinstall_torch)
        self.torch_status_label = card.addRow(
            self.tr('Torch'), self.reinstall_torch_btn, self.tr('Not installed'),
        ).description_label
        self.refreshTorchStatus()
        self.package_auto_install_checker = card.addSwitch(
            self.tr('Auto install missing packages'),
            tooltip=self.tr(
                'Install missing Python packages automatically when a selected '
                'module requires them.'
            ),
        )
        self.package_auto_install_checker.stateChanged.connect(self.on_package_auto_install_changed)

        card = page.addCard(self.tr('Module Actions'))
        self.prepare_modules_btn = QPushButton(self.tr('Prepare'))
        self.prepare_modules_btn.clicked.connect(self.prepare_selected_modules)
        card.addRow(self.tr('Prepare Selected Modules'), self.prepare_modules_btn)
        self.unload_model_btn = QPushButton(self.tr('Unload'))
        self.unload_model_btn.clicked.connect(self.unload_models)
        card.addRow(self.tr('Unload All Models'), self.unload_model_btn)
        self.empty_runcache_checker = card.addSwitch(
            self.tr('Empty cache after RUN'),
            tooltip=self.tr('Empty cache after RUN to save memory.'),
        )
        self.empty_runcache_checker.stateChanged.connect(self.on_runcache_changed)

        card = page.addCard(self.tr('Keyword Substitution'))
        self.replaceOCRkeywordBtn = QPushButton(self.tr('Edit...'))
        self.replaceOCRkeywordBtn.clicked.connect(self.show_OCR_keyword_window)
        self.replacePreMTkeywordBtn = QPushButton(self.tr('Edit...'))
        self.replacePreMTkeywordBtn.clicked.connect(self.show_pre_MT_keyword_window)
        self.replaceMTkeywordBtn = QPushButton(self.tr('Edit...'))
        self.replaceMTkeywordBtn.clicked.connect(self.show_MT_keyword_window)
        for name, button in (
            (self.tr('Keyword substitution for source text'), self.replaceOCRkeywordBtn),
            (
                self.tr('Keyword substitution for machine translation source text'),
                self.replacePreMTkeywordBtn,
            ),
            (self.tr('Keyword substitution for machine translation'), self.replaceMTkeywordBtn),
        ):
            button.setAccessibleName(name)
            card.addRow(name, button)

    def _setup_application_page(self, page: ConfigBlock) -> None:
        card = page.addCard()
        self.check_update_btn = QPushButton(self.tr('Check update'))
        self.check_update_btn.clicked.connect(self.check_update)
        self.latest_version_label = card.addRow(
            self.tr('Current version: ') + APP_VERSION,
            self.check_update_btn,
            self.tr('Latest version: ') + self.tr('Not checked'),
        ).description_label
        self.check_update_on_startup_checker = card.addSwitch(self.tr('Check update on startup'))
        self.check_update_on_startup_checker.stateChanged.connect(self.on_check_update_onstartup_changed)
        self.open_on_startup_checker = card.addSwitch(self.tr('Reopen last project on startup'))
        self.open_on_startup_checker.stateChanged.connect(self.on_open_onstartup_changed)

        card = page.addCard(self.tr('Image Saving'))
        result_dir_row = QWidget()
        result_dir_row.setObjectName('ConfigInlineRow')
        result_dir_layout = QHBoxLayout(result_dir_row)
        result_dir_layout.setContentsMargins(0, 0, 0, 0)
        result_dir_layout.setSpacing(8)
        self.result_dir_edit = QLineEdit(result_dir_row)
        self.result_dir_edit.setReadOnly(True)
        self.result_dir_edit.setPlaceholderText(self.tr('"result" folder inside each project'))
        self.result_dir_browse_btn = QPushButton(self.tr('Browse...'), result_dir_row)
        self.result_dir_browse_btn.clicked.connect(self.on_browse_result_dir)
        self.result_dir_reset_btn = QPushButton(self.tr('Use default'), result_dir_row)
        self.result_dir_reset_btn.clicked.connect(self.on_reset_result_dir)
        result_dir_layout.addWidget(self.result_dir_edit, 1)
        result_dir_layout.addWidget(self.result_dir_browse_btn)
        result_dir_layout.addWidget(self.result_dir_reset_btn)
        card.addRow(
            self.tr('Result folder'),
            result_dir_row,
            self.tr('Finished pages are saved here, in one subfolder per project named after its folder.'),
            stacked=True,
        )
        self.rst_imgformat_combobox = card.addCombobox(
            self.tr('Result image format'), ['PNG', 'JPG', 'WEBP', 'JXL'],
        )
        self.rst_imgformat_combobox.activated.connect(self.on_rst_imgformat_changed)
        self.rst_imgquality_edit = PercentageLineEdit('100')
        self.rst_imgquality_edit.setFixedWidth(CONFIG_CONTROL_WIDTH)
        self.rst_imgquality_edit.finish_edited.connect(self.on_edit_quality_changed)
        card.addRow(self.tr('Quality'), self.rst_imgquality_edit)
        self.intermediate_imgformat_combobox = card.addCombobox(
            self.tr('Intermediate image format'), ['PNG', 'JXL'],
        )
        self.intermediate_imgformat_combobox.activated.connect(self.on_intermediate_imgformat_changed)

        card = page.addCard(self.tr('Download Mirrors'))
        none_label = self.tr('None')
        self.huggingface_mirror_combobox = card.addCombobox(
            self.tr('Huggingface Mirrors'),
            display_options(HUGGINGFACE_MIRROR_OPTIONS, none_label=none_label),
        )
        self.huggingface_mirror_combobox.currentTextChanged.connect(self.on_huggingface_mirror_changed)
        self.pypi_mirror_combobox = card.addCombobox(
            self.tr('PyPI Mirrors'),
            display_options(PYPI_MIRROR_OPTIONS, none_label=none_label),
        )
        self.pypi_mirror_combobox.currentTextChanged.connect(self.on_pypi_mirror_changed)

    def _setup_typesetting_page(self, page: ConfigBlock) -> None:
        card = page.addCard()
        self.let_autolayout_checker = card.addSwitch(
            self.tr('Auto layout'),
            self.tr(
                'Fit translated text to balloon regions. Koharu blocks use saved bubble shapes; '
                'automatic font sizing follows Pipeline Font Formatting.'
            ),
        )
        self.let_autolayout_checker.stateChanged.connect(self.on_autolayout_changed)
        self.let_autolayout_measured_fit_checker = card.addSwitch(
            self.tr('Measured fitting for all detectors'),
            self.tr(
                'Fit text by measuring it inside the detected text box for non-Koharu detectors too, '
                'including vertical text. Text that would shrink may use the rest of its speech bubble.'
            ),
        )
        self.let_autolayout_measured_fit_checker.stateChanged.connect(
            self.on_autolayout_measured_fit_changed
        )
        self._add_letter_case_row(card)

        self._setup_font_format_card(page.addCard(self.tr('Pipeline Font Formatting')))
        self._setup_vertical_layout_card(page.addCard(self.tr('Vertical Text Layout')))

        card = page.addCard(self.tr('Fonts and Styles'))
        self.exclude_fonts_btn = QPushButton(self.tr('Hide Unused Fonts'))
        self.exclude_fonts_btn.clicked.connect(self.show_font_exclusion_dialog)
        card.addRow(self.tr('Font Exclusion'), self.exclude_fonts_btn)
        self.let_show_only_custom_fonts = card.addSwitch(self.tr('Show only custom fonts'))
        self.let_show_only_custom_fonts.stateChanged.connect(self.on_show_only_custom_fonts)
        self.let_textstyle_indep_checker = card.addSwitch(
            self.tr('Independent text styles for each projects')
        )
        self.let_textstyle_indep_checker.stateChanged.connect(self.on_textstyle_indep_changed)
        self.quick_insert_characters_edit = QLineEdit(pcfg.quick_insert_characters)
        self.quick_insert_characters_edit.setFixedWidth(CONFIG_CONTROL_WIDTH)
        self.quick_insert_characters_edit.textChanged.connect(
            self.on_quick_insert_characters_changed
        )
        card.addRow(self.tr('Quick insert characters'), self.quick_insert_characters_edit)
        self._add_font_backend_row(card)

    def _add_letter_case_row(self, card: ConfigCard) -> None:
        letter_case_row = QWidget()
        letter_case_row.setObjectName('ConfigInlineRow')
        letter_case_layout = QHBoxLayout(letter_case_row)
        letter_case_layout.setContentsMargins(0, 0, 0, 0)
        letter_case_layout.setSpacing(14)
        self.let_letter_case_group = QButtonGroup(letter_case_row)
        self.let_letter_case_buttons = {}
        letter_case_options = (
            (
                self.tr('None'),
                OCRTextPostprocess.NONE,
                self.tr('Keep translated text letter case unchanged.'),
            ),
            (
                self.tr('Capitalize'),
                OCRTextPostprocess.CAPITALIZE,
                self.tr(
                    'Lowercase translated text, then capitalize the first letter of each sentence.'
                ),
            ),
            (
                self.tr('Uppercase'),
                OCRTextPostprocess.UPPERCASE,
                self.tr('Convert translated text to uppercase.'),
            ),
        )
        for text, mode, tooltip in letter_case_options:
            button = QRadioButton(text, letter_case_row)
            button.setObjectName('ConfigLetterCaseOption')
            button.setProperty('letterCaseMode', mode)
            button.setToolTip(tooltip)
            button.setChecked(pcfg.let_letter_case == mode)
            button.toggled.connect(self.on_letter_case_changed)
            self.let_letter_case_group.addButton(button)
            self.let_letter_case_buttons[mode] = button
            letter_case_layout.addWidget(button)
        row = card.addRow(self.tr('Letter Case'), letter_case_row)
        row.name_label.setToolTip(self.tr(
            'Choose how translated text letter case is adjusted after keyword substitution.'
        ))

    def _setup_font_format_card(self, card: ConfigCard) -> None:
        grid_widget = QWidget(card)
        grid_widget.setObjectName('ConfigInlineRow')
        grid = QGridLayout(grid_widget)
        grid.setContentsMargins(0, 8, 0, 12)
        grid.setHorizontalSpacing(24)
        grid.setVerticalSpacing(4)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        flag_options = [self.tr('decide by program'), self.tr('use global setting')]
        family_options = [self.tr('Keep existing'), self.tr('Always use global setting')]
        comboboxes = []
        for index, (name, options, slot) in enumerate((
            (self.tr('Font Size'), flag_options, self.on_fntsize_flag_changed),
            (self.tr('Stroke Size'), flag_options, self.on_fntstroke_flag_changed),
            (self.tr('Font Color'), flag_options, self.on_fontcolor_flag_changed),
            (self.tr('Stroke Color'), flag_options, self.on_font_scolor_flag_changed),
            (self.tr('Effect'), flag_options, self.on_effect_flag_changed),
            (self.tr('Alignment'), flag_options, self.on_alignment_flag_changed),
            (self.tr('Writing-mode'), flag_options, self.on_writing_mode_flag_changed),
            (self.tr('Font Family'), family_options, self.on_family_flag_changed),
        )):
            row, column = divmod(index, 2)
            if row and not column:
                grid.setRowMinimumHeight(row * 3 - 1, 4)
            label = QLabel(name, grid_widget)
            label.setObjectName('ConfigRowName')
            combobox = config_combobox(options, scroll_widget=card)
            combobox.setMaximumWidth(CONFIG_CONTENT_MAX_WIDTH)
            combobox.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            combobox.activated.connect(slot)
            grid.addWidget(label, row * 3, column)
            grid.addWidget(combobox, row * 3 + 1, column)
            comboboxes.append(combobox)
        (
            self.let_fntsize_combox,
            self.let_fntstroke_combox,
            self.let_fntcolor_combox,
            self.let_fnt_scolor_combox,
            self.let_effect_combox,
            self.let_alignment_combox,
            self.let_writing_mode_combox,
            self.let_family_combox,
        ) = comboboxes
        card.vlayout.addWidget(grid_widget)

    def _setup_vertical_layout_card(self, card: ConfigCard) -> None:
        self.compact_vertical_punctuation_checker = card.addSwitch(
            self.tr('Compact punctuation spacing'),
            self.tr('Remove extra spacing around punctuation in vertical text.'),
        )
        self.compact_vertical_punctuation_checker.setChecked(
            pcfg.compact_vertical_punctuation_spacing
        )
        self.compact_vertical_punctuation_checker.toggled.connect(
            self.on_compact_vertical_punctuation_changed
        )

        auto_tcy_name = self.tr('Automatic Tate-chu-yoko')
        auto_tcy_description = self.tr(
            'Automatically combine matching character runs into one upright horizontal unit in vertical text.'
        )
        auto_tcy_controls = QWidget()
        auto_tcy_controls.setObjectName('ConfigInlineRow')
        auto_tcy_layout = QHBoxLayout(auto_tcy_controls)
        auto_tcy_layout.setContentsMargins(0, 0, 0, 0)
        auto_tcy_layout.setSpacing(12)
        self.auto_tate_chu_yoko_apply_btn = QPushButton(self.tr('Apply'), auto_tcy_controls)
        self.auto_tate_chu_yoko_checker = config_switch(auto_tcy_name, auto_tcy_description)
        auto_tcy_layout.addWidget(self.auto_tate_chu_yoko_apply_btn)
        auto_tcy_layout.addWidget(self.auto_tate_chu_yoko_checker)
        card.addRow(
            auto_tcy_name,
            auto_tcy_controls,
            auto_tcy_description,
            toggle=self.auto_tate_chu_yoko_checker,
        )

        self.auto_tate_chu_yoko_options = ConfigCard(card, nested=True)
        card.vlayout.addWidget(self.auto_tate_chu_yoko_options)
        options = self.auto_tate_chu_yoko_options
        self.auto_tate_chu_yoko_numbers = options.addSwitch(
            self.tr('Numbers'),
            tooltip=self.tr('Include consecutive digits from 0 to 9 in automatic runs.'),
        )
        self.auto_tate_chu_yoko_letters = options.addSwitch(
            self.tr('Letters'),
            tooltip=self.tr(
                'Include consecutive Latin letters from A to Z and a to z in automatic runs.'
            ),
        )
        self.auto_tate_chu_yoko_additional_chars = QLineEdit()
        self.auto_tate_chu_yoko_additional_chars.setFixedWidth(CONFIG_CONTROL_WIDTH)
        self.auto_tate_chu_yoko_additional_chars.setToolTip(self.tr(
            'Other characters that can participate in an automatic run.'
        ))
        options.addRow(
            self.tr('Additional Characters'), self.auto_tate_chu_yoko_additional_chars,
        )
        self.auto_tate_chu_yoko_max_length = QSpinBox()
        self.auto_tate_chu_yoko_max_length.setObjectName('AutoTateChuYokoMaxLength')
        self.auto_tate_chu_yoko_max_length.setRange(1, 99)
        self.auto_tate_chu_yoko_max_length.setFixedWidth(CONFIG_CONTROL_WIDTH)
        self.auto_tate_chu_yoko_max_length.setToolTip(self.tr(
            'Maximum number of consecutive matching characters to combine.'
        ))
        options.addRow(self.tr('Maximum Run Length'), self.auto_tate_chu_yoko_max_length)

        auto_tcy = pcfg.auto_tate_chu_yoko
        self.auto_tate_chu_yoko_checker.setChecked(auto_tcy.enabled)
        self.auto_tate_chu_yoko_max_length.setValue(auto_tcy.max_length)
        self.auto_tate_chu_yoko_numbers.setChecked(auto_tcy.include_numbers)
        self.auto_tate_chu_yoko_letters.setChecked(auto_tcy.include_letters)
        self.auto_tate_chu_yoko_additional_chars.setText(
            auto_tcy.additional_chars
        )
        self.auto_tate_chu_yoko_options.setVisible(auto_tcy.enabled)
        self.auto_tate_chu_yoko_apply_btn.setVisible(auto_tcy.enabled)

        self.auto_tate_chu_yoko_checker.toggled.connect(
            self.on_auto_tate_chu_yoko_changed
        )
        self.auto_tate_chu_yoko_apply_btn.clicked.connect(
            self.on_apply_auto_tate_chu_yoko_clicked
        )
        self.auto_tate_chu_yoko_max_length.valueChanged.connect(
            self.on_auto_tate_chu_yoko_max_length_changed
        )
        self.auto_tate_chu_yoko_numbers.toggled.connect(
            self.on_auto_tate_chu_yoko_numbers_changed
        )
        self.auto_tate_chu_yoko_letters.toggled.connect(
            self.on_auto_tate_chu_yoko_letters_changed
        )
        self.auto_tate_chu_yoko_additional_chars.textChanged.connect(
            self.on_auto_tate_chu_yoko_additional_chars_changed
        )

    def _add_font_backend_row(self, card: ConfigCard) -> None:
        self.font_backend_combobox = None
        if sys.platform not in ('win32', 'darwin'):
            return
        self._font_backend_key = 'windows' if sys.platform == 'win32' else 'macos'
        backends = [('default', self.tr('Default')), ('freetype', 'FreeType')]
        if sys.platform == 'win32':
            backends.insert(1, ('gdi', 'GDI'))
        controls = QWidget()
        controls.setObjectName('ConfigInlineRow')
        controls_layout = QHBoxLayout(controls)
        controls_layout.setContentsMargins(0, 0, 0, 0)
        controls_layout.setSpacing(8)
        self.font_backend_restart_button = QPushButton(self.tr('Restart to apply'), controls)
        self.font_backend_restart_button.hide()
        self.font_backend_restart_button.clicked.connect(self.restart_requested.emit)
        controls_layout.addWidget(self.font_backend_restart_button)
        self.font_backend_combobox = config_combobox(
            [label for _value, label in backends], scroll_widget=card,
        )
        self.font_backend_combobox.setFixedWidth(CONFIG_CONTROL_WIDTH)
        controls_layout.addWidget(self.font_backend_combobox)
        for index, (value, _label) in enumerate(backends):
            self.font_backend_combobox.setItemData(index, value)
        self.font_backend_combobox.setCurrentIndex(max(
            0, self.font_backend_combobox.findData(pcfg.font_backend[self._font_backend_key]),
        ))
        self._active_font_backend = self.font_backend_combobox.currentData()
        card.addRow(self.tr('Font backend'), controls, self.tr(
            'Choose the Qt font engine. GDI supports tools such as NexusFont on Windows. '
            'Changes require a restart.'
        ))
        self.font_backend_combobox.activated.connect(self.on_font_backend_changed)

    def _setup_spellcheck_page(self, page: ConfigBlock) -> None:
        card = page.addCard()
        self.spellcheck_checker = card.addSwitch(self.tr('Enable'))
        self.spellcheck_checker.stateChanged.connect(self.on_spellcheck_changed)
        self.spellcheck_on_source_checker = card.addSwitch(self.tr('Apply for source text'))
        self.spellcheck_on_source_checker.stateChanged.connect(self.on_spellcheck_on_source_changed)
        self.spellcheck_distance_spin = QSpinBox()
        self.spellcheck_distance_spin.setObjectName('SpellCheckDistanceSpin')
        self.spellcheck_distance_spin.setRange(1, 4)
        self.spellcheck_distance_spin.setFixedWidth(CONFIG_CONTROL_WIDTH)
        self.spellcheck_distance_spin.valueChanged.connect(self.on_spellcheck_distance_changed)
        card.addRow(
            self.tr('Edit Distance'),
            self.spellcheck_distance_spin,
            self.tr('Higher value, slower analysis'),
        )
        self.manage_words_btn = QPushButton(self.tr('Edit...'))
        self.manage_words_btn.clicked.connect(self.open_words_manager)
        card.addRow(self.tr('Dictionary Words'), self.manage_words_btn)

        card = page.addCard(self.tr('Repository Dictionaries'))
        self.repo_dicts_list = self._add_dictionary_list(card, 150)
        self.repo_dicts_list.itemChanged.connect(self.on_repo_dict_item_changed)

        card = page.addCard(self.tr('External Dictionaries'))
        self.external_dicts_list = self._add_dictionary_list(card, 96)
        buttons_layout = QHBoxLayout()
        buttons_layout.setContentsMargins(0, 0, 0, 10)
        buttons_layout.setSpacing(8)
        self.add_ext_btn = QPushButton(self.tr('Add Dictionary...'), card)
        self.add_ext_btn.clicked.connect(self.add_external_dictionary)
        self.remove_ext_btn = QPushButton(self.tr('Remove Selected'), card)
        self.remove_ext_btn.clicked.connect(self.remove_external_dictionary)
        buttons_layout.addStretch()
        buttons_layout.addWidget(self.add_ext_btn)
        buttons_layout.addWidget(self.remove_ext_btn)
        card.vlayout.addLayout(buttons_layout)

    @staticmethod
    def _add_dictionary_list(card: ConfigCard, height: int) -> QListWidget:
        dictionary_list = QListWidget(card)
        dictionary_list.setObjectName('SpellCheckDictionaryList')
        dictionary_list.setFixedHeight(height)
        dictionary_list.scrollbar_v = ScrollBar(Qt.Orientation.Vertical, dictionary_list, hover_style=True)
        dictionary_list.scrollbar_h = ScrollBar(Qt.Orientation.Horizontal, dictionary_list, hover_style=True)
        card.vlayout.addSpacing(8)
        card.vlayout.addWidget(dictionary_list)
        card.vlayout.addSpacing(10)
        return dictionary_list

    def on_runcache_changed(self):
        pcfg.module.empty_runcache = self.empty_runcache_checker.isChecked()

    def on_package_auto_install_changed(self):
        pcfg.package_manager.auto_install_missing_packages = self.package_auto_install_checker.isChecked()

    def refreshTorchStatus(self) -> None:
        version, device = probe_torch_package()
        if version is not None:
            status = self.tr(
                'Installed ({version}, {device})'
            ).format(version=version, device=device)
        else:
            status = self.tr('Not installed')
        self.torch_status_label.setText(status)
        self.reinstall_torch_btn.setText(
            self.tr('Reinstall Torch') if version is not None else self.tr('Install Torch')
        )
        self.reinstall_torch_btn.setEnabled(True)

    def setTorchInstalling(self) -> None:
        self.torch_status_label.setText(self.tr('Installing...'))
        self.reinstall_torch_btn.setEnabled(False)

    def addConfigBlock(self, header: str, parent_item: TableItem, section_key: str) -> ConfigBlock:
        cb = ConfigBlock(header, parent=self)
        self.configContent.addConfigBlock(cb, section_key)
        self.configTable.addSection(parent_item, header, section_key)
        return cb

    def showConfigDialog(self, section_key: str = None):
        self.refreshTorchStatus()
        if section_key is not None:
            self.showSection(section_key)
        elif self.configContent.currentIndex() < 0:
            self.showSection('application')
        self.show()
        self.raise_()
        self.activateWindow()

    def showSection(self, section_key: str):
        section_key = SECTION_ALIASES.get(section_key, section_key)
        self.configContent.showSection(section_key)
        self.configTable.setCurrentSection(section_key)

    def on_font_backend_changed(self, index: int) -> None:
        selected_backend = self.font_backend_combobox.itemData(index)
        if selected_backend is None or selected_backend == pcfg.font_backend[self._font_backend_key]:
            return
        pcfg.font_backend[self._font_backend_key] = selected_backend
        self.font_backend_restart_button.setVisible(selected_backend != self._active_font_backend)
        self.save_config.emit()

    def on_open_onstartup_changed(self):
        pcfg.open_recent_on_startup = self.open_on_startup_checker.isChecked()

    def on_check_update_onstartup_changed(self):
        pcfg.check_update_on_startup = self.check_update_on_startup_checker.isChecked()

    def on_spellcheck_changed(self):
        enabled = self.spellcheck_checker.isChecked()
        if enabled:
            manager = SpellCheckManager.get_instance()
            if not manager.is_available():
                # Uncheck immediately to prevent UI state drift while prompting
                blocker = QSignalBlocker(self.spellcheck_checker)
                self.spellcheck_checker.setChecked(False)
                del blocker

                if manager.install_pyspellchecker(self):
                    blocker = QSignalBlocker(self.spellcheck_checker)
                    self.spellcheck_checker.setChecked(True)
                    del blocker
                    enabled = True
                else:
                    return

        pcfg.spellcheck_enabled = enabled
        self.spellcheck_on_source_checker.setEnabled(enabled)
        self.manage_words_btn.setEnabled(enabled)
        self.repo_dicts_list.setEnabled(enabled)
        self.external_dicts_list.setEnabled(enabled)
        self.add_ext_btn.setEnabled(enabled)
        self.remove_ext_btn.setEnabled(enabled)
        self.spellcheck_distance_spin.setEnabled(enabled)
        SpellCheckManager.get_instance().notify_config_changed()
        self.save_config.emit()

    def on_spellcheck_on_source_changed(self):
        enabled = self.spellcheck_on_source_checker.isChecked()
        pcfg.spellcheck_on_source_enabled = enabled
        SpellCheckManager.get_instance().notify_config_changed()
        self.save_config.emit()

    def on_spellcheck_distance_changed(self):
        pcfg.spellcheck_distance = self.spellcheck_distance_spin.value()
        SpellCheckManager.get_instance().notify_config_changed()
        self.save_config.emit()

    def open_words_manager(self) -> None:
        dialog = DictionaryManagerDialog(self)
        try:
            dialog.exec_()
        finally:
            dialog.deleteLater()

    def on_repo_dict_item_changed(self, item):
        url, filename = item.data(Qt.ItemDataRole.UserRole)
        save_path = os.path.join(PROGRAM_PATH, 'data', 'dictionaries', filename)

        LOGGER.info(f"on_repo_dict_item_changed: item={item.text()}, checkState={item.checkState()}")

        if item.checkState() == Qt.CheckState.Checked:
            if not os.path.exists(save_path):
                # Uncheck immediately so it doesn't look enabled while downloading
                blocker = QSignalBlocker(self.repo_dicts_list)
                item.setCheckState(Qt.CheckState.Unchecked)
                del blocker
                
                # Start async download
                self.download_repo_dict_async(item, url, filename)
                return

        self.save_repo_dicts_config()

    def save_repo_dicts_config(self):
        blocker = QSignalBlocker(self.repo_dicts_list)
        try:
            enabled_files = []
            for idx in range(self.repo_dicts_list.count()):
                it = self.repo_dicts_list.item(idx)
                if it.checkState() == Qt.CheckState.Checked:
                    _, fname = it.data(Qt.ItemDataRole.UserRole)
                    enabled_files.append(fname)

            pcfg.spellcheck_repo_dicts = ",".join(enabled_files)
            SpellCheckManager.get_instance().notify_config_changed()
            self.save_config.emit()
        finally:
            del blocker

    def _on_dict_download_progress(self, downloaded: int, total: int) -> None:
        progress = getattr(self, '_active_download_dialog', None)
        if progress is not None and total > 0:
            progress.setValue(int(downloaded * 100 / total))

    def _on_dict_download_finished(self, success: bool, err: str) -> None:
        progress = getattr(self, '_active_download_dialog', None)
        if progress is not None:
            progress.close()
        state = getattr(self, '_active_download_state', None)
        self._active_download_state = None
        self.active_download_thread = None
        if state is None:
            return
        thread, item, filename = state
        try:
            if success:
                LOGGER.info(f"download_repo_dict_async: successful download of {filename}")
                blocker = QSignalBlocker(self.repo_dicts_list)
                try:
                    item.setCheckState(Qt.CheckState.Checked)
                    clean_text = item.text().replace(self.tr(" - Installed"), "")
                    item.setText(clean_text + self.tr(" - Installed"))
                finally:
                    del blocker
                self.save_repo_dicts_config()
                QMessageBox.information(self, self.tr("Download Complete"), self.tr("Dictionary downloaded successfully!"))
            else:
                LOGGER.warning(f"download_repo_dict_async: download failed for {filename}: {err}")
                if "cancelled" not in err.lower():
                    QMessageBox.warning(self, self.tr("Download Failed"), self.tr("Failed to download dictionary: ") + err)
        finally:
            for signal, slot in (
                (thread.progress, self._on_dict_download_progress),
                (thread.download_finished, self._on_dict_download_finished),
            ):
                try:
                    signal.disconnect(slot)
                except (TypeError, RuntimeError):
                    pass

    def stop_dict_download(self) -> None:
        """Cancel a running dictionary download before the panel is destroyed."""
        thread = self.active_download_thread
        if thread is not None:
            thread.cancel()
            thread.wait()

    def download_repo_dict_async(self, item, url, filename):
        if self.active_download_thread is not None:
            LOGGER.warning('Dictionary download already in progress.')
            return
        save_path = os.path.join(PROGRAM_PATH, 'data', 'dictionaries', filename)

        progress = QProgressDialog(self.tr("Downloading dictionary..."), self.tr("Cancel"), 0, 100, self)
        progress.setWindowModality(Qt.WindowModality.WindowModal)

        # The parent keeps the thread alive until its deferred deletion.
        thread = DictDownloadThread(url, save_path, self)
        self._active_download_dialog = progress
        self._active_download_state = (thread, item, filename)
        self.active_download_thread = thread

        thread.progress.connect(self._on_dict_download_progress)
        thread.download_finished.connect(self._on_dict_download_finished)
        thread.finished.connect(thread.deleteLater)
        progress.canceled.connect(thread.cancel)

        thread.start()
        try:
            progress.exec_()
        finally:
            self._active_download_dialog = None
            progress.deleteLater()

    def add_external_dictionary(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            self.tr("Select Dictionary File"),
            "",
            self.tr("Dictionary files (*.txt *.dic)")
        )
        if path:
            self.external_dicts_list.addItem(path)
            self.update_external_dicts_config()

    def remove_external_dictionary(self):
        selected_items = self.external_dicts_list.selectedItems()
        if not selected_items:
            return
        for item in selected_items:
            self.external_dicts_list.takeItem(self.external_dicts_list.row(item))
        self.update_external_dicts_config()

    def update_external_dicts_config(self):
        paths = []
        for idx in range(self.external_dicts_list.count()):
            paths.append(self.external_dicts_list.item(idx).text())
        pcfg.spellcheck_external_dict_path = ";".join(paths)
        SpellCheckManager.get_instance().notify_config_changed()
        self.save_config.emit()

    def setLatestVersion(self, version: str):
        self.latest_version_label.setText(self.tr('Latest version: ') + version)

    def setUpdateChecking(self, checking: bool):
        self.check_update_btn.setEnabled(not checking)

    def on_huggingface_mirror_changed(self):
        pcfg.mirrors.huggingface = mirror_from_display(
            self.huggingface_mirror_combobox.currentText(),
            none_label=self.tr('None'),
        )

    def on_pypi_mirror_changed(self):
        pcfg.mirrors.pypi = mirror_from_display(
            self.pypi_mirror_combobox.currentText(),
            none_label=self.tr('None'),
        )

    def on_fntsize_flag_changed(self):
        pcfg.let_fntsize_flag = self.let_fntsize_combox.currentIndex()

    def on_fntstroke_flag_changed(self):
        pcfg.let_fntstroke_flag = self.let_fntstroke_combox.currentIndex()

    def on_autolayout_changed(self):
        pcfg.let_autolayout_flag = self.let_autolayout_checker.isChecked()

    def on_autolayout_measured_fit_changed(self) -> None:
        pcfg.let_autolayout_measured_fit = self.let_autolayout_measured_fit_checker.isChecked()

    def on_quick_insert_characters_changed(self, text: str) -> None:
        pcfg.quick_insert_characters = text

    def on_letter_case_changed(self, checked: bool) -> None:
        button = self.sender()
        if checked and isinstance(button, QRadioButton):
            pcfg.let_letter_case = button.property('letterCaseMode')

    def on_auto_tate_chu_yoko_changed(self, enabled: bool) -> None:
        pcfg.auto_tate_chu_yoko.enabled = enabled
        self.auto_tate_chu_yoko_options.setVisible(enabled)
        self.auto_tate_chu_yoko_apply_btn.setVisible(enabled)

    def on_apply_auto_tate_chu_yoko_clicked(self) -> None:
        self.apply_auto_tate_chu_yoko_requested.emit()

    def on_compact_vertical_punctuation_changed(
        self,
        enabled: bool,
    ) -> None:
        pcfg.compact_vertical_punctuation_spacing = enabled
        self.compact_vertical_punctuation_changed.emit(enabled)

    def on_auto_tate_chu_yoko_max_length_changed(self, value: int) -> None:
        pcfg.auto_tate_chu_yoko.max_length = value

    def on_auto_tate_chu_yoko_numbers_changed(self, checked: bool) -> None:
        pcfg.auto_tate_chu_yoko.include_numbers = checked

    def on_auto_tate_chu_yoko_letters_changed(self, checked: bool) -> None:
        pcfg.auto_tate_chu_yoko.include_letters = checked

    def on_auto_tate_chu_yoko_additional_chars_changed(
        self,
        text: str,
    ) -> None:
        pcfg.auto_tate_chu_yoko.additional_chars = text

    def on_textstyle_indep_changed(self):
        pcfg.let_textstyle_indep_flag = self.let_textstyle_indep_checker.isChecked()
        self.reload_textstyle.emit(pcfg.let_textstyle_indep_flag)

    def on_browse_result_dir(self) -> None:
        path = QFileDialog.getExistingDirectory(
            self, self.tr('Select Result Folder'), pcfg.result_save_dir,
        )
        if path:
            self._set_result_dir(os.path.normpath(path))

    def on_reset_result_dir(self) -> None:
        self._set_result_dir('')

    def _set_result_dir(self, path: str) -> None:
        pcfg.result_save_dir = path
        self._show_result_dir()
        self.save_config.emit()

    def _show_result_dir(self) -> None:
        self.result_dir_edit.setText(pcfg.result_save_dir)
        self.result_dir_edit.setCursorPosition(0)
        self.result_dir_edit.setToolTip(pcfg.result_save_dir)
        self.result_dir_reset_btn.setEnabled(bool(pcfg.result_save_dir))

    def on_rst_imgformat_changed(self):
        pcfg.imgsave_ext = '.' + self.rst_imgformat_combobox.currentText().lower()

    def on_intermediate_imgformat_changed(self):
        pcfg.intermediate_imgsave_ext = '.' + self.intermediate_imgformat_combobox.currentText().lower()

    def on_edit_quality_changed(self, value: str):
        pcfg.imgsave_quality = int(value)

    def on_fontcolor_flag_changed(self):
        pcfg.let_fntcolor_flag = self.let_fntcolor_combox.currentIndex()

    def on_font_scolor_flag_changed(self):
        pcfg.let_fnt_scolor_flag = self.let_fnt_scolor_combox.currentIndex()

    def on_alignment_flag_changed(self):
        pcfg.let_alignment_flag = self.let_alignment_combox.currentIndex()

    def on_writing_mode_flag_changed(self):
        pcfg.let_writing_mode_flag = self.let_writing_mode_combox.currentIndex()

    def on_family_flag_changed(self):
        pcfg.let_family_flag = self.let_family_combox.currentIndex()

    def on_effect_flag_changed(self):
        pcfg.let_fnteffect_flag = self.let_effect_combox.currentIndex()

    def on_show_only_custom_fonts(self) -> None:
        pcfg.let_show_only_custom_fonts_flag = self.let_show_only_custom_fonts.isChecked()
        self.font_list_changed.emit(pcfg.let_show_only_custom_fonts_flag)

    def show_font_exclusion_dialog(self) -> None:
        dialog = self.font_exclude_dialog
        if dialog is not None:
            dialog.raise_()
            dialog.activateWindow()
            return

        dialog = FontExcludeDialog(self.parentWidget() or self)
        dialog.accepted.connect(self._apply_pending_font_exclusions)
        dialog.finished.connect(self._clear_font_exclude_dialog)
        self.font_exclude_dialog = dialog
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def _apply_pending_font_exclusions(self) -> None:
        dialog = self.font_exclude_dialog
        if dialog is not None:
            self._apply_font_exclusions(dialog.get_excluded_fonts())

    def _clear_font_exclude_dialog(self, _result: int) -> None:
        self.font_exclude_dialog = None

    def _apply_font_exclusions(self, excluded_fonts: List[str]) -> None:
        if excluded_fonts == pcfg.excluded_fonts:
            return
        pcfg.excluded_fonts = excluded_fonts
        self.font_list_changed.emit(pcfg.let_show_only_custom_fonts_flag)
        self.save_config.emit()

    def syncLLMProfile(self, profile_id: str) -> None:
        if profile_id == 'codex':
            self.codex_panel.syncFromProfile()
        else:
            self.llm_profiles_panel.syncProfile(profile_id)

    def focusOnLLMProfile(self, profile_id: str, expand_details: bool = True, target: str = 'api_key') -> None:
        if profile_id == 'codex':
            self.showConfigDialog('codex')
            self.codex_panel.focusControl(target)
            return
        self.showConfigDialog('llm_profile')
        self.llm_profiles_panel.focusProfileControl(profile_id, target=target, expand_details=expand_details)

    def hideEvent(self, e) -> None:
        if hasattr(self, 'llm_profiles_panel'):
            self.llm_profiles_panel.collapseProfiles()
        self.save_config.emit()
        return super().hideEvent(e)

    def _preserve_on_outside_click(self) -> bool:
        return self._activeWidgetInWhitelist()

    def _activeWidgetInWhitelist(self) -> bool:
        return any(
            self._widgetInWhitelist(widget)
            for widget in (
                QApplication.activeWindow(),
                QApplication.activeModalWidget(),
                QApplication.focusWidget(),
            )
        )

    def _widgetInWhitelist(self, widget) -> bool:
        while widget is not None:
            if self._isWhitelistedWidget(widget):
                return True
            window = widget.window()
            if window is not widget and self._isWhitelistedWidget(window):
                return True
            widget = widget.parentWidget()
        return False

    def _isWhitelistedWidget(self, widget) -> bool:
        return (
            isinstance(widget, QMessageBox)
            or widget.__class__.__name__ in PRESERVE_ACTIVE_WIDGET_CLASS_NAMES
        )

    def setupConfig(self):
        blockers = [
            QSignalBlocker(w)
            for w in (
                self.open_on_startup_checker,
                self.check_update_on_startup_checker,
                self.repo_dicts_list,
                self.spellcheck_checker,
                self.spellcheck_on_source_checker,
                self.spellcheck_distance_spin,
            )
        ]

        if pcfg.open_recent_on_startup:
            self.open_on_startup_checker.setChecked(True)
        self.check_update_on_startup_checker.setChecked(pcfg.check_update_on_startup)
        
        # Setup repository dictionaries
        active_repos = pcfg.spellcheck_repo_dicts.split(',')
        active_repos = [x.strip() for x in active_repos if x.strip()]
        
        self.repo_dicts_list.clear()
        
        for lang_name, url in self.dictionary_urls.items():
            filename = url.split('/')[-1]
            dict_path = os.path.join(PROGRAM_PATH, 'data', 'dictionaries', filename)

            display_text = self.tr(lang_name)
            exists = os.path.exists(dict_path)
            if exists:
                display_text += self.tr(" - Installed")

            item = QListWidgetItem(display_text, self.repo_dicts_list)
            item.setData(Qt.ItemDataRole.UserRole, (url, filename))
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)

            if filename in active_repos and exists:
                item.setCheckState(Qt.CheckState.Checked)
            else:
                item.setCheckState(Qt.CheckState.Unchecked)

        # Synchronize config to remove any manually deleted dictionaries
        enabled_files = []
        for idx in range(self.repo_dicts_list.count()):
            it = self.repo_dicts_list.item(idx)
            if it.checkState() == Qt.CheckState.Checked:
                _, fname = it.data(Qt.ItemDataRole.UserRole)
                enabled_files.append(fname)
        pcfg.spellcheck_repo_dicts = ",".join(enabled_files)

        # Setup external dictionaries
        self.external_dicts_list.clear()
        ext_paths = pcfg.spellcheck_external_dict_path.split(';')
        for p in ext_paths:
            p = p.strip()
            if p:
                self.external_dicts_list.addItem(p)

        if pcfg.spellcheck_enabled and not SpellCheckManager.get_instance().is_available():
            pcfg.spellcheck_enabled = False
        self.spellcheck_checker.setChecked(pcfg.spellcheck_enabled)
        self.spellcheck_on_source_checker.setChecked(getattr(pcfg, 'spellcheck_on_source_enabled', False))
        self.spellcheck_on_source_checker.setEnabled(pcfg.spellcheck_enabled)
        self.spellcheck_distance_spin.setValue(getattr(pcfg, 'spellcheck_distance', 1))
        self.spellcheck_distance_spin.setEnabled(pcfg.spellcheck_enabled)
        self.manage_words_btn.setEnabled(pcfg.spellcheck_enabled)
        self.repo_dicts_list.setEnabled(pcfg.spellcheck_enabled)
        self.external_dicts_list.setEnabled(pcfg.spellcheck_enabled)
        self.add_ext_btn.setEnabled(pcfg.spellcheck_enabled)
        self.remove_ext_btn.setEnabled(pcfg.spellcheck_enabled)
        self.huggingface_mirror_combobox.setCurrentText(mirror_to_display(
            pcfg.mirrors.huggingface,
            none_label=self.tr('None'),
        ))
        self.pypi_mirror_combobox.setCurrentText(mirror_to_display(
            pcfg.mirrors.pypi,
            none_label=self.tr('None'),
        ))

        self.let_effect_combox.setCurrentIndex(pcfg.let_fnteffect_flag)
        self.let_fntsize_combox.setCurrentIndex(pcfg.let_fntsize_flag)
        self.let_fntstroke_combox.setCurrentIndex(pcfg.let_fntstroke_flag)
        self.let_fntcolor_combox.setCurrentIndex(pcfg.let_fntcolor_flag)
        self.let_fnt_scolor_combox.setCurrentIndex(pcfg.let_fnt_scolor_flag)
        self.let_alignment_combox.setCurrentIndex(pcfg.let_alignment_flag)
        self.let_family_combox.setCurrentIndex(pcfg.let_family_flag)
        self.let_writing_mode_combox.setCurrentIndex(pcfg.let_writing_mode_flag)
        self.let_autolayout_checker.setChecked(pcfg.let_autolayout_flag)
        self.let_autolayout_measured_fit_checker.setChecked(pcfg.let_autolayout_measured_fit)
        self.quick_insert_characters_edit.setText(pcfg.quick_insert_characters)
        self.let_letter_case_buttons[pcfg.let_letter_case].setChecked(True)
        self.compact_vertical_punctuation_checker.setChecked(
            pcfg.compact_vertical_punctuation_spacing
        )
        auto_tcy = pcfg.auto_tate_chu_yoko
        self.auto_tate_chu_yoko_checker.setChecked(auto_tcy.enabled)
        self.auto_tate_chu_yoko_max_length.setValue(auto_tcy.max_length)
        self.auto_tate_chu_yoko_numbers.setChecked(auto_tcy.include_numbers)
        self.auto_tate_chu_yoko_letters.setChecked(auto_tcy.include_letters)
        self.auto_tate_chu_yoko_additional_chars.setText(
            auto_tcy.additional_chars
        )
        self.auto_tate_chu_yoko_options.setVisible(auto_tcy.enabled)
        self.auto_tate_chu_yoko_apply_btn.setVisible(auto_tcy.enabled)
        self.let_textstyle_indep_checker.setChecked(pcfg.let_textstyle_indep_flag)
        self._show_result_dir()
        self.rst_imgformat_combobox.setCurrentText(pcfg.imgsave_ext.replace('.', '').upper())
        self.intermediate_imgformat_combobox.setCurrentText(pcfg.intermediate_imgsave_ext.replace('.', '').upper())
        self.rst_imgquality_edit.setText(str(pcfg.imgsave_quality))
        self.empty_runcache_checker.setChecked(pcfg.module.empty_runcache)
        self.package_auto_install_checker.setChecked(pcfg.package_manager.auto_install_missing_packages)
        self.let_show_only_custom_fonts.setChecked(pcfg.let_show_only_custom_fonts_flag)
        if self.font_backend_combobox is not None:
            self.font_backend_combobox.setCurrentIndex(max(
                0, self.font_backend_combobox.findData(pcfg.font_backend[self._font_backend_key]),
            ))
            self.font_backend_restart_button.setVisible(
                self.font_backend_combobox.currentData() != self._active_font_backend
            )
        del blockers
