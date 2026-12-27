import os.path as osp
from typing import List, Tuple, Union

from qtpy.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QPushButton,
    QSizePolicy,
    QSpacerItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)
from qtpy.QtCore import QEvent, QPoint, QSize, Qt, QUrl, Signal
from qtpy.QtGui import (
    QActionGroup,
    QDesktopServices,
    QIcon,
    QKeySequence,
    QMouseEvent,
    QResizeEvent,
)

from .custom_widget import Widget, PaintQSlider
from .module_tool_button import ModuleSelectionWidget
from .misc import themed_icon_path
from .themed_icon_button import ThemedIconButton
from .llm_modality import (
    LLM_MODALITY_IMAGE,
    LLM_MODALITY_TEXT,
    LLM_MODALITY_VISION,
    LLM_MODALITY_VISION_COLOR,
)
from ballontranslator.utils.shared import (
    BOTTOMBAR_HEIGHT,
    LEFTBAR_WIDTH,
    TITLEBAR_HEIGHT,
    WINDOW_BORDER_WIDTH,
)
from .framelesswindow import FramelessMoveResize
from ballontranslator.utils.config import pcfg
from ballontranslator.utils import shared
if shared.FLAG_QT6:
    from qtpy.QtGui import QAction
else:
    from qtpy.QtWidgets import QAction

class NavButton(ThemedIconButton):
    """Icon-over-label button of the left bar."""

    ICON_SIZE = 22
    BUTTON_STYLE = Qt.ToolButtonStyle.ToolButtonTextUnderIcon


class ZoomControl(QFrame):
    """Show the page scale and offer the common ways to change it."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName('ZoomControl')
        self.zoom_out_button = ThemedIconButton('zoom_out', self.tr('Zoom out'), self)
        self.zoom_in_button = ThemedIconButton('zoom_in', self.tr('Zoom in'), self)
        self.scale_button = QToolButton(self)
        self.scale_button.setObjectName('ZoomScaleButton')
        self.scale_button.setToolTip(self.tr('Page zoom'))
        self.scale_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        menu = QMenu(self.scale_button)
        self.fit_height_action = menu.addAction(self.tr('Fit height'))
        self.fit_width_action = menu.addAction(self.tr('Fit width'))
        self.actual_size_action = menu.addAction(self.tr('Actual size (100%)'))
        self.scale_button.setMenu(menu)
        self.scale_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        for button in (self.zoom_out_button, self.scale_button, self.zoom_in_button):
            layout.addWidget(button)
        self.set_scale(1.0)

    def set_scale(self, scale: float) -> None:
        self.scale_button.setText(f'{scale * 100:.0f}%')


class StatusButton(QPushButton):
    pass


class TitleBarToolBtn(QToolButton):
    pass


class LeftBar(Widget):
    recent_proj_list = []
    configChecked = Signal()
    open_dir = Signal(str)
    open_json_proj = Signal(str)
    save_proj = Signal()
    save_config = Signal()
    run_imgtrans_clicked = Signal()
    def __init__(self, mainwindow, *args, **kwargs) -> None:
        super().__init__(mainwindow, *args, **kwargs)
        self.mainwindow: QMainWindow = mainwindow

        self.setFixedWidth(LEFTBAR_WIDTH)
        self.showPageListLabel = NavButton('nav_pages', self.tr('Pages'), self)
        self.showPageListLabel.setCheckable(True)
        self.showPageListLabel.setToolTip(
            self.tr('Page List and Context')
        )

        self.globalSearchChecker = NavButton('nav_search', self.tr('Search'), self)
        self.globalSearchChecker.setCheckable(True)
        self.globalSearchChecker.setToolTip(self.tr('Global Search (Ctrl+G)'))

        self.configBtn = NavButton('nav_settings', self.tr('Settings'), self)
        self.configBtn.clicked.connect(self.configChecked)

        actionOpenFolder = QAction(self.tr("Open Folder ..."), self)
        actionOpenFolder.triggered.connect(self.onOpenFolder)
        actionOpenFolder.setShortcut(QKeySequence.Open)

        actionOpenProj = QAction(self.tr("Open Project ... *.json"), self)
        actionOpenProj.triggered.connect(self.onOpenProj)

        actionSaveProj = QAction(self.tr("Save Project"), self)
        self.save_proj = actionSaveProj.triggered
        actionSaveProj.setShortcut(QKeySequence.StandardKey.Save)

        actionOpenResultDir = QAction(self.tr("Open result folder"), self)
        self.open_result_dir = actionOpenResultDir.triggered

        actionExportAsDoc = QAction(self.tr("Export as Doc"), self)
        self.export_doc = actionExportAsDoc.triggered
        actionImportFromDoc = QAction(self.tr("Import from Doc"), self)
        self.import_doc = actionImportFromDoc.triggered

        actionExportSrcTxt = QAction(self.tr("Export source text as TXT"), self)
        self.export_src_txt = actionExportSrcTxt.triggered
        actionExportTranslationTxt = QAction(self.tr("Export translation as TXT"), self)
        self.export_trans_txt = actionExportTranslationTxt.triggered

        actionExportSrcMD = QAction(self.tr("Export source text as markdown"), self)
        self.export_src_md = actionExportSrcMD.triggered
        actionExportTranslationMD = QAction(self.tr("Export translation as markdown"), self)
        self.export_trans_md = actionExportTranslationMD.triggered

        actionImportTranslationTxt = QAction(self.tr("Import translation from TXT/markdown"), self)
        self.import_trans_txt = actionImportTranslationTxt.triggered

        self.openBtn = NavButton('nav_open', self.tr('Open'), self)

        openMenu = QMenu(self.openBtn)
        # Keep submenu ownership aligned with the visual popup chain for Wayland.
        self.recentMenu = QMenu(self.tr("Open Recent"), openMenu)
        openMenu.addActions([actionOpenFolder, actionOpenProj])
        openMenu.addMenu(self.recentMenu)
        openMenu.addSeparator()
        openMenu.addActions([
            actionSaveProj,
            actionOpenResultDir,
            actionExportAsDoc,
            actionImportFromDoc,
            actionExportSrcTxt,
            actionExportTranslationTxt,
            actionExportSrcMD,
            actionExportTranslationMD,
            actionImportTranslationTxt,
        ])
        self.openBtn.setMenu(openMenu)
        self.openBtn.setPopupMode(QToolButton.InstantPopup)
    
        self.runImgtransBtn = NavButton('nav_run', self.tr('Run'), self)
        self.runImgtransBtn.setObjectName('LeftBarRunButton')
        self.runImgtransBtn.setToolTip('{} (F5)'.format(self.tr('Run')))
        self.runImgtransBtn.setShortcut(QKeySequence('F5'))
        self.runImgtransBtn.clicked.connect(self.run_imgtrans_clicked.emit)
        
        vlayout = QVBoxLayout(self)
        vlayout.addWidget(self.openBtn)
        vlayout.addWidget(self.showPageListLabel)
        vlayout.addWidget(self.globalSearchChecker)
        vlayout.addItem(QSpacerItem(0, 0, QSizePolicy.Minimum, QSizePolicy.Expanding))
        vlayout.addWidget(self.configBtn)
        vlayout.addWidget(self.runImgtransBtn)
        vlayout.setContentsMargins(6, 8, 6, 8)
        vlayout.setSpacing(4)
        self.setGeometry(0, 0, 300, 500)
        self.setMouseTracking(True)

    def initRecentProjMenu(self, proj_list: List[str]):
        self.recent_proj_list = proj_list
        for proj in proj_list:
            action = QAction(proj, self)
            self.recentMenu.addAction(action)
            action.triggered.connect(self.recentActionTriggered)

    def updateRecentProjList(self, proj_list: Union[str, List[str]]):
        if len(proj_list) == 0:
            return
        if isinstance(proj_list, str):
            proj_list = [proj_list]
        if self.recent_proj_list == proj_list:
            return

        actionlist = self.recentMenu.actions()
        if len(self.recent_proj_list) == 0:
            self.recent_proj_list.append(proj_list.pop())
            topAction = QAction(self.recent_proj_list[-1], self)
            topAction.triggered.connect(self.recentActionTriggered)
            self.recentMenu.addAction(topAction)
        else:
            topAction = actionlist[0]
        for proj in proj_list[::-1]:
            try:    # remove duplicated
                idx = self.recent_proj_list.index(proj)
                if idx == 0:
                    continue
                del self.recent_proj_list[idx]
                self.recentMenu.removeAction(self.recentMenu.actions()[idx])
                if len(self.recent_proj_list) == 0:
                    topAction = QAction(proj, self)
                    self.recentMenu.addAction(topAction)
                    topAction.triggered.connect(self.recentActionTriggered)
                    continue
            except ValueError:
                pass
            newTop = QAction(proj, self)
            self.recentMenu.insertAction(topAction, newTop)
            newTop.triggered.connect(self.recentActionTriggered)
            self.recent_proj_list.insert(0, proj)
            topAction = newTop

        MAXIUM_RECENT_PROJ_NUM = 14
        actionlist = self.recentMenu.actions()
        num_to_remove = len(actionlist) - MAXIUM_RECENT_PROJ_NUM
        if num_to_remove > 0:
            actions_to_remove = actionlist[-num_to_remove:]
            for action in actions_to_remove:
                self.recentMenu.removeAction(action)
                self.recent_proj_list.pop()

        self.save_config.emit()

    def recentActionTriggered(self):
        path = self.sender().text()
        if osp.exists(path):
            self.updateRecentProjList(path)
            self.open_dir.emit(path)
        else:
            self.recent_proj_list.remove(path)
            self.recentMenu.removeAction(self.sender())

    def open_recent(self, path: str) -> None:
        """Open a listed project, or drop it from the list once it is gone."""
        for action in self.recentMenu.actions():
            if action.text() == path:
                action.trigger()
                return

    def onOpenFolder(self) -> None:
        
        d = None
        if len(self.recent_proj_list) > 0:
            for projp in self.recent_proj_list:
                if not osp.isdir(projp):
                    projp = osp.dirname(projp)
                if osp.exists(projp):
                    d = projp
                    break
        
        dialog = QFileDialog()
        folder_path = str(dialog.getExistingDirectory(self, self.tr("Select Directory"), d))
        if osp.exists(folder_path):
            self.updateRecentProjList(folder_path)
            self.open_dir.emit(folder_path)

    def onOpenProj(self):
        dialog = QFileDialog()
        json_path = str(dialog.getOpenFileUrl(self.parent(), self.tr('Import *.docx'), filter="*.json")[0].toLocalFile())
        if osp.exists(json_path):
            self.open_json_proj.emit(json_path)


class TitleBar(Widget):

    closebtn_clicked = Signal()
    display_lang_changed = Signal(str)
    show_module = Signal(int, bool)

    def __init__(self, parent, *args, **kwargs) -> None:
        super().__init__(parent, *args, **kwargs)
        self.mainwindow : QMainWindow = parent
        self.mainwindow.installEventFilter(self)
        self.mPos: QPoint = None
        self.normalsize = False
        self.proj_name = ''
        self.page_name = ''
        self.page_position = ''
        self.view_state = ''
        self.save_state = ''
        self.setFixedHeight(TITLEBAR_HEIGHT)
        self.setMouseTracking(True)

        self.editToolBtn = TitleBarToolBtn(self)
        self.editToolBtn.setText(self.tr('Edit'))

        undoAction = QAction(self.tr('Undo'), self)
        self.undo_trigger = undoAction.triggered
        undoAction.setShortcut(QKeySequence.StandardKey.Undo)
        redoAction = QAction(self.tr('Redo'), self)
        self.redo_trigger = redoAction.triggered
        redoAction.setShortcut(QKeySequence.StandardKey.Redo)
        pageSearchAction = QAction(self.tr('Search'), self)
        self.page_search_trigger = pageSearchAction.triggered
        pageSearchAction.setShortcut(QKeySequence('Ctrl+F'))
        globalSearchAction = QAction(self.tr('Global Search'), self)
        self.global_search_trigger = globalSearchAction.triggered
        globalSearchAction.setShortcut(QKeySequence('Ctrl+G'))

        replacePreMTkeyword = QAction(self.tr("Keyword substitution for machine translation source text"), self)
        self.replacePreMTkeyword_trigger = replacePreMTkeyword.triggered
        replaceMTkeyword = QAction(self.tr("Keyword substitution for machine translation"), self)
        self.replaceMTkeyword_trigger = replaceMTkeyword.triggered
        replaceOCRkeyword = QAction(self.tr("Keyword substitution for source text"), self)
        self.replaceOCRkeyword_trigger = replaceOCRkeyword.triggered

        editMenu = QMenu(self.editToolBtn)
        editMenu.addActions([undoAction, redoAction])
        editMenu.addSeparator()
        editMenu.addActions([pageSearchAction, globalSearchAction, replaceOCRkeyword, replacePreMTkeyword, replaceMTkeyword])
        self.editToolBtn.setMenu(editMenu)
        self.editToolBtn.setPopupMode(QToolButton.InstantPopup)

        self.viewToolBtn = TitleBarToolBtn(self)
        self.viewToolBtn.setText(self.tr('View'))

        self.viewMenu = viewMenu = QMenu(self.viewToolBtn)
        # Keep submenu ownership aligned with the visual popup chain for Wayland.
        self.displayLanguageMenu = QMenu(self.tr("Display Language"), viewMenu)
        self.lang_ac_group = lang_ac_group = QActionGroup(self)
        lang_ac_group.setExclusive(True)
        lang_actions = []
        for lang, lang_code in shared.DISPLAY_LANGUAGE_MAP.items():
            la = QAction(lang, self)
            if lang_code == pcfg.display_lang:
                la.setChecked(True)
            la.triggered.connect(self.on_displaylang_triggered)
            la.setCheckable(True)
            lang_ac_group.addAction(la)
            lang_actions.append(la)
        self.displayLanguageMenu.addActions(lang_actions)

        drawBoardAction = QAction(self.tr('Drawing Board'), self)
        drawBoardAction.setShortcut(QKeySequence('P'))
        texteditAction = QAction(self.tr('Text Editor'), self)
        texteditAction.setShortcut(QKeySequence('T'))
        self.original_preview_action = QAction(self.tr('Show Original Image'), self)
        self.original_preview_action.setCheckable(True)
        self.original_preview_action.setShortcut(QKeySequence('O'))
        self.original_preview_trigger = self.original_preview_action.triggered
        importTextStyles = QAction(self.tr('Import Text Styles'), self)
        exportTextStyles = QAction(self.tr('Export Text Styles'), self)
        self.darkModeAction = darkModeAction = QAction(self.tr('Dark Mode'), self)
        darkModeAction.setCheckable(True)

        visibility_specs = (
            (self.tr('Show Text Detection'), pcfg.show_textdetector_tool),
            (self.tr('Show OCR'), pcfg.show_ocr_tool),
            (self.tr('Show Translation'), pcfg.show_translator_tool),
            (self.tr('Show Inpainting'), pcfg.show_inpainter_tool),
        )
        self.moduleVisibilityActions = module_visibility_actions = [
            QAction(text, self) for text, _ in visibility_specs
        ]
        for action, (_, visible) in zip(module_visibility_actions, visibility_specs):
            action.setCheckable(True)
            action.setChecked(visible)
            action.triggered.connect(self.moduleVisibilityStateChanged)

        viewMenu.addAction(darkModeAction)
        viewMenu.addMenu(self.displayLanguageMenu)
        viewMenu.addSeparator()
        viewMenu.addActions(module_visibility_actions)
        viewMenu.addSeparator()
        viewMenu.addActions([drawBoardAction, texteditAction, self.original_preview_action])
        viewMenu.addSeparator()
        viewMenu.addAction(importTextStyles)
        viewMenu.addAction(exportTextStyles)
        self.viewToolBtn.setMenu(viewMenu)
        self.viewToolBtn.setPopupMode(QToolButton.InstantPopup)
        self.textedit_trigger = texteditAction.triggered
        self.drawboard_trigger = drawBoardAction.triggered
        self.importtstyle_trigger = importTextStyles.triggered
        self.exporttstyle_trigger = exportTextStyles.triggered
        self.darkmode_trigger = darkModeAction.triggered

        self.goToolBtn = TitleBarToolBtn(self)
        self.goToolBtn.setText(self.tr('Go'))
        prevPageAction = QAction(self.tr('Previous Page'), self)
        # prevPageAction.setShortcuts([QKeySequence.StandardKey.MoveToPreviousPage, QKeySequence('A')])
        nextPageAction = QAction(self.tr('Next Page'), self)
        # nextPageAction.setShortcuts([QKeySequence.StandardKey.MoveToNextPage, QKeySequence('D')])
        goMenu = QMenu(self.goToolBtn)
        goMenu.addActions([prevPageAction, nextPageAction])
        self.goToolBtn.setMenu(goMenu)
        self.goToolBtn.setPopupMode(QToolButton.InstantPopup)
        self.prevpage_trigger = prevPageAction.triggered
        self.nextpage_trigger = nextPageAction.triggered

        # Tools Menu
        self.toolsToolBtn = TitleBarToolBtn(self)
        self.toolsToolBtn.setText(self.tr('Tools'))
        
        # Merge Tool
        mergeToolAction = QAction(self.tr('区域合并工具'), self)
        mergeToolAction.setShortcut(QKeySequence('Ctrl+Shift+M'))
        self.merge_tool_trigger = mergeToolAction.triggered

        # Photoshop Bridge Tool
        psBridgeAction = QAction(self.tr('Photoshop Bridge'), self)
        psBridgeAction.setShortcut(QKeySequence('Ctrl+Shift+P'))
        self.ps_bridge_trigger = psBridgeAction.triggered

        self.path_reorder_action = QAction(self.tr('Path Reorder'), self)
        self.path_reorder_action.setCheckable(True)
        self.path_reorder_trigger = self.path_reorder_action.triggered

        fontExclusionAction = QAction(self.tr('Font Exclusion'), self)
        self.font_exclusion_trigger = fontExclusionAction.triggered

        shortcutListAction = QAction(self.tr('Keyboard Shortcuts'), self)
        shortcutListAction.setShortcut(QKeySequence('F1'))
        self.shortcut_list_trigger = shortcutListAction.triggered
        
        toolsMenu = QMenu(self.toolsToolBtn)
        toolsMenu.addAction(mergeToolAction)
        toolsMenu.addAction(psBridgeAction)
        toolsMenu.addAction(self.path_reorder_action)
        toolsMenu.addSeparator()
        toolsMenu.addAction(fontExclusionAction)
        toolsMenu.addSeparator()
        toolsMenu.addAction(shortcutListAction)
        self.toolsToolBtn.setMenu(toolsMenu)
        self.toolsToolBtn.setPopupMode(QToolButton.InstantPopup)

        self.sponsorToolBtn = TitleBarToolBtn(self)
        self.sponsorToolBtn.setText(self.tr('Sponsor'))
        self.sponsorToolBtn.setIcon(QIcon(themed_icon_path('heart.svg')))
        self.sponsorToolBtn.setIconSize(QSize(16, 16))
        self.sponsorToolBtn.setToolButtonStyle(
            Qt.ToolButtonStyle.ToolButtonTextBesideIcon
        )
        sponsor_menu = QMenu(self.sponsorToolBtn)
        self.patreonSponsorAction = QAction('Patreon', self)
        self.patreonSponsorAction.triggered.connect(
            lambda _checked=False: QDesktopServices.openUrl(
                QUrl('https://patreon.com/dreMaze')
            )
        )
        self.afdianSponsorAction = QAction(self.tr('Afdian'), self)
        self.afdianSponsorAction.triggered.connect(
            lambda _checked=False: QDesktopServices.openUrl(
                QUrl('https://afdian.com/a/dmMaze')
            )
        )
        sponsor_menu.addActions([
            self.patreonSponsorAction,
            self.afdianSponsorAction,
        ])
        self.sponsorToolBtn.setMenu(sponsor_menu)
        self.sponsorToolBtn.setPopupMode(QToolButton.InstantPopup)

        self.iconLabel = QLabel(self)
        if not shared.ON_MACOS:
            self.iconLabel.setFixedWidth(12)
        else:
            self.iconLabel.setFixedWidth(LEFTBAR_WIDTH + 8)

        self.titleLabel = QLabel('BallonTranslator')
        self.titleLabel.setObjectName('TitleLabel')
        self.titleLabel.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.prevPageButton = ThemedIconButton('page_prev', self.tr('Previous Page') + ' (A)', self)
        self.nextPageButton = ThemedIconButton('page_next', self.tr('Next Page') + ' (D)', self)
        for button in (self.prevPageButton, self.nextPageButton):
            button.setObjectName('TitleBarPageButton')
            button.hide()
        
        hlayout = QHBoxLayout(self)
        hlayout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hlayout.addWidget(self.iconLabel)
        hlayout.addWidget(self.editToolBtn)
        hlayout.addWidget(self.viewToolBtn)
        hlayout.addWidget(self.goToolBtn)
        hlayout.addWidget(self.toolsToolBtn)
        hlayout.addWidget(self.sponsorToolBtn)
        hlayout.addStretch()
        hlayout.addWidget(self.prevPageButton)
        hlayout.addWidget(self.titleLabel)
        hlayout.addWidget(self.nextPageButton)
        hlayout.addStretch()
        hlayout.setContentsMargins(0, 0, 0, 0)

        if not shared.ON_MACOS:
            self.minBtn = QPushButton()
            self.minBtn.setObjectName('minBtn')
            self.minBtn.clicked.connect(self.onMinBtnClicked)
            self.maxBtn = QCheckBox()
            self.maxBtn.setObjectName('maxBtn')
            self.maxBtn.clicked.connect(self.onMaxBtnClicked)
            self.maxBtn.setFixedSize(48, TITLEBAR_HEIGHT - 1)
            self.closeBtn = QPushButton()
            self.closeBtn.setObjectName('closeBtn')
            self.closeBtn.clicked.connect(self.closebtn_clicked)
            hlayout.addWidget(self.minBtn)
            hlayout.addWidget(self.maxBtn)
            hlayout.addWidget(self.closeBtn)
            hlayout.setContentsMargins(0, 0, 0, 0)
            hlayout.setSpacing(0)

    def eventFilter(self, obj, e):
        if obj == self.mainwindow:
            if e.type() == QEvent.Type.WindowStateChange and not shared.ON_MACOS:
                self.maxBtn.setChecked(self.mainwindow.isMaximized())
                return False

        return super().eventFilter(obj, e)

    def moduleVisibilityStateChanged(self):
        sender = self.sender()
        idx = self.moduleVisibilityActions.index(sender)
        checked = sender.isChecked()
        self.show_module.emit(idx, checked)

    def mouseDoubleClickEvent(self, e: QMouseEvent) -> None:
        if e.button() != Qt.MouseButton.LeftButton:
            return
        FramelessMoveResize.toggleMaxState(self.mainwindow)

    def onMaxBtnClicked(self):
        FramelessMoveResize.toggleMaxState(self.mainwindow)

    def onMinBtnClicked(self):
        self.mainwindow.showMinimized()

    def on_displaylang_triggered(self):
        ac = self.lang_ac_group.checkedAction()
        self.display_lang_changed.emit(shared.DISPLAY_LANGUAGE_MAP[ac.text()])

    def mousePressEvent(self, event: QMouseEvent) -> None:

        if shared.FLAG_QT6:
            g_pos = event.globalPosition().toPoint()
        else:
            g_pos = event.globalPos()
        if event.button() == Qt.MouseButton.LeftButton:
            if not self.mainwindow.isMaximized() and \
                event.pos().y() < WINDOW_BORDER_WIDTH:
                pass
            else:
                self.mPos = event.pos()
                self.mPosGlobal = g_pos
        return super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self.mPos = None
        return super().mouseReleaseEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self.mPos is not None:
            if shared.FLAG_QT6:
                g_pos = event.globalPosition().toPoint()
            else:
                g_pos = event.globalPos()
            FramelessMoveResize.startSystemMove(self.window(), g_pos)

    def hideEvent(self, e) -> None:
        self.mPos = None
        return super().hideEvent(e)

    def leaveEvent(self, e) -> None:
        self.mPos = None
        return super().leaveEvent(e)

    def setTitleContent(
        self,
        proj_name: str = None,
        page_name: str = None,
        save_state: str = None,
        page_position: str = None,
        view_state: str = None,
    ) -> None:
        max_proj_len = 50
        max_page_len = 50
        if proj_name is not None:
            if len(proj_name) > max_proj_len:
                proj_name = proj_name[:max_proj_len-3] + '...'
            self.proj_name = proj_name
        if page_name is not None:
            if len(page_name) > max_page_len:
                page_name = page_name[:max_page_len-3] + '...'
            self.page_name = page_name
        if save_state is not None:
            self.save_state = save_state
        if page_position is not None:
            self.page_position = page_position
        if view_state is not None:
            self.view_state = view_state
        title = ' - '.join(filter(None, (self.proj_name, self.page_name)))
        if self.page_position != '':
            title += f' ({self.page_position})'
        if self.view_state != '':
            title += ' - ' + self.view_state
        if self.save_state != '':
            title += ' - '  + self.save_state
        self.titleLabel.setText(title)




class BottomBar(Widget):
    
    textedit_checkchanged = Signal()
    paintmode_checkchanged = Signal()
    textblock_checkchanged = Signal()

    def __init__(self, mainwindow: QMainWindow, *args, **kwargs) -> None:
        super().__init__(mainwindow, *args, **kwargs)
        self.setFixedHeight(BOTTOMBAR_HEIGHT)
        self.setMouseTracking(True)
        self.mainwindow = mainwindow
        
        self.textdet_selector = ModuleSelectionWidget(
            self.tr('Text Detector'),
            'textdetect_activate.svg',
            icon_color=LLM_MODALITY_VISION_COLOR,
        )
        self.ocr_selector = ModuleSelectionWidget(self.tr('OCR'), 'small_ocr.svg', LLM_MODALITY_VISION)
        self.inpaint_selector = ModuleSelectionWidget(self.tr('Inpaint'), 'drawingtools_inpaint.svg', LLM_MODALITY_IMAGE)
        self.trans_selector = ModuleSelectionWidget(
            self.tr('Translator'),
            'bottombar_translate_activate.svg',
            LLM_MODALITY_TEXT,
        )
        self.module_selectors = (
            self.textdet_selector,
            self.ocr_selector,
            self.inpaint_selector,
            self.trans_selector,
        )
        for selector, caption in zip(self.module_selectors, (
            self.tr('Detect'), self.tr('Read'), self.tr('Erase'), self.tr('Translate'),
        )):
            selector.caption_label.setText(caption)
        self.zoom_control = ZoomControl(self)

        self.hlayout = QHBoxLayout(self)
        self.paintChecker = QCheckBox(self.tr('Draw'))
        self.paintChecker.setObjectName('PaintChecker')
        self.paintChecker.setToolTip(self.tr('Enable/disable paint mode'))
        self.paintChecker.clicked.connect(self.onPaintCheckerPressed)
        self.texteditChecker = QCheckBox(self.tr('Text'))
        self.texteditChecker.setObjectName('TexteditChecker')
        self.texteditChecker.setToolTip(self.tr('Enable/disable text edit mode'))
        self.texteditChecker.clicked.connect(self.onTextEditCheckerPressed)
        self.textblockChecker = QCheckBox(self.tr('Edit boxes'))
        self.textblockChecker.setObjectName('TextblockChecker')
        self.textblockChecker.clicked.connect(self.onTextblockCheckerClicked)
        
        self.originalSlider = PaintQSlider(None, Qt.Orientation.Horizontal, self)
        self.originalSlider.setRange(0, 100)

        self.editingLayerSlider = PaintQSlider(None, Qt.Orientation.Horizontal, self)
        self.editingLayerSlider.setValue(100)
        self.editingLayerSlider.setRange(0, 100)
        
        self.hlayout.addWidget(self.textdet_selector)
        self.hlayout.addWidget(self.ocr_selector)
        self.hlayout.addWidget(self.inpaint_selector)
        self.hlayout.addWidget(self.trans_selector)
        # self.hlayout.addWidget(self.translatorStatusbtn)
        # self.hlayout.addWidget(self.transTranspageBtn)
        # self.hlayout.addWidget(self.inpainterStatBtn)
        self.hlayout.addSpacerItem(QSpacerItem(0, 0, QSizePolicy.Expanding, QSizePolicy.Minimum))
        self.hlayout.addWidget(self.zoom_control)
        self.hlayout.addSpacing(8)
        self.slider_labels = []
        for text, tooltip, slider in (
            (self.tr('Editing layer'), self.tr("Editing layer opacity"), self.editingLayerSlider),
            (self.tr('Original'), self.tr("Original image opacity"), self.originalSlider),
        ):
            label = QLabel(text, self)
            label.setObjectName('BottomBarCaption')
            label.setToolTip(tooltip)
            slider.setToolTip(tooltip)
            slider.setMinimumWidth(56)
            slider.setMaximumWidth(116)
            self.slider_labels.append(label)
            self.hlayout.addWidget(label)
            self.hlayout.addWidget(slider, 1)
        mode_switch = QFrame(self)
        mode_switch.setObjectName('ModeSwitch')
        mode_layout = QHBoxLayout(mode_switch)
        mode_layout.setContentsMargins(2, 2, 2, 2)
        mode_layout.setSpacing(2)
        mode_layout.addWidget(self.paintChecker)
        mode_layout.addWidget(self.texteditChecker)
        self.hlayout.addWidget(self.textblockChecker)
        self.hlayout.addWidget(mode_switch)
        self.hlayout.setSpacing(6)
        self.hlayout.setContentsMargins(8, WINDOW_BORDER_WIDTH, 10, WINDOW_BORDER_WIDTH)

    def resizeEvent(self, event: QResizeEvent) -> None:
        self._fit_optional_parts()
        super().resizeEvent(event)

    def event(self, event: QEvent) -> bool:
        # A longer module name or a newly shown module changes the free space.
        if event.type() == QEvent.Type.LayoutRequest:
            self._fit_optional_parts()
        return super().event(event)

    def _optional_parts(self) -> List[Tuple[List[QWidget], int]]:
        """Return the parts a narrow bar can lose, most useful first, with widths."""
        captions = [
            selector.caption_label
            for selector in self.module_selectors
            if not selector.isHidden()
        ]
        spacing = self.hlayout.spacing()
        return [
            (group, sum(part.sizeHint().width() + spacing for part in group))
            for group in ([self.zoom_control], self.slider_labels, captions)
        ]

    def minimumSizeHint(self) -> QSize:
        # Optional parts must not keep the window from getting narrower.
        size = super().minimumSizeHint()
        for group, width in self._optional_parts():
            if group and not group[0].isHidden():
                size.setWidth(size.width() - width)
        return size

    def _fit_optional_parts(self) -> None:
        free = self.width() - self.minimumSizeHint().width()
        for group, width in self._optional_parts():
            visible = width <= free
            if visible:
                free -= width
            for part in group:
                part.setVisible(visible)

    def onPaintCheckerPressed(self):
        checked = self.paintChecker.isChecked()
        if checked:
            self.texteditChecker.setChecked(False)
        pcfg.imgtrans_paintmode = checked
        self.paintmode_checkchanged.emit()

    def onTextEditCheckerPressed(self):
        checked = self.texteditChecker.isChecked()
        if checked:
            self.paintChecker.setChecked(False)
        pcfg.imgtrans_textedit = checked
        self.textedit_checkchanged.emit()

    def onTextblockCheckerClicked(self):
        self.textblock_checkchanged.emit()
