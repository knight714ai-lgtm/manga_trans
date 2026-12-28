import os.path as osp
from typing import Dict, List, Optional

from qtpy.QtCore import (
    QModelIndex,
    QPoint,
    QRect,
    QRectF,
    QSize,
    Qt,
    QThread,
    QUrl,
    Signal,
)
from qtpy.QtGui import (
    QColor,
    QDesktopServices,
    QFont,
    QFontMetrics,
    QImage,
    QImageReader,
    QPainter,
    QPainterPath,
    QPalette,
    QPen,
    QPixmap,
    QTextLayout,
)
from qtpy.QtWidgets import (
    QApplication,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListView,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QVBoxLayout,
    QWidget,
)

from ballontranslator.utils.proj_imgtrans import (
    ProjectSummary,
    project_folder,
    summarize_project,
)

from .custom_widget.helper import borderColor, themeColor
from .framelesswindow import DialogCloseButton, OutsideClickFramelessMixin

COVER_SIZE = QSize(150, 212)
PATH_ROLE = Qt.ItemDataRole.UserRole
SUMMARY_ROLE = Qt.ItemDataRole.UserRole + 1


def _read_cover(path: str, size: QSize) -> QImage:
    """Decode a cover that fills ``size``; the image is null when unreadable.

    >>> _read_cover('missing.png', QSize(10, 10)).isNull()
    True
    """
    reader = QImageReader(path)
    reader.setAutoTransform(True)
    source_size = reader.size()
    if source_size.isValid():
        reader.setScaledSize(source_size.scaled(
            size, Qt.AspectRatioMode.KeepAspectRatioByExpanding,
        ))
    return reader.read()


class _SummaryThread(QThread):
    """Read covers and progress away from the interface.

    The application owns the thread, so closing the window during a slow read
    neither blocks nor destroys a running thread.
    """

    loaded = Signal(str, object, QImage)

    def __init__(self, paths: List[str], cover_size: QSize) -> None:
        app = QApplication.instance()
        super().__init__(app)
        self._paths = paths
        self._cover_size = cover_size
        self.finished.connect(self.deleteLater)
        app.aboutToQuit.connect(self._stop)

    def _stop(self) -> None:
        self.requestInterruption()
        self.wait()

    def run(self) -> None:
        for path in self._paths:
            if self.isInterruptionRequested():
                return
            summary = summarize_project(path)
            cover = QImage()
            if summary.cover_path:
                cover = _read_cover(summary.cover_path, self._cover_size)
            self.loaded.emit(path, summary, cover)


class _ComicDelegate(QStyledItemDelegate):
    """Draw a comic as its cover, a two-line title and its progress."""

    MARGIN = 10
    TITLE_LINES = 2

    def sizeHint(
        self, option: QStyleOptionViewItem, index: QModelIndex,
    ) -> QSize:
        line_height = QFontMetrics(option.font).lineSpacing()
        return QSize(
            COVER_SIZE.width() + 2 * self.MARGIN,
            COVER_SIZE.height() + 3 * self.MARGIN
            + (self.TITLE_LINES + 1) * line_height,
        )

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionViewItem,
        index: QModelIndex,
    ) -> None:
        state = QStyle.StateFlag
        hovered = bool(option.state & state.State_MouseOver)
        focused = bool(option.state & state.State_Selected)
        foreground = option.palette.color(QPalette.ColorRole.Text)
        summary: Optional[ProjectSummary] = index.data(SUMMARY_ROLE)
        line_height = QFontMetrics(option.font).lineSpacing()

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        if hovered or focused:
            background = QColor(themeColor())
            background.setAlpha(34)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(background)
            painter.drawRoundedRect(option.rect.adjusted(1, 1, -1, -1), 10, 10)

        cover_rect = QRect(
            option.rect.topLeft() + QPoint(self.MARGIN, self.MARGIN),
            COVER_SIZE,
        )
        self._paint_cover(
            painter, cover_rect, index.data(Qt.ItemDataRole.DecorationRole),
            foreground, hovered or focused,
        )
        painter.setFont(option.font)
        painter.setPen(foreground)
        top = cover_rect.bottom() + self.MARGIN
        for line in self._title_lines(
            index.data(Qt.ItemDataRole.DisplayRole), option.font,
        ):
            painter.drawText(
                QRect(cover_rect.x(), top, cover_rect.width(), line_height),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                line,
            )
            top += line_height
        muted = QColor(foreground)
        muted.setAlpha(160)
        painter.setPen(muted)
        painter.drawText(
            QRect(cover_rect.x(), top, cover_rect.width(), line_height),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            self._progress_text(summary),
        )
        painter.restore()

    def _paint_cover(
        self,
        painter: QPainter,
        rect: QRect,
        cover: Optional[QPixmap],
        foreground: QColor,
        active: bool,
    ) -> None:
        frame = QPainterPath()
        frame.addRoundedRect(QRectF(rect), 6, 6)
        placeholder = QColor(foreground)
        placeholder.setAlpha(18)
        painter.fillPath(frame, placeholder)
        if cover is not None and not cover.isNull():
            size = cover.size().scaled(
                rect.size(), Qt.AspectRatioMode.KeepAspectRatioByExpanding,
            )
            target = QRect(QPoint(0, 0), size)
            target.moveCenter(rect.center())
            painter.save()
            painter.setClipPath(frame)
            painter.drawPixmap(target, cover)
            painter.restore()
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(themeColor(), 2) if active else QPen(borderColor(), 1))
        painter.drawPath(frame)

    def _title_lines(self, title: str, font: QFont) -> List[str]:
        """Wrap a title into the available lines and elide the remainder."""
        layout = QTextLayout(title, font)
        text_option = layout.textOption()
        text_option.setWrapMode(
            text_option.WrapMode.WrapAtWordBoundaryOrAnywhere
        )
        layout.setTextOption(text_option)
        lines: List[str] = []
        layout.beginLayout()
        while len(lines) < self.TITLE_LINES:
            line = layout.createLine()
            if not line.isValid():
                break
            line.setLineWidth(COVER_SIZE.width())
            start = line.textStart()
            is_last = len(lines) == self.TITLE_LINES - 1
            end = len(title) if is_last else start + line.textLength()
            lines.append(QFontMetrics(font).elidedText(
                title[start:end].strip(),
                Qt.TextElideMode.ElideRight,
                COVER_SIZE.width(),
            ))
        layout.endLayout()
        return lines

    def _progress_text(self, summary: Optional[ProjectSummary]) -> str:
        if summary is None:
            return ''
        if not summary.exists:
            return self.tr('Folder not found')
        if not summary.translated_pages:
            return self.tr('Not translated yet, {0} pages').format(summary.pages)
        if summary.translated_pages >= summary.pages:
            return self.tr('Finished, {0} pages').format(summary.pages)
        return self.tr('Translated {0} of {1} pages').format(
            summary.translated_pages, summary.pages,
        )


class RecentComicsDialog(OutsideClickFramelessMixin, QDialog):
    """Show recently opened comics by cover so one can be picked again."""

    open_requested = Signal(str)
    remove_requested = Signal(str)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(
            parent,
            Qt.WindowType.Dialog | Qt.WindowType.FramelessWindowHint,
        )
        self._thread: Optional[_SummaryThread] = None
        self.setObjectName('RecentComicsDialog')
        self.setWindowTitle(self.tr('Recent Comics'))
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)

        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(5, 5, 5, 5)
        surface = QFrame(self)
        surface.setObjectName('RecentComicsSurface')
        root_layout.addWidget(surface)
        layout = QVBoxLayout(surface)
        layout.setContentsMargins(22, 16, 12, 18)
        layout.setSpacing(10)

        self.title_bar = QWidget(surface)
        self.title_bar.setObjectName('RecentComicsTitleBar')
        title_layout = QHBoxLayout(self.title_bar)
        title_layout.setContentsMargins(0, 0, 10, 0)
        title_label = QLabel(self.windowTitle(), self.title_bar)
        title_label.setObjectName('RecentComicsTitle')
        title_layout.addWidget(title_label)
        title_layout.addStretch()
        self.close_button = DialogCloseButton(self.title_bar)
        self.close_button.clicked.connect(self.hide)
        title_layout.addWidget(self.close_button)
        layout.addWidget(self.title_bar)

        self.status_label = QLabel(surface)
        self.status_label.setObjectName('RecentComicsStatus')
        layout.addWidget(self.status_label)

        self.comic_list = QListWidget(surface)
        self.comic_list.setObjectName('RecentComicsList')
        self.comic_list.setViewMode(QListView.ViewMode.IconMode)
        self.comic_list.setResizeMode(QListView.ResizeMode.Adjust)
        self.comic_list.setMovement(QListView.Movement.Static)
        self.comic_list.setSpacing(4)
        self.comic_list.setMouseTracking(True)
        self.comic_list.setVerticalScrollMode(
            QListView.ScrollMode.ScrollPerPixel
        )
        self.comic_list.setItemDelegate(_ComicDelegate(self.comic_list))
        self.comic_list.setContextMenuPolicy(
            Qt.ContextMenuPolicy.CustomContextMenu
        )
        self.comic_list.customContextMenuRequested.connect(self._show_menu)
        self.comic_list.itemClicked.connect(self._open_item)
        self.comic_list.itemActivated.connect(self._open_item)
        layout.addWidget(self.comic_list, 1)
        self.resize(
            QSize(960, 680).boundedTo(self.screen().availableGeometry().size())
        )

    def show_recent(self, paths: List[str]) -> None:
        """List ``paths``, then refresh their covers in the background."""
        known: Dict[str, QListWidgetItem] = {}
        while self.comic_list.count():
            item = self.comic_list.takeItem(0)
            known[item.data(PATH_ROLE)] = item
        for path in paths:
            item = known.get(path)
            if item is None:
                folder = project_folder(path)
                item = QListWidgetItem(osp.basename(folder) or path)
                item.setData(PATH_ROLE, path)
                item.setToolTip(path)
            self.comic_list.addItem(item)
        self._update_status()
        self.show()
        self.raise_()
        self.activateWindow()

        if self._thread is not None:
            self._thread.requestInterruption()
        ratio = self.devicePixelRatioF()
        self._thread = _SummaryThread(list(paths), COVER_SIZE * ratio)
        self._thread.loaded.connect(self._on_loaded)
        self._thread.finished.connect(self._on_thread_finished)
        self._thread.start()

    def _update_status(self) -> None:
        self.status_label.setText(
            self.tr('Click a cover to open it. Right-click to take it off this list.')
            if self.comic_list.count()
            else self.tr('Comics you open will show up here.')
        )

    def _on_thread_finished(self) -> None:
        # A newer listing may already have replaced the thread that ended.
        if self.sender() is self._thread:
            self._thread = None

    def _on_loaded(
        self, path: str, summary: ProjectSummary, cover: QImage,
    ) -> None:
        for row in range(self.comic_list.count()):
            item = self.comic_list.item(row)
            if item.data(PATH_ROLE) == path:
                item.setData(SUMMARY_ROLE, summary)
                item.setData(
                    Qt.ItemDataRole.DecorationRole, QPixmap.fromImage(cover),
                )
                return

    def _open_item(self, item: QListWidgetItem) -> None:
        # Enter and a click may both report the same choice.
        if self.isVisible():
            self.hide()
            self.open_requested.emit(item.data(PATH_ROLE))

    def _show_menu(self, position: QPoint) -> None:
        item = self.comic_list.itemAt(position)
        if item is None:
            return
        path = item.data(PATH_ROLE)
        menu = QMenu(self)
        folder_action = menu.addAction(self.tr('Open in File Explorer'))
        remove_action = menu.addAction(
            self.tr('Remove from list (keeps the files)')
        )
        chosen = menu.exec_(self.comic_list.viewport().mapToGlobal(position))
        menu.deleteLater()
        if chosen is None:
            return
        if chosen is folder_action:
            QDesktopServices.openUrl(QUrl.fromLocalFile(project_folder(path)))
        elif chosen is remove_action:
            self.comic_list.takeItem(self.comic_list.row(item))
            self._update_status()
            self.remove_requested.emit(path)
