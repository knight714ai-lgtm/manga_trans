from enum import Enum
from typing import Optional

from qtpy.QtCore import QEvent, QModelIndex, QPointF, QRect, QRectF, QSize, QSizeF, Qt, Signal
from qtpy.QtGui import (
    QColor,
    QContextMenuEvent,
    QHelpEvent,
    QIcon,
    QPainter,
    QPainterPath,
    QPalette,
    QPen,
)
from qtpy.QtWidgets import (
    QAbstractItemView,
    QListWidget,
    QMenu,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QToolTip,
    QWidget,
)

from .custom_widget import ScrollBar
from .custom_widget.helper import borderColor, themeColor
from ballontranslator.utils import shared
from ballontranslator.utils.config import RunStatus, pcfg
from ballontranslator.utils.proj_imgtrans import ProjImgTrans


class PageStatus(Enum):
    PENDING = 'pending'
    MISSING = 'missing'
    DONE = 'done'


def page_status(
    project: Optional[ProjImgTrans], page_name: str, target_language: str,
) -> PageStatus:
    """Summarize how far the translation of a page has come.

    >>> page_status(None, '001.png', '')
    <PageStatus.PENDING: 'pending'>
    """
    if project is None or page_name not in project.pages:
        return PageStatus.PENDING
    if not project.get_page_progress(page_name, RunStatus.FIN_TRANSLATE):
        return PageStatus.PENDING
    if any(
        block.lacks_translation(target_language)
        for block in project.pages[page_name]
    ):
        return PageStatus.MISSING
    return PageStatus.DONE


class PageItemDelegate(QStyledItemDelegate):
    """Draw a page as its number, bordered thumbnail and elided file name."""

    MARGIN = 6
    TEXT_ROW_HEIGHT = 30
    NUMBER_WIDTH = 28
    THUMBNAIL_WIDTH = 46
    STATUS_WIDTH = 24
    MISSING_COLOR = QColor(226, 145, 34)

    def sizeHint(
        self, option: QStyleOptionViewItem, index: QModelIndex,
    ) -> QSize:
        has_thumbnail = index.data(Qt.ItemDataRole.DecorationRole) is not None
        height = (
            shared.PAGELIST_THUMBNAIL_SIZE + 2 * self.MARGIN
            if has_thumbnail
            else self.TEXT_ROW_HEIGHT
        )
        # Names are elided, so the row never asks for horizontal scrolling.
        return QSize(self.NUMBER_WIDTH + self.THUMBNAIL_WIDTH, height)

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionViewItem,
        index: QModelIndex,
    ) -> None:
        state = QStyle.StateFlag
        selected = bool(option.state & state.State_Selected)
        hovered = bool(option.state & state.State_MouseOver)
        foreground = option.palette.color(QPalette.ColorRole.Text)
        row = option.rect.adjusted(0, 1, 0, -1)

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        if selected or hovered:
            background = QColor(themeColor() if selected else foreground)
            background.setAlpha(40 if selected else 18)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(background)
            painter.drawRoundedRect(row, 8, 8)

        number_rect = QRect(row.x(), row.y(), self.NUMBER_WIDTH, row.height())
        muted = QColor(foreground)
        muted.setAlpha(255 if selected else 150)
        painter.setPen(muted)
        font = option.font
        font.setBold(selected)
        painter.setFont(font)
        painter.drawText(
            number_rect,
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            str(index.row() + 1),
        )

        text_left = number_rect.right() + 1 + 2 * self.MARGIN
        icon = index.data(Qt.ItemDataRole.DecorationRole)
        if icon is not None:
            cell = QRect(
                text_left,
                row.y(),
                self.THUMBNAIL_WIDTH,
                row.height(),
            )
            self._paint_thumbnail(painter, icon, cell, selected)
            text_left = cell.right() + 1 + 2 * self.MARGIN

        painter.setPen(foreground)
        name_rect = QRect(
            text_left,
            row.y(),
            max(0, row.right() - self.STATUS_WIDTH - text_left),
            row.height(),
        )
        painter.drawText(
            name_rect,
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            painter.fontMetrics().elidedText(
                index.data(Qt.ItemDataRole.DisplayRole) or '',
                Qt.TextElideMode.ElideMiddle,
                name_rect.width(),
            ),
        )
        self._paint_status(
            painter,
            self.parent().status_of(index.data(Qt.ItemDataRole.DisplayRole)),
            QPointF(row.right() - self.STATUS_WIDTH / 2, row.center().y() + 0.5),
        )
        painter.restore()

    def _paint_status(
        self, painter: QPainter, status: PageStatus, center: QPointF,
    ) -> None:
        if status is PageStatus.DONE:
            tick = QPainterPath(center + QPointF(-4, 0))
            tick.lineTo(center + QPointF(-1.2, 3))
            tick.lineTo(center + QPointF(4.4, -3.4))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(
                themeColor(), 1.8, Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin,
            ))
            painter.drawPath(tick)
        elif status is PageStatus.MISSING:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(self.MISSING_COLOR)
            painter.drawEllipse(center, 4, 4)

    def helpEvent(
        self,
        event: QHelpEvent,
        view: QAbstractItemView,
        option: QStyleOptionViewItem,
        index: QModelIndex,
    ) -> bool:
        if event.type() != QEvent.Type.ToolTip or not index.isValid():
            return super().helpEvent(event, view, option, index)
        page_name = index.data(Qt.ItemDataRole.DisplayRole)
        status = {
            PageStatus.PENDING: self.tr('Not translated yet'),
            PageStatus.MISSING: self.tr('Some text boxes have no translation'),
            PageStatus.DONE: self.tr('Translated'),
        }[self.parent().status_of(page_name)]
        QToolTip.showText(event.globalPos(), f'{page_name}\n{status}', view)
        return True

    def _paint_thumbnail(
        self,
        painter: QPainter,
        icon: QIcon,
        cell: QRect,
        selected: bool,
    ) -> None:
        height = shared.PAGELIST_THUMBNAIL_SIZE
        pixmap = icon.pixmap(QSize(height, height))
        if pixmap.isNull():
            return
        size = QSizeF(pixmap.size()).scaled(
            cell.width(), height, Qt.AspectRatioMode.KeepAspectRatio,
        )
        target = QRectF(0, 0, size.width(), size.height())
        target.moveCenter(QPointF(cell.center()) + QPointF(0.5, 0.5))
        frame = QPainterPath()
        frame.addRoundedRect(target, 3, 3)
        painter.save()
        painter.setClipPath(frame)
        painter.drawPixmap(target, pixmap, QRectF(pixmap.rect()))
        painter.restore()
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(
            QPen(themeColor(), 2) if selected else QPen(borderColor(), 1)
        )
        painter.drawPath(frame)


class PageListView(QListWidget):

    reveal_file = Signal()
    rerun_page = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.project: Optional[ProjImgTrans] = None
        self.setIconSize(QSize(shared.PAGELIST_THUMBNAIL_SIZE, shared.PAGELIST_THUMBNAIL_SIZE))
        self.setItemDelegate(PageItemDelegate(self))
        self.setMouseTracking(True)
        self.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.scrollbar_v = ScrollBar(
            Qt.Orientation.Vertical, self, fadeout=True
        )

    def status_of(self, page_name: str) -> PageStatus:
        return page_status(
            self.project, page_name, pcfg.module.translate_target,
        )

    def contextMenuEvent(self, e: QContextMenuEvent):
        # The theme lives on the main window, so a parentless menu misses it.
        menu = QMenu(self)
        rerun_act = menu.addAction(self.tr('Re-run This Page'))
        rerun_act.setEnabled(self.currentItem() is not None)
        reveal_act = menu.addAction(self.tr('Reveal in File Explorer'))
        rst = menu.exec_(e.globalPos())
        menu.deleteLater()

        if rst is None:
            pass
        elif rst == rerun_act:
            self.rerun_page.emit()
        elif rst == reveal_act:
            self.reveal_file.emit()

        return super().contextMenuEvent(e)
