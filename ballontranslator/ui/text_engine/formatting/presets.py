from typing import Any, List, Optional

from qtpy.QtWidgets import QApplication, QMenu, QMessageBox, QLineEdit, QSizePolicy, QHBoxLayout, QPushButton, QLabel
from qtpy.QtCore import QEvent, QMimeData, QPoint, Signal, Qt, QRectF
from qtpy.QtGui import QDrag, QFontMetrics, QColor, QPen, QPixmap, QPainter, QContextMenuEvent, QMouseEvent


from ballontranslator.utils.fontformat import FontFormat
from ballontranslator.utils.text_effects import (
    effect_paint_fallback_color,
    without_project_raster_effects,
    primary_stroke,
)
from ballontranslator.utils.config import save_text_styles, text_styles
from ballontranslator.utils import config as C
from ..font_family import qfont_with_family
from ...custom_widget import PanelArea, Widget, FlowLayout
from ...custom_widget.helper import setStyleProperty
from ... import shared_widget as SW


def _drop_event_position(event: Any) -> QPoint:
    position = getattr(event, 'position', None)
    if callable(position):
        return position().toPoint()
    return event.pos()


class StyleLabel(QLineEdit):

    edit_finished = Signal()

    def __init__(self, style_name: str = None, parent = None):
        super().__init__(parent=parent)

        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setStyleSheet("background-color: rgba(0, 0, 0, 0); border: none; padding: 0px")
        self.setTextMargins(0, 0, 0, 0)
        self.setContentsMargins(0, 0, 0, 0)

        self.editingFinished.connect(self.edit_finished)
        self.setEnabled(False)
        self.setAcceptDrops(False)
        
        if style_name is not None:
            self.setText(style_name)

        self.resizeToContent()
        self.edit_finished.connect(self.resizeToContent)

    def focusOutEvent(self, e) -> None:
        super().focusOutEvent(e)
        self.edit_finished.emit()

    def resizeToContent(self):
        fm = QFontMetrics(self.font())
        text = self.text()
        w = fm.boundingRect(text).width() + 5

        self.setFixedWidth(max(w, 32))


class TextStyleLabel(Widget):

    text_style_mime_type = 'application/x-ballonstranslator-text-style'
    SWATCH_SIZE = 14
    clicked = Signal()
    stylelabel_activated = Signal(bool)
    apply_fontfmt = Signal(FontFormat)

    def __init__(self, style_name: str = '', parent: Widget = None, fontfmt: FontFormat = None, active_stylename_edited: Signal = None):
        super().__init__(parent=parent)
        self._double_clicked = False
        self._drag_start_pos: Optional[QPoint] = None
        self.active = False
        if fontfmt is None:
            if C.active_format is None:
                self.fontfmt = FontFormat()
            else:
                self.fontfmt = C.active_format.copy()
            self.fontfmt._style_name = style_name
        else:
            self.fontfmt = fontfmt
            style_name = fontfmt._style_name

        # following subwidgets must have parents, otherwise they kinda of pop up when creating it
        self.active_stylename_edited = active_stylename_edited
        self.stylelabel = StyleLabel(style_name, parent=self)
        self.stylelabel.edit_finished.connect(self.on_style_name_edited)
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Maximum)

        self.setToolTip(
            self.tr('Click to apply to the selected text boxes. With nothing selected, it becomes the default format of new text.')
            + '\n' + self.tr('On the text canvas, 1-9 and 0 apply the first 10 styles to the selected text blocks.')
            + '\n' + self.tr('Right-click to update, rename or delete. Drag to reorder.')
        )
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        self.colorw = QLabel(parent=self)
        self.colorw.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.colorw.setFixedSize(self.SWATCH_SIZE + 8, 28)

        self.shortcut_label = QLabel(parent=self)
        self.shortcut_label.setObjectName('TextStyleShortcut')
        self.shortcut_label.hide()

        hlayout = QHBoxLayout(self)
        hlayout.setContentsMargins(3, 0, 7, 0)
        hlayout.setSpacing(2)
        hlayout.addWidget(self.colorw)
        hlayout.addWidget(self.stylelabel)
        hlayout.addWidget(self.shortcut_label)

        self.updatePreview()

    def set_shortcut(self, index: int) -> None:
        """Show the digit that applies the style at this position."""
        self.shortcut_label.setText(str((index + 1) % 10))
        self.shortcut_label.setVisible(index < 10)

    def apply(self) -> None:
        self.apply_fontfmt.emit(self.fontfmt)

    def toggle_active(self) -> None:
        self.setActive(not self.active)
        self.stylelabel_activated.emit(self.active)

    def update_style(self, fontfmt: FontFormat = None):
        if fontfmt is None:
            fontfmt = C.active_format
        if fontfmt is None:
            return
        portable_format = fontfmt.deepcopy()
        portable_format.text_effects = without_project_raster_effects(
            portable_format.text_effects
        )
        updated_keys = self.fontfmt.merge(portable_format, compare=True)
        if len(updated_keys) > 0:
            save_text_styles()
        
        preview_keys = {'font_family', 'frgb', 'text_effects'}
        for k in updated_keys:
            if k in preview_keys:
                self.updatePreview()
                break
            
    def setActive(self, active: bool):
        self.active = active
        setStyleProperty(self, 'styleActive', active)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_start_pos = None
            if self._double_clicked:
                self._double_clicked = False
            else:
                self.clicked.emit()
        return super().mouseReleaseEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_start_pos = event.pos()
        return super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if (
            self._drag_start_pos is not None
            and event.buttons() & Qt.MouseButton.LeftButton
            and (event.pos() - self._drag_start_pos).manhattanLength()
            >= QApplication.startDragDistance()
        ):
            self._drag_start_pos = None
            drag = QDrag(self)
            mime_data = QMimeData()
            mime_data.setData(self.text_style_mime_type, b'')
            drag.setMimeData(mime_data)
            drag.setPixmap(self.grab())
            drag.setHotSpot(event.pos())
            drag.exec(Qt.DropAction.MoveAction)
            return
        return super().mouseMoveEvent(event)

    def updatePreview(self):
        font = qfont_with_family(
            self.stylelabel.font(),
            self.fontfmt.font_family,
        )
        self.stylelabel.setFont(font)

        d = self.SWATCH_SIZE
        radius = d / 2
        ratio = self.devicePixelRatioF()
        pixmap = QPixmap(round(d * ratio), round(d * ratio))
        pixmap.setDevicePixelRatio(ratio)
        pixmap.fill(Qt.GlobalColor.transparent)

        painter = QPainter(pixmap)
        painter.setRenderHints(QPainter.Antialiasing)
        painter.setPen(Qt.NoPen)
        painter.setOpacity(self.fontfmt.text_effects.overall_opacity)

        draw_rect, draw_radius = QRectF(0, 0, d, d), radius
        stroke = primary_stroke(self.fontfmt.text_effects)
        if stroke is not None and not stroke.is_neutral():
            r, g, b = effect_paint_fallback_color(stroke.paint)
            color = QColor(r, g, b, round(255 * stroke.opacity))
            painter.setBrush(color)
            painter.drawRoundedRect(draw_rect, draw_radius, draw_radius)
            draw_radius = draw_radius * 0.66
            offset = d / 2 - draw_radius
            draw_rect = QRectF(offset, offset, draw_radius*2, draw_radius*2)

        r, g, b = self.fontfmt.frgb
        color = QColor(r, g, b, 255)
        painter.setBrush(color)
        painter.drawRoundedRect(draw_rect, draw_radius, draw_radius)
        # Black or white text must stay visible on a panel of the same color.
        painter.setOpacity(1.0)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(128, 134, 146, 150), 1))
        painter.drawEllipse(QRectF(0.5, 0.5, d - 1, d - 1))
        painter.end()
        self.colorw.setPixmap(pixmap)

        self.stylelabel.resizeToContent()

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        # The first click already acted; its second release must not undo it.
        self._double_clicked = True
        return super().mouseDoubleClickEvent(event)

    def startEdit(self, select_all=False):
        self.stylelabel.setEnabled(True)
        self.stylelabel.setFocus()
        self.setCursor(Qt.CursorShape.IBeamCursor)
        if select_all:
            self.stylelabel.selectAll()

    def on_style_name_edited(self):
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.stylelabel.setEnabled(False)
        new_name = self.stylelabel.text()
        if self.fontfmt._style_name != new_name:
            self.fontfmt._style_name = new_name
            save_text_styles()

        if self.active and self.active_stylename_edited is not None:
            self.active_stylename_edited.emit()


class TextAreaStyleButton(QPushButton):
    pass


class TextStylePresetPanel(PanelArea):

    active_text_style_label_changed = Signal()
    apply_fontfmt = Signal(FontFormat)
    active_stylename_edited = Signal()
    export_style = Signal()
    import_style = Signal()

    def __init__(self, panel_name: str, config_name: str, config_expand_name: str):
        super().__init__(panel_name, config_name, config_expand_name)

        self.active_text_style_label: TextStyleLabel = None
        self.flayout = FlowLayout()
        self.default_preset_name = self.tr('Style')
        
        self.new_btn = TextAreaStyleButton()
        self.new_btn.setObjectName("NewTextStyleButton")
        self.new_btn.setToolTip(self.tr("New Text Style"))
        self.new_btn.clicked.connect(self.on_newbtn_clicked)

        self.flayout.addWidget(self.new_btn)
        self.setContentLayout(self.flayout)
        self.scrollContent.setAcceptDrops(True)
        self.scrollContent.installEventFilter(self)

    def on_newbtn_clicked(self, clicked = None):
        textstylelabel = self.new_textstyle_label()
        textstylelabel.startEdit(select_all=True)
        self.resizeToContent()

    def on_clearbtn_clicked(self, clicked = None):
        msg = QMessageBox()
        msg.setText(self.tr('Remove all styles?'))
        msg.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        ret = msg.exec_()
        if ret == QMessageBox.StandardButton.Yes:
            self.clearStyles()

    def count(self):
        return self.flayout.count() - 1
    
    def isEmpty(self):
        return self.count() < 1

    def new_textstyle_label(self, preset_name: str = None):
        if preset_name is None:
            sno = str(self.count() + 1)
            if len(sno) < 2:
                preset_name = self.default_preset_name + ' ' + sno
            else:
                preset_name = self.default_preset_name + sno
        textstylelabel = TextStyleLabel(preset_name, active_stylename_edited=self.active_stylename_edited)
        self._connect_style_label(textstylelabel)
        self.flayout.insertWidget(self.count(), textstylelabel)
        self._sync_shortcuts()
        text_styles.append(textstylelabel.fontfmt)
        save_text_styles()
        return textstylelabel

    def resizeToContent(self):
        TEXTSTYLEAREA_MAXH = 200
        self.setFixedHeight(min(TEXTSTYLEAREA_MAXH, self.flayout.heightForWidth(self.width())))

    def resizeEvent(self, e):
        self.resizeToContent()
        return super().resizeEvent(e)
    
    def _clear_styles(self):
        self.active_text_style_label = None
        for _ in range(self.count()):
            w: TextStyleLabel = self.flayout.takeAt(0)
            if w is not None:
                if w.active:
                    w.setActive(False)
                    self.active_text_style_label_changed.emit()
                w.deleteLater()

    def _add_style_label(self, fontfmt: FontFormat):
        textstylelabel = TextStyleLabel(fontfmt=fontfmt, active_stylename_edited=self.active_stylename_edited)
        self._connect_style_label(textstylelabel)
        self.flayout.insertWidget(self.count(), textstylelabel)

    def _connect_style_label(self, textstylelabel: TextStyleLabel) -> None:
        textstylelabel.clicked.connect(self.on_stylelabel_clicked)
        textstylelabel.stylelabel_activated.connect(self.on_stylelabel_activated)
        textstylelabel.apply_fontfmt.connect(self.apply_fontfmt)

    def apply_style(self, index: int) -> None:
        """Apply a style to the selected text blocks only.

        Activating the label would also replace the global format, which later
        pipeline runs use for new text.
        """
        if 0 <= index < self.count():
            self.flayout.itemAt(index).widget().apply()

    def _sync_shortcuts(self) -> None:
        for index in range(self.count()):
            self.flayout.itemAt(index).widget().set_shortcut(index)

    def _moveStyleLabelToIndex(self, source_index: int, target_index: int) -> None:
        if not 0 <= source_index < self.count():
            return
        target_index = max(0, min(target_index, self.count() - 1))
        if source_index == target_index:
            return

        # Preserve the existing QLayoutItem wrapper while the native drag ends.
        self.flayout.moveItem(source_index, target_index)
        text_styles.insert(target_index, text_styles.pop(source_index))
        self._sync_shortcuts()
        self.resizeToContent()
        save_text_styles()

    def _style_label_index(self, label: TextStyleLabel) -> Optional[int]:
        for index in range(self.count()):
            item = self.flayout.itemAt(index)
            if item is not None and item.widget() is label:
                return index
        return None

    def eventFilter(self, watched: object, event: QEvent) -> bool:
        if watched is not self.scrollContent:
            return super().eventFilter(watched, event)

        event_type = event.type()
        if event_type in (
            QEvent.Type.DragEnter,
            QEvent.Type.DragMove,
            QEvent.Type.Drop,
        ):
            source = event.source()
            if not (
                isinstance(source, TextStyleLabel)
                and event.mimeData().hasFormat(TextStyleLabel.text_style_mime_type)
            ):
                return super().eventFilter(watched, event)
            if event_type == QEvent.Type.Drop:
                self._reorderStyleAtPosition(source, _drop_event_position(event))
            event.acceptProposedAction()
            return True
        return super().eventFilter(watched, event)

    def _reorderStyleAtPosition(self, source: TextStyleLabel, position: QPoint) -> None:
        source_index = self._style_label_index(source)
        if source_index is None:
            return

        insert_index = self.count()
        for index in range(self.count()):
            label = self.flayout.itemAt(index).widget()
            geometry = label.geometry()
            if position.y() < geometry.top() or (
                position.y() <= geometry.bottom()
                and position.x() < geometry.center().x()
            ):
                insert_index = index
                break

        # Removing an earlier source shifts the pre-move drop index left by one.
        if source_index < insert_index:
            insert_index -= 1
        self._moveStyleLabelToIndex(source_index, insert_index)

    @staticmethod
    def _has_selected_text() -> bool:
        return SW.canvas is not None and bool(SW.canvas.selected_text_items())

    def on_stylelabel_clicked(self) -> None:
        label: TextStyleLabel = self.sender()
        if self._has_selected_text():
            label.apply()
        else:
            label.toggle_active()

    def on_stylelabel_activated(self, active: bool):
        if self.active_text_style_label is not None:
            self.active_text_style_label.setActive(False)
            self.active_text_style_label = None
        if active:
            self.active_text_style_label = self.sender()
        self.active_text_style_label_changed.emit()

    def clearStyles(self):
        if self.isEmpty():
            return
        self._clear_styles()
        text_styles.clear()
        save_text_styles()
        self.resizeToContent()

    def removeStyleLabel(self, w: TextStyleLabel):
        for i, item in enumerate(self.flayout._items):
            if item.widget() is w:
                if w is self.active_text_style_label:
                    w.setActive(False)
                    self.active_text_style_label = None
                    self.active_text_style_label_changed.emit()
                self.flayout.takeAt(i)
                self.flayout.update()
                self._sync_shortcuts()
                text_styles.pop(i)
                save_text_styles()
                w.deleteLater()
                self.resizeToContent()
                break
        
    def initStyles(self, styles: List[FontFormat]):
        assert self.isEmpty()
        for style in styles:
            self._add_style_label(style)
        self._sync_shortcuts()
        self.resizeToContent()

    def setStyles(self, styles: List[FontFormat], save_styles = False):
        self._clear_styles()
        for style in styles:
            self._add_style_label(style)
        
        self._sync_shortcuts()
        self.resizeToContent()
        if save_styles:
            save_text_styles()

    def _style_label_at(self, global_pos: QPoint) -> Optional[TextStyleLabel]:
        for index in range(self.count()):
            label = self.flayout.itemAt(index).widget()
            if label.rect().contains(label.mapFromGlobal(global_pos)):
                return label
        return None

    def contextMenuEvent(self, e: QContextMenuEvent):
        menu = QMenu(self)
        handlers = {}
        label = self._style_label_at(e.globalPos())
        if label is not None:
            apply_act = menu.addAction(self.tr('Apply to selected text boxes'))
            apply_act.setEnabled(self._has_selected_text())
            handlers[apply_act] = label.apply
            default_act = menu.addAction(self.tr('Use as default for new text'))
            default_act.setCheckable(True)
            default_act.setChecked(label.active)
            handlers[default_act] = label.toggle_active
            menu.addSeparator()
            handlers[menu.addAction(self.tr('Update from current format'))] = label.update_style
            handlers[menu.addAction(self.tr('Rename'))] = lambda: label.startEdit(select_all=True)
            handlers[menu.addAction(self.tr('Delete Style'))] = lambda: self.removeStyleLabel(label)
            menu.addSeparator()
        handlers[menu.addAction(self.tr('New Text Style'))] = self.on_newbtn_clicked
        handlers[menu.addAction(self.tr('Remove all'))] = self.on_clearbtn_clicked
        menu.addSeparator()
        handlers[menu.addAction(self.tr('Import Text Styles'))] = self.import_style.emit
        handlers[menu.addAction(self.tr('Export Text Styles'))] = self.export_style.emit
        try:
            handler = handlers.get(menu.exec_(e.globalPos()))
        finally:
            menu.deleteLater()
        if handler is not None:
            handler()
