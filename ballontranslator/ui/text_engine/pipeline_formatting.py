"""Final text-document formatting at page and project boundaries."""

import threading
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from qtpy import QT6
from qtpy.QtCore import QThread, Signal
from qtpy.QtGui import (
    QColor,
    QFont,
    QTextCharFormat,
    QTextCursor,
    QTextDocument,
)

from ballontranslator.utils.config import AutoTateChuYokoConfig
from ballontranslator.utils.fontformat import font_weight_to_qt
from ballontranslator.utils.imgproc_utils import enlarge_window
from ballontranslator.utils.message import create_error_dialog
from ballontranslator.utils.text_effects import (
    SolidPaint,
    primary_stroke,
    with_primary_stroke,
)
from ballontranslator.utils.textblock import TextBlock
from ballontranslator.utils.textblock_mask import text_background_color
from .font_family import qfont_with_family
from .annotations import (
    apply_auto_text_combine_upright,
    apply_letter_spacing,
    apply_line_spacing,
    load_rich_text_html,
    to_rich_text_html,
)


def _load_text_block_document(block: TextBlock) -> QTextDocument:
    """Build a formatting document without constructing a scene item."""
    document = QTextDocument()
    font_format = block.fontformat
    font = qfont_with_family(
        document.defaultFont(),
        font_format.font_family,
    )
    font.setPointSizeF(font_format.size_pt)
    font.setWeight(QFont.Weight(font_weight_to_qt(
        font_format.font_weight,
        qt6=QT6,
    )))
    font.setItalic(font_format.italic)
    font.setUnderline(font_format.underline)
    document.setDefaultFont(font)

    if block.rich_text:
        load_rich_text_html(
            document,
            block.rich_text,
            letter_spacing_fallback=font_format.letter_spacing,
            vertical=font_format.vertical,
        )
        return document

    document.setPlainText(block.translation)
    cursor = QTextCursor(document)
    cursor.select(QTextCursor.SelectionType.Document)
    char_format = QTextCharFormat()
    char_format.setFont(font)
    char_format.setForeground(QColor(*font_format.foreground_color()))
    cursor.mergeCharFormat(char_format)
    cursor.mergeBlockCharFormat(char_format)
    apply_letter_spacing(
        cursor,
        font_format.letter_spacing,
        vertical=font_format.vertical,
    )
    apply_line_spacing(
        cursor,
        font_format.line_spacing,
        font_format.line_spacing_type,
    )
    return document


def apply_pipeline_font_size(block: TextBlock) -> None:
    """Apply an explicit pipeline size to saved ranges as well as block defaults."""
    if not block.rich_text:
        return
    document = _load_text_block_document(block)
    cursor = QTextCursor(document)
    cursor.select(QTextCursor.SelectionType.Document)
    char_format = QTextCharFormat()
    char_format.setFontPointSize(block.fontformat.size_pt)
    cursor.mergeCharFormat(char_format)
    cursor.mergeBlockCharFormat(char_format)
    block.rich_text = to_rich_text_html(
        document,
        line_spacing_fallback=block.fontformat.line_spacing,
        line_spacing_type_fallback=block.fontformat.line_spacing_type,
    )


# Same width as the bundled outlined text styles.
ARTWORK_OUTLINE_WIDTH = 0.2
MIN_TEXT_CONTRAST = 90


def _brightness(color: Sequence[float]) -> float:
    """Return the perceived brightness of an RGB color, from 0 to 255."""
    return float(np.dot(np.asarray(color)[:3], (0.299, 0.587, 0.114)))


def outline_text_on_artwork(
    blocks: Sequence[TextBlock],
    img: np.ndarray,
    mask: np.ndarray,
) -> int:
    """Outline text that was written on artwork and return how many changed.

    Text on a plain area, such as a balloon, stays as it is unless its color is
    too close to that area to be read. Outlines that are already set are kept.
    """
    changed = 0
    img_h, img_w = img.shape[:2]
    for block in blocks:
        stroke = primary_stroke(block.fontformat.text_effects)
        if stroke is not None and not stroke.is_neutral():
            continue
        x1, y1, x2, y2 = enlarge_window(block.xyxy, img_w, img_h, ratio=1.7)
        text_mask = mask[y1:y2, x1:x2]
        if not text_mask.any():
            continue
        background = text_background_color(
            img[y1:y2, x1:x2, :3],
            text_mask,
            block.detected_font_size,
        )
        brightness = _brightness(block.fontformat.foreground_color())
        if (
            background is not None
            and abs(_brightness(background) - brightness) >= MIN_TEXT_CONTRAST
        ):
            continue
        block.fontformat.text_effects = with_primary_stroke(
            block.fontformat.text_effects,
            enabled=True,
            opacity=1.0,
            width=ARTWORK_OUTLINE_WIDTH,
            paint=SolidPaint((255, 255, 255) if brightness < 128 else (0, 0, 0)),
            position='outside',
        )
        changed += 1
    return changed


def apply_auto_tate_chu_yoko(
    blocks: Sequence[TextBlock],
    settings: AutoTateChuYokoConfig,
) -> int:
    """Replace automatic Tate-chu-yoko on finalized text blocks.

    Horizontal blocks have existing Tate-chu-yoko removed but receive no new
    runs. Return the number of blocks whose persisted rich text changed.

    >>> settings = AutoTateChuYokoConfig(enabled=True, max_length=2)
    >>> block = TextBlock(translation='12')
    >>> block.vertical = True
    >>> apply_auto_tate_chu_yoko([block], settings)
    1
    """
    if not settings.enabled:
        return 0
    allowed_characters = settings.allowed_characters()
    no_characters: frozenset[str] = frozenset()
    changed = 0
    for block in blocks:
        if not block.rich_text and not block.translation:
            continue
        if (
            not block.rich_text
            and (
                not block.vertical
                or not allowed_characters
                or not any(
                    character in allowed_characters
                    for character in block.translation
                )
            )
        ):
            continue
        document = _load_text_block_document(block)
        block_allowed_characters = (
            allowed_characters if block.vertical else no_characters
        )
        if not apply_auto_text_combine_upright(
            document,
            block_allowed_characters,
            settings.max_length,
        ):
            continue
        block.rich_text = to_rich_text_html(
            document,
            line_spacing_fallback=block.fontformat.line_spacing,
            line_spacing_type_fallback=block.fontformat.line_spacing_type,
        )
        changed += 1
    return changed


class AutoTateChuYokoThread(QThread):
    """Apply automatic Tate-chu-yoko to project documents off the UI thread.

    >>> issubclass(AutoTateChuYokoThread, QThread)
    True
    """

    progress_changed = Signal(int, str)
    processing_finished = Signal(int, object)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._pages: List[Tuple[str, List[TextBlock]]] = []
        self._settings = AutoTateChuYokoConfig()
        self._stop_event = threading.Event()

    def start_processing(
        self,
        pages: Dict[str, List[TextBlock]],
        settings: AutoTateChuYokoConfig,
    ) -> bool:
        if self.isRunning():
            return False
        self._pages = list(pages.items())
        self._settings = settings.copy()
        self._stop_event.clear()
        self.start()
        return True

    def request_stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        changed_blocks: List[TextBlock] = []
        error: Optional[Exception] = None
        try:
            total_pages = len(self._pages)
            for page_index, (page_name, blocks) in enumerate(
                self._pages,
                start=1,
            ):
                for block in blocks:
                    if self._stop_event.is_set():
                        break
                    if apply_auto_tate_chu_yoko(
                        (block,),
                        self._settings,
                    ):
                        changed_blocks.append(block)
                if self._stop_event.is_set():
                    break
                self.progress_changed.emit(
                    round(page_index / total_pages * 100),
                    page_name,
                )
        except Exception as exception:
            error = exception

        self.processing_finished.emit(
            len(changed_blocks),
            tuple(changed_blocks),
        )
        if error is not None:
            create_error_dialog(
                error,
                self.tr('Failed to apply automatic Tate-chu-yoko.'),
                'AutoTateChuYokoApplyFailed',
            )
