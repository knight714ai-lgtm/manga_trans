import os
import unittest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from qtpy.QtGui import QTextCursor
from qtpy.QtWidgets import QApplication

from ballontranslator.ui.text_engine.annotations import apply_text_combine_upright
from ballontranslator.ui.text_engine.item import TextBlkItem
from ballontranslator.utils.textblock import TextBlock


class VerticalPunctuationWrapTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def _item(self, text: str, fitting: int) -> TextBlkItem:
        """Create an item just tall enough for its first ``fitting`` characters."""
        item = TextBlkItem(TextBlock(
            xyxy=[0, 0, 400, 3000], _bounding_rect=[0, 0, 400, 3000],
            translation=text, text_layout_version=1,
            fontformat={'font_size': 30, 'vertical': True},
        ), 0)
        self.addCleanup(item.deleteLater)
        layout = item.layout
        cells = layout.line_spaces_lst[0]
        height = cells[fitting - 1][2][-1] - cells[0][2][0]
        padding = layout.max_height - layout.available_height
        item.set_size(400, height + padding + 1, set_layout_maxsize=True)
        return item

    def _columns(self, item: TextBlkItem) -> list[str]:
        columns = []
        block = item.document().firstBlock()
        while block.isValid():
            text, layout, last_x = block.text(), block.layout(), None
            for number in range(layout.lineCount()):
                line = layout.lineAt(number)
                part = text[line.textStart():line.textStart() + line.textLength()]
                if last_x is None or abs(line.x() - last_x) > .5:
                    columns.append(part)
                else:
                    columns[-1] += part
                last_x = line.x()
            block = block.next()
        return columns

    def test_marks_do_not_open_a_column(self) -> None:
        for mark in '。，、！？」』）…—～.!?':
            with self.subTest(mark=mark):
                item = self._item('一二三四' + mark, 4)
                self.assertEqual(self._columns(item), ['一二三', '四' + mark])
                self.assertEqual(item.toPlainText(), '一二三四' + mark)

    def test_consecutive_marks_and_opening_brackets_stay_attached(self) -> None:
        self.assertEqual(
            self._columns(self._item('一二三四」。五', 4)), ['一二三', '四」。五'],
        )
        self.assertEqual(
            self._columns(self._item('一二「四。五', 4)), ['一二', '「四。五'],
        )

    def test_every_affected_column_and_paragraph_is_adjusted(self) -> None:
        item = self._item('一二三四，五六七。八\n一二三四。', 4)
        self.assertEqual(
            self._columns(item),
            ['一二三', '四，五六', '七。八', '一二三', '四。'],
        )
        layout = item.layout
        for records in (
            layout.y_offset_lst, layout.line_spaces_lst, layout.per_char_records,
            layout.text_combine_ranges, layout._ruby_metrics,
        ):
            self.assertEqual(len(records), item.document().blockCount())

    def test_unaffected_or_unfixable_columns_keep_their_breaks(self) -> None:
        self.assertEqual(
            self._columns(self._item('一二三四五六', 4)), ['一二三四', '五六'],
        )
        self.assertEqual(self._columns(self._item('一二。', 1)), ['一', '二', '。'])
        # A run that cannot follow the moved character must not add a column.
        self.assertEqual(
            self._columns(self._item('一二三————', 3)), ['一二三', '————'],
        )

    def test_combined_run_moves_as_one_cell(self) -> None:
        item = self._item('一二三12。', 4)
        cursor = QTextCursor(item.document())
        cursor.setPosition(3)
        cursor.setPosition(5, QTextCursor.MoveMode.KeepAnchor)
        apply_text_combine_upright(cursor, True)
        item.refreshVerticalLayout()
        self.assertEqual(self._columns(item), ['一二三', '12。'])

    def test_squeezing_and_resizing_are_stable(self) -> None:
        item = self._item('一二三四。', 4)
        item.squeezeBoundingRect()
        self.assertEqual(self._columns(item), ['一二三', '四。'])
        item.set_size(400, 3000, set_layout_maxsize=True)
        self.assertEqual(self._columns(item), ['一二三四。'])


if __name__ == '__main__':
    unittest.main()
