import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import cv2
import numpy as np
from qtpy.QtCore import QCoreApplication, QEvent
from qtpy.QtWidgets import QApplication

from ballontranslator.ui.text_engine.editing.manager import (
    SceneTextManager,
    uses_measured_layout,
)
from ballontranslator.ui.text_engine.item import TextBlkItem
from ballontranslator.utils.config import ProgramConfig, pcfg
from ballontranslator.utils.fontformat import FontFormat
from ballontranslator.utils.imgproc_utils import centered_bubble_frames
from ballontranslator.utils.textblock import TextBlock


class MeasuredAutoLayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def tearDown(self) -> None:
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    @staticmethod
    def _ctd_vertical_item(text: str, *, font_size: float = 36.0) -> TextBlkItem:
        block = TextBlock(
            [10, 20, 170, 220],
            _bounding_rect=[10, 20, 160, 200],
            translation=text,
            det_model='ctd',
            bubble_layout=False,
            fontformat=FontFormat(
                font_family='Arial',
                font_size=font_size,
                vertical=True,
                alignment=1,
            ),
            text_layout_version=1,
        )
        item = TextBlkItem(block, 0)
        return item

    def test_config_defaults_and_legacy_load_keep_measured_fit_disabled(self) -> None:
        self.assertFalse(ProgramConfig().let_autolayout_measured_fit)
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = os.path.join(tmpdir, 'config.json')
            with open(cfg_path, 'w', encoding='utf-8') as f:
                json.dump({'let_autolayout_flag': True}, f)
            loaded = ProgramConfig.load(cfg_path)
        self.assertFalse(loaded.let_autolayout_measured_fit)

    def test_ctd_vertical_block_only_scales_when_measured_fit_enabled(self) -> None:
        long_text = '這是一段非常長的中文直排測試譯文用來確認字級會被縮小放進框內。' * 2
        manager = SimpleNamespace(
            imgtrans_proj=SimpleNamespace(img_array=np.zeros((300, 300, 3), dtype=np.uint8)),
            auto_textlayout_flag=True,
        )

        # Disabled (default): ctd vertical block is skipped by legacy layout.
        item_off = self._ctd_vertical_item(long_text, font_size=36.0)
        self.addCleanup(item_off.deleteLater)
        size_before = item_off.layout.max_font_size(to_px=True)
        with patch.object(pcfg, 'let_autolayout_measured_fit', False), \
                patch.object(pcfg, 'let_fntsize_flag', 0):
            self.assertFalse(uses_measured_layout(item_off))
            rst = SceneTextManager.layout_textblk(
                manager, item_off, bounding_rect=[10, 20, 160, 200],
            )
        self.assertIsNone(rst)
        self.assertEqual(item_off.layout.max_font_size(to_px=True), size_before)

        # Enabled with auto font size: ctd vertical block uses measured fit and shrinks.
        item_on = self._ctd_vertical_item(long_text, font_size=36.0)
        self.addCleanup(item_on.deleteLater)
        with patch.object(pcfg, 'let_autolayout_measured_fit', True), \
                patch.object(pcfg, 'let_fntsize_flag', 0):
            self.assertTrue(uses_measured_layout(item_on))
            rst = SceneTextManager.layout_textblk(
                manager, item_on, bounding_rect=[10, 20, 160, 200],
            )
        self.assertTrue(rst)
        self.assertLess(item_on.layout.max_font_size(to_px=True), size_before)
        self.assertFalse(item_on.layout.flow_overflow)

        # Enabled with fixed font size (let_fntsize_flag == 1): keeps configured size.
        item_fixed = self._ctd_vertical_item(long_text, font_size=36.0)
        self.addCleanup(item_fixed.deleteLater)
        with patch.object(pcfg, 'let_autolayout_measured_fit', True), \
                patch.object(pcfg, 'let_fntsize_flag', 1):
            rst = SceneTextManager.layout_textblk(
                manager, item_fixed, bounding_rect=[10, 20, 160, 200],
            )
        self.assertTrue(rst)
        self.assertAlmostEqual(item_fixed.layout.max_font_size(to_px=True), 36.0, delta=0.5)

    @staticmethod
    def _bubble_page(*, closed: bool = True, bubble: bool = True) -> np.ndarray:
        page = np.full((500, 400, 3), 255, dtype=np.uint8)
        if bubble:
            cv2.ellipse(page, (200, 250), (110, 150), 0, 0, 360 if closed else 250, (0, 0, 0), 4)
        page[200:300, 185:215:6] = 0
        return page

    def _layout_in_page(self, page: np.ndarray, text: str, placed: tuple = (), **kwargs) -> TextBlkItem:
        rect = [180, 195, 40, 110]
        block = TextBlock(
            [180, 195, 220, 305], lines=[[[180, 195], [220, 195], [220, 305], [180, 305]]],
            translation=text, det_model='ctd', text_layout_version=1,
            fontformat=FontFormat(font_family='Arial', font_size=40, vertical=True, alignment=1),
        )
        for name, value in kwargs.pop('block', {}).items():
            setattr(block, name, value)
        item = TextBlkItem(block, 0)
        self.addCleanup(item.deleteLater)
        manager = SimpleNamespace(
            imgtrans_proj=SimpleNamespace(img_array=page), textblk_item_list=[*placed, item],
        )
        with patch.object(pcfg, 'let_autolayout_measured_fit', True), \
                patch.object(pcfg, 'let_fntsize_flag', 0):
            SceneTextManager.layout_textblk(
                manager, item, bounding_rect=rect, **{'use_bubble_frame': True, **kwargs})
        return item

    def test_shrunk_text_grows_into_its_closed_bubble(self) -> None:
        def size(item: TextBlkItem) -> float:
            return item.layout.max_font_size(to_px=True)

        page = self._bubble_page()
        short = self._layout_in_page(page, '現在的我')
        self.assertAlmostEqual(size(short), 40, delta=.5)
        long = self._layout_in_page(page, '還要二十分鐘左右的樣子')
        self.assertGreater(size(long), 30)
        for item in (short, long):
            rect = item.absBoundingRect(qrect=True)
            self.assertFalse(item.layout.flow_overflow)
            self.assertAlmostEqual(rect.center().x(), 200, delta=2)
            self.assertAlmostEqual(rect.center().y(), 250, delta=2)
            for x in (rect.left(), rect.right()):
                for y in (rect.top(), rect.bottom()):
                    self.assertLess(((x - 200) / 110) ** 2 + ((y - 250) / 150) ** 2, 1)
        # Text that already fits keeps the size chosen from the source box.
        self.assertGreaterEqual(size(self._layout_in_page(page, '嗯')), 36)

    def test_text_without_a_usable_bubble_keeps_the_source_box(self) -> None:
        for name, page, kwargs in (
            ('free text', self._bubble_page(bubble=False), {}),
            ('open outline', self._bubble_page(closed=False), {}),
            ('saved frame', self._bubble_page(), {'use_bubble_frame': False}),
            ('rotated', self._bubble_page(), {'block': {'angle': 10}}),
            ('koharu', self._bubble_page(), {'block': {'det_model': 'koharu'}}),
        ):
            with self.subTest(name):
                item = self._layout_in_page(page, '現在的我', **kwargs)
                self.assertLess(item.layout.max_font_size(to_px=True), 30)

    def test_growing_text_avoids_text_already_placed_in_the_bubble(self) -> None:
        page = self._bubble_page()
        other = SimpleNamespace(absBoundingRect=lambda: [180, 150, 40, 40])
        item = self._layout_in_page(page, '現在的我', placed=(other,))
        self.assertGreaterEqual(item.absBoundingRect(qrect=True).top(), 190)

    def test_bubble_frames_handle_writing_modes_and_bad_boxes(self) -> None:
        page = np.full((400, 500, 3), 40, dtype=np.uint8)
        cv2.ellipse(page, (250, 200), (150, 110), 0, 0, 360, (255, 255, 255), -1)
        frames = centered_bubble_frames(page, [195, 180, 110, 40], 40, 1.2, 1, False)
        self.assertGreater(len(frames), 1)
        self.assertGreater(frames[0][2], 200)
        self.assertGreater(frames[1][3], frames[0][3])
        self.assertLess(frames[1][2], frames[0][2])
        for rect, size in (([195, 180, 0, 40], 40), ([900, 900, 40, 40], 40), ([195, 180, 40, 40], 0)):
            self.assertEqual(centered_bubble_frames(page, rect, size, 1.2, 1, False), [])

    def test_manual_auto_layout_selection_includes_vertical_ctd_only_when_enabled(self) -> None:
        item = self._ctd_vertical_item('測試文字', font_size=24.0)
        self.addCleanup(item.deleteLater)
        fake_manager = SimpleNamespace(
            formatpanel=SimpleNamespace(resolve_text_transform_edits_for_history_change=Mock()),
            canvas=SimpleNamespace(
                selected_text_items=Mock(return_value=[item]),
                push_undo_command=Mock(),
            ),
            pairwidget_list=[SimpleNamespace(e_trans=Mock())],
            layout_textblk=Mock(return_value=True),
        )
        with patch.object(pcfg, 'let_autolayout_measured_fit', False):
            SceneTextManager.onAutoLayoutTextblks(fake_manager)
        fake_manager.canvas.push_undo_command.assert_not_called()

        with patch.object(pcfg, 'let_autolayout_measured_fit', True), \
                patch('ballontranslator.ui.text_engine.editing.manager.AutoLayoutCommand') as cmd_cls:
            SceneTextManager.onAutoLayoutTextblks(fake_manager)
        cmd_cls.assert_called_once()
        fake_manager.canvas.push_undo_command.assert_called_once()


if __name__ == '__main__':
    unittest.main()
