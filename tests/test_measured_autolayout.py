import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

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
