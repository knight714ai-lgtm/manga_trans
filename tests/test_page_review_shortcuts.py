import os
import unittest
from types import MethodType, SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import numpy as np
from qtpy.QtCore import QCoreApplication, QEvent, QPoint, QPointF, Qt
from qtpy.QtGui import QContextMenuEvent, QPalette, QWheelEvent
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QApplication, QMainWindow, QMenu

from ballontranslator.ui import mainwindow
from ballontranslator.ui.canvas import Canvas
from ballontranslator.ui.mainwindow import MainWindow, PageListView
from ballontranslator.ui.misc import pixmap2ndarray
from ballontranslator.ui.text_engine.item import TextBlkItem
from ballontranslator.utils.config import ProgramConfig, pcfg
from ballontranslator.utils.proj_imgtrans import ProjImgTrans
from ballontranslator.utils.textblock import TextBlock


class OriginalPreviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        for name, value in (('original_transparency', 0.25), ('mask_transparency', 0.5)):
            config_patch = patch.object(pcfg, name, value)
            config_patch.start()
            self.addCleanup(config_patch.stop)
        project = ProjImgTrans()
        project.img_array = np.full((120, 120, 3), 230, np.uint8)
        project.inpainted_array = np.full((120, 120, 3), 90, np.uint8)
        project.mask_array = np.full((120, 120), 255, np.uint8)
        self.canvas = Canvas()
        self.canvas.imgtrans_proj = project
        self.canvas.updateCanvas()
        self.item = TextBlkItem(TextBlock(
            [10, 5, 110, 50], _bounding_rect=[10, 5, 100, 45], translation='Text',
        ), 0)
        self.canvas.attach_text_item(self.item)

    def tearDown(self) -> None:
        self.item.geometry_controller.release_render_resources()
        self.canvas.gv.deleteLater()
        self.canvas.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.app.processEvents()

    def background(self) -> np.ndarray:
        return pixmap2ndarray(self.canvas.inpaintLayer.pixmap(), keep_alpha=False)

    def test_preview_shows_source_and_restores_review_opacity(self) -> None:
        self.canvas.setEditingLayerOpacityBySlider(40)
        edited = self.background()
        self.canvas.set_original_preview(True)
        self.assertTrue(np.all(self.background() == 230))
        self.assertEqual(self.canvas.textLayer.opacity(), 0)
        self.assertEqual(pcfg.original_transparency, 0.25)
        self.canvas.set_original_preview(False)
        np.testing.assert_array_equal(self.background(), edited)
        self.assertEqual(self.canvas.textLayer.opacity(), 0.4)
        self.assertEqual(self.canvas.drawingLayer.opacity(), 0.4)

    def test_export_is_unchanged_while_previewing(self) -> None:
        expected = pixmap2ndarray(self.canvas.render_result_img())
        self.canvas.set_original_preview(True)
        np.testing.assert_array_equal(
            pixmap2ndarray(self.canvas.render_result_img()), expected,
        )
        self.assertTrue(self.canvas.original_preview)

    def test_page_mode_and_slider_changes_end_preview(self) -> None:
        for change in (
            self.canvas.updateCanvas,
            lambda: self.canvas.setPaintMode(True),
            lambda: self.canvas.setOriginalTransparencyBySlider(25),
            lambda: self.canvas.setEditingLayerOpacityBySlider(100),
        ):
            self.canvas.set_original_preview(True)
            change()
            self.assertFalse(self.canvas.original_preview)
            self.assertEqual(self.canvas.textLayer.opacity(), 1)

    def test_preview_is_refused_without_a_page(self) -> None:
        self.canvas.imgtrans_proj = ProjImgTrans()
        self.canvas.set_original_preview(True)
        self.assertFalse(self.canvas.original_preview)
        self.assertEqual(self.canvas.textLayer.opacity(), 1)


class PageViewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.canvas = Canvas()
        self.view = self.canvas.gv
        self.view.resize(500, 400)
        self.view.show()
        self.open_page(300, 900)
        self.turns = []
        self.view.page_turn_requested.connect(self.turns.append)

    def tearDown(self) -> None:
        self.view.deleteLater()
        self.canvas.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def open_page(self, width: int, height: int) -> None:
        project = ProjImgTrans()
        project.img_array = np.full((height, width, 3), 230, np.uint8)
        project.inpainted_array = project.img_array
        self.canvas.imgtrans_proj = project
        self.canvas.updateCanvas()
        self.canvas.fit_page_height()
        self.app.processEvents()

    def wheel(self, delta: int, modifiers=Qt.KeyboardModifier.NoModifier) -> None:
        pos = QPointF(50, 50)
        self.app.sendEvent(self.view.viewport(), QWheelEvent(
            pos, pos, QPoint(), QPoint(0, delta), Qt.MouseButton.NoButton, modifiers,
            Qt.ScrollPhase.NoScrollPhase, False,
        ))

    def assert_fits(self, height: int) -> None:
        shown = self.canvas.scale_factor * height
        self.assertAlmostEqual(shown, self.view.maximumViewportSize().height(), delta=1)
        self.assertEqual(self.view.verticalScrollBar().maximum(), 0)

    def test_pages_open_at_view_height_and_follow_it_until_zoomed(self) -> None:
        self.assert_fits(900)
        self.view.resize(700, 610)
        self.app.processEvents()
        self.assert_fits(900)
        self.canvas.scaleUp()
        zoomed = self.canvas.scale_factor
        self.view.resize(500, 400)
        self.app.processEvents()
        self.assertEqual(self.canvas.scale_factor, zoomed)
        for size in ((300, 200), (2000, 1500)):
            self.open_page(*size)
            self.assert_fits(size[1])

    def test_wheel_turns_pages_only_when_the_page_height_is_visible(self) -> None:
        for delta, expected in (
            (-120, [1]), (120, [1, -1]),
            # Touchpad fractions add up; changing direction starts over.
            (-60, [1, -1]), (60, [1, -1]), (-60, [1, -1]), (-60, [1, -1, 1]),
        ):
            self.wheel(delta)
            self.app.processEvents()
            self.assertEqual(self.turns, expected)
        self.wheel(120, Qt.KeyboardModifier.ControlModifier)
        self.wheel(120, Qt.KeyboardModifier.ControlModifier)
        before = self.view.verticalScrollBar().value()
        self.wheel(-120)
        self.app.processEvents()
        self.assertGreater(self.view.verticalScrollBar().value(), before)
        self.assertEqual(self.turns, [1, -1, 1])

    def test_wheel_steps_queued_during_a_page_load_become_one_turn(self) -> None:
        for _ in range(4):
            self.wheel(-120)
        self.app.processEvents()
        self.assertEqual(self.turns, [4])

    def test_mouse_side_buttons_turn_pages(self) -> None:
        QTest.mouseClick(self.view.viewport(), Qt.MouseButton.ForwardButton)
        QTest.mouseClick(self.view.viewport(), Qt.MouseButton.BackButton)
        QTest.mouseDClick(self.view.viewport(), Qt.MouseButton.BackButton)
        self.assertEqual(self.turns[:2], [1, -1])
        self.assertEqual(set(self.turns[2:]), {-1})

    def test_page_list_is_shown_by_default(self) -> None:
        self.assertTrue(ProgramConfig().show_page_list)


class PageActionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.pages = PageListView()
        self.addCleanup(self.pages.deleteLater)
        self.pages.addItems(['1.png', '2.png', '3.png'])
        self.pages.setCurrentRow(1)
        self.owner = SimpleNamespace(
            pageList=self.pages,
            canvas=SimpleNamespace(gv=self.pages),
            imgtrans_proj=SimpleNamespace(
                current_img='2.png', pages={'1.png': [], '2.png': [object()]},
            ),
            module_manager=Mock(pipelineRunning=Mock(return_value=False)),
            on_run_imgtrans=Mock(),
            _confirm_rerun_page=Mock(return_value=True),
            tr=lambda text: text,
        )

    def test_page_turn_announces_only_wrapping(self) -> None:
        with patch.object(mainwindow.QToolTip, 'showText') as hint:
            MainWindow._turn_page(self.owner, 1)
            self.assertEqual(self.pages.currentRow(), 2)
            hint.assert_not_called()
            MainWindow._turn_page(self.owner, 1)
            self.assertEqual(self.pages.currentRow(), 0)
            MainWindow._turn_page(self.owner, -1)
            self.assertEqual(self.pages.currentRow(), 2)
            self.assertEqual(hint.call_count, 2)

    def test_mouse_page_turns_stop_at_the_ends_and_while_typing(self) -> None:
        self.owner._turn_page = MethodType(MainWindow._turn_page, self.owner)
        self.owner.canvas.editing_textblkitem = object()
        MainWindow.on_canvas_page_turn(self.owner, 1)
        self.assertEqual(self.pages.currentRow(), 1)
        self.owner.canvas.editing_textblkitem = None
        for step, expected in ((1, 2), (1, 2), (-1, 1), (-1, 0), (-1, 0), (5, 2)):
            MainWindow.on_canvas_page_turn(self.owner, step)
            self.assertEqual(self.pages.currentRow(), expected)

    def test_rerun_targets_only_the_current_page_after_confirmation(self) -> None:
        self.owner._confirm_rerun_page.return_value = False
        MainWindow.on_rerun_page(self.owner)
        self.owner.on_run_imgtrans.assert_not_called()
        self.owner._confirm_rerun_page.return_value = True
        MainWindow.on_rerun_page(self.owner)
        self.owner.on_run_imgtrans.assert_called_once_with(pages_to_process=['2.png'])

    def test_rerun_skips_confirmation_for_an_empty_page(self) -> None:
        self.owner.imgtrans_proj.current_img = '1.png'
        MainWindow.on_rerun_page(self.owner)
        self.owner._confirm_rerun_page.assert_not_called()
        self.owner.on_run_imgtrans.assert_called_once_with(pages_to_process=['1.png'])

    def test_rerun_is_ignored_without_a_page_or_during_a_run(self) -> None:
        self.owner.module_manager.pipelineRunning.return_value = True
        MainWindow.on_rerun_page(self.owner)
        self.owner.module_manager.pipelineRunning.return_value = False
        self.owner.imgtrans_proj.current_img = None
        MainWindow.on_rerun_page(self.owner)
        self.owner._confirm_rerun_page.assert_not_called()
        self.owner.on_run_imgtrans.assert_not_called()

    def test_block_shortcuts_need_text_mode_without_live_editing(self) -> None:
        owner = SimpleNamespace(
            centralStackWidget=Mock(currentIndex=Mock(return_value=0)),
            canvas=Mock(textEditMode=Mock(return_value=True), editing_textblkitem=None),
            on_run_blktrans=Mock(),
            sender=lambda: Mock(property=Mock(return_value=0)),
        )
        owner._can_run_selected_blocks = MethodType(
            MainWindow._can_run_selected_blocks, owner,
        )
        MainWindow.shortcutRunBlktrans(owner)
        owner.on_run_blktrans.assert_called_once_with(0)
        MainWindow.shortcutAutoLayout(owner)
        owner.canvas.layout_textblks.emit.assert_called_once_with()
        owner.canvas.editing_textblkitem = object()
        MainWindow.shortcutRunBlktrans(owner)
        MainWindow.shortcutAutoLayout(owner)
        owner.canvas.editing_textblkitem = None
        owner.canvas.textEditMode.return_value = False
        MainWindow.shortcutRunBlktrans(owner)
        self.assertEqual(owner.on_run_blktrans.call_count, 1)
        self.assertEqual(owner.canvas.layout_textblks.emit.call_count, 1)

    def test_translating_blocks_without_source_keeps_their_translation(self) -> None:
        sources = ['原文', ' \n']
        items = [
            SimpleNamespace(idx=idx, blk=TextBlock(text=['stale'], translation=f'old {idx}'))
            for idx in range(2)
        ]
        owner = SimpleNamespace(
            imgtrans_proj=SimpleNamespace(img_array=object(), current_img='1.png'),
            global_search_widget=Mock(),
            st_manager=SimpleNamespace(pairwidget_list=[
                SimpleNamespace(e_source=Mock(toPlainText=Mock(return_value=text)))
                for text in sources
            ]),
            module_manager=Mock(),
            tr=lambda text: text,
        )
        run = owner.module_manager.runBlktransPipeline
        with patch.object(mainwindow, 'create_info_dialog') as notice:
            self.assertFalse(MainWindow.translateBlkitemList(owner, items[1:], -1))
            run.assert_not_called()
            notice.assert_called_once()

            self.assertTrue(MainWindow.translateBlkitemList(owner, items, -1))
            run.assert_called_once_with([items[0].blk], -1, [0], page_key='1.png')
            self.assertEqual(notice.call_count, 2)

            # OCR modes read the missing text, so they keep every block.
            run.reset_mock()
            self.assertTrue(MainWindow.translateBlkitemList(owner, items, 1))
            run.assert_called_once_with(
                [item.blk for item in items], 1, [0, 1], page_key='1.png',
            )
            self.assertEqual(notice.call_count, 2)
        self.assertEqual(items[1].blk.translation, 'old 1')

    def test_missing_text_action_translates_blank_and_echoed_blocks(self) -> None:
        def pair(source: str, translation: str) -> SimpleNamespace:
            return SimpleNamespace(
                e_source=Mock(toPlainText=Mock(return_value=source)),
                e_trans=Mock(toPlainText=Mock(return_value=translation)),
            )

        items = [object() for _ in range(5)]
        owner = SimpleNamespace(
            imgtrans_proj=SimpleNamespace(img_array=object()),
            st_manager=SimpleNamespace(
                textblk_item_list=items,
                pairwidget_list=[
                    pair('行くよ', '走囉'), pair('行くよ', ' '), pair('', ''),
                    pair('行くよ', '行くよ'), pair('大丈夫', '大丈夫'),
                ],
            ),
            translateBlkitemList=Mock(),
            tr=lambda text: text,
        )
        with patch.object(mainwindow, 'create_info_dialog') as notice, \
                patch.object(pcfg.module, 'translate_target', '繁體中文'):
            MainWindow.on_translate_missing(owner)
            owner.translateBlkitemList.assert_called_once_with([items[1], items[3]], -1)
            notice.assert_not_called()
            for index in (1, 3):
                owner.st_manager.pairwidget_list[index] = pair('行くよ', '走囉')
            MainWindow.on_translate_missing(owner)
            owner.translateBlkitemList.assert_called_once()
            notice.assert_called_once()


class PageListMenuTests(unittest.TestCase):
    def test_context_menu_follows_the_window_theme(self) -> None:
        app = QApplication.instance() or QApplication([])
        window = QMainWindow()
        self.addCleanup(window.deleteLater)
        window.setStyleSheet('QMenu { color: #123456; }')
        page_list = PageListView()
        window.setCentralWidget(page_list)
        colors = []

        def inspect_menu(menu: QMenu, _position: QPoint) -> None:
            menu.ensurePolished()
            colors.append(menu.palette().color(QPalette.ColorRole.WindowText).name())

        with patch.object(QMenu, 'exec_', inspect_menu):
            page_list.contextMenuEvent(QContextMenuEvent(
                QContextMenuEvent.Reason.Mouse, QPoint(5, 5), QPoint(5, 5),
            ))
        self.assertEqual(colors, ['#123456'])
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        app.processEvents()
        self.assertEqual(page_list.findChildren(QMenu), [])


if __name__ == '__main__':
    unittest.main()
