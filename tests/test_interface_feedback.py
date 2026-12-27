import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from qtpy.QtCore import QCoreApplication, QEvent, Qt
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QApplication, QMainWindow, QToolButton, QWidget

from ballontranslator.ui.canvas import Canvas
from ballontranslator.ui.empty_canvas_hint import EmptyCanvasHint
from ballontranslator.ui.mainwindow import MainWindow
from ballontranslator.ui.mainwindowbars import BottomBar, LeftBar
from ballontranslator.ui.misc import refresh_themed_icons, set_themed_icon
from ballontranslator.ui.page_list import PageStatus, page_status
from ballontranslator.utils import shared
from ballontranslator.utils.config import RunStatus, pcfg
from ballontranslator.utils.proj_imgtrans import ProjImgTrans
from ballontranslator.utils.textblock import TextBlock


class InterfaceFeedbackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.window = QMainWindow()

    def tearDown(self) -> None:
        self.window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.app.processEvents()

    def test_page_status_tells_missing_translations_from_finished_pages(self) -> None:
        project = ProjImgTrans()
        project.pages = {
            'done.png': [TextBlock(text=['はい'], translation='是')],
            'missing.png': [TextBlock(text=['はい'], translation='')],
            'pending.png': [TextBlock(text=['はい'], translation='')],
            'empty.png': [],
        }
        project._image_info = {
            name: {'finish_code': RunStatus.FIN_ALL} for name in project.pages
        }
        project._image_info['pending.png']['finish_code'] = RunStatus.FIN_DET
        self.assertEqual(
            [page_status(project, name, '') for name in project.pages],
            [PageStatus.DONE, PageStatus.MISSING, PageStatus.PENDING, PageStatus.DONE],
        )
        self.assertIs(page_status(project, 'gone.png', ''), PageStatus.PENDING)

    def test_toast_blocks_the_page_only_when_it_offers_an_action(self) -> None:
        canvas = Canvas()
        self.addCleanup(canvas.deleteLater)
        self.addCleanup(canvas.gv.deleteLater)
        canvas.gv.show()
        transparent = Qt.WidgetAttribute.WA_TransparentForMouseEvents
        canvas.toast.show_message('Saved')
        self.assertTrue(canvas.toast.testAttribute(transparent))
        self.assertTrue(canvas.toast.action_button.isHidden())

        action = Mock()
        canvas.toast.show_message('Finished', 'Open', action)
        self.assertFalse(canvas.toast.testAttribute(transparent))
        QTest.mouseClick(canvas.toast.action_button, Qt.MouseButton.LeftButton)
        action.assert_called_once_with()
        self.assertTrue(canvas.toast.isHidden())

    def test_recent_comic_opens_and_a_missing_one_leaves_the_list(self) -> None:
        with tempfile.TemporaryDirectory() as existing:
            missing = os.path.join(existing, 'gone')
            left_bar = LeftBar(self.window)
            left_bar.initRecentProjMenu([missing, existing])
            opened = Mock()
            left_bar.open_dir.connect(opened)
            canvas = Canvas()
            self.addCleanup(canvas.deleteLater)
            self.addCleanup(canvas.gv.deleteLater)
            hint = EmptyCanvasHint(canvas.gv)
            hint.set_recent(left_bar.recent_proj_list)
            owner = SimpleNamespace(
                leftBar=left_bar, emptyCanvasHint=hint, canvas=canvas,
                tr=lambda text: text,
            )

            MainWindow.on_open_recent_requested(owner, missing)
            opened.assert_not_called()
            self.assertEqual(left_bar.recent_proj_list, [existing])
            self.assertEqual(hint.recent_buttons[0].toolTip(), existing)
            self.assertTrue(hint.recent_buttons[1].isHidden())

            MainWindow.on_open_recent_requested(owner, existing)
            opened.assert_called_once_with(existing)

    def test_bottom_bar_keeps_its_modes_reachable_when_narrow(self) -> None:
        bar = BottomBar(self.window)
        host = QWidget()
        self.addCleanup(host.deleteLater)
        bar.setParent(host)
        host.show()
        bar.show()
        bar.resize(2600, bar.height())
        self.app.processEvents()
        self.assertFalse(bar.zoom_control.isHidden())
        self.assertFalse(bar.trans_selector.caption_label.isHidden())
        bar.resize(bar.minimumSizeHint().width(), bar.height())
        self.app.processEvents()
        self.assertTrue(bar.zoom_control.isHidden())
        self.assertTrue(bar.trans_selector.caption_label.isHidden())
        self.assertFalse(bar.texteditChecker.isHidden())
        self.assertLessEqual(bar.texteditChecker.geometry().right(), bar.width())

    def test_buttons_follow_a_theme_switched_while_running(self) -> None:
        button = QToolButton(self.window)
        with patch.object(pcfg, 'darkmode', False):
            set_themed_icon(button, 'files.svg')
            light = button.icon().pixmap(16, 16).toImage()
        with patch.object(pcfg, 'darkmode', True):
            refresh_themed_icons(self.window)
            self.assertNotEqual(button.icon().pixmap(16, 16).toImage(), light)

    def _finish(self, **manager_state: object) -> str:
        manager = SimpleNamespace(
            imgtrans_thread=SimpleNamespace(
                isStopRequested=lambda: manager_state.get('stopped', False),
            ),
            failed_read_pages=lambda: [],
            failed_translation_pages=lambda: manager_state.get('failed', []),
            failed_inpaint_pages=lambda: [],
            missing_translation_pages=lambda: [],
            unload_all_models=Mock(),
        )
        toast = Mock()
        owner = SimpleNamespace(
            _render_only=manager_state.get('render_only', False),
            backup_blkstyles=[],
            module_manager=manager,
            pageList=Mock(),
            canvas=SimpleNamespace(toast=toast),
            app=Mock(),
            on_open_result_dir=Mock(),
            tr=lambda text: text,
        )
        with patch.object(shared, 'HEADLESS', False), patch.object(
            shared, 'args', SimpleNamespace(
                export_translation_txt=False, export_source_txt=False,
            ),
        ), patch.object(pcfg.module, 'enable_translate', True):
            MainWindow.on_imgtrans_pipeline_finished(owner)
        return toast.show_message.call_args.args[0]

    def test_finished_message_matches_how_the_run_ended(self) -> None:
        finished = self._finish()
        self.assertNotEqual(self._finish(stopped=True), finished)
        self.assertNotEqual(self._finish(failed=['1.png']), finished)
        # Rendering ignores what an earlier model run left on the worker.
        self.assertEqual(self._finish(stopped=True, render_only=True), finished)


if __name__ == '__main__':
    unittest.main()
