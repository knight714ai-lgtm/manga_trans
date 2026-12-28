import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from qtpy.QtCore import QCoreApplication, QEvent, Qt
from qtpy.QtGui import QColor, QImage
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QApplication, QMainWindow, QToolButton, QWidget

from ballontranslator.ui.canvas import Canvas
from ballontranslator.ui.mainwindow import MainWindow
from ballontranslator.ui.mainwindowbars import BottomBar, LeftBar
from ballontranslator.ui.misc import refresh_themed_icons, set_themed_icon
from ballontranslator.ui.page_list import PageStatus, page_status
from ballontranslator.ui.recent_comics_dialog import SUMMARY_ROLE, RecentComicsDialog
from ballontranslator.utils import shared
from ballontranslator.utils.config import RunStatus, pcfg
from ballontranslator.utils.proj_imgtrans import ProjImgTrans, summarize_project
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
        with tempfile.TemporaryDirectory() as folder:
            existing = Path(folder).as_posix()
            missing = f'{existing}/gone'
            recent = [missing, existing]
            left_bar = LeftBar(self.window)
            left_bar.set_recent_projects(recent)
            opened, saved, toast = Mock(), Mock(), Mock()
            left_bar.open_dir.connect(opened)
            left_bar.save_config.connect(saved)
            owner = SimpleNamespace(
                leftBar=left_bar, canvas=SimpleNamespace(toast=toast),
                tr=lambda text: text,
            )

            MainWindow.on_open_recent_requested(owner, missing)
            opened.assert_not_called()
            toast.show_message.assert_called_once()
            saved.assert_called_once()
            self.assertEqual(recent, [existing])

            MainWindow.on_open_recent_requested(owner, existing)
            opened.assert_called_once_with(existing)

    def test_recent_list_keeps_one_entry_per_comic_and_newest_first(self) -> None:
        recent = ['D:/comics/a', 'D:/comics/b']
        left_bar = LeftBar(self.window)
        left_bar.set_recent_projects(recent)
        left_bar.updateRecentProjList('D:/comics/b')
        self.assertEqual(recent, ['D:/comics/b', 'D:/comics/a'])
        for number in range(LeftBar.MAX_RECENT_PROJECTS):
            left_bar.updateRecentProjList(f'D:/comics/{number}')
        self.assertEqual(len(recent), LeftBar.MAX_RECENT_PROJECTS)
        self.assertNotIn('D:/comics/a', recent)

    def test_open_button_goes_straight_to_the_folder_picker(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            left_bar = LeftBar(self.window)
            left_bar.set_recent_projects([])
            opened = Mock()
            left_bar.open_dir.connect(opened)
            with patch(
                'ballontranslator.ui.mainwindowbars.QFileDialog.getExistingDirectory',
                return_value=folder,
            ):
                left_bar.openBtn.click()
            opened.assert_called_once_with(folder)

    def test_switching_comics_saves_the_open_page_first(self) -> None:
        for saved in (True, False):
            owner = Mock()
            owner.imgtrans_proj.is_empty = False
            owner.conditional_save.return_value = saved
            owner._save_before_switching = lambda: MainWindow._save_before_switching(owner)
            with tempfile.TemporaryDirectory() as folder, patch.object(
                pcfg, 'let_textstyle_indep_flag', False,
            ):
                MainWindow.OpenProj(owner, folder)
                owner.conditional_save.assert_called_once_with()
                # A failed save keeps the comic open instead of losing the edits.
                self.assertEqual(owner.openDir.called, saved)

    def test_recent_comics_show_covers_and_progress(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            comic = Path(root) / 'My Comic'
            comic.mkdir()
            for number in (10, 2, 1):
                image = QImage(40, 60, QImage.Format.Format_RGB32)
                image.fill(QColor('red' if number == 1 else 'blue'))
                image.save(str(comic / f'{number}.png'))
            (comic / 'imgtrans_My Comic.json').write_text(json.dumps({
                'pages': {'1.png': [], '2.png': [], '10.png': [{'text': ['a']}]},
                'image_info': {
                    '1.png': {'finish_code': RunStatus.FIN_ALL},
                    '2.png': {'finish_code': RunStatus.FIN_DET},
                },
            }), encoding='utf8')
            files = sorted(os.listdir(comic))
            path, missing = comic.as_posix(), f'{root}/gone'
            dialog = RecentComicsDialog(self.window)
            opened = Mock()
            dialog.open_requested.connect(opened)
            dialog.show_recent([path, missing])
            for _ in range(200):
                if dialog._thread is None:
                    break
                QTest.qWait(10)

            comic_item, missing_item = (dialog.comic_list.item(row) for row in (0, 1))
            summary = comic_item.data(SUMMARY_ROLE)
            self.assertEqual((summary.translated_pages, summary.pages), (2, 3))
            cover = comic_item.data(Qt.ItemDataRole.DecorationRole).toImage()
            self.assertEqual(cover.pixelColor(5, 5).name(), '#ff0000')
            self.assertFalse(missing_item.data(SUMMARY_ROLE).exists)
            # Listing a comic must not create project files in its folder.
            self.assertEqual(sorted(os.listdir(comic)), files)

            QTest.mouseClick(
                dialog.comic_list.viewport(), Qt.MouseButton.LeftButton,
                pos=dialog.comic_list.visualItemRect(comic_item).center(),
            )
            opened.assert_called_once_with(path)
            self.assertFalse(dialog.isVisible())

    def test_damaged_project_file_still_lists_the_comic(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            QImage(4, 4, QImage.Format.Format_RGB32).save(f'{folder}/1.png')
            project = Path(folder) / f'imgtrans_{os.path.basename(folder)}.json'
            for content in ('{', '[]', '{"image_info": []}', '{"image_info": {"1.png": 3}}'):
                project.write_text(content, encoding='utf8')
                summary = summarize_project(folder)
                self.assertEqual((summary.pages, summary.translated_pages), (1, 0))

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
