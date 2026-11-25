import json
import os
import tempfile
import threading
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from qtpy.QtCore import QCoreApplication, QEvent
from qtpy.QtWidgets import QApplication

from ballontranslator.ui import io_thread as io_mod
from ballontranslator.ui.io_thread import ImgTransProjFileIOThread, MergeThread


class _RecordingProgressBar:
    def __init__(self) -> None:
        self.hide_threads = []

    def hide(self) -> None:
        self.hide_threads.append(threading.get_ident())

    def updateTaskProgress(self, _value: int) -> None:
        pass


class IOThreadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def tearDown(self) -> None:
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def test_merge_thread_atomic_write_and_failure_preservation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = os.path.join(tmpdir, 'project.json')
            initial = {
                'pages': {
                    '001.png': [
                        {'xyxy': [0, 0, 20, 20], 'label': 'text'},
                        {'xyxy': [0, 21, 20, 41], 'label': 'text'},
                    ]
                }
            }
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(initial, f, indent=2, ensure_ascii=False)
            with open(json_path, 'r', encoding='utf-8') as f:
                original_text = f.read()

            config = {'MERGE_MODE': 'VERTICAL'}
            merged_dummy = ([{'xyxy': [0, 0, 20, 41], 'label': 'text'}], 1)

            # Failure during json.dump keeps original JSON, removes .tmp, emits (0, total).
            thread = MergeThread()
            self.addCleanup(thread.deleteLater)
            self.addCleanup(thread.progress_bar.deleteLater)
            results = []
            thread.merge_finished.connect(lambda s, fail: results.append((s, fail)))
            thread.json_path = json_path
            thread.img_list = ['001.png']
            thread.config = config
            thread.stop_requested = False

            with patch('ballontranslator.utils.merger.perform_merge', return_value=merged_dummy), \
                    patch('json.dump', side_effect=OSError('write error')), \
                    patch.object(io_mod, 'create_error_dialog') as show_err:
                thread._run_merge()
                self.app.processEvents()

            self.assertEqual(results, [(0, 1)])
            show_err.assert_called_once()
            self.assertFalse(os.path.exists(json_path + '.tmp'))
            with open(json_path, 'r', encoding='utf-8') as f:
                self.assertEqual(f.read(), original_text)

            # Success updates JSON and leaves no .tmp behind.
            results.clear()
            with patch('ballontranslator.utils.merger.perform_merge', return_value=merged_dummy):
                thread._run_merge()
                self.app.processEvents()

            self.assertEqual(results, [(1, 0)])
            self.assertFalse(os.path.exists(json_path + '.tmp'))
            with open(json_path, 'r', encoding='utf-8') as f:
                updated = json.load(f)
            self.assertEqual(updated['pages']['001.png'], merged_dummy[0])

    def test_proj_file_io_thread_hides_progress_bar_only_on_main_thread(self) -> None:
        main_tid = threading.get_ident()
        for should_fail in (False, True):
            with self.subTest(should_fail=should_fail):
                thread = ImgTransProjFileIOThread()
                self.addCleanup(thread.deleteLater)
                old_bar = thread.progress_bar
                self.addCleanup(old_bar.deleteLater)
                fake_bar = _RecordingProgressBar()
                thread.progress_bar = fake_bar

                def job() -> None:
                    if should_fail:
                        raise RuntimeError('job error')

                thread.job = job
                with patch.object(io_mod, 'create_error_dialog'):
                    thread.start()
                    self.assertTrue(thread.wait(5000))
                    self.app.processEvents()

                self.assertEqual(fake_bar.hide_threads, [main_tid])


if __name__ == '__main__':
    unittest.main()
