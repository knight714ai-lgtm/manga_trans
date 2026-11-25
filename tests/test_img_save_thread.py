import os
import tempfile
import threading
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import numpy as np
from qtpy.QtCore import QCoreApplication, QEvent
from qtpy.QtWidgets import QApplication

from ballontranslator.ui.io_thread import ImgSaveThread
from ballontranslator.utils.io_utils import imread


class ImgSaveThreadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def tearDown(self) -> None:
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def test_single_image_failure_continues_queue_without_recursion(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            writer = ImgSaveThread()
            self.addCleanup(writer.deleteLater)
            paths = [
                os.path.join(tmpdir, f'page_{i}.png')
                for i in range(1, 4)
            ]
            written_events = []
            writer.img_writed.connect(written_events.append)
            img = np.full((8, 8, 3), 42, dtype=np.uint8)
            from ballontranslator.ui import io_thread as io_mod
            real_imwrite = io_mod.imwrite

            def failing_second(path, array, **kwargs):
                if path == paths[1]:
                    raise OSError('disk full on second image')
                return real_imwrite(path, array, **kwargs)

            with patch.object(io_mod, 'imwrite', side_effect=failing_second), \
                    patch.object(io_mod, 'create_error_dialog') as show_err:
                writer.saveImg(paths[0], img, pagename_in_proj='p1')
                writer.saveImg(paths[1], img + 1, pagename_in_proj='p2')
                writer.saveImg(paths[2], img + 2, pagename_in_proj='p3')
                self.assertTrue(writer.wait(5000))
                self.app.processEvents()

            self.assertTrue(os.path.exists(paths[0]))
            self.assertFalse(os.path.exists(paths[1]))
            self.assertTrue(os.path.exists(paths[2]))
            np.testing.assert_array_equal(imread(paths[0]), img)
            np.testing.assert_array_equal(imread(paths[2]), img + 2)
            self.assertEqual(written_events, ['p1', 'p3'])
            self.assertEqual(writer.failed_paths, {os.path.splitext(paths[1])[0]})
            self.assertEqual(writer.im_save_list, [])
            show_err.assert_called_once()

    def test_enqueue_during_worker_exit_writes_without_wait_for_saves(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            writer = ImgSaveThread()
            self.addCleanup(writer.deleteLater)
            first = os.path.join(tmpdir, 'first.png')
            second = os.path.join(tmpdir, 'second.png')
            img = np.full((8, 8, 3), 77, dtype=np.uint8)

            exiting_entered = threading.Event()
            release_exit = threading.Event()
            real_finish = writer._finish_save_run
            paused_once = False

            def pause_after_declaring_exit() -> bool:
                nonlocal paused_once
                done = real_finish()
                if done and not paused_once:
                    paused_once = True
                    exiting_entered.set()
                    if not release_exit.wait(5):
                        raise TimeoutError('Test release_exit was never set')
                return done

            with patch.object(writer, '_finish_save_run', side_effect=pause_after_declaring_exit):
                writer.saveImg(first, img, pagename_in_proj='first')
                self.assertTrue(exiting_entered.wait(5))

                # Worker has declared exit (self.job is None) while still inside run().
                # Release it shortly after saveImg() begins waiting so saveImg() can restart it.
                timer = threading.Timer(0.05, release_exit.set)
                timer.start()
                try:
                    writer.saveImg(second, img + 5, pagename_in_proj='second')
                finally:
                    timer.cancel()
                    release_exit.set()
                self.assertTrue(writer.wait(5000))

            self.assertTrue(os.path.exists(first))
            self.assertTrue(os.path.exists(second))
            np.testing.assert_array_equal(imread(second), img + 5)


if __name__ == '__main__':
    unittest.main()
