import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from ballontranslator.utils import image_preload, proj_imgtrans
from ballontranslator.utils.image_preload import ImagePreloader
from ballontranslator.utils.io_utils import imwrite
from ballontranslator.utils.proj_imgtrans import ProjImgTrans


def flat_image(value: int) -> np.ndarray:
    return np.full((24, 16, 3), value, np.uint8)


class PageImagePreloadTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for page in range(1, 5):
            imwrite(str(self.root / f'{page}.png'), flat_image(page * 10))
        self.project = ProjImgTrans(str(self.root))
        for page in range(1, 5):
            self.project.save_inpainted(f'{page}.png', flat_image(page * 10 + 1))
            self.project.save_mask(f'{page}.png', flat_image(page * 10 + 2)[..., 0])

    def finish_preload(self) -> None:
        for future in list(self.project._image_preloader._pending.values()):
            future.result()

    def assert_page(self, page: int) -> None:
        self.assertTrue(np.all(self.project.img_array == page * 10))
        self.assertTrue(np.all(self.project.inpainted_array == page * 10 + 1))
        self.assertTrue(np.all(self.project.mask_array == page * 10 + 2))
        self.assertEqual(self.project.mask_array.ndim, 2)

    def test_adjacent_pages_open_without_reading_files_again(self) -> None:
        for page in (3, 1):
            self.project.set_current_img('2.png')
            self.project.preload_adjacent_pages()
            self.finish_preload()
            with patch.object(proj_imgtrans, 'imread', side_effect=AssertionError):
                self.project.set_current_img(f'{page}.png')
            self.assert_page(page)

    def test_files_changed_after_preloading_are_read_again(self) -> None:
        self.project.set_current_img('1.png')
        self.project.preload_adjacent_pages()
        self.finish_preload()
        self.project.save_inpainted('2.png', flat_image(99))
        os.remove(self.project.get_mask_path('2.png'))
        self.project.set_current_img('2.png')
        self.assertTrue(np.all(self.project.inpainted_array == 99))
        self.assertTrue(np.all(self.project.mask_array == 0))

    def test_edits_to_an_opened_page_do_not_leak_into_its_next_visit(self) -> None:
        self.project.set_current_img('1.png')
        for _ in range(2):
            self.project.preload_adjacent_pages()
            self.finish_preload()
            self.project.set_current_img('2.png')
            self.assert_page(2)
            self.project.inpainted_array[:] = 0
            self.project.mask_array[:] = 0
            self.project.set_current_img('1.png')

    def test_only_neighbours_are_kept_and_closing_drops_them(self) -> None:
        pending = self.project._image_preloader._pending
        for page in ('1.png', '3.png', '4.png'):
            self.project.set_current_img(page)
            self.project.preload_adjacent_pages()
        self.assertEqual({Path(path).stem for path, _ in pending}, {'3'})
        self.project.set_current_img(None)
        self.assertFalse(pending)

    def test_failed_preload_leaves_the_error_to_the_direct_read(self) -> None:
        preloader = ImagePreloader()
        path = str(self.root / '1.png')
        with patch.object(image_preload, 'imread', side_effect=OSError('truncated')):
            preloader.request([(path, cv2.IMREAD_COLOR)])
            preloader._pending[path, cv2.IMREAD_COLOR].exception()
        self.assertIsNone(preloader.take(path))


if __name__ == '__main__':
    unittest.main()
