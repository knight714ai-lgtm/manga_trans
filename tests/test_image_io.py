import tempfile
import unittest
from pathlib import Path

from unittest.mock import patch

import numpy as np
from PIL import Image

from ballontranslator.utils import io_utils
from ballontranslator.utils.io_utils import imread, imwrite


class ImageIOTest(unittest.TestCase):
    def test_imread_normalizes_16_bit_grayscale_png_to_uint8_rgb(self):
        source = np.array(
            [[0, 256], [32768, 65535]],
            dtype=np.uint16,
        )
        with tempfile.TemporaryDirectory() as directory:
            image_path = Path(directory) / 'gray16.png'
            Image.fromarray(source).save(image_path)

            loaded = imread(str(image_path))

        self.assertEqual(loaded.dtype, np.uint8)
        self.assertEqual(loaded.shape, (2, 2, 3))
        np.testing.assert_array_equal(
            loaded[:, :, 0],
            np.array([[0, 1], [128, 255]], dtype=np.uint8),
        )
        np.testing.assert_array_equal(loaded[:, :, 0], loaded[:, :, 1])
        np.testing.assert_array_equal(loaded[:, :, 1], loaded[:, :, 2])

    def test_imwrite_preserves_directory_name_and_checks_imencode_status(self):
        img = np.full((6, 6, 3), 120, dtype=np.uint8)
        with tempfile.TemporaryDirectory() as directory:
            sub = Path(directory) / 'chapter.png_raw'
            sub.mkdir()
            src_path = sub / '001.png'
            imwrite(str(src_path), img, ext='.webp')
            self.assertTrue((sub / '001.webp').exists())
            self.assertFalse((Path(directory) / 'chapter.webp_raw').exists())

            with patch.object(io_utils.cv2, 'imencode', return_value=(False, None)):
                with self.assertRaises(RuntimeError):
                    imwrite(str(src_path), img, ext='.png')
            self.assertFalse(src_path.exists())


if __name__ == '__main__':
    unittest.main()
