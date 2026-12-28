import unittest
from unittest.mock import patch

import numpy as np

from ballontranslator.modules.inpaint.base import InpainterBase
from ballontranslator.ui.funcmaps import segment_text
from ballontranslator.utils.config import pcfg
from ballontranslator.utils.textblock import TextBlock

BOX = [80, 60, 120, 140]
GLYPHS = [(slice(70, 90), slice(94, 106)), (slice(105, 130), slice(94, 106))]
OUTLINE_WIDTH = 6
MARKER = (1, 2, 3)


class RecordingInpainter(InpainterBase):
    """Paint the received mask with a marker instead of running a model."""

    def __init__(self, by_block: bool = True) -> None:
        super().__init__()
        self.inpaint_by_block = by_block
        self.calls = 0

    def all_model_loaded(self) -> bool:
        return True

    def _inpaint(self, img, mask, textblock_list=None, **kwargs) -> np.ndarray:
        self.calls += 1
        result = img.copy()
        result[mask > 127] = MARKER
        return result


def artwork() -> np.ndarray:
    """Return a colored background without any flat area."""
    y, x = np.mgrid[0:200, 0:200]
    stripes = ((x // 5 + y // 7) % 2) * 60
    return np.stack([60 + x // 2 + stripes, 150 - y // 3 + stripes // 2, 90 + stripes], axis=2).astype(np.uint8)


def draw_text(img: np.ndarray, text: int, outline: int = None) -> np.ndarray:
    """Draw the glyphs and return the area their outline occupies."""
    outlined = np.zeros(img.shape[:2], bool)
    for rows, cols in GLYPHS:
        outlined[
            rows.start - OUTLINE_WIDTH:rows.stop + OUTLINE_WIDTH,
            cols.start - OUTLINE_WIDTH:cols.stop + OUTLINE_WIDTH,
        ] = True
    if outline is not None:
        img[outlined] = outline
    for glyph in GLYPHS:
        img[glyph] = text
    return outlined


def glyph_mask() -> np.ndarray:
    mask = np.zeros((200, 200), np.uint8)
    for glyph in GLYPHS:
        mask[glyph] = 255
    return mask


class TextOutlineMaskTests(unittest.TestCase):
    def setUp(self) -> None:
        self.block = TextBlock(BOX, _detected_font_size=30)

    def test_outline_on_artwork_is_removed_with_the_text(self) -> None:
        for by_block in (True, False):
            for text, outline in ((0, 255), (255, 0)):
                with self.subTest(by_block=by_block, text=text):
                    img = artwork()
                    outlined = draw_text(img, text, outline)
                    result = RecordingInpainter(by_block).inpaint(img, glyph_mask(), [self.block])
                    self.assertTrue((result[outlined] == MARKER).all())
                    far = np.ones((200, 200), bool)
                    far[45:155, 75:125] = False
                    np.testing.assert_array_equal(result[far], img[far])

    def test_partly_hidden_outline_leaves_no_rim(self) -> None:
        img = artwork()
        outlined = draw_text(img, 0, 255)
        mask = np.zeros((200, 200), np.uint8)
        mask[65:95, 89:111] = mask[100:135, 89:111] = 255
        result = RecordingInpainter().inpaint(img, mask, [self.block])
        self.assertTrue((result[outlined] == MARKER).all())

    def test_text_without_outline_keeps_the_detected_mask(self) -> None:
        img = artwork()
        draw_text(img, 0)
        result = RecordingInpainter().inpaint(img, glyph_mask(), [self.block])
        np.testing.assert_array_equal((result == MARKER).all(axis=2), glyph_mask() > 0)

    def test_balloon_is_filled_without_touching_its_border(self) -> None:
        img = artwork()
        img[30:170, 50:150] = 0
        img[33:167, 53:147] = 255
        expected = img.copy()
        draw_text(img, 0)
        inpainter = RecordingInpainter()
        with patch.object(pcfg.module, 'check_need_inpaint', True):
            result = inpainter.inpaint(img, glyph_mask(), [self.block])
        self.assertEqual(inpainter.calls, 0)
        np.testing.assert_array_equal(result, expected)

    def test_framed_text_is_segmented_with_its_outline(self) -> None:
        existing = np.zeros((200, 200), np.uint8)
        with patch.object(pcfg.drawpanel, 'rectool_method', 0):
            for text, outline in ((0, 255), (255, 0)):
                with self.subTest(text=text):
                    img = artwork()
                    outlined = draw_text(img, text, outline)
                    mask, _, info = segment_text(img, existing, box=BOX)
                    self.assertTrue(mask[outlined].all())
                    self.assertFalse(mask[:45].any() or mask[155:].any())
                    self.assertTrue(info['need_inpaint'])

    def test_framed_balloon_is_still_a_plain_fill(self) -> None:
        img = np.full((200, 200, 3), 255, np.uint8)
        draw_text(img, 0)
        with patch.object(pcfg.drawpanel, 'rectool_method', 0):
            _, _, info = segment_text(img, np.zeros((200, 200), np.uint8), box=BOX)
        self.assertFalse(info['need_inpaint'])

    def test_existing_mask_method_is_respected(self) -> None:
        img = artwork()
        draw_text(img, 0, 255)
        existing = glyph_mask()
        with patch.object(pcfg.drawpanel, 'rectool_method', 2):
            mask, _, _ = segment_text(img, existing, box=BOX)
        np.testing.assert_array_equal(mask, existing)


if __name__ == '__main__':
    unittest.main()
