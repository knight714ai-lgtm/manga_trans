import unittest
from unittest.mock import patch

import numpy as np

from ballontranslator.modules.inpaint.base import InpainterBase
from ballontranslator.ui.funcmaps import segment_text
from ballontranslator.ui.text_engine.pipeline_formatting import outline_text_on_artwork
from ballontranslator.utils.config import pcfg
from ballontranslator.utils.text_effects import primary_stroke, with_primary_stroke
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


class OutlineTextOnArtworkTests(unittest.TestCase):
    @staticmethod
    def _stroke_of(img: np.ndarray, color: int = 0, **stroke: object):
        block = TextBlock(BOX, _detected_font_size=30)
        block.set_font_colors((color,) * 3, (color,) * 3)
        if stroke:
            block.fontformat.text_effects = with_primary_stroke(block.fontformat.text_effects, **stroke)
        outline_text_on_artwork([block], img, glyph_mask())
        found = primary_stroke(block.fontformat.text_effects)
        return None if found is None or found.is_neutral() else found

    @staticmethod
    def _balloon(color: tuple, text: int = 0) -> np.ndarray:
        img = artwork()
        img[30:170, 50:150] = 0
        img[33:167, 53:147] = color
        draw_text(img, text)
        return img

    def test_text_on_artwork_gets_a_contrasting_outline(self) -> None:
        for original_outline in (None, 255):
            img = artwork()
            draw_text(img, 0, original_outline)
            self.assertEqual(self._stroke_of(img, color=0).paint.color, (255, 255, 255))
            self.assertEqual(self._stroke_of(img, color=255).paint.color, (0, 0, 0))

    def test_text_in_balloons_is_left_alone(self) -> None:
        for color in ((255, 255, 255), (250, 205, 215), (190, 225, 250)):
            with self.subTest(color=color):
                self.assertIsNone(self._stroke_of(self._balloon(color)))

    def test_text_hidden_by_its_balloon_color_is_outlined(self) -> None:
        img = self._balloon((12, 12, 12), text=255)
        self.assertEqual(self._stroke_of(img, color=0).paint.color, (255, 255, 255))
        self.assertIsNone(self._stroke_of(img, color=255))

    def test_neutral_outline_is_replaced_and_a_chosen_one_kept(self) -> None:
        img = artwork()
        draw_text(img, 0, 255)
        self.assertGreater(self._stroke_of(img, width=0.0).width, 0)
        self.assertGreater(self._stroke_of(img, width=0.3, enabled=False).width, 0)
        self.assertEqual(self._stroke_of(img, width=0.05).width, 0.05)

    def test_unmasked_text_is_left_alone(self) -> None:
        block = TextBlock(BOX, _detected_font_size=30)
        self.assertEqual(outline_text_on_artwork([block], artwork(), np.zeros((200, 200), np.uint8)), 0)


if __name__ == '__main__':
    unittest.main()
