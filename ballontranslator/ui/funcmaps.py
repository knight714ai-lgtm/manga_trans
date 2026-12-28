from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from ballontranslator.utils.config import pcfg
from ballontranslator.utils.textblock_mask import (
    canny_flood, connected_canny_flood, existing_mask, outlined_text_mask, region_mask,
)


def get_maskseg_method() -> Callable[..., tuple[np.ndarray, np.ndarray, dict]]:
    return [canny_flood, connected_canny_flood, existing_mask][pcfg.drawpanel.rectool_method]


def segment_text(
    img: np.ndarray, mask: np.ndarray, box: Sequence[int] = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Segment the text a user framed, given its surroundings and existing mask.

    ``box`` is the framed part of ``img``; the whole image is framed without it.
    """
    method = get_maskseg_method()
    if method is not existing_mask:
        outlined = outlined_text_mask(img, box or (0, 0, img.shape[1], img.shape[0]))
        if outlined is not None:
            # Outlined text is on artwork, so it is never a plain fill.
            return outlined, outlined, region_mask(img, mask)[2]
    return method(img, mask=mask)
