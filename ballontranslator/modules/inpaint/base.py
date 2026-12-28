import numpy as np
import cv2
from typing import List, Optional, Tuple

from ballontranslator.utils.registry import Registry
from ballontranslator.utils.textblock_mask import cover_outline, extract_ballon_mask
from ballontranslator.utils.imgproc_utils import enlarge_window, rotate_polygons, xywh2xyxypoly
from ballontranslator.utils.config import pcfg

from ..base import BaseModule, soft_empty_cache, require_torch
from ..textdetector import TextBlock

INPAINTERS = Registry('inpainters')
register_inpainter = INPAINTERS.register_module

# Keep this file limited to shared base logic; concrete inpainters live elsewhere.


def filter_mask_by_bboxes(mask: np.ndarray, textblock_list: List[TextBlock] = None) -> np.ndarray:
    """Keep mask pixels inside detected text block rects, with a small margin.

    Example:
        >>> mask = np.full((4, 5), 255, dtype=np.uint8)
        >>> blk = TextBlock(xyxy=[1, 1, 3, 2])
        >>> filtered = filter_mask_by_bboxes(mask, [blk])
        >>> filtered.tolist()
        [[255, 255, 255, 255, 255], [255, 255, 255, 255, 255], [255, 255, 255, 255, 255], [255, 255, 255, 255, 255]]
    """
    if mask is None or not textblock_list:
        return mask

    rect_mask = np.zeros_like(mask)
    for blk in textblock_list:
        x1, y1, bbox_w, bbox_h = np.array(blk.bounding_rect()).astype(np.int64)
        y2, x2 = y1 + bbox_h, x1 + bbox_w
        if bbox_w <= 0 or bbox_h <= 0:
            continue
        rect = xywh2xyxypoly(np.array([[x1, y1, bbox_w, bbox_h]]))
        if blk.angle != 0:
            rect = rotate_polygons([x1 + bbox_w / 2, y1 + bbox_h / 2], rect, -blk.angle)
        rect = rect.reshape(-1, 4, 2).astype(np.int32)
        cv2.fillPoly(rect_mask, [rect], 255)
        cv2.polylines(rect_mask, [rect], True, 255, 1)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    rect_mask = cv2.dilate(rect_mask, kernel)
    return cv2.bitwise_and(mask, rect_mask)


def prepare_text_mask(
    img: np.ndarray,
    mask: np.ndarray,
    font_size: float,
) -> Tuple[np.ndarray, Optional[Tuple[np.ndarray, np.ndarray]]]:
    """Return the mask to inpaint, and the plain area around the text if any.

    Detectors mark the glyphs only. A white outline left outside the mask is
    what an inpainting model then continues, turning the text into a white blob.
    The plain area is a mask and a color, ready for a direct fill.

    >>> img = np.full((60, 60, 3), 255, np.uint8)
    >>> mask = np.zeros((60, 60), np.uint8)
    >>> mask[25:35, 25:35] = 255
    >>> text_mask, plain_area = prepare_text_mask(img, mask, 20)
    >>> np.array_equal(text_mask, mask), plain_area[1].tolist()
    (True, [255.0, 255.0, 255.0])
    """
    covered = cover_outline(img, mask, font_size)
    ballon_msk, non_text_msk = extract_ballon_mask(img, mask)
    if ballon_msk is not None:
        # A contour that ends with the outline is the outline, not a balloon.
        is_outline = covered is not None and (
            np.count_nonzero((ballon_msk > 0) & (covered == 0))
            < 0.1 * np.count_nonzero(ballon_msk)
        )
        non_text_px = img[non_text_msk > 0]
        average_bg_color = np.median(non_text_px, axis=0)
        std_rgb = np.std(non_text_px - average_bg_color, axis=0)
        inpaint_thresh = 7 if np.std(std_rgb) > 1 else 10
        if not is_outline and np.max(std_rgb) < inpaint_thresh:
            return mask, (ballon_msk, average_bg_color)
    return mask if covered is None else covered, None


def inpaint_handle_alpha_channel(original_alpha, mask):
    '''
    perhaps a better idea is to feed the alpha into inpainting model, but it'll double the cost  
    for now it just return the original alpha
    '''

    result_alpha = original_alpha.copy()

    # Analyze the alpha values around the original mask to determine appropriate transparency
    mask_dilated = cv2.dilate((mask > 127).astype(np.uint8), np.ones((15, 15), np.uint8), iterations=1)
    surrounding_mask = mask_dilated - (mask > 127).astype(np.uint8)

    if np.any(surrounding_mask > 0):
        surrounding_alpha = original_alpha[surrounding_mask > 0]
        if len(surrounding_alpha) > 0:
            median_surrounding_alpha = np.median(surrounding_alpha)
            # If surrounding area is mostly transparent (median alpha < 128),
            # make inpainted areas transparent too
            if median_surrounding_alpha < 128:
                inpainted_mask = (mask > 127)
                result_alpha[inpainted_mask] = median_surrounding_alpha

    return result_alpha

class InpainterBase(BaseModule):

    inpaint_by_block = True

    def __init__(self, **params) -> None:
        super().__init__(**params)
        self.name = ''
        for key in INPAINTERS.module_dict:
            if INPAINTERS.module_dict[key] == self.__class__:
                self.name = key
                break
    
    def memory_safe_inpaint(self, img: np.ndarray, mask: np.ndarray, textblock_list: List[TextBlock] = None, **kwargs: object) -> np.ndarray:
        '''
        handle cuda out of memory
        '''
        def is_cuda_oom(exc):
            try:
                torch = require_torch()
            except ModuleNotFoundError:
                return False
            return hasattr(torch, 'cuda') and isinstance(exc, torch.cuda.OutOfMemoryError)

        def try_inpaint() -> Tuple[Optional[np.ndarray], str]:
            # Return the OOM instead of handling it in the except block: the
            # active traceback would keep the failed attempt's tensors allocated.
            try:
                return self._inpaint(img, mask, textblock_list, **kwargs), ''
            except Exception as e:
                if not is_cuda_oom(e):
                    raise
                return None, str(e)

        inpainted, oom_message = try_inpaint()
        if inpainted is None:
            soft_empty_cache()
            inpainted, oom_message = try_inpaint()
        if inpainted is not None:
            return inpainted

        soft_empty_cache()
        if type(self).moveToDevice is InpainterBase.moveToDevice:
            raise RuntimeError(oom_message)
        self.logger.warning(
            f'CUDA out of memory while calling {self.name}, fall back to cpu...\n'
            'if running into it frequently, consider lowering the inpaint_size'
        )
        original_device = None
        if self.params is not None and 'device' in self.params:
            original_device = self.get_param_value('device')
        precision = getattr(self, 'precision', None)
        self.moveToDevice('cpu')
        try:
            return self._inpaint(img, mask, textblock_list, **kwargs)
        finally:
            # A failed page must not leave later pages running on the CPU.
            if original_device is not None:
                self.moveToDevice(original_device, precision)

    def inpaint(self, img: np.ndarray, mask: np.ndarray, textblock_list: List[TextBlock] = None, check_need_inpaint: bool = False, **kwargs: object) -> np.ndarray:
        """Preserve crop and alpha handling for request-specific module options.

        >>> result = inpainter.inpaint(image, mask, profile=profile)  # doctest: +SKIP
        """
        
        if not self.all_model_loaded():
            self.load_model()
        
        # Handle RGBA images by preserving alpha channel
        original_alpha = None
        if len(img.shape) == 3 and img.shape[2] == 4:
            original_alpha = img[:, :, 3:4]  # Keep alpha channel
            img_rgb = img[:, :, :3]  # Use only RGB for inpainting
        else:
            img_rgb = img

        if pcfg.module.filter_mask_by_bboxes:
            mask = filter_mask_by_bboxes(mask, textblock_list)
        
        if not self.inpaint_by_block or textblock_list is None:
            if check_need_inpaint:
                ballon_msk, non_text_msk = extract_ballon_mask(img_rgb, mask)
                if ballon_msk is not None:
                    non_text_region = np.where(non_text_msk > 0)
                    non_text_px = img_rgb[non_text_region]
                    average_bg_color = np.median(non_text_px, axis=0)
                    std_rgb = np.std(non_text_px - average_bg_color, axis=0)
                    std_max = np.max(std_rgb)
                    inpaint_thresh = 7 if np.std(std_rgb) > 1 else 10
                    if std_max < inpaint_thresh:
                        result_rgb = img_rgb.copy()
                        result_rgb[np.where(ballon_msk > 0)] = average_bg_color
                        # Recombine with alpha if original was RGBA
                        if original_alpha is not None:
                            return np.concatenate([result_rgb, original_alpha], axis=2)
                        return result_rgb
            if textblock_list and mask is not None:
                page_mask = mask
                mask = mask.copy()
                for blk in textblock_list:
                    x1, y1, x2, y2 = enlarge_window(
                        blk.xyxy, img_rgb.shape[1], img_rgb.shape[0], ratio=1.7,
                    )
                    if x2 > x1 and y2 > y1:
                        widened, _ = prepare_text_mask(
                            img_rgb[y1:y2, x1:x2], page_mask[y1:y2, x1:x2], blk.detected_font_size,
                        )
                        mask[y1:y2, x1:x2] |= widened
            result_rgb = self.memory_safe_inpaint(img_rgb, mask, textblock_list, **kwargs)
            # Recombine with alpha if original was RGBA
            if original_alpha is not None:
                result_alpha = inpaint_handle_alpha_channel(original_alpha, mask)
                return np.concatenate([result_rgb, result_alpha], axis=2)
            return result_rgb
        else:
            im_h, im_w = img_rgb.shape[:2]
            inpainted = np.copy(img_rgb)
            
            # Preserve original mask for transparency analysis
            original_mask = mask.copy()
            
            for blk in textblock_list:
                xyxy = blk.xyxy
                xyxy_e = enlarge_window(xyxy, im_w, im_h, ratio=1.7)
                im = inpainted[xyxy_e[1]:xyxy_e[3], xyxy_e[0]:xyxy_e[2]]
                msk = mask[xyxy_e[1]:xyxy_e[3], xyxy_e[0]:xyxy_e[2]]
                msk, plain_area = prepare_text_mask(im, msk, blk.detected_font_size)
                if plain_area is not None and (pcfg.module.check_need_inpaint or check_need_inpaint):
                    ballon_msk, average_bg_color = plain_area
                    im[ballon_msk > 0] = average_bg_color
                else:
                    inpainted[xyxy_e[1]:xyxy_e[3], xyxy_e[0]:xyxy_e[2]] = self.memory_safe_inpaint(im, msk, **kwargs)

                mask[xyxy[1]:xyxy[3], xyxy[0]:xyxy[2]] = 0
            
            # Recombine with alpha if original was RGBA
            if original_alpha is not None:
                result_alpha = inpaint_handle_alpha_channel(original_alpha, original_mask)
                return np.concatenate([inpainted, result_alpha], axis=2)
            return inpainted

    def _inpaint(self, img: np.ndarray, mask: np.ndarray, textblock_list: List[TextBlock] = None, **kwargs: object) -> np.ndarray:
        raise NotImplementedError
    
    def moveToDevice(self, device: str, precision: str = None):
        raise NotImplementedError
