import json, os, shutil, sys, tempfile, time, io
import os.path as osp
from pathlib import Path
from typing import List, Optional, Union
import base64
import traceback

from .logger import logger as LOGGER
import requests
from PIL import Image
import PIL
import cv2
import numpy as np
import pillow_jxl
from natsort import natsorted

IMG_EXT = ['.bmp', '.jpg', '.png', '.jpeg', '.webp', '.jxl']

NP_INT_TYPES = (np.int_, np.int8, np.int16, np.int32, np.int64, np.uint, np.uint8, np.uint16, np.uint32, np.uint64)
if int(np.version.full_version.split('.')[0]) == 1:
    NP_BOOL_TYPES = (np.bool_, np.bool8)
    NP_FLOAT_TYPES = (np.float_, np.float16, np.float32, np.float64)
else:
    NP_BOOL_TYPES = (np.bool_, np.bool)
    NP_FLOAT_TYPES = (np.float16, np.float32, np.float64)

def to_dict(obj):
    return json.loads(json.dumps(obj, default=lambda o: o.__dict__, ensure_ascii=False))

def serialize_np(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, np.ScalarType):
        if isinstance(obj, NP_BOOL_TYPES):
            return bool(obj)
        elif isinstance(obj, NP_FLOAT_TYPES):
            return float(obj)
        elif isinstance(obj, NP_INT_TYPES):
            return int(obj)
    return obj

def json_dump_nested_obj(obj, **kwargs):
    def _default(obj):
        if isinstance(obj, (np.ndarray, np.ScalarType)):
            return serialize_np(obj)
        serializer = getattr(obj, 'to_serializable_dict', None)
        if serializer is not None:
            return serializer()
        return obj.__dict__
    return json.dumps(obj, default=lambda o: _default(o), ensure_ascii=False, **kwargs)

# https://stackoverflow.com/questions/26646362/numpy-array-is-not-json-serializable
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.ndarray, np.ScalarType)):
            return serialize_np(obj)
        return json.JSONEncoder.default(self, obj)

def find_all_imgs(img_dir, abs_path=False, sort=False):
    imglist = []
    for filename in os.listdir(img_dir):
        file_suffix = Path(filename).suffix
        if file_suffix.lower() not in IMG_EXT:
            continue
        # 额外检查：确保不包含原始TIF文件，但可以包含预览图
        if file_suffix.lower() in ['.tif', '.tiff']:
            continue
        if abs_path:
            imglist.append(osp.join(img_dir, filename))
        else:
            imglist.append(filename)

    if sort:
        imglist = natsorted(imglist)
        
    return imglist

def create_thumbnail(img_path, max_width=1000):
    """
    为图像创建缩略图，保持宽高比。
    缩略图的最大宽度为 max_width（默认 1000），
    高度将根据原始比例自动计算。

    参数:
        img_path (str): 原始图像的文件路径
        max_width (int): 缩略图最大宽度，默认为 1000

    返回:
        bool: 成功创建缩略图返回 True，否则返回 False
    """
    try:
        # 使用 PIL 打开图像
        with Image.open(img_path) as img:
            # 获取原始尺寸
            original_width, original_height = img.size
            # 如果原图tif是黑白位图转换为灰度
            if img.mode == '1':
                img = img.convert('L')
            # 计算缩放比例并确定新尺寸
            scale_factor = max_width / original_width
            new_width = max_width
            new_height = int(original_height * scale_factor)

            # 使用高质量重采样算法进行缩放（LANCZOS）
            thumbnail = img.resize((new_width, new_height), Image.Resampling.LANCZOS)

            # 构造缩略图保存路径：原路径目录下，文件名 + _thumb.jpg
            base_path = Path(img_path)
            thumb_path = base_path.parent / f"{base_path.stem}_thumb.jpg"

            # 保存为 JPEG 格式，质量设为 95，启用优化
            thumbnail.save(thumb_path, 'JPEG', quality=95, optimize=True)

            LOGGER.info(f"Thumbnail created: {thumb_path}")
            return True

    except Exception as e:
        LOGGER.error(f"Failed to create thumbnail for {img_path}: {e}")
        return False
def find_tif_files(img_dir, abs_path=False, sort=False):
    """
    查找目录中的TIF文件，用于生成预览图
    """
    imglist = []
    for filename in os.listdir(img_dir):
        file_suffix = Path(filename).suffix.lower()
        if file_suffix in ['.tif', '.tiff']:
            if abs_path:
                imglist.append(osp.join(img_dir, filename))
            else:
                imglist.append(filename)

    if sort:
        imglist = natsorted(imglist)
        
    return imglist

def find_all_files_recursive(tgt_dir: Union[List, str], ext: Union[List, set], exclude_dirs=None):
    if isinstance(tgt_dir, str):
        tgt_dir = [tgt_dir]
    
    if exclude_dirs is None:
        exclude_dirs = set()

    filelst = []
    for d in tgt_dir:
        for root, _, files in os.walk(d):
            if osp.basename(root) in exclude_dirs:
                continue
            for f in files:
                if Path(f).suffix.lower() in ext:
                    filelst.append(osp.join(root, f))
    
    return filelst

def imread(imgpath, read_type=cv2.IMREAD_COLOR, max_retry_limit=5, retry_interval=0.1):
    if not osp.exists(imgpath):
        return None
    
    num_tries = 0
    while True:
        try:
            with Image.open(imgpath) as src_img:
                img = src_img
                if img.mode == 'CMYK':
                    img = img.convert('RGB')
                elif img.mode == 'P':
                    img = img.convert('RGBA')
                elif img.mode == 'LA':
                    # grayscale + alpha (2-channel) isn't handled below; promote to RGBA
                    img = img.convert('RGBA')
                elif img.mode == '1':
                    img = img.convert('RGBA' if 'transparency' in img.info else 'RGB')
                if read_type == cv2.IMREAD_GRAYSCALE:
                    img = img.convert('L')
                img = np.array(img)
            if img.dtype == np.uint16:
                # Canvas and model inputs use 8-bit channels; keep the high byte
                # so 16-bit PNG tones retain their full-range visual mapping.
                img = (img >> 8).astype(np.uint8)
            if read_type != cv2.IMREAD_GRAYSCALE:
                if img.ndim == 3 and img.shape[-1] == 1:
                    img = img[..., 0]
                if img.ndim == 2:
                    img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

            if img.ndim == 3 and img.shape[-1] == 4:
                if np.all(img[..., -1] == 255):
                    img = np.ascontiguousarray(img[..., :3])
            break
        except PIL.UnidentifiedImageError as e:
            # IMG I/O thread might not finished yet
            num_tries += 1
            if max_retry_limit is not None and num_tries >= max_retry_limit:
                LOGGER.exception(e)
                return None
            LOGGER.warning(f'PIL.UnidentifiedImageError: failed to read {imgpath}, retries: {num_tries} / {max_retry_limit}')
            time.sleep(retry_interval)
    
    return img


def _cleanup_temp_file(tmp_path: Optional[str]) -> None:
    if tmp_path and osp.exists(tmp_path):
        try:
            os.remove(tmp_path)
        except OSError as remove_err:
            LOGGER.warning(f'Failed to remove temporary file {tmp_path}: {remove_err}')


_REPLACE_RETRY_DELAYS = (0.05, 0.1, 0.2, 0.4)


def replace_file(tmp_path: str, target_path: str, *, allow_overwrite: bool = False) -> None:
    """Move a finished temp file onto ``target_path``, tolerating brief locks.

    Windows refuses the rename while an image viewer, antivirus or sync client
    has the target open. ``allow_overwrite`` then writes through the existing
    file, which is not atomic but still works for regenerable images.
    """
    for delay in _REPLACE_RETRY_DELAYS:
        try:
            os.replace(tmp_path, target_path)
            return
        except PermissionError:
            time.sleep(delay)
    try:
        os.replace(tmp_path, target_path)
    except PermissionError:
        if not allow_overwrite:
            raise
        shutil.copyfile(tmp_path, target_path)
        _cleanup_temp_file(tmp_path)


def atomic_write_bytes(
    target_path: str,
    data: bytes,
    *,
    prefix: str = '.tmp-',
    suffix: str = '.tmp',
    allow_overwrite: bool = False,
) -> None:
    """Write ``data`` to a same-directory temp file, fsync, and replace ``target_path``.

    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as d:
    ...     p = osp.join(d, 'demo.bin')
    ...     atomic_write_bytes(p, b'abc')
    ...     open(p, 'rb').read()
    b'abc'
    """
    target_dir = osp.dirname(target_path)
    if target_dir:
        os.makedirs(target_dir, exist_ok=True)
    tmp_path: Optional[str] = None
    try:
        fd, tmp_path = tempfile.mkstemp(
            dir=target_dir or '.',
            prefix=prefix,
            suffix=suffix,
        )
        with os.fdopen(fd, 'wb') as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        replace_file(tmp_path, target_path, allow_overwrite=allow_overwrite)
        tmp_path = None
    finally:
        _cleanup_temp_file(tmp_path)


def atomic_write_text(
    target_path: str,
    text: str,
    *,
    encoding: str = 'utf-8',
    prefix: str = '.tmp-',
    suffix: str = '.tmp',
) -> None:
    """Atomically write encoded ``text`` to ``target_path``."""
    atomic_write_bytes(
        target_path,
        text.encode(encoding),
        prefix=prefix,
        suffix=suffix,
    )


def atomic_copy_file(src_path: str, dst_path: str) -> None:
    """Copy ``src_path`` to ``dst_path`` atomically via a same-directory temp file."""
    dst_dir = osp.dirname(dst_path)
    if dst_dir:
        os.makedirs(dst_dir, exist_ok=True)
    tmp_path: Optional[str] = None
    try:
        fd, tmp_path = tempfile.mkstemp(
            dir=dst_dir or '.',
            prefix=osp.basename(dst_path) + '.',
            suffix='.tmp',
        )
        with open(src_path, 'rb') as src_f, os.fdopen(fd, 'wb') as dst_f:
            shutil.copyfileobj(src_f, dst_f)
            dst_f.flush()
            os.fsync(dst_f.fileno())
        replace_file(tmp_path, dst_path)
        tmp_path = None
    finally:
        _cleanup_temp_file(tmp_path)


def imwrite(img_path, img, ext='.png', quality=100, jxl_encode_effort=3):
    # cv2 writing is faster than PIL
    path_obj = Path(img_path)
    suffix = path_obj.suffix
    ext = ext.lower()
    assert ext in IMG_EXT
    if suffix != '':
        img_path = str(path_obj.with_suffix(ext))
    else:
        img_path = str(img_path) + ext

    if ext != '.webp':
        quality = min(quality, 100) # for webp quality above 100 the lossless compression is used

    # Ensure directory exists
    save_dir = osp.dirname(img_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    encode_param = None
    if ext in {'.jpg', '.jpeg'}:
        encode_param = [cv2.IMWRITE_JPEG_QUALITY, quality]
    elif ext == '.webp':
        encode_param = [cv2.IMWRITE_WEBP_QUALITY, quality]
    if ext == '.jxl':
        # jxl_encode_effort: https://github.com/Isotr0py/pillow-jpegxl-plugin/issues/23
        # higher values theoretically produce smaller files at the expense of time, 3 seems to strike a balance
        lossless = quality > 99 # quality=100, lossless=False seems to result in larger file compared with lossless=True
        tmp_path: Optional[str] = None
        try:
            fd, tmp_path = tempfile.mkstemp(
                dir=save_dir or '.',
                prefix='.img-',
                suffix='.jxl',
            )
            os.close(fd)
            Image.fromarray(img).save(
                tmp_path,
                quality=quality,
                lossless=lossless,
                effort=jxl_encode_effort,
            )
            replace_file(tmp_path, img_path, allow_overwrite=True)
            tmp_path = None
        finally:
            _cleanup_temp_file(tmp_path)
        return
    else:
        if len(img.shape) == 3:
            if img.shape[-1] == 3:
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            elif img.shape[-1] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGRA)
        ok, encoded = cv2.imencode(ext, img, encode_param)
        if not ok or encoded is None:
            raise RuntimeError(f'Failed to encode image as {ext}: {img_path}')
        atomic_write_bytes(
            img_path,
            encoded.tobytes(),
            prefix='.img-',
            suffix=ext,
            allow_overwrite=True,
        )


def show_img_by_dict(imgdicts):
    for keyname in imgdicts.keys():
        cv2.imshow(keyname, imgdicts[keyname])
    cv2.waitKey(0)

def text_is_empty(text) -> bool:
    if isinstance(text, str):
        if text.strip() == '':
            return True
    if isinstance(text, list):
        for t in text:
            t_is_empty = text_is_empty(t)
            if not t_is_empty:
                return False
        return True    
    elif text is None:
        return True
    
def empty_func(*args, **kwargs):
    return

def _b64encode(x: bytes) -> str:
    return base64.b64encode(x).decode("utf-8")

def img2b64(img):
    """
    Convert a PIL image to a base64-encoded string.
    """
    if isinstance(img, np.ndarray):
        img = Image.fromarray(img)
    buffered = io.BytesIO()
    img.save(buffered, format='PNG')
    return _b64encode(buffered.getvalue())

def save_encoded_image(b64_image: str, output_path: str):
    with open(output_path, "wb") as image_file:
        image_file.write(base64.b64decode(b64_image))

def submit_request(url, data, exist_on_exception=True, auth=None, wait_time = 5):
    response = None
    try:
        while True:
            try:
                response = requests.post(url, data=data, auth=auth)
                response.raise_for_status()
                break
            except Exception as e:
                if wait_time > 0:
                    print(traceback.format_exc(), file=sys.stderr)
                    print(f'sleep {wait_time} sec...')
                    time.sleep(wait_time)
                    continue
                else:
                    raise e
    except Exception as e:
        print(traceback.format_exc(), file=sys.stderr)
        if response is not None:
            print('response content: ' + response.text)
        if exist_on_exception:
            exit()
    return response
