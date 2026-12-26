import importlib.util
import os
from pathlib import Path
import sys

if sys.platform == 'win32' and 'QT_QPA_FONTDIR' not in os.environ:
    _win_fonts = Path(os.environ.get('WINDIR', r'C:\Windows')) / 'Fonts'
    if _win_fonts.is_dir():
        os.environ['QT_QPA_FONTDIR'] = str(_win_fonts)

_TORCH_TEST_FILES = (
    'test_ctbd_detector.py',
    'test_hayai_supernova.py',
    'test_koharu_detector.py',
    'test_manga_ocr_processor.py',
    'test_paddle_ocr_transformers.py',
)

collect_ignore = []
if (
    importlib.util.find_spec('torch') is None
    or importlib.util.find_spec('safetensors') is None
):
    collect_ignore.extend(_TORCH_TEST_FILES)
