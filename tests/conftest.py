import importlib.util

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
