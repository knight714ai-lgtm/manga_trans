import os
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Dict, Iterable, Optional, Tuple

import cv2
import numpy as np

from .io_utils import imread

ImageRequest = Tuple[str, int]
FileStamp = Tuple[int, int]


def _file_stamp(path: str) -> FileStamp:
    stat = os.stat(path)
    return stat.st_mtime_ns, stat.st_size


def _read_with_stamp(path: str, read_type: int) -> Tuple[FileStamp, Optional[np.ndarray]]:
    # Stamp first: a file replaced during the read must look outdated later.
    return _file_stamp(path), imread(path, read_type)


class ImagePreloader:
    """Decode images likely to be opened next on worker threads.

    A taken image belongs to the caller, which may edit it in place. Images
    whose file changed since they were read are never returned.

    >>> ImagePreloader().take('never_requested.png') is None
    True
    """

    def __init__(self) -> None:
        self._executor: Optional[ThreadPoolExecutor] = None
        self._pending: Dict[ImageRequest, Future] = {}

    def request(self, requests: Iterable[ImageRequest]) -> None:
        """Preload exactly these images, dropping any others still held."""
        wanted = list(requests)
        for key in set(self._pending).difference(wanted):
            self._pending.pop(key).cancel()
        for key in wanted:
            if key in self._pending:
                continue
            if self._executor is None:
                self._executor = ThreadPoolExecutor(2, thread_name_prefix='image-preload')
            self._pending[key] = self._executor.submit(_read_with_stamp, *key)

    def take(self, path: str, read_type: int = cv2.IMREAD_COLOR) -> Optional[np.ndarray]:
        """Return the preloaded image, or ``None`` if the caller must read it."""
        future = self._pending.pop((path, read_type), None)
        # A read that has not started is faster to do directly; one already
        # running is worth waiting for.
        if future is None or future.cancel():
            return None
        try:
            stamp, image = future.result()
            return image if stamp == _file_stamp(path) else None
        except Exception:
            # The direct read reports the problem to the user.
            return None
