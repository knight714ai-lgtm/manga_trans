# https://learn.microsoft.com/en-us/windows/powertoys/text-extractor#how-to-query-for-ocr-language-packs
import platform
from typing import Dict, List, Optional


def _is_supported_windows() -> bool:
    if platform.system() != 'Windows':
        return False
    parts = []
    for part in platform.version().split('.')[:3]:
        try:
            parts.append(int(part))
        except ValueError:
            parts.append(0)
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts) >= (10, 0, 10240)


if _is_supported_windows():
    from .base import register_OCR, OCRBase, LOGGER

    try:
        from winsdk.windows.media.ocr import OcrEngine
        from winsdk.windows.globalization import Language
        from winsdk.windows.storage.streams import DataWriter
        from winsdk.windows.graphics.imaging import SoftwareBitmap, BitmapPixelFormat
        import numpy as np
        import cv2, asyncio

        def get_supported_language_packs():
            return list(OcrEngine.available_recognizer_languages)

        def ocr(byte, width, height, lang='en'):
            writer = DataWriter()
            writer.write_bytes(byte)
            sb = SoftwareBitmap.create_copy_from_buffer(writer.detach_buffer(), BitmapPixelFormat.RGBA8, width, height)
            engine = OcrEngine.try_create_from_language(Language(lang))
            if engine is None:
                raise RuntimeError(f'Windows OCR engine is unavailable for language tag: {lang}')
            return engine.recognize_async(sb)

        async def coroutine(awaitable):
            return await awaitable

        class WindowsOCR:
            def __init__(self, lang: str = 'en') -> None:
                self.lang = lang

            def __call__(self, img: np.ndarray) -> str:
                img = cv2.cvtColor(img, cv2.COLOR_RGB2RGBA)
                w, h = img.shape[1], img.shape[0]
                return asyncio.run(coroutine(ocr(img.tobytes(), w, h, self.lang))).text

        @register_OCR('windows_ocr')
        class OCRWindows(OCRBase):
            dependencies = ['winsdk']

            params = {
                'language': {
                    'type': 'selector',
                    'options': ['Default'],
                    'value': 'Default',
                    'flush_btn': True,
                }
            }
            language = 'Default'

            def __init__(self, **params) -> None:
                super().__init__(**params)
                self._language_tags: Dict[str, str] = {}
                options = self._refresh_languages()
                self.engine = WindowsOCR(self.get_engine_lang() if options else 'en')

            def _refresh_languages(self) -> List[str]:
                packs = get_supported_language_packs()
                self._language_tags = {
                    pack.display_name: pack.language_tag
                    for pack in packs
                }
                options = list(self._language_tags.keys())
                lang_param = self.params['language']
                lang_param['options'] = options
                current = str(lang_param.get('value') or '')
                if current not in self._language_tags:
                    if options:
                        if current and current != 'Default':
                            self.logger.warning(
                                f'Windows OCR language {current!r} is unavailable; using {options[0]!r}.'
                            )
                        lang_param['value'] = options[0]
                    else:
                        lang_param['value'] = ''
                        self.logger.warning(
                            'No supported language packs found for Windows OCR.'
                        )
                self.language = lang_param['value']
                return options

            def flush(self, param_key: str) -> Optional[List[str]]:
                if param_key == 'language':
                    return self._refresh_languages()
                return None

            def get_engine_lang(self) -> str:
                if not self._language_tags:
                    self._refresh_languages()
                if not self._language_tags:
                    raise RuntimeError('No supported Windows OCR language packs installed.')
                language = str(self.params['language'].get('value') or '')
                if language in self._language_tags:
                    return self._language_tags[language]
                fallback_name = next(iter(self._language_tags))
                self.params['language']['value'] = fallback_name
                self.language = fallback_name
                return self._language_tags[fallback_name]

            def ocr_img(self, img: np.ndarray, **kwargs) -> str:
                self.engine.lang = self.get_engine_lang()
                return self.engine(img)

            def updateParam(self, param_key: str, param_content):
                super().updateParam(param_key, param_content)
                if param_key == 'language' and getattr(self, 'engine', None) is not None:
                    self.engine.lang = self.get_engine_lang()

    except Exception as e:
        LOGGER.error(f'Failed to initialize windows OCR:')
        LOGGER.error(e)
