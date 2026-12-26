import unittest

from ballontranslator.modules.translators.base import postprocess_translation_text


def _convert(text: str, target: str = '繁體中文') -> str:
    return postprocess_translation_text(
        text, '日本語', target, [], convert_to_traditional=True,
    )


class TraditionalChineseConversionTest(unittest.TestCase):

    def test_taiwan_forms_from_the_translator_are_kept(self) -> None:
        for text in ('要吃點什麼嗎？', '才不', '床單', '一群人', '為什麼這麼溫柔', '秘密'):
            with self.subTest(text=text):
                self.assertEqual(_convert(text), text)

    def test_dialogue_vocabulary_is_not_replaced(self) -> None:
        for text in ('戀愛對象', '我支持你', '通過考試'):
            with self.subTest(text=text):
                self.assertEqual(_convert(text), text)

    def test_simplified_output_is_still_converted(self) -> None:
        self.assertEqual(_convert('为什么不吃这里的面包'), '為什麼不吃這裡的麵包')

    def test_other_target_languages_are_untouched(self) -> None:
        self.assertEqual(_convert('为什么', target='简体中文'), '为什么')


if __name__ == '__main__':
    unittest.main()
