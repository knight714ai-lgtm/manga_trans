import os
import json
import tempfile
import threading
import unittest
from unittest import mock

import cv2
import numpy as np

from ballontranslator.modules.exceptions import LLMRequestStopped
from ballontranslator.modules.translators.llm_translation_contract import (
    translation_cache_messages,
)
from _llm_translation_test_support import (
    LLMTranslationTestMixin,
)
from ballontranslator.utils.config import (
    LLMGlossaryMode,
    LLMTranslateContext,
    pcfg,
)


class LLMTranslationIntegrationTest(
    LLMTranslationTestMixin,
    unittest.TestCase,
):
    def test_original_translation_history_survives_finalization_only_in_its_run(self) -> None:
        project = self._project(4)
        self.translator.lang_source = 'English'
        self.translator.set_stop_event(threading.Event())
        pcfg.module.llm_translate_context = LLMTranslateContext.HISTORY
        pcfg.module.llm_prior_context_token_budget = 4096
        captured = []
        original = '你好世界。 Ａ!'

        def translate(_profile, messages, **_usage) -> str:
            captured.append(messages)
            return json.dumps({'1': original}, ensure_ascii=False)

        with mock.patch.object(type(self.translator), 'profile', new_callable=mock.PropertyMock,
                               return_value=self.profile), \
                mock.patch.object(self.translator, 'all_model_loaded', return_value=True), \
                mock.patch.object(self.translator, '_request_translation', side_effect=translate), \
                mock.patch.object(pcfg, 'pre_mt_sublist', []), \
                mock.patch.object(pcfg, 'mt_sublist', []), \
                mock.patch.object(pcfg, 'let_letter_case', 'none'):
            with self.assertLogs(self.translator.logger, level='DEBUG') as logs:
                for page_key in ('001.png', '002.png', '003.png'):
                    self.translator.translate_textblk_lst(project.pages[page_key], project=project,
                                                          page_key=page_key, full_page=True)
                    self._complete(project, page_key)
                    block = project.pages[page_key][0]
                    self.assertEqual(block.translation, '你好世界.A!')
                    block.translation = '你好\n世界.A!'
            self.assertNotIn('reason=snapshot-changed', '\n'.join(logs.output))
            self.assertEqual(self.translator._history_window.token_count, sum(
                page.token_count for page in self.translator._history_window.history))
            self.translator.set_stop_event(threading.Event())
            self.translator.translate_textblk_lst(project.pages['004.png'], project=project,
                                                  page_key='004.png', full_page=True)

        for messages in captured[1:3]:
            self.assertTrue(all(set(message) == {'role', 'content'} for message in messages))
            for message in messages:
                if message['role'] == 'assistant':
                    self.assertEqual(json.loads(message['content'])['1'], original)
        self.assertEqual(captured[1][1]['content'], captured[0][-1]['content'])
        self.assertEqual(captured[2][:len(captured[1]) - 1], captured[1][:-1])
        for message in captured[3]:
            if message['role'] == 'assistant':
                self.assertEqual(json.loads(message['content'])['1'], '你好\n世界.A!')

    def test_original_response_keeps_the_run_that_started_its_request(self) -> None:
        project = self._project(1)
        original_run = threading.Event()
        self.translator.set_stop_event(original_run)
        pcfg.module.llm_translate_context = LLMTranslateContext.HISTORY

        def translate(_profile, _messages, **_usage) -> str:
            self.translator.set_stop_event(threading.Event())
            return '{"1":"translated"}'

        with mock.patch.object(type(self.translator), 'profile', new_callable=mock.PropertyMock,
                               return_value=self.profile), \
                mock.patch.object(self.translator, 'all_model_loaded', return_value=True), \
                mock.patch.object(self.translator, '_request_translation', side_effect=translate):
            self.translator.translate_textblk_lst(project.pages['001.png'], project=project,
                                                  page_key='001.png', full_page=True)
        self.assertIs(self.translator._history_window.last_response.response_run, original_run)

    def test_vision_is_a_suffix_and_keeps_selected_translation_model(self):
        self.profile.model = 'selected-translation-model'
        self.profile.vision_model = 'ignored-ocr-model'
        project = self._project(1)
        project.read_img = mock.Mock(
            return_value=np.zeros((32, 24, 3), dtype=np.uint8)
        )
        vision = self.translator._vision_request_context(
            project,
            '001.png',
            self.profile,
        )

        text_messages, _ = self._assemble_request(
            ['source-1'],
            self.profile,
        )
        vision_messages, _ = self._assemble_request(
            ['source-1'],
            self.profile,
            vision_request=vision,
        )

        self.assertEqual(vision_messages[:-1], text_messages[:-1])
        vision_prompt = vision_messages[-1]['content'][0]['text']
        self.assertTrue(
            vision_prompt.startswith(text_messages[-1]['content']),
        )
        self.assertIn('infer the natural comic reading order', vision_prompt)
        self.assertIn('mapped to its original input ID', vision_prompt)
        self.assertNotIn(
            'infer the natural comic reading order',
            text_messages[-1]['content'],
        )
        self.assertEqual(
            vision_messages[-1]['content'][1]['type'],
            'image_url',
        )
        self.assertTrue(
            vision_messages[-1]['content'][1]['image_url']['url'].startswith(
                'data:image/jpeg;base64,'
            )
        )
        self.assertEqual(
            self.translator._api_args(
                self.profile,
                vision_messages,
            )['model'],
            self.profile.model,
        )

    def test_vision_scales_long_side_before_explicit_quality_encoding(self):
        project = self._project(1)
        source = np.zeros((2000, 1000, 3), dtype=np.uint8)
        resized = np.zeros((1536, 768, 3), dtype=np.uint8)
        project.read_img = mock.Mock(return_value=source)
        encoded = np.frombuffer(b'jpeg', dtype=np.uint8)

        with mock.patch(
            'ballontranslator.modules.translators.trans_llm.cv2.resize',
            return_value=resized,
        ) as resize, mock.patch(
            'ballontranslator.modules.llm_vision.cv2.imencode',
            return_value=(True, encoded),
        ) as imencode:
            self.translator._vision_request_context(
                project,
                '001.png',
                self.profile,
            )

        resize.assert_called_once_with(
            source,
            (768, 1536),
            interpolation=cv2.INTER_AREA,
        )
        self.assertEqual(imencode.call_args.args[1].shape, (1536, 768, 3))
        self.assertEqual(
            imencode.call_args.args[2],
            [int(cv2.IMWRITE_JPEG_QUALITY), 85],
        )

    def test_vision_image_is_encoded_once_across_translation_retries(self):
        project = self._project(1)
        project.pages['001.png'][0].translation = ''
        project.read_img = mock.Mock(
            return_value=np.zeros((32, 24, 3), dtype=np.uint8)
        )
        pcfg.module.llm_translate_vision = True
        self.translator.set_param_value('retry timeout', 0)

        with mock.patch.object(
            type(self.translator),
            'profile',
            new_callable=mock.PropertyMock,
            return_value=self.profile,
        ), mock.patch.object(
            self.translator,
            'all_model_loaded',
            return_value=True,
        ), mock.patch.object(
            self.translator,
            '_request_translation',
            side_effect=('not json', '{"1":"translated"}'),
        ) as request:
            self.translator.translate_textblk_lst(
                project.pages['001.png'],
                project=project,
                page_key='001.png',
                full_page=True,
            )

        project.read_img.assert_called_once_with('001.png')
        self.assertIs(
            request.call_args_list[0].args[1],
            request.call_args_list[1].args[1],
        )

    def test_build_copy_prompt_includes_glossary_but_not_project_history(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'terms.txt')
            with open(path, 'w', encoding='utf-8') as glossary_file:
                glossary_file.write('Hero->勇者\nMage->法师\n')
            pcfg.module.llm_glossary_path = path
            pcfg.module.llm_glossary_mode = LLMGlossaryMode.Matching

            prompt = self.translator.build_copy_prompt(['The Hero returns'])

        self.assertIn('"source":"Hero"', prompt)
        self.assertNotIn('"source":"Mage"', prompt)
        self.assertNotIn('"translations"', prompt)

    def test_blank_translations_are_requested_again_within_the_page(self) -> None:
        self.translator.set_stop_event(threading.Event())
        pcfg.module.llm_translate_context = LLMTranslateContext.HISTORY
        project = self._project(2)
        context = self._snapshot_request_context(project, '001.png', self.profile)
        with mock.patch.object(self.translator, '_request_translation', side_effect=(
            '{"1":"one","2":" ","3":null}', '{"1":"two","2":""}', '{"1":"three"}',
        )) as request:
            result = self._translate(
                ['src-a', 'src-b', 'src-c'], request_context=context, page_key='001.png',
            )

        self.assertEqual(result, ['one', 'two', 'three'])
        first, second, third = (call.args[1] for call in request.call_args_list)
        self.assertEqual(second[:len(first)], first)
        self.assertNotIn('src-a', second[-1]['content'])
        self.assertIn('src-b', second[-1]['content'])
        self.assertNotIn('src-b', third[-1]['content'])
        self.assertIn('src-c', third[-1]['content'])
        self.assertEqual(
            [call.kwargs['expected_translations'] for call in request.call_args_list],
            [3, 2, 1],
        )
        # Later pages must learn from the completed page, not from its blanks.
        response = self.translator._history_window.last_response
        self.assertEqual(response.snapshot.translations, ('one', 'two', 'three'))
        self.assertIsNone(response.codex_response)

    def test_text_left_in_the_source_language_is_requested_again(self) -> None:
        page = json.dumps({'1': '早安', '2': '今日は學校だ', '3': '大丈夫'}, ensure_ascii=False)
        sources = ['おはよう', '今日は学校だ', '大丈夫']
        with mock.patch.object(self.translator, '_request_translation', side_effect=(
            page, '{"1":"今天要上学"}',
        )) as request:
            self.assertEqual(self._translate(sources), ['早安', '今天要上学', '大丈夫'])
        refill = request.call_args_list[1].args[1][-1]['content']
        self.assertIn('学校', refill)
        self.assertNotIn('おはよう', refill)

        # A blank follow-up must not erase the text that is already there.
        with mock.patch.object(self.translator, '_request_translation', side_effect=(
            page, '{"1":""}', '{"1":""}',
        )):
            self.assertEqual(self._translate(sources)[1], '今日は學校だ')

    def test_history_skips_pages_left_in_the_source_language(self) -> None:
        pcfg.module.llm_translate_context = LLMTranslateContext.HISTORY
        project = self._project(3)
        project.pages['001.png'][0].text = ['行くよ']
        project.pages['001.png'][0].translation = '行くよ'
        for page_key in ('001.png', '002.png'):
            self._complete(project, page_key)
        context = self._snapshot_request_context(project, '003.png', self.profile)
        self.assertEqual(
            [page.snapshot.page_key for page in context.history], ['002.png'],
        )

    def test_unfilled_blanks_keep_the_translations_that_arrived(self) -> None:
        page = '{"1":"one","2":""}'
        cases = (
            ('still blank', (page, '{"1":""}', '{"1":""}'), 3),
            ('unusable answer', (page, 'not json', '{"9":"x"}'), 3),
            ('request failure', (page, RuntimeError('offline')), 2),
        )
        for name, responses, calls in cases:
            with self.subTest(name), mock.patch.object(
                self.translator, '_request_translation', side_effect=responses,
            ) as request:
                self.assertEqual(self._translate(['src-a', 'src-b']), ['one', ''])
                self.assertEqual(request.call_count, calls)

        with mock.patch.object(
            self.translator, '_request_translation', side_effect=(page, LLMRequestStopped()),
        ), self.assertRaises(LLMRequestStopped):
            self._translate(['src-a', 'src-b'])

    def test_cache_markers_leave_image_messages_unchanged(self) -> None:
        image_message = {'role': 'user', 'content': [{'type': 'text', 'text': 'page'}]}
        messages = [
            {'role': 'system', 'content': 'rules'}, image_message,
            {'role': 'assistant', 'content': '{}'}, {'role': 'user', 'content': 'again'},
        ]
        self.assertEqual(translation_cache_messages(messages)[1], image_message)


if __name__ == '__main__':
    unittest.main()
