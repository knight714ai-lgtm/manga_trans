import threading
import unittest
from types import SimpleNamespace
from typing import Tuple
from unittest.mock import Mock, patch

import numpy as np
from qtpy.QtWidgets import QApplication

from ballontranslator.modules.exceptions import (
    LLMApiKeyRequiredError,
    LLMContentBlockedError,
    LLMModelRequiredError,
    LLMRequestStopped,
    LLMUserActionRequiredError,
    ModuleRunError,
)
from ballontranslator.modules.ocr.base import OCRBase, postprocess_ocr_text
from ballontranslator.modules.textdetector.base import TextDetectorBase
from ballontranslator.ui import module_manager
from ballontranslator.utils import global_callbacks, shared
from ballontranslator.utils.config import ModuleConfig, OCRTextPostprocess, RunStatus, pcfg
from ballontranslator.utils.proj_imgtrans import ProjImgTrans
from ballontranslator.utils.registry import ModuleSpec
from ballontranslator.utils.textblock import TextBlock
from ballontranslator.utils.text_processing import capitalize_sentences


class SuccessfulOCR(OCRBase):
    def _ocr_blk_list(self, _img, blk_list, *args, **kwargs):
        blk_list[0].text = ['new text']


class FailingOCR(OCRBase):
    def _ocr_blk_list(self, _img, blk_list, *args, **kwargs):
        blk_list[0].text = ['partial text']
        raise ValueError('ocr backend failed')


class MissingKeyOCR(OCRBase):
    def _ocr_blk_list(self, _img, blk_list, *args, **kwargs):
        blk_list[0].text = ['partial text']
        raise LLMApiKeyRequiredError('profile-1', 'Profile 1')


class MissingModelOCR(OCRBase):
    def _ocr_blk_list(self, _img, blk_list, *args, **kwargs):
        blk_list[0].text = ['partial text']
        raise LLMModelRequiredError('profile-1', 'Profile 1', vision=True)


class FailingDetector(TextDetectorBase):
    def _detect(self, _img, _proj):
        raise ValueError('detector backend failed')

    def setup_detector(self):
        pass


class ReloadableOCR(OCRBase):
    _load_model_keys = {'model'}
    params = {}

    def __init__(self):
        super().__init__()
        self.name = 'reloadable_ocr'
        self.model = None
        self.load_count = 0

    def _load_model(self):
        self.load_count += 1
        self.model = object()


class FakeOCRRegistry:
    def get_spec(self, module_name):
        return ModuleSpec(
            key=module_name,
            import_path='tests.fake_ocr',
            class_name='ReloadableOCR',
            dependencies=[],
        )

    def resolve_module(self, _module_name):
        return ReloadableOCR


class FakeManager:
    def __init__(self, thread):
        self.thread = thread

    def _thread_for_module_key(self, _module_key):
        return self.thread


class ModuleRunErrorTest(unittest.TestCase):

    def test_ocr_postprocesses_new_text_only_after_success(self):
        ocr = SuccessfulOCR()
        block = TextBlock(xyxy=[0, 0, 10, 10], text=['old text'])
        substitutions = [{
            'keyword': 'new',
            'sub': 'final',
            'use_reg': False,
            'case_sens': True,
        }]

        with patch.object(pcfg, 'ocr_sublist', substitutions):
            with patch.object(
                pcfg.module,
                'ocr_text_postprocess',
                OCRTextPostprocess.UPPERCASE,
            ):
                ocr.run_ocr(
                    np.zeros((12, 12, 3), dtype=np.uint8),
                    [block],
                )

        self.assertEqual(block.text, 'FINAL TEXT')

    def test_ocr_restores_existing_text_after_failure(self):
        ocr = FailingOCR()
        ocr.name = 'failing_ocr'
        block = TextBlock(xyxy=[0, 0, 10, 10], text=['old text'])

        with self.assertRaises(ModuleRunError) as caught:
            ocr.run_ocr(np.zeros((12, 12, 3), dtype=np.uint8), [block])

        self.assertEqual(block.text, ['old text'])
        self.assertEqual(caught.exception.module_key, 'ocr')
        self.assertEqual(caught.exception.module_name, 'failing_ocr')
        self.assertIsInstance(caught.exception.__cause__, ValueError)

    def test_ocr_preserves_llm_key_error_after_restoring_text(self):
        ocr = MissingKeyOCR()
        ocr.name = 'LLMOCR'
        block = TextBlock(xyxy=[0, 0, 10, 10], text=['old text'])

        with self.assertRaises(LLMApiKeyRequiredError):
            ocr.run_ocr(np.zeros((12, 12, 3), dtype=np.uint8), [block])

        self.assertEqual(block.text, ['old text'])

    def test_ocr_preserves_llm_model_error_after_restoring_text(self):
        ocr = MissingModelOCR()
        ocr.name = 'LLMOCR'
        block = TextBlock(xyxy=[0, 0, 10, 10], text=['old text'])

        with self.assertRaises(LLMModelRequiredError):
            ocr.run_ocr(np.zeros((12, 12, 3), dtype=np.uint8), [block])

        self.assertEqual(block.text, ['old text'])

    def test_text_detector_wraps_runtime_failure(self):
        detector = FailingDetector()
        detector.name = 'failing_detector'

        with self.assertRaises(ModuleRunError) as caught:
            detector.detect(np.zeros((12, 12, 3), dtype=np.uint8))

        self.assertEqual(caught.exception.module_key, 'textdetector')
        self.assertEqual(caught.exception.module_name, 'failing_detector')
        self.assertIsInstance(caught.exception.__cause__, ValueError)

    def test_unloaded_same_module_is_not_ready(self):
        thread = module_manager.ModuleThread('ocr', FakeOCRRegistry())
        thread.module = ReloadableOCR()
        manager = FakeManager(thread)

        ready = module_manager.ModuleManager._module_ready(
            manager, 'ocr', 'reloadable_ocr'
        )

        self.assertFalse(ready)

    def test_same_module_is_reloaded_through_prepare_thread(self):
        thread = module_manager.ModuleThread('ocr', FakeOCRRegistry())
        module = ReloadableOCR()
        thread.module = module

        thread._set_module('reloadable_ocr')

        self.assertTrue(thread.last_set_success)
        self.assertIs(thread.module, module)
        self.assertTrue(module.all_model_loaded())
        self.assertEqual(module.load_count, 1)

    def test_empty_ocr_restoration_skips_unusable_regions_and_restores_masked_pixels(self) -> None:
        config = ModuleConfig()
        for index in range(4):
            config.set_stage_enabled(index, index == 1)
        config.ocr_font_detect = False
        config.ocr_text_postprocess = OCRTextPostprocess.NONE
        image = np.full((16, 16, 3), 23, dtype=np.uint8)
        original_mask = np.zeros((16, 16), dtype=np.uint8)
        original_mask[3:5, 3:5] = 255
        original_mask[10:12, 10:12] = 255

        for xyxy, angle in (([24, 24, 28, 28], 0), ([24, 24, 28, 28], 45), ([0, 0, 1, 4], 0)):
            with self.subTest(xyxy=xyxy, angle=angle), \
                    patch.object(module_manager, 'cfg_module', config), \
                    patch.object(pcfg, 'module', config), \
                    patch.object(pcfg, 'restore_ocr_empty', True), \
                    patch.dict(global_callbacks._REGISTERED_CALLBACKS, clear=True):
                project = ProjImgTrans()
                x1, y1, x2, y2 = xyxy
                project.pages = {
                    'outside.png': [TextBlock(
                        xyxy=xyxy, angle=angle, text=['old'],
                        lines=[[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]],
                    )],
                    'inside.png': [TextBlock(
                        xyxy=[2, 2, 8, 8], text=['old'],
                        lines=[[[2, 2], [8, 2], [8, 8], [2, 8]]],
                    )],
                }
                project._image_info = {key: {'finish_code': 0} for key in project.pages}
                masks = {key: original_mask.copy() for key in project.pages}
                inpainted = {key: np.full_like(image, 99) for key in project.pages}
                project.read_img = Mock(return_value=image)
                project.load_mask_by_imgname = Mock(side_effect=masks.get)
                project.load_inpainted_by_imgname = Mock(side_effect=inpainted.get)
                project.save_mask = Mock()
                project.save_inpainted = Mock()
                workers = (
                    module_manager.TextDetectThread(), module_manager.OCRThread(),
                    module_manager.TranslateThread(), module_manager.InpaintThread(),
                )
                for worker in workers:
                    self.addCleanup(worker.deleteLater)
                ocr = workers[1].module = OCRBase()
                thread = module_manager.ImgtransThread(*workers)
                self.addCleanup(thread.deleteLater)
                with patch.object(ocr, 'ocr_img', return_value=''), \
                        patch.object(thread, 'start', side_effect=thread.run), \
                        patch.object(module_manager, 'create_error_dialog') as show_error:
                    thread.runImgtransPipeline(project)

                show_error.assert_not_called()
                self.assertEqual(thread.ocr_counter, 2)
                for key in project.pages:
                    self.assertEqual(project.pages[key], [])
                    self.assertTrue(project._image_info[key]['finish_code'] & RunStatus.FIN_OCR)
                np.testing.assert_array_equal(masks['outside.png'], original_mask)
                np.testing.assert_array_equal(inpainted['outside.png'], np.full_like(image, 99))
                expected_mask = original_mask.copy()
                expected_mask[2:8, 2:8] = 0
                expected_image = np.full_like(image, 99)
                expected_image[3:5, 3:5] = image[3:5, 3:5]
                np.testing.assert_array_equal(masks['inside.png'], expected_mask)
                np.testing.assert_array_equal(inpainted['inside.png'], expected_image)
                project.save_mask.assert_called_once()
                project.save_inpainted.assert_called_once()
                self.assertEqual(project.save_mask.call_args.args[0], 'inside.png')
                self.assertEqual(project.save_inpainted.call_args.args[0], 'inside.png')

    def _run_ocr_keeping_latin_text(self, source_language: str) -> Tuple[list, np.ndarray]:
        config = ModuleConfig()
        for index in range(4):
            config.set_stage_enabled(index, index == 1)
        config.translate_source = source_language
        mask = np.zeros((40, 40), dtype=np.uint8)
        mask[1:13, 1:21] = 255  # dilated past the title box
        mask[20:24, 4:8] = 255
        texts = iter(('FRAME', 'そよ', '!?'))

        def block(x1: int, y1: int, x2: int, y2: int) -> TextBlock:
            return TextBlock(
                xyxy=[x1, y1, x2, y2],
                lines=[[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]],
            )

        project = ProjImgTrans()
        project.pages = {'1.png': [
            block(3, 3, 19, 11), block(3, 19, 9, 25), block(25, 25, 35, 35),
        ]}
        project._image_info = {'1.png': {'finish_code': 0}}
        project.read_img = Mock(return_value=np.zeros((40, 40, 3), dtype=np.uint8))
        project.load_mask_by_imgname = Mock(return_value=mask)
        project.load_inpainted_by_imgname = Mock(return_value=None)
        project.save_mask = Mock()
        workers = (
            module_manager.TextDetectThread(), module_manager.OCRThread(),
            module_manager.TranslateThread(), module_manager.InpaintThread(),
        )
        for worker in workers:
            self.addCleanup(worker.deleteLater)
        ocr = workers[1].module = OCRBase()
        thread = module_manager.ImgtransThread(*workers)
        self.addCleanup(thread.deleteLater)

        def run_ocr(_img: np.ndarray, blocks: list) -> None:
            for item in blocks:
                item.text = [next(texts)]

        with patch.object(module_manager, 'cfg_module', config), \
                patch.object(pcfg, 'module', config), \
                patch.object(pcfg, 'restore_ocr_empty', False), \
                patch.object(pcfg, 'keep_latin_text', True), \
                patch.dict(global_callbacks._REGISTERED_CALLBACKS, clear=True), \
                patch.object(ocr, 'run_ocr', side_effect=run_ocr), \
                patch.object(thread, 'start', side_effect=thread.run), \
                patch.object(module_manager, 'create_error_dialog') as show_error:
            thread.runImgtransPipeline(project)
        show_error.assert_not_called()
        return [item.get_text() for item in project.pages['1.png']], mask

    def test_latin_text_stays_as_artwork_without_mask_outline(self) -> None:
        texts, mask = self._run_ocr_keeping_latin_text('日本語')

        self.assertEqual(texts, ['そよ', '!?'])
        self.assertFalse(mask[:15].any())
        self.assertTrue(mask[20:24, 4:8].all())

    def test_latin_text_is_translated_for_latin_source_languages(self) -> None:
        texts, mask = self._run_ocr_keeping_latin_text('English')

        self.assertEqual(texts, ['FRAME', 'そよ', '!?'])
        self.assertTrue(mask[1:13, 1:21].all())

    def test_released_mask_keeps_overlapping_remaining_block(self) -> None:
        mask = np.full((20, 20), 255, dtype=np.uint8)
        title = TextBlock(xyxy=[0, 0, 20, 20], lines=[[[0, 0], [20, 0], [20, 20], [0, 20]]])
        line = TextBlock(xyxy=[5, 5, 15, 10], lines=[[[5, 5], [15, 5], [15, 10], [5, 10]]])

        released = module_manager._released_mask_region(mask, [title], [line])

        self.assertFalse(released[5:10, 5:15].any())
        self.assertEqual(int(released.sum()), 400 - 50)


class FailedTranslationReportingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    @staticmethod
    def _translation_only_config() -> ModuleConfig:
        config = ModuleConfig()
        for index in range(4):
            config.set_stage_enabled(index, index == 2)
        return config

    def _project(self, pages=('page1.png', 'page2.png')) -> ProjImgTrans:
        project = ProjImgTrans()
        project.pages = {
            name: [TextBlock(xyxy=[0, 0, 10, 10], text=['source'])]
            for name in pages
        }
        project._image_info = {name: {'finish_code': 0} for name in project.pages}
        project._idx2pagename = dict(enumerate(project.pages))
        project.read_img = Mock(return_value=np.zeros((8, 8, 3), dtype=np.uint8))
        return project

    def _manager_with_workers(self, project: ProjImgTrans, translator):
        manager = module_manager.ModuleManager(project)
        self.addCleanup(manager.deleteLater)
        manager.progress_msgbox = SimpleNamespace(hide=Mock())
        manager.textdetect_thread = module_manager.TextDetectThread()
        manager.ocr_thread = module_manager.OCRThread()
        manager.translate_thread = module_manager.TranslateThread()
        manager.inpaint_thread = module_manager.InpaintThread()
        manager.translate_thread.module = manager.translate_thread.translator = translator
        manager.imgtrans_thread = module_manager.ImgtransThread(
            manager.textdetect_thread,
            manager.ocr_thread,
            manager.translate_thread,
            manager.inpaint_thread,
        )
        manager.imgtrans_thread.imgtrans_proj = project
        manager.imgtrans_thread.num_pages = len(project.pages)
        for worker in (
            manager.textdetect_thread,
            manager.ocr_thread,
            manager.translate_thread,
            manager.inpaint_thread,
            manager.imgtrans_thread,
        ):
            self.addCleanup(worker.deleteLater)
        return manager

    def test_serial_pipeline_reports_single_failed_page_once(self) -> None:
        config = self._translation_only_config()
        project = self._project(('page1.png', 'page2.png'))

        def translate_blocks(blk_list, *, project=None, page_key=None, full_page=False):
            if page_key == 'page1.png':
                raise RuntimeError('transient failure')
            blk_list[0].translation = 'translated'

        translator = SimpleNamespace(
            name='fake_translator',
            lang_source='Japanese',
            lang_target='English',
            low_vram_mode=False,
            is_computational_intensive=Mock(return_value=True),
            delay=Mock(return_value=0),
            set_stop_event=Mock(),
            translate_textblk_lst=Mock(side_effect=translate_blocks),
            on_page_translation_finished=Mock(),
        )
        manager = self._manager_with_workers(project, translator)

        with patch.object(module_manager, 'cfg_module', config), \
                patch.object(pcfg, 'module', config), \
                patch.dict(global_callbacks._REGISTERED_CALLBACKS, clear=True), \
                patch.object(module_manager, 'create_error_dialog'), \
                patch.object(module_manager, 'create_info_dialog') as show_info, \
                patch.object(module_manager.LOGGER, 'warning') as log_warning, \
                patch.object(shared, 'HEADLESS', False):
            manager.imgtrans_thread.imgtrans_proj = project
            manager.imgtrans_thread.clearStopRequest()
            manager.imgtrans_thread.process_idx_to_page_idx = {}
            manager.imgtrans_thread._imgtrans_pipeline()
            manager.finishImgtransPipeline()
            manager.finishImgtransPipeline()

        self.assertEqual(manager.failed_translation_pages(), ['page1.png'])
        show_info.assert_called_once()
        message = show_info.call_args.args[0]
        self.assertIn('1', message)
        self.assertIn('page1.png', message)
        self.assertIn('Continue', message)
        log_warning.assert_called_once()

        # Headless mode logs warning without opening a dialog, and a new run resets the list.
        manager._run_finished = False
        project2 = self._project(('page1.png', 'page2.png'))
        translator.translate_textblk_lst.side_effect = None
        with patch.object(module_manager, 'cfg_module', config), \
                patch.object(pcfg, 'module', config), \
                patch.dict(global_callbacks._REGISTERED_CALLBACKS, clear=True), \
                patch.object(module_manager, 'create_info_dialog') as show_info, \
                patch.object(shared, 'HEADLESS', True):
            manager.imgtrans_thread.imgtrans_proj = project2
            manager.imgtrans_thread.clearStopRequest()
            manager.imgtrans_thread.process_idx_to_page_idx = {}
            manager.imgtrans_thread._imgtrans_pipeline()
            manager.finishImgtransPipeline()

        self.assertEqual(manager.failed_translation_pages(), [])
        show_info.assert_not_called()

    def test_parallel_pipeline_ignores_user_stop_and_reports_on_action_required(self) -> None:
        config = self._translation_only_config()
        project = self._project(('page1.png', 'page2.png', 'page3.png'))

        def translate_blocks(blk_list, *, project=None, page_key=None, full_page=False):
            if page_key == 'page1.png':
                raise RuntimeError('boom')
            if page_key == 'page2.png':
                raise LLMRequestStopped()
            raise LLMUserActionRequiredError('quota gone')

        translator = SimpleNamespace(
            name='fake_translator',
            lang_source='Japanese',
            lang_target='English',
            low_vram_mode=False,
            is_computational_intensive=Mock(return_value=False),
            delay=Mock(return_value=0),
            set_stop_event=Mock(),
            translate_textblk_lst=Mock(side_effect=translate_blocks),
            on_page_translation_finished=Mock(),
        )
        manager = self._manager_with_workers(project, translator)
        stop_event = threading.Event()
        manager.translate_thread.imgtrans_proj = project
        manager.translate_thread.num_process_pages = 3
        manager.translate_thread.finished_counter = 0
        manager.translate_thread.pipeline_stop_event = stop_event
        manager.translate_thread.pipeline_pagekey_queue = ['page1.png', 'page2.png', 'page3.png']
        manager.imgtrans_thread.stop_event = stop_event

        with patch.object(module_manager, 'cfg_module', config), \
                patch.object(pcfg, 'module', config), \
                patch.object(module_manager, 'create_error_dialog'), \
                patch.object(module_manager, 'create_info_dialog') as show_info, \
                patch.object(module_manager.LOGGER, 'warning'), \
                patch.object(shared, 'HEADLESS', False):
            manager.translate_thread._run_translate_pipeline()
            manager.on_imgtrans_thread_stopped()

        # page2.png raised LLMRequestStopped and must NOT be counted as failed.
        self.assertEqual(manager.failed_translation_pages(), ['page1.png', 'page3.png'])
        show_info.assert_called_once()

    def test_blocked_page_is_explained_once_and_the_run_continues(self) -> None:
        def translate_blocks(blk_list, *, project=None, page_key=None, full_page=False):
            if page_key == 'page1.png':
                raise LLMContentBlockedError('Gemini', 'PROHIBITED_CONTENT')
            blk_list[0].translation = 'translated'

        for parallel in (False, True):
            with self.subTest(parallel=parallel):
                config = self._translation_only_config()
                config.llm_translate_vision = True
                project = self._project(('page1.png', 'page2.png'))
                translator = SimpleNamespace(
                    name='fake_translator',
                    lang_source='Japanese',
                    lang_target='English',
                    low_vram_mode=False,
                    is_computational_intensive=Mock(return_value=not parallel),
                    delay=Mock(return_value=0),
                    set_stop_event=Mock(),
                    translate_textblk_lst=Mock(side_effect=translate_blocks),
                    on_page_translation_finished=Mock(),
                )
                manager = self._manager_with_workers(project, translator)
                with patch.object(module_manager, 'cfg_module', config), \
                        patch.object(pcfg, 'module', config), \
                        patch.dict(global_callbacks._REGISTERED_CALLBACKS, clear=True), \
                        patch.object(module_manager, 'create_error_dialog') as show_error, \
                        patch.object(module_manager, 'create_info_dialog') as show_info, \
                        patch.object(shared, 'HEADLESS', False):
                    if parallel:
                        thread = manager.translate_thread
                        thread.imgtrans_proj = project
                        thread.num_process_pages = 2
                        thread.finished_counter = 0
                        thread.pipeline_stop_event = threading.Event()
                        thread.pipeline_pagekey_queue = list(project.pages)
                        thread._run_translate_pipeline()
                    else:
                        thread = manager.imgtrans_thread
                        thread.imgtrans_proj = project
                        thread.clearStopRequest()
                        thread.process_idx_to_page_idx = {}
                        thread._imgtrans_pipeline()
                    manager._report_failed_pages()
                    message = show_info.call_args.args[0]
                    config.llm_translate_vision = False
                    manager._report_failed_pages()
                    without_vision = show_info.call_args.args[0]

                self.assertEqual(
                    project.pages['page2.png'][0].translation, 'translated'
                )
                self.assertEqual(manager.failed_translation_pages(), ['page1.png'])
                show_error.assert_not_called()
                self.assertIn('Gemini blocked 1 page(s): page1.png', message)
                self.assertIn('Vision', message)
                self.assertNotIn('Vision', without_vision)
                self.assertNotIn('Continue', message)
                self.assertNotIn('Translation failed', message)

    def test_blocked_selection_explains_what_to_do(self) -> None:
        project = self._project(('page1.png',))
        translator = SimpleNamespace(
            set_stop_event=Mock(),
            translate_textblk_lst=Mock(side_effect=LLMContentBlockedError('Gemini')),
        )
        manager = self._manager_with_workers(project, translator)
        with patch.object(module_manager, 'create_error_dialog') as show_error, \
                patch.object(module_manager, 'create_info_dialog') as show_info:
            self.assertFalse(manager.imgtrans_thread._translate_textblocks(
                project.pages['page1.png'], project=project, page_key='page1.png',
            ))
        show_error.assert_not_called()
        self.assertIn('Gemini', show_info.call_args.args[0])
        self.assertEqual(manager.failed_translation_pages(), [])

    def test_run_reports_finished_pages_that_still_have_blank_translations(self) -> None:
        project = self._project(('page1.png', 'page2.png', 'page3.png', 'page4.png'))
        for index, page_key in enumerate(project.pages):
            project.pages[page_key] = [
                TextBlock(text=['src'], translation='done'),
                TextBlock(text=[''], translation=''),
                TextBlock(text=['src'], translation='' if index else 'done'),
            ]
            # page3 never finished translating and page4 is outside the run.
            if page_key != 'page3.png':
                project.update_page_progress(page_key, RunStatus.FIN_TRANSLATE)
        manager = self._manager_with_workers(project, SimpleNamespace())
        manager.imgtrans_thread.pages_to_process = ['page1.png', 'page2.png', 'page3.png']
        config = ModuleConfig()

        with patch.object(module_manager, 'cfg_module', config), \
                patch.object(module_manager, 'create_info_dialog') as show_info, \
                patch.object(shared, 'HEADLESS', False):
            self.assertEqual(manager.missing_translation_pages(), ['page2.png'])
            manager._report_failed_pages()
            message = show_info.call_args.args[0]
            self.assertIn('page2.png', message)
            self.assertNotIn('Continue', message)

            config.translate_target = '繁體中文'
            echoed = project.pages['page1.png'][0]
            echoed.text, echoed.translation = ['行くよ'], '行くよ'
            self.assertEqual(
                manager.missing_translation_pages(), ['page1.png', 'page2.png'],
            )
            # Copy Source keeps the source language on purpose.
            config.translator = 'Copy Source'
            self.assertEqual(manager.missing_translation_pages(), ['page2.png'])
            config.set_stage_enabled(2, False)
            self.assertEqual(manager.missing_translation_pages(), [])

    def test_failed_page_summary_truncates_beyond_twenty_pages(self) -> None:
        manager = module_manager.ModuleManager(ProjImgTrans())
        self.addCleanup(manager.deleteLater)
        pages = [f'p{i:02d}.png' for i in range(25)]
        msg = manager._format_failed_pages_message(failed_translation_pages=pages)
        self.assertIn('25', msg)
        self.assertIn('p19.png', msg)
        self.assertNotIn('p20.png', msg)
        self.assertIn('5 more', msg)

    def test_failed_pages_message_formats_each_stage_combination(self) -> None:
        manager = module_manager.ModuleManager(ProjImgTrans())
        self.addCleanup(manager.deleteLater)

        trans_only = manager._format_failed_pages_message(
            failed_translation_pages=['p1.png'],
            failed_inpaint_pages=[],
        )
        self.assertIn('Translation failed on 1 page(s): p1.png', trans_only)
        self.assertNotIn('Inpainting failed', trans_only)
        self.assertIn('Continue', trans_only)

        inpaint_only = manager._format_failed_pages_message(
            failed_translation_pages=[],
            failed_inpaint_pages=['p2.png'],
        )
        self.assertIn('Inpainting failed on 1 page(s): p2.png', inpaint_only)
        self.assertNotIn('Translation failed', inpaint_only)
        self.assertIn('Continue', inpaint_only)

        both = manager._format_failed_pages_message(
            failed_translation_pages=['p1.png'],
            failed_inpaint_pages=['p2.png'],
        )
        self.assertIn('Translation failed on 1 page(s): p1.png', both)
        self.assertIn('Inpainting failed on 1 page(s): p2.png', both)
        self.assertIn(
            'Translation failed on 1 page(s): p1.png\nInpainting failed on 1 page(s): p2.png',
            both,
        )
        self.assertIn('Continue', both)

        with patch.object(module_manager, 'create_info_dialog') as show_info, \
                patch.object(module_manager.LOGGER, 'warning') as log_warning, \
                patch.object(shared, 'HEADLESS', False):
            manager.imgtrans_thread = SimpleNamespace(
                failed_translation_pages=['p1.png'],
                failed_inpaint_pages=['p2.png'],
                translate_thread=None,
            )
            with patch.object(manager, 'failed_translation_pages', return_value=['p1.png']), \
                    patch.object(manager, 'failed_inpaint_pages', return_value=['p2.png']):
                manager._report_failed_pages()

        show_info.assert_called_once()
        self.assertEqual(show_info.call_args.args[0], both)
        self.assertEqual(log_warning.call_count, 2)

    def test_inpaint_failure_records_failed_page_and_clears_fin_inpaint(self) -> None:
        config = ModuleConfig()
        for index in range(4):
            config.set_stage_enabled(index, index == 3)
        project = self._project(('page1.png', 'page2.png', 'page3.png'))
        # Pre-mark page2 as FIN_INPAINT to ensure an exception clears stale status.
        project._image_info['page2.png']['finish_code'] = RunStatus.FIN_INPAINT
        project.load_mask_by_imgname = Mock(
            return_value=np.ones((8, 8), dtype=np.uint8) * 255
        )
        project.save_inpainted = Mock()

        def run_inpaint(img, mask, blk_list):
            if run_inpaint.calls == 1:
                run_inpaint.calls += 1
                raise RuntimeError('inpaint failure on page 2')
            run_inpaint.calls += 1
            return np.zeros_like(img)

        run_inpaint.calls = 0
        inpainter = SimpleNamespace(
            name='fake_inpainter',
            set_stop_event=Mock(),
            inpaint=Mock(side_effect=run_inpaint),
        )
        manager = self._manager_with_workers(project, translator=None)
        manager.inpaint_thread.module = inpainter

        with patch.object(module_manager, 'cfg_module', config), \
                patch.object(pcfg, 'module', config), \
                patch.dict(global_callbacks._REGISTERED_CALLBACKS, clear=True), \
                patch.object(module_manager, 'create_error_dialog'), \
                patch.object(module_manager, 'create_info_dialog') as show_info, \
                patch.object(module_manager.LOGGER, 'warning') as log_warning, \
                patch.object(shared, 'HEADLESS', False):
            manager.imgtrans_thread.clearStopRequest()
            manager.imgtrans_thread.process_idx_to_page_idx = {}
            manager.imgtrans_thread._imgtrans_pipeline()
            manager.finishImgtransPipeline()

        self.assertEqual(manager.imgtrans_thread.inpaint_counter, 3)
        self.assertTrue(project._image_info['page1.png']['finish_code'] & RunStatus.FIN_INPAINT)
        self.assertFalse(project._image_info['page2.png']['finish_code'] & RunStatus.FIN_INPAINT)
        self.assertTrue(project._image_info['page3.png']['finish_code'] & RunStatus.FIN_INPAINT)
        self.assertEqual(manager.failed_inpaint_pages(), ['page2.png'])
        show_info.assert_called_once()
        dialog_msg = show_info.call_args.args[0]
        self.assertIn('Inpainting failed on 1 page(s): page2.png', dialog_msg)
        self.assertIn('Continue', dialog_msg)
        log_warning.assert_called_once()

        # Subsequent successful run clears failed_inpaint_pages and marks all FIN_INPAINT.
        manager._run_finished = False
        inpainter.inpaint.side_effect = lambda img, mask, blk_list: np.zeros_like(img)
        with patch.object(module_manager, 'cfg_module', config), \
                patch.object(pcfg, 'module', config), \
                patch.dict(global_callbacks._REGISTERED_CALLBACKS, clear=True), \
                patch.object(module_manager, 'create_info_dialog') as show_info, \
                patch.object(shared, 'HEADLESS', False):
            manager.imgtrans_thread.clearStopRequest()
            manager.imgtrans_thread.process_idx_to_page_idx = {}
            manager.imgtrans_thread._imgtrans_pipeline()
            manager.finishImgtransPipeline()

        self.assertEqual(manager.failed_inpaint_pages(), [])
        self.assertTrue(project._image_info['page2.png']['finish_code'] & RunStatus.FIN_INPAINT)
        show_info.assert_not_called()

    def test_translate_finished_waits_for_translation_when_ocr_disabled(self) -> None:
        config = ModuleConfig()
        config.set_stage_enabled(0, False)  # detect off
        config.set_stage_enabled(1, False)  # ocr off
        config.set_stage_enabled(2, True)   # translate on
        config.set_stage_enabled(3, True)   # inpaint on

        project = self._project(('page1.png', 'page2.png'))
        manager = self._manager_with_workers(project, translator=None)
        manager.progress_msgbox = SimpleNamespace(
            hide=Mock(),
            updateInpaintProgress=Mock(),
            updateTranslateProgress=Mock(),
        )
        manager.imgtrans_thread.process_idx_to_page_idx = {0: 0, 1: 1}
        manager.imgtrans_thread.parallel_trans = True
        manager.imgtrans_thread.inpaint_counter = 2
        manager.translate_thread.finished_counter = 1
        finished_spy = Mock()
        manager.imgtrans_pipeline_finished.connect(finished_spy)

        with patch.object(module_manager, 'cfg_module', config), \
                patch.object(pcfg, 'module', config):
            self.assertFalse(manager.imgtrans_thread.translate_finished())
            self.assertFalse(manager.proj_finished())
            self.assertAlmostEqual(manager.progress()['translate'], 0.5)

            manager.on_update_inpaint_progress(2)
            finished_spy.assert_not_called()

            manager.translate_thread.finished_counter = 2
            self.assertTrue(manager.imgtrans_thread.translate_finished())
            self.assertTrue(manager.proj_finished())
            self.assertAlmostEqual(manager.progress()['translate'], 1.0)

            manager.on_update_translate_progress(2)
            finished_spy.assert_called_once()

            # When translate stage is disabled, translate_finished stays True even with OCR off.
            config.set_stage_enabled(2, False)
            manager.translate_thread.finished_counter = 0
            self.assertTrue(manager.imgtrans_thread.translate_finished())

    def test_imgtrans_thread_unexpected_exception_stops_pipeline(self) -> None:
        thread = module_manager.ImgtransThread(
            module_manager.TextDetectThread(),
            module_manager.OCRThread(),
            module_manager.TranslateThread(),
            module_manager.InpaintThread(),
        )
        self.addCleanup(thread.deleteLater)
        stopped_emitted = Mock()
        thread.pipeline_stopped.connect(stopped_emitted)
        thread.job = Mock(side_effect=OSError('unexpected IO error'))
        with patch.object(module_manager, 'create_error_dialog'):
            thread.clearStopRequest()
            thread.run()
        self.assertTrue(thread.isStopRequested())
        stopped_emitted.assert_called_once()

    def test_inpaint_action_required_clears_fin_inpaint_and_records_page(self) -> None:
        config = ModuleConfig()
        for index in range(4):
            config.set_stage_enabled(index, index == 3)
        project = self._project(('page1.png',))
        project._image_info['page1.png']['finish_code'] = RunStatus.FIN_INPAINT
        project.load_mask_by_imgname = Mock(return_value=np.ones((8, 8), dtype=np.uint8) * 255)
        inpainter = SimpleNamespace(
            name='fake_inpainter',
            set_stop_event=Mock(),
            inpaint=Mock(side_effect=LLMUserActionRequiredError('sign in needed')),
        )
        manager = self._manager_with_workers(project, translator=None)
        manager.inpaint_thread.module = inpainter
        with patch.object(module_manager, 'cfg_module', config), \
                patch.object(pcfg, 'module', config), \
                patch.dict(global_callbacks._REGISTERED_CALLBACKS, clear=True), \
                patch.object(module_manager, '_show_llm_user_action_required_dialog'), \
                patch.object(module_manager, 'create_info_dialog') as show_info, \
                patch.object(module_manager.LOGGER, 'warning'), \
                patch.object(shared, 'HEADLESS', False):
            manager.imgtrans_thread.clearStopRequest()
            manager.imgtrans_thread.process_idx_to_page_idx = {}
            manager.imgtrans_thread._imgtrans_pipeline()
            manager.on_imgtrans_thread_stopped()
        self.assertEqual(manager.failed_inpaint_pages(), ['page1.png'])
        self.assertFalse(project._image_info['page1.png']['finish_code'] & RunStatus.FIN_INPAINT)
        show_info.assert_called_once()

    def test_progress_handles_zero_pages_without_zero_division(self) -> None:
        manager = module_manager.ModuleManager(ProjImgTrans())
        self.addCleanup(manager.deleteLater)
        manager.imgtrans_thread = SimpleNamespace(num_pages=0, detect_counter=0, ocr_counter=0, inpaint_counter=0, translate_counter=0, parallel_trans=False, translate_thread=None)
        self.assertEqual(manager.progress(), {})


if __name__ == '__main__':
    unittest.main()
