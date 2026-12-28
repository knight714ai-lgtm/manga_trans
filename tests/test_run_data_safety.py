"""Failures and interruptions of a run must not lose pages, settings, or results."""

import importlib.util
import os
import tempfile
import threading
import time
import unittest
from types import MethodType, SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import numpy as np
from qtpy.QtCore import Qt
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QApplication

from ballontranslator.modules.context.errors import (
    is_quota_exhausted,
    provider_retry_delay,
)
from ballontranslator.modules.exceptions import (
    LLMProxyError,
    LLMRequestStopped,
    ModuleRunError,
)
from ballontranslator.modules.http_proxy import create_http_client
from ballontranslator.modules.inpaint import base as inpaint_base
from ballontranslator.modules.translators.base import BaseTranslator
from ballontranslator.ui import module_manager
from ballontranslator.ui.custom_widget import ImgtransProgressMessageBox, ProgressMessageBox
from ballontranslator.ui.io_thread import ImgSaveThread
from ballontranslator.ui.mainwindow import MainWindow
from ballontranslator.utils import global_callbacks, io_utils, message
from ballontranslator.utils.config import ModuleConfig, RunStatus, pcfg
from ballontranslator.utils.proj_imgtrans import ProjImgTrans
from ballontranslator.utils.textblock import TextBlock


PAGES = ('1.png', '2.png', '3.png')


class PipelineRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.config = ModuleConfig()
        for index in range(4):
            self.config.set_stage_enabled(index, False)
        for patcher in (
            patch.object(module_manager, 'cfg_module', self.config),
            patch.object(pcfg, 'module', self.config),
            patch.dict(global_callbacks._REGISTERED_CALLBACKS, clear=True),
            patch.object(module_manager, 'create_error_dialog'),
            patch.object(module_manager, 'create_info_dialog'),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        for name in PAGES:
            io_utils.imwrite(os.path.join(directory.name, name), np.zeros((32, 32, 3), np.uint8))
        self.project = ProjImgTrans(directory.name)
        for name in PAGES:
            self.project.pages[name] = [self._block(f'old {name}')]
        self.manager = self._manager()

    @staticmethod
    def _block(text: str) -> TextBlock:
        return TextBlock(
            xyxy=[2, 2, 20, 20], text=[text], translation=text, rich_text=f'<p>{text}</p>',
        )

    def _manager(self) -> module_manager.ModuleManager:
        manager = module_manager.ModuleManager(self.project)
        manager.progress_msgbox = Mock()
        manager.textdetect_thread = module_manager.TextDetectThread()
        manager.ocr_thread = module_manager.OCRThread()
        manager.translate_thread = module_manager.TranslateThread()
        manager.inpaint_thread = module_manager.InpaintThread()
        manager.imgtrans_thread = thread = module_manager.ImgtransThread(
            manager.textdetect_thread, manager.ocr_thread,
            manager.translate_thread, manager.inpaint_thread,
        )
        thread.imgtrans_proj = self.project
        thread.process_idx_to_page_idx = {}
        for worker in (
            manager, manager.textdetect_thread, manager.ocr_thread,
            manager.translate_thread, manager.inpaint_thread, thread,
        ):
            self.addCleanup(worker.deleteLater)
        return manager

    def _texts(self, attribute: str = 'translation') -> list:
        return [[getattr(blk, attribute) for blk in self.project.pages[name]] for name in PAGES]

    def _detector(self, detect) -> None:
        self.config.set_stage_enabled(0, True)
        self.manager.textdetect_thread.module = SimpleNamespace(
            detect=Mock(side_effect=detect), unload_model=lambda: False,
        )

    def _translator(self, translate, low_vram: bool = False, intensive: bool = True) -> Mock:
        self.config.set_stage_enabled(2, True)
        translator = SimpleNamespace(
            name='fake', lang_source='Japanese', lang_target='English', low_vram_mode=low_vram,
            is_computational_intensive=lambda: intensive, delay=lambda: 0,
            set_stop_event=Mock(), translate_textblk_lst=Mock(side_effect=translate),
            on_page_translation_finished=Mock(), unload_model=Mock(return_value=False),
        )
        self.manager.translate_thread.module = translator
        self.manager.translate_thread.translator = translator
        return translator

    def test_starting_a_run_keeps_every_queued_page_and_writes_a_backup(self) -> None:
        self.project.save()
        for detect in (True, False):
            with self.subTest(detect=detect):
                for index in range(3):
                    self.config.set_stage_enabled(index, detect or index > 0)
                window = SimpleNamespace(
                    backup_blkstyles=[], _run_imgtrans_wo_textstyle_update=False,
                    imgtrans_proj=self.project, canvas=SimpleNamespace(projstate_unsaved=False),
                    st_manager=Mock(), textPanel=Mock(), bottomBar=Mock(),
                    module_manager=Mock(),
                )
                window.bottomBar.textblockChecker.isChecked.return_value = False
                window.module_manager.pipelineRunning.return_value = False
                window._save_before_run = MethodType(MainWindow._save_before_run, window)
                before = self._texts('rich_text'), self._texts('text')
                MainWindow.on_run_imgtrans(window)
                window.module_manager.runImgtransPipeline.assert_called_once()
                self.assertEqual((self._texts('rich_text'), self._texts('text')), before)
                self.assertTrue(os.path.exists(self.project.proj_path + '.backup'))

    def _run_range(self, pages: list, **kwargs) -> list:
        """Run a page range and return the result files once saving ends."""
        writer = ImgSaveThread()
        self.addCleanup(writer.deleteLater)
        window = SimpleNamespace(
            backup_blkstyles=[], _run_imgtrans_wo_textstyle_update=False, tr=str,
            imgtrans_proj=self.project, canvas=SimpleNamespace(projstate_unsaved=False),
            st_manager=Mock(), textPanel=Mock(), bottomBar=Mock(), module_manager=Mock(),
            imsave_thread=writer,
        )
        window.bottomBar.textblockChecker.isChecked.return_value = False
        window.module_manager.pipelineRunning.return_value = False
        for name in ('_save_before_run', '_prepare_result_dir', '_export_unselected_pages'):
            setattr(window, name, MethodType(getattr(MainWindow, name), window))
        self.config.set_stage_enabled(0, True)
        MainWindow.on_run_imgtrans(window, pages_to_process=pages, **kwargs)
        self.assertEqual(window.module_manager.runImgtransPipeline.call_args.args, (pages,))
        self.assertTrue(writer.wait(5000))
        directory = self.project.local_result_dir()
        return sorted(os.listdir(directory)) if os.path.isdir(directory) else []

    def test_unselected_untouched_pages_are_saved_as_originals(self) -> None:
        original = np.full((32, 32, 3), 90, np.uint8)
        for name in ('1.png', '3.png'):
            io_utils.imwrite(os.path.join(self.project.directory, name), original)
            self.project.pages[name] = []
        with patch.object(pcfg, 'result_save_dir', ''), patch.object(pcfg, 'imgsave_ext', '.png'):
            self.assertEqual(self._run_range(['2.png']), [])
            self.assertEqual(self._run_range(list(PAGES), export_unselected=True), [])
            self.assertEqual(self._run_range(['2.png'], export_unselected=True), ['1.png', '3.png'])
            saved = io_utils.imread(os.path.join(self.project.local_result_dir(), '1.png'))
        np.testing.assert_array_equal(saved, original)

    def test_originals_never_replace_pages_that_were_worked_on(self) -> None:
        result_dir = self.project.local_result_dir()
        self.project.pages['1.png'] = []
        self.project.pages['3.png'] = []
        finished = os.path.join(result_dir, '1.jpg')
        io_utils.imwrite(finished, np.full((32, 32, 3), 200, np.uint8), ext='.jpg')
        with open(finished, 'rb') as f:
            before = f.read()
        with patch.object(pcfg, 'result_save_dir', ''), patch.object(pcfg, 'imgsave_ext', '.png'):
            io_utils.imwrite(self.project.get_inpainted_path('3.png'), np.zeros((32, 32, 3), np.uint8))
            # 1 has a result in another format, 2 has text, 3 has a cleaned background.
            self.project.pages['4.png'] = []
            self.project._image_info['4.png'] = {'finish_code': 0}
            self.assertEqual(self._run_range(['4.png'], export_unselected=True), ['1.jpg'])
        with open(finished, 'rb') as f:
            self.assertEqual(f.read(), before)

    def test_stopping_keeps_pages_the_run_never_reached(self) -> None:
        thread = self.manager.imgtrans_thread

        def detect(_img, _proj) -> tuple:
            if thread.detect_counter == 1:
                thread.requestStop()
            return np.zeros((32, 32), np.uint8), [self._block('new')]

        self._detector(detect)
        thread._imgtrans_pipeline()
        self.assertEqual(self._texts(), [['new'], ['new'], ['old 3.png']])

    def test_stopped_ocr_run_only_changes_the_page_it_finished(self) -> None:
        self.config.set_stage_enabled(1, True)
        for name in PAGES:
            self.project.pages[name][0].set_font_colors([1, 2, 3], [4, 5, 6])

        def run_ocr(_img, blocks) -> list:
            if self.manager.imgtrans_thread.ocr_counter:
                raise LLMRequestStopped()
            blocks[0].text = ['new']
            return blocks

        self.manager.ocr_thread.module = SimpleNamespace(name='fake', run_ocr=run_ocr)
        self.manager.imgtrans_thread._imgtrans_pipeline()
        self.assertEqual(self._texts('text'), [[['new']], [['old 2.png']], [['old 3.png']]])
        self.assertEqual(self._texts('rich_text'), [[''], ['<p>old 2.png</p>'], ['<p>old 3.png</p>']])
        for name in PAGES[1:]:
            self.assertEqual(list(self.project.pages[name][0].fg_colors), [1, 2, 3])

    def test_failed_translation_keeps_the_old_formatted_text(self) -> None:
        for intensive in (True, False):
            with self.subTest(parallel=not intensive):
                for name in PAGES:
                    self.project.pages[name] = [self._block('old')]

                def translate(blocks, *, page_key=None, **_kwargs) -> None:
                    if page_key == '2.png':
                        raise RuntimeError('failed')
                    blocks[0].translation = 'new'

                self._translator(translate, intensive=intensive)
                self.manager.imgtrans_thread._imgtrans_pipeline()
                self.assertTrue(self.manager.translate_thread.wait(5000))
                self.assertEqual(self._texts(), [['new'], ['old'], ['new']])
                self.assertEqual(self._texts('rich_text'), [[''], ['<p>old</p>'], ['']])

    def test_unreadable_page_is_skipped_and_never_reported_as_finished(self) -> None:
        with open(os.path.join(self.project.directory, '2.png'), 'wb') as broken:
            broken.write(b'not an image')
        for low_vram, intensive in ((False, True), (True, True), (False, False)):
            with self.subTest(low_vram=low_vram, intensive=intensive):
                self._detector(lambda *_: (np.zeros((32, 32), np.uint8), [self._block('new')]))
                translator = self._translator(lambda *_, **__: None, low_vram, intensive)
                self.config.set_stage_enabled(3, True)
                self.manager.inpaint_thread.module = SimpleNamespace(
                    inpaint=lambda img, *_: img, unload_model=lambda: False,
                )
                self.manager._run_finished = False
                self.manager._finished_page_count = 0
                pages, finished = [], Mock()
                self.manager.page_trans_finished.connect(pages.append)
                self.manager.imgtrans_pipeline_finished.connect(finished)
                thread = self.manager.imgtrans_thread
                thread._imgtrans_pipeline()
                self.assertTrue(self.manager.translate_thread.wait(5000))
                self.assertTrue(self.manager.proj_finished())
                for progress in range(1, 4):
                    self.manager.on_update_inpaint_progress(progress)
                self.manager.page_trans_finished.disconnect()
                self.manager.imgtrans_pipeline_finished.disconnect()
                self.assertEqual(pages, [0, 2])
                finished.assert_called_once()
                self.assertEqual(self.manager.failed_read_pages(), ['2.png'])
                self.assertEqual(translator.translate_textblk_lst.call_count, 2)
                self.assertFalse(self.project.get_page_progress('2.png', RunStatus.FIN_DET))

    def test_continue_does_not_merge_a_finished_detection_again(self) -> None:
        self.config.keep_exist_textlines = True
        self._detector(lambda *_: (np.full((32, 32), 255, np.uint8), [self._block('new')]))
        self.config.set_stage_enabled(1, True)
        self.manager.ocr_thread.module = SimpleNamespace(
            name='fake', run_ocr=Mock(side_effect=ModuleRunError('ocr', 'fake')),
        )
        thread = self.manager.imgtrans_thread
        thread._imgtrans_pipeline()
        self.assertEqual(len(self.project.pages['1.png']), 2)
        thread.clearStopRequest()
        self.manager.ocr_thread.module.run_ocr = Mock(side_effect=lambda _img, blocks: blocks)
        thread._imgtrans_pipeline()
        self.assertEqual([len(self.project.pages[name]) for name in PAGES], [2, 2, 2])
        self.assertTrue(thread.detect_finished())

    def test_lagging_progress_signals_report_each_page_and_the_run_once(self) -> None:
        self.config.set_stage_enabled(0, True)
        self.config.set_stage_enabled(2, True)
        thread = self.manager.imgtrans_thread
        thread.num_pages = 3
        thread.parallel_trans = True
        pages, finished = [], Mock()
        self.manager.page_trans_finished.connect(pages.append)
        self.manager.imgtrans_pipeline_finished.connect(finished)
        # The first update sees no translation; then the workers finish at once.
        thread.detect_counter = 1
        self.manager.on_update_detect_progress(1)
        self.assertEqual(pages, [])
        thread.detect_counter = thread.translate_thread.finished_counter = 3
        self.manager.on_update_detect_progress(2)
        for progress in (1, 2):
            self.manager.on_update_translate_progress(progress)
        self.manager.on_update_detect_progress(3)
        self.manager.on_update_translate_progress(3)
        self.manager.on_imgtrans_thread_stopped()
        self.assertEqual(pages, [0, 1, 2])
        finished.assert_called_once()

    def test_selected_block_run_finishes_once_after_every_outcome(self) -> None:
        self.project.set_current_img('1.png')
        self.project.mask_array[:] = 255
        blocks = self.project.pages['1.png']
        thread = self.manager.imgtrans_thread
        thread.post_process_mask = lambda mask: mask
        self.manager.ocr_thread.module = SimpleNamespace(run_ocr=lambda *_args, **_kwargs: None)
        translator = self._translator(lambda *_args, **_kwargs: None)
        translator.on_page_translation_finished = Mock()
        outcomes = {
            'success': lambda img, _mask: img,
            'failure': RuntimeError('inpaint failed'),
            'stopped': LLMRequestStopped(),
        }
        for label, outcome in outcomes.items():
            with self.subTest(outcome=label):
                events, page_run_finished = [], Mock()
                inpaint = Mock(side_effect=outcome)
                thread.inpaint_thread.module = SimpleNamespace(inpaint=inpaint)
                inpaint.side_effect = outcome
                self.manager._run_finished = True
                self.manager.imgtrans_pipeline_finished.connect(page_run_finished)
                thread.finish_blktrans.connect(lambda *_: events.append(inpaint.called))
                thread.clearStopRequest()
                with patch.object(module_manager, 'segment_text', side_effect=lambda im, mask, box: (mask, None, None)):
                    thread.job = lambda: thread._blktrans_pipeline(blocks, 2, [0], page_key='1.png')
                    thread.run()
                thread.finish_blktrans.disconnect()
                self.manager.on_imgtrans_thread_stopped()
                self.manager.imgtrans_pipeline_finished.disconnect()
                self.assertEqual(events, [True])
                page_run_finished.assert_not_called()

    def test_running_pipeline_rejects_a_second_run(self) -> None:
        release = threading.Event()
        thread = self.manager.imgtrans_thread
        thread.job = release.wait
        thread.start()
        try:
            self.assertTrue(self.manager.pipelineRunning())
            window = SimpleNamespace(
                module_manager=self.manager, imgtrans_proj=self.project, backup_blkstyles=['kept'],
            )
            stop_event = thread.stop_event
            MainWindow.on_run_imgtrans(window)
            self.manager.runBlktransPipeline([], 0, [])
            self.assertIs(thread.stop_event, stop_event)
            self.assertEqual(window.backup_blkstyles, ['kept'])
        finally:
            release.set()
            self.assertTrue(thread.wait(5000))
        self.assertFalse(self.manager.pipelineRunning())

    def test_finished_signal_allows_the_next_run_to_start(self) -> None:
        self.config.set_stage_enabled(0, True)
        thread = self.manager.imgtrans_thread
        thread.update_detect_progress.connect(self.manager.on_update_detect_progress)
        running = []
        self.manager.imgtrans_pipeline_finished.connect(
            lambda: running.append(self.manager.pipelineRunning())
        )

        def finish_slowly() -> None:
            thread.num_pages = thread.detect_counter = 3
            thread.update_detect_progress.emit(3)
            time.sleep(0.2)

        thread.job = finish_slowly
        thread.start()
        deadline = time.monotonic() + 5
        while not running and time.monotonic() < deadline:
            self.app.processEvents()
        self.assertEqual(running, [False])

    def test_unsaved_edits_are_committed_even_without_text_to_back_up(self) -> None:
        for name in PAGES:
            self.project.pages[name] = []
        window = SimpleNamespace(
            imgtrans_proj=self.project, st_manager=Mock(), canvas=Mock(projstate_unsaved=True),
            saveCurrentPage=Mock(return_value=True), imsave_thread=Mock(),
        )
        self.assertTrue(MainWindow._save_before_run(window, list(PAGES)))
        window.saveCurrentPage.assert_called_once()
        window.canvas.setProjSaveState.assert_called_once_with(False)

    def test_escape_cannot_expose_the_ui_of_a_running_pipeline(self) -> None:
        running = ImgtransProgressMessageBox()
        optional = ProgressMessageBox('saving')
        for dialog, visible in ((running, True), (optional, False)):
            self.addCleanup(dialog.deleteLater)
            dialog.show()
            QTest.keyClick(dialog, Qt.Key.Key_Escape)
            self.assertEqual(dialog.isVisible(), visible)
        running.hide()
        self.assertFalse(running.isVisible())

    def test_page_save_failure_is_reported_without_leaving_the_slot(self) -> None:
        window = SimpleNamespace(
            imgtrans_proj=self.project, backup_blkstyles=[], _render_only=False,
            _render_global_format=pcfg.global_fontformat, postprocess_translations=Mock(),
            _outline_text_on_artwork=Mock(),
            st_manager=Mock(textblk_item_list=[]), canvas=Mock(), pageList=Mock(),
            llmContextEditor=Mock(), saveCurrentPage=Mock(), tr=str, _llm_context_dirty=False,
            _run_imgtrans_wo_textstyle_update=False,
        )
        window.pageList.currentIndex.return_value.row.return_value = 0
        with patch.object(self.project, 'save', side_effect=RuntimeError('locked')), \
                patch('ballontranslator.ui.mainwindow.create_error_dialog') as dialog:
            MainWindow.on_pagtrans_finished(window, 0)
        dialog.assert_called_once()
        self.assertTrue(window._llm_context_dirty)
        window.canvas.setProjSaveState.assert_called_with(True)


class FileReplacementTests(unittest.TestCase):
    def test_brief_lock_is_retried_and_images_can_overwrite_a_held_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(io_utils, '_REPLACE_RETRY_DELAYS', (0, 0)):
            target = os.path.join(directory, 'a.png')
            io_utils.imwrite(target, np.zeros((4, 4, 3), np.uint8))
            replace, locked = os.replace, PermissionError('locked')
            with patch.object(io_utils.os, 'replace', side_effect=[locked, locked, None]) as attempts:
                io_utils.atomic_write_text(target + '.json', 'x')
            self.assertEqual(attempts.call_count, 3)
            with patch.object(io_utils.os, 'replace', side_effect=locked):
                io_utils.imwrite(target, np.full((4, 4, 3), 9, np.uint8))
                with self.assertRaises(PermissionError):
                    io_utils.atomic_write_text(target + '.json', 'x')
            self.assertIs(io_utils.os.replace, replace)
            self.assertTrue(np.all(io_utils.imread(target) == 9))
            self.assertFalse([name for name in os.listdir(directory) if name.startswith('.img-')])

    def test_merging_known_pages_keeps_the_page_list_order(self) -> None:
        project = ProjImgTrans()
        project.pages = {name: [] for name in ('1.png', '2.png', '10.png')}
        project.merge_from_proj_dict({'10.png': [], '2.png': []})
        self.assertEqual(list(project.pages), ['1.png', '2.png', '10.png'])
        self.assertEqual(project.pagename2idx('2.png'), 1)
        project.merge_from_proj_dict({'3.png': []})
        self.assertEqual(list(project.pages), ['1.png', '2.png', '3.png', '10.png'])


class ModuleFailureTests(unittest.TestCase):
    def test_legacy_translator_delay_reads_the_standardized_parameter(self) -> None:
        for params, expected in (
            ({'delay': {'value': 3.0}}, 3.0), ({'delay': 2}, 2.0), ({'delay': {'value': 'x'}}, 0.0), (None, 0.0),
        ):
            translator = SimpleNamespace(params=params)
            translator.get_param_value = MethodType(BaseTranslator.get_param_value, translator)
            self.assertEqual(BaseTranslator.delay(translator), expected)

    def test_proxy_is_never_bypassed_and_credentials_stay_private(self) -> None:
        with create_http_client('127.0.0.1:7890') as client:
            self.assertEqual({pattern.pattern for pattern in client._mounts}, {'http://', 'https://'})
        with self.assertRaises(LLMProxyError) as caught:
            create_http_client('bad://user:secret@host:1')
        self.assertNotIn('secret', str(caught.exception))
        self.assertIsNone(caught.exception.__context__)

    def test_billing_quota_and_compound_retry_delays_are_recognized(self) -> None:
        error = RuntimeError('You exceeded your current quota')
        self.assertFalse(is_quota_exhausted(error))
        error.code = 'insufficient_quota'
        self.assertTrue(is_quota_exhausted(error))
        for text, expected in (
            ('Please try again in 1.2s.', 1.2), ('try again in 6m0s', 360.0),
            ('retry in 1m30s', 90.0), ('retry in 250ms', 0.25), ('try again in 2 minutes', 120.0),
            ('try again in 1h2m', 3720.0), ('try again in 5 months', None),
        ):
            with self.subTest(text=text):
                delay = provider_retry_delay(RuntimeError(text))
                self.assertEqual(delay is None, expected is None)
                if expected is not None:
                    self.assertAlmostEqual(delay, expected)

    def test_ysg_without_enabled_labels_returns_an_empty_detection(self) -> None:
        from ballontranslator.modules.textdetector.detector_ysg import YSGYoloDetector

        result = SimpleNamespace(names={0: 'balloon'}, boxes=None, obb=None)
        detector = SimpleNamespace(
            model=SimpleNamespace(predict=lambda **_kwargs: [result]),
            get_param_value=lambda _key: 0.3, get_valid_labels=lambda: [],
        )
        mask, blocks = YSGYoloDetector._detect(detector, np.zeros((8, 9, 3), np.uint8))
        self.assertEqual((mask.shape, blocks), ((8, 9), []))

    def test_inpaint_memory_recovery(self) -> None:
        class OutOfMemory(RuntimeError):
            pass

        class Inpainter(inpaint_base.InpainterBase):
            params = {'device': {'value': 'cuda'}}

            def __init__(self, outcomes: list) -> None:
                super().__init__()
                self.outcomes, self.devices = outcomes, []

            def _inpaint(self, img, *_args, **_kwargs) -> np.ndarray:
                outcome = self.outcomes.pop(0)
                if isinstance(outcome, Exception):
                    raise outcome
                return img

            def moveToDevice(self, device: str, precision: str = None) -> None:
                self.devices.append(device)

        image, oom = np.zeros((2, 2, 3), np.uint8), OutOfMemory('oom')
        torch = SimpleNamespace(cuda=SimpleNamespace(OutOfMemoryError=OutOfMemory))
        with patch.object(inpaint_base, 'require_torch', return_value=torch):
            for outcomes, error, devices in (
                ([oom, None], None, []),
                ([oom, oom, None], None, ['cpu', 'cuda']),
                ([oom, ValueError('other')], ValueError, []),
                ([oom, oom, ValueError('cpu')], ValueError, ['cpu', 'cuda']),
            ):
                with self.subTest(outcomes=outcomes):
                    inpainter = Inpainter(list(outcomes))
                    if error is None:
                        self.assertIs(inpainter.memory_safe_inpaint(image, None), image)
                    else:
                        with self.assertRaises(error):
                            inpainter.memory_safe_inpaint(image, None)
                    self.assertEqual(inpainter.devices, devices)
            fixed = Inpainter([oom, oom])
            with patch.object(Inpainter, 'moveToDevice', inpaint_base.InpainterBase.moveToDevice), \
                    self.assertRaisesRegex(RuntimeError, 'oom'):
                fixed.memory_safe_inpaint(image, None)

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'requires torch')
    def test_cpu_fft_fallback_matches_the_native_result(self) -> None:
        import torch
        from ballontranslator.modules.inpaint import ffc

        torch.manual_seed(0)
        unit = ffc.FourierUnit(4, 4).eval()
        sample = torch.rand(1, 4, 16, 16)
        with torch.no_grad(), patch.object(ffc, 'FFT_OP_SUPPORT', True):
            expected = unit(sample)
            with patch.object(ffc, 'FFT_OP_SUPPORT', False):
                torch.testing.assert_close(unit(sample), expected)
            with patch.object(torch.fft, 'rfftn', side_effect=torch.cuda.OutOfMemoryError('oom')), \
                    self.assertRaises(torch.cuda.OutOfMemoryError):
                unit(sample)
            self.assertTrue(ffc.FFT_OP_SUPPORT)

    def test_unhandled_slot_exception_is_reported_once_per_source(self) -> None:
        def fail() -> None:
            raise ValueError('slot failure')

        with patch.object(message, '_reported_unhandled', set()), \
                patch.object(message, 'create_error_dialog') as dialog:
            for _ in range(2):
                try:
                    fail()
                except ValueError as error:
                    message.report_unhandled_exception(type(error), error, error.__traceback__)
        dialog.assert_called_once()


if __name__ == '__main__':
    unittest.main()
