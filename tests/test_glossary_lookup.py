import os
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import requests
from qtpy.QtCore import QCoreApplication, QEvent, Qt
from qtpy.QtWidgets import QApplication, QDialog, QFileDialog

from ballontranslator.modules.context import glossary_lookup
from ballontranslator.modules.context.glossary import (
    GlossaryEntry,
    GlossaryError,
    load_glossary,
    save_text_glossary,
)
from ballontranslator.modules.context.glossary_lookup import (
    BANGUMI,
    WIKIPEDIA,
    GlossaryWork,
    build_name_entries,
    fetch_character_names,
    parse_wikipedia_names,
    search_works,
)
from ballontranslator.ui import glossary_lookup_dialog
from ballontranslator.ui.glossary_lookup_dialog import GlossaryLookupDialog
from ballontranslator.ui.run_pipeline_dialog import RunPipelineDialog
from ballontranslator.utils.config import pcfg
from ballontranslator.utils.llm_profiles import LLM_TRANSLATOR_KEY


def _response(data: dict) -> Mock:
    response = Mock()
    response.json.return_value = data
    return response


def _pairs(entries) -> dict:
    return {entry.source: entry.translation for entry in entries}


class NameParsingTest(unittest.TestCase):
    def test_reads_only_character_headings(self):
        page = (
            '<dt>胡蝶忍<span>（<span lang="ja">胡蝶 しのぶ／こちょう</span>，Kochou）'
            '</span><sup>[1]</sup></dt>'
            '<dt>伏黑惠（<span lang="ja">伏黒 恵（ふしぐろ めぐみ）</span>，Megumi）</dt>'
            '<h4>寺內清、中原澄（<span lang="ja">寺内 清、中原 澄</span>）</h4>'
            '<dt>妃英理／毛利英理（<span lang="ja">妃 英理</span>）</dt>'
            '<dt>領域展開「庭」（<span lang="ja">領域展開「庭」</span>）</dt>'
            '<dt>鎹鴉（官方名稱未知）</dt>'
            '<dd>最愛的歌（<span lang="ja">歌</span>）</dd>'
        )
        self.assertEqual(parse_wikipedia_names(page), [
            ('胡蝶 しのぶ', '胡蝶忍'),
            ('伏黒 恵', '伏黑惠'),
            ('寺内 清', '寺內清'),
            ('中原 澄', '中原澄'),
            ('妃 英理', '妃英理'),
        ])

    def test_splits_names_only_at_reliable_boundaries(self):
        entries = _pairs(build_name_entries([
            ('山田 リョウ', '山田涼'),
            ('江戸川コナン', '江戶川柯南'),
            ('千早愛音', '千早愛音'),
            ('高松燈', '高松燈'),
            ('愛音の母', '愛音的母親'),
        ]))
        self.assertEqual(entries['リョウ'], '涼')
        self.assertEqual(entries['コナン'], '柯南')
        self.assertEqual(entries['愛音'], '愛音')
        self.assertEqual(entries['高松燈'], '高松燈')
        self.assertNotIn('高松', entries)
        self.assertNotIn('の母', entries)

    def test_result_never_conflicts_and_matches_ocr_text(self):
        entries = build_name_entries([
            ('小嶋 元太', '小嶋元太'),
            ('小嶋 元次', '小島元次'),
            ('竈門 禰\U000e0100豆子', '竈門禰豆子'),
        ])
        self.assertEqual(_pairs(entries)['小嶋'], '小嶋')
        self.assertIn('禰豆子', _pairs(entries))
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'names.txt')
            save_text_glossary(path, entries, 'source')
            self.assertEqual(load_glossary(path), tuple(entries))


class SaveGlossaryTest(unittest.TestCase):
    def test_separator_characters_survive_and_conflicts_keep_the_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'names.txt')
            entries = (
                GlossaryEntry('人造人間18号', '人造人#18'),
                GlossaryEntry('A->B', '甲'),
            )
            save_text_glossary(path, entries)
            self.assertEqual(load_glossary(path), entries)
            with self.assertRaises(GlossaryError):
                save_text_glossary(path, (
                    GlossaryEntry('A', '甲'), GlossaryEntry('A', '乙'),
                ))
            self.assertEqual(load_glossary(path), entries)


class LookupRequestTest(unittest.TestCase):
    def test_one_unreachable_source_keeps_the_other(self):
        found = {'data': [
            {'id': 1, 'name': '作品', 'name_cn': '后藤'},
            {'id': 2, 'name': '作品 (1)', 'name_cn': ''},
            {'id': 3, 'name': '作品', 'name_cn': '后藤'},
        ]}
        with patch.object(
            glossary_lookup.requests, 'get',
            side_effect=requests.ConnectionError('offline'),
        ), patch.object(
            glossary_lookup.requests, 'post', return_value=_response(found),
        ):
            works, failed = search_works('作品', True)
        self.assertEqual(works, [GlossaryWork(BANGUMI, '1', '後藤')])
        self.assertEqual(failed, [WIKIPEDIA])

    def test_wikipedia_falls_back_to_the_work_page(self):
        missing = {'error': {'code': 'missingtitle'}}
        page = {'parse': {
            'text': '<dt>芙莉蓮（<span lang="ja">フリーレン</span>）</dt>',
        }}
        with patch.object(
            glossary_lookup.requests, 'get',
            side_effect=[_response(missing), _response(page)],
        ) as get:
            entries = fetch_character_names(
                GlossaryWork(WIKIPEDIA, '作品 (動畫)', '作品 (動畫)'), True
            )
        self.assertEqual(entries, [GlossaryEntry('フリーレン', '芙莉蓮')])
        self.assertEqual(
            [call.kwargs['params']['page'] for call in get.call_args_list],
            ['作品角色列表', '作品 (動畫)'],
        )

    def test_bangumi_reads_every_page_and_skips_untranslated_names(self):
        pages = [
            {'total': 101, 'data': [
                {'character': {'name': '長崎そよ', 'nameCN': '长崎爽世'}},
                {'character': {'name': 'MyGO!!!!!', 'nameCN': ''}},
            ]},
            {'total': 101, 'data': [
                {'character': {'name': '若葉睦', 'nameCN': '若叶睦'}},
            ]},
        ]
        with patch.object(
            glossary_lookup.requests, 'get',
            side_effect=[_response(page) for page in pages],
        ):
            entries = _pairs(fetch_character_names(
                GlossaryWork(BANGUMI, '1', '作品'), True
            ))
        self.assertEqual(entries['長崎そよ'], '長崎爽世')
        self.assertEqual(entries['若葉睦'], '若葉睦')
        self.assertNotIn('MyGO!!!!!', entries)


class GlossaryLookupDialogTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = os.path.join(folder.name, 'names.txt')
        for target, attribute, value in (
            (glossary_lookup_dialog, 'GLOSSARY_DIR', folder.name),
            (glossary_lookup_dialog, 'search_works', Mock(return_value=(
                [GlossaryWork(BANGUMI, '1', '作品')], [WIKIPEDIA],
            ))),
            (glossary_lookup_dialog, 'fetch_character_names', Mock(return_value=[
                GlossaryEntry('後藤', '後藤'), GlossaryEntry('ひとり', '一里'),
            ])),
            (QFileDialog, 'getSaveFileName', Mock(return_value=(self.path, ''))),
        ):
            patcher = patch.object(target, attribute, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.dialog = GlossaryLookupDialog(True)
        self.addCleanup(self.dialog.deleteLater)

    def _wait(self) -> None:
        deadline = time.monotonic() + 10
        while self.dialog._thread is not None:
            self.assertLess(time.monotonic(), deadline)
            self.app.processEvents()

    def _look_up(self) -> None:
        self.dialog.query_edit.setText('作品')
        self.dialog.search_button.click()
        self._wait()
        self.dialog.work_list.itemClicked.emit(self.dialog.work_list.item(0))
        self._wait()

    def test_saves_ticked_and_added_names(self):
        self._look_up()
        table = self.dialog.name_table
        self.assertEqual(
            table.item(1, 0).checkState(), Qt.CheckState.Unchecked
        )
        self.dialog.add_button.click()
        table.item(2, 0).setText('ぼっち')
        table.item(2, 1).setText('波奇')
        self.dialog.save_button.click()

        self.assertEqual(self.dialog.result(), QDialog.DialogCode.Accepted)
        self.assertEqual(self.dialog.saved_path, self.path)
        self.assertEqual(
            _pairs(load_glossary(self.path)),
            {'後藤': '後藤', 'ぼっち': '波奇'},
        )

    def test_conflicting_translations_are_not_saved(self):
        self._look_up()
        self.dialog.add_button.click()
        table = self.dialog.name_table
        table.item(2, 0).setText('後藤')
        table.item(2, 1).setText('后藤')
        self.dialog.save_button.click()
        self.assertEqual(self.dialog.saved_path, '')
        self.assertFalse(os.path.exists(self.path))

    def test_failed_lookup_can_be_retried(self):
        with patch.object(
            glossary_lookup_dialog, 'fetch_character_names',
            side_effect=requests.Timeout('slow'),
        ):
            self._look_up()
        self.assertEqual(self.dialog.name_table.rowCount(), 0)
        self.assertTrue(self.dialog.search_button.isEnabled())
        self._look_up()
        self.assertEqual(self.dialog.name_table.rowCount(), 2)

    def test_run_window_offers_the_lookup_for_chinese_and_uses_the_file(self):
        def save_glossary(dialog: GlossaryLookupDialog) -> None:
            dialog.saved_path = self.path

        with patch.multiple(
            pcfg.module, translate_target='English', llm_glossary_path=''
        ), patch.object(GlossaryLookupDialog, 'exec_', save_glossary):
            run_dialog = RunPipelineDialog(translator_metadata={
                'name': LLM_TRANSLATOR_KEY,
                'supported_tgt_list': ['English', '繁體中文'],
            })
            self.addCleanup(run_dialog.deleteLater)
            button = run_dialog.glossary_lookup_button
            self.assertTrue(button.isHidden())
            run_dialog.target_combobox.setCurrentText('繁體中文')
            self.assertFalse(button.isHidden())
            button.click()
            self.assertEqual(pcfg.module.llm_glossary_path, self.path)

    def test_closing_during_a_lookup_is_safe(self):
        def slow_search(_query, _traditional):
            time.sleep(0.2)
            return [], []

        with patch.object(
            glossary_lookup_dialog, 'search_works', slow_search
        ):
            dialog = GlossaryLookupDialog(True)
            dialog.query_edit.setText('作品')
            dialog.search_button.click()
            thread = dialog._thread
            destroyed = []
            thread.destroyed.connect(lambda: destroyed.append(True))
            dialog.reject()
            dialog.deleteLater()
            del dialog
            QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
            self.assertTrue(thread.wait(5000))
            deadline = time.monotonic() + 5
            while not destroyed and time.monotonic() < deadline:
                self.app.processEvents()
                QCoreApplication.sendPostedEvents(
                    None, QEvent.Type.DeferredDelete
                )
        self.assertTrue(destroyed)


if __name__ == '__main__':
    unittest.main()
