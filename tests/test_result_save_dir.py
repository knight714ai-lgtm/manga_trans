import json
import os
import os.path as osp
import tempfile
import unittest
from unittest.mock import patch

from ballontranslator.utils.config import ProgramConfig, pcfg
from ballontranslator.utils.proj_imgtrans import ProjImgTrans


class ResultSaveDirTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = directory.name
        self.shared = osp.join(self.root, 'finished')
        config = patch.object(pcfg, 'result_save_dir', self.shared)
        config.start()
        self.addCleanup(config.stop)

    def _project(self, *parts: str) -> ProjImgTrans:
        project = ProjImgTrans()
        project.directory = osp.join(self.root, *parts)
        os.makedirs(project.directory, exist_ok=True)
        return project

    def test_default_keeps_results_inside_the_project(self) -> None:
        project = self._project('Manga A')
        with patch.object(pcfg, 'result_save_dir', ''):
            path = project.prepare_result_dir()
        self.assertEqual(path, osp.join(project.directory, 'result'))
        self.assertEqual(os.listdir(path), [])

    def test_each_manga_uses_its_own_named_subfolder(self) -> None:
        for name in ('Manga A', '(C108) [社團 (作者)] 作品名!'):
            project = self._project(name)
            expected = osp.join(self.shared, name)
            self.assertEqual(project.prepare_result_dir(), expected)
            self.assertEqual(osp.dirname(project.get_result_path('001.webp')), expected)
            open(project.get_result_path('001.webp'), 'w').close()
            # Later pages and later sessions keep using the same folder.
            self.assertEqual(self._project(name).prepare_result_dir(), expected)

    def test_same_folder_name_does_not_overwrite_another_manga(self) -> None:
        first = self._project('Series 1', 'Chapter 1')
        second = self._project('Series 2', 'Chapter 1')
        self.assertEqual(first.prepare_result_dir(), osp.join(self.shared, 'Chapter 1'))
        self.assertEqual(second.prepare_result_dir(), osp.join(self.shared, 'Chapter 1 (2)'))
        self.assertEqual(first.result_dir(), osp.join(self.shared, 'Chapter 1'))
        self.assertEqual(second.result_dir(), osp.join(self.shared, 'Chapter 1 (2)'))

    def test_originals_and_unrelated_files_are_never_overwritten(self) -> None:
        project = self._project('Manga A')
        original = osp.join(project.directory, '001.png')
        with open(original, 'w') as f:
            f.write('original')
        # Choosing the parent of the manga would otherwise resolve to the manga.
        with patch.object(pcfg, 'result_save_dir', self.root):
            path = project.prepare_result_dir()
            self.assertEqual(path, osp.join(self.root, 'Manga A (2)'))
            self.assertNotEqual(project.get_result_path('001.png'), original)
        os.makedirs(osp.join(self.shared, 'Manga A'))
        self.assertEqual(project.result_dir(), osp.join(self.shared, 'Manga A'))
        open(osp.join(self.shared, 'Manga A', 'note.txt'), 'w').close()
        self.assertEqual(project.result_dir(), osp.join(self.shared, 'Manga A (2)'))

    def test_invalid_saved_value_is_discarded(self) -> None:
        path = osp.join(self.root, 'config.json')
        for value, expected in ((None, ''), (3, ''), (self.shared, self.shared)):
            with open(path, 'w', encoding='utf8') as f:
                json.dump({'result_save_dir': value}, f)
            self.assertEqual(ProgramConfig.load(path).result_save_dir, expected)
        with open(path, 'w', encoding='utf8') as f:
            json.dump({}, f)
        self.assertEqual(ProgramConfig.load(path).result_save_dir, '')
