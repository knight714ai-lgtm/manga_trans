import json
import os
import tempfile
import unittest
from unittest.mock import patch

from ballontranslator.utils.proj_imgtrans import ProjImgTrans
from ballontranslator.utils.textblock import TextBlock


class ProjImgTransSaveTests(unittest.TestCase):
    def _project(self, directory: str) -> ProjImgTrans:
        proj = ProjImgTrans()
        proj.directory = directory
        proj.proj_path = os.path.join(directory, 'imgtrans_demo.json')
        proj.pages = {'001.png': [TextBlock(xyxy=[0, 0, 10, 10], text=['src'], translation='orig')]}
        proj._pagename2idx = {'001.png': 0}
        proj._idx2pagename = {0: '001.png'}
        proj._image_info = {'001.png': {'finish_code': 0}}
        proj.current_img = '001.png'
        return proj

    def test_save_failure_preserves_original_removes_tmp_and_chains_cause(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            proj = self._project(tmpdir)
            proj.save()
            with open(proj.proj_path, 'r', encoding='utf-8') as f:
                original_json = f.read()

            proj.pages['001.png'][0].translation = 'new-secret-marker'
            root_cause = ValueError('disk serialization failure')

            with patch.object(proj, 'to_dict', wraps=proj.to_dict) as to_dict_spy, \
                    patch('ballontranslator.utils.proj_imgtrans.json.dumps', side_effect=root_cause):
                with self.assertRaises(RuntimeError) as caught:
                    proj.save()

            self.assertEqual(to_dict_spy.call_count, 1)
            self.assertIs(caught.exception.__cause__, root_cause)
            self.assertIn(proj.proj_path, str(caught.exception))
            self.assertNotIn('new-secret-marker', str(caught.exception))
            self.assertFalse(os.path.exists(proj.proj_path + '.tmp'))
            with open(proj.proj_path, 'r', encoding='utf-8') as f:
                self.assertEqual(f.read(), original_json)

    def test_save_failure_ignores_tmp_cleanup_error_and_logs_warning(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            proj = self._project(tmpdir)
            proj.save()
            root_cause = OSError('write failed')

            with patch('ballontranslator.utils.proj_imgtrans.json.dumps', side_effect=root_cause), \
                    patch('ballontranslator.utils.proj_imgtrans.os.remove', side_effect=PermissionError('locked')), \
                    patch('ballontranslator.utils.proj_imgtrans.LOGGER.warning') as warning:
                with self.assertRaises(RuntimeError) as caught:
                    proj.save()

            self.assertIs(caught.exception.__cause__, root_cause)
            warning.assert_called_once()

    def test_save_with_backup_still_creates_backup_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            proj = self._project(tmpdir)
            proj.save()
            with open(proj.proj_path, 'r', encoding='utf-8') as f:
                first_json = f.read()

            proj.pages['001.png'][0].translation = 'updated'
            proj.save(keep_exist_as_backup=True)

            self.assertFalse(os.path.exists(proj.proj_path + '.tmp'))
            with open(proj.proj_path + '.backup', 'r', encoding='utf-8') as f:
                self.assertEqual(f.read(), first_json)
            with open(proj.proj_path, 'r', encoding='utf-8') as f:
                self.assertIn('updated', f.read())


if __name__ == '__main__':
    unittest.main()
