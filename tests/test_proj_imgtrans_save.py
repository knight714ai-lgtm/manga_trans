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

    def test_save_with_backup_preserves_main_project_on_replace_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            proj = self._project(tmpdir)
            proj.save()
            with open(proj.proj_path, 'r', encoding='utf-8') as f:
                original_json = f.read()

            proj.pages['001.png'][0].translation = 'new-version'
            real_replace = os.replace

            def fail_final_replace(src: str, dst: str) -> None:
                if dst == proj.proj_path:
                    raise PermissionError('locked target')
                real_replace(src, dst)

            with patch('ballontranslator.utils.proj_imgtrans.os.replace', side_effect=fail_final_replace):
                with self.assertRaises(RuntimeError):
                    proj.save(keep_exist_as_backup=True)

            self.assertTrue(os.path.exists(proj.proj_path))
            with open(proj.proj_path, 'r', encoding='utf-8') as f:
                self.assertEqual(f.read(), original_json)
            self.assertTrue(os.path.exists(proj.proj_path + '.backup'))

    def test_load_from_json_without_prior_project_and_malformed_image_info(self) -> None:
        from ballontranslator.utils.proj_imgtrans import ProjectLoadFailureException

        proj = ProjImgTrans()
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_json = os.path.join(tmpdir, 'bad.json')
            with open(bad_json, 'w', encoding='utf-8') as f:
                f.write('{broken')
            with self.assertRaises(ProjectLoadFailureException):
                proj.load_from_json(bad_json)

            img_path = os.path.join(tmpdir, '001.png')
            from PIL import Image
            import numpy as np
            Image.fromarray(np.zeros((4, 4, 3), dtype=np.uint8)).save(img_path)

            proj.directory = tmpdir
            proj.new_pages = ['stale.png']
            proj.load_from_dict({'pages': {}, 'image_info': 'not-a-dict'})
            self.assertNotIn('stale.png', proj.new_pages)
            self.assertIsInstance(proj._image_info['001.png'], dict)


if __name__ == '__main__':
    unittest.main()
