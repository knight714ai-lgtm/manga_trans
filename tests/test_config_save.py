import os
import tempfile
import unittest
from unittest.mock import patch

from ballontranslator.utils import config as cfg_mod
from ballontranslator.utils import shared


class ConfigSaveSafetyTests(unittest.TestCase):
    def test_save_config_and_styles_handle_os_replace_permission_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = os.path.join(tmpdir, 'config.json')
            style_path = os.path.join(tmpdir, 'styles.json')
            with open(cfg_path, 'w', encoding='utf-8') as f:
                f.write('{"keep": "config"}')
            with open(style_path, 'w', encoding='utf-8') as f:
                f.write('[{"keep": "style"}]')

            with patch.object(shared, 'CONFIG_PATH', cfg_path), \
                    patch.object(cfg_mod.pcfg, 'text_styles_path', style_path), \
                    patch('ballontranslator.utils.config.os.replace', side_effect=PermissionError('locked')):
                self.assertFalse(cfg_mod.save_config())
                self.assertFalse(cfg_mod.save_text_styles())
                with self.assertRaises(PermissionError):
                    cfg_mod.save_text_styles(raise_exception=True)

            self.assertFalse(os.path.exists(cfg_path + '.tmp'))
            self.assertFalse(os.path.exists(style_path + '.tmp'))
            with open(cfg_path, 'r', encoding='utf-8') as f:
                self.assertEqual(f.read(), '{"keep": "config"}')
            with open(style_path, 'r', encoding='utf-8') as f:
                self.assertEqual(f.read(), '[{"keep": "style"}]')

    def test_save_config_and_styles_do_not_raise_unbound_local_on_early_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = os.path.join(tmpdir, 'config.json')
            style_path = os.path.join(tmpdir, 'styles.json')
            with open(cfg_path, 'w', encoding='utf-8') as f:
                f.write('{"keep": "config"}')
            with open(style_path, 'w', encoding='utf-8') as f:
                f.write('[{"keep": "style"}]')

            with patch.object(shared, 'CONFIG_PATH', cfg_path), \
                    patch.object(cfg_mod.pcfg, 'text_styles_path', style_path), \
                    patch.object(cfg_mod, 'text_styles', [cfg_mod.FontFormat()]), \
                    patch('ballontranslator.utils.config.without_project_raster_effects', side_effect=RuntimeError('early boom')):
                self.assertFalse(cfg_mod.save_config())
                self.assertFalse(cfg_mod.save_text_styles())
                with self.assertRaisesRegex(RuntimeError, 'early boom'):
                    cfg_mod.save_text_styles(raise_exception=True)

            self.assertFalse(os.path.exists(cfg_path + '.tmp'))
            self.assertFalse(os.path.exists(style_path + '.tmp'))
            with open(cfg_path, 'r', encoding='utf-8') as f:
                self.assertEqual(f.read(), '{"keep": "config"}')
            with open(style_path, 'r', encoding='utf-8') as f:
                self.assertEqual(f.read(), '[{"keep": "style"}]')


if __name__ == '__main__':
    unittest.main()
