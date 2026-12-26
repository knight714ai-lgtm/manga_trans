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

    def test_corrupt_config_is_backed_up_and_settings_save_again(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = os.path.join(tmpdir, 'config.json')
            style_dir = os.path.join(tmpdir, 'styles')
            corrupt_content = '{"broken_json": '
            with open(cfg_path, 'w', encoding='utf-8') as f:
                f.write(corrupt_content)

            original_protected = cfg_mod._corrupt_config_protected
            original_created = cfg_mod.config_created_on_load
            original_backup = cfg_mod.corrupt_config_backup
            original_pcfg = cfg_mod.pcfg
            try:
                cfg_mod.pcfg = cfg_mod.ProgramConfig()
                with patch.object(shared, 'CONFIG_PATH', cfg_path), \
                        patch.object(shared, 'DEFAULT_TEXTSTYLE_DIR', style_dir), \
                        patch.object(cfg_mod.pcfg, 'text_styles_path', os.path.join(style_dir, 'default.json')):
                    cfg_mod.load_config(cfg_path)
                    self.assertTrue(cfg_mod.config_load_failed())
                    with open(cfg_path, 'r', encoding='utf-8') as f:
                        self.assertEqual(f.read(), corrupt_content)
                    backups = [name for name in os.listdir(tmpdir) if name.startswith('config.json.corrupt.')]
                    self.assertEqual(len(backups), 1)
                    with open(os.path.join(tmpdir, backups[0]), 'r', encoding='utf-8') as f:
                        self.assertEqual(f.read(), corrupt_content)
                    self.assertEqual(cfg_mod.corrupt_config_backup, os.path.join(tmpdir, backups[0]))
                    self.assertTrue(cfg_mod.save_config())
                    cfg_mod.load_config(cfg_path)
                    self.assertFalse(cfg_mod.config_load_failed())

                    # Without a backup the unreadable file is the only copy left.
                    with open(cfg_path, 'w', encoding='utf-8') as f:
                        f.write(corrupt_content)
                    with patch.object(cfg_mod, 'atomic_copy_file', side_effect=OSError('denied')):
                        cfg_mod.load_config(cfg_path)
                    self.assertTrue(cfg_mod.config_load_failed())
                    self.assertFalse(cfg_mod.save_config())
                    with open(cfg_path, 'r', encoding='utf-8') as f:
                        self.assertEqual(f.read(), corrupt_content)
                    self.assertTrue(cfg_mod.save_config(force=True))

                # Missing text_styles_path with missing default style dir creates default.json cleanly.
                import json
                with open(cfg_path, 'w', encoding='utf-8') as f:
                    json.dump({'text_styles_path': os.path.join(tmpdir, 'nonexistent', 'custom.json')}, f)
                with patch.object(shared, 'CONFIG_PATH', cfg_path), \
                        patch.object(shared, 'DEFAULT_TEXTSTYLE_DIR', style_dir):
                    cfg_mod.load_config(cfg_path)
                    self.assertTrue(os.path.exists(os.path.join(style_dir, 'default.json')))
                    self.assertEqual(cfg_mod.pcfg.text_styles_path, os.path.join(style_dir, 'default.json'))
            finally:
                cfg_mod._corrupt_config_protected = original_protected
                cfg_mod.config_created_on_load = original_created
                cfg_mod.corrupt_config_backup = original_backup
                cfg_mod.pcfg = original_pcfg

    def test_program_config_load_discards_non_mapping_module_sections(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = os.path.join(tmpdir, 'config.json')
            with open(cfg_path, 'w', encoding='utf-8') as f:
                f.write('{"module": "bad-module-value"}')
            loaded = cfg_mod.ProgramConfig.load(cfg_path)
            self.assertIsInstance(loaded.module, cfg_mod.ModuleConfig)


if __name__ == '__main__':
    unittest.main()
