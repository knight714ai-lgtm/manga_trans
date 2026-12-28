import os
import unittest
from typing import List, Set
from unittest.mock import Mock, patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from qtpy.QtCore import QCoreApplication, QEvent, Qt
from qtpy.QtGui import QKeySequence
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QApplication, QLabel, QMainWindow, QToolButton

from ballontranslator.ui import mainwindow
from ballontranslator.ui.mainwindow import MainWindow
from ballontranslator.ui.mainwindowbars import LeftBar, TitleBar
from ballontranslator.ui.shortcut_dialog import ShortcutDialog


def key_text(key) -> str:
    return QKeySequence(key).toString(QKeySequence.SequenceFormat.PortableText)


class ShortcutDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.window = QMainWindow()

    def tearDown(self) -> None:
        self.window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def listed_keys(self) -> Set[str]:
        dialog = ShortcutDialog(self.window)
        labels = dialog.findChildren(QLabel, 'ShortcutKey')
        return {
            key_text(part)
            for label in labels for part in label.text().split(' / ')
        }

    def registered_keys(self) -> List[str]:
        """Collect bindings from the menus, side bar and main window."""
        title_bar = TitleBar(self.window)
        left_bar = LeftBar(self.window)
        title_bar.fileToolBtn.setMenu(left_bar.create_file_menu(title_bar.fileToolBtn))
        actions = [
            action
            for button in title_bar.findChildren(QToolButton)
            if button.menu() is not None
            for action in button.menu().actions()
        ]
        keys = [key_text(action.shortcut()) for action in actions]
        keys.append(key_text(left_bar.runImgtransBtn.shortcut()))
        with patch.object(mainwindow, 'QShortcut') as shortcut:
            MainWindow.setupShortcuts(Mock())
        keys.extend(key_text(call.args[0]) for call in shortcut.call_args_list)
        return [key for key in keys if key]

    def test_every_registered_shortcut_is_listed(self) -> None:
        registered = self.registered_keys()
        self.assertIn('F1', registered)
        self.assertIn('Ctrl+Shift+T', registered)
        self.assertEqual(set(registered) - self.listed_keys(), set())
        self.assertEqual(len(registered), len(set(registered)))

    def test_reopening_reuses_the_window_and_escape_hides_it(self) -> None:
        self.window.shortcut_dialog = None
        MainWindow.show_shortcut_dialog(self.window)
        dialog = self.window.shortcut_dialog
        self.assertTrue(dialog.isVisible())
        QTest.keyClick(dialog, Qt.Key.Key_Escape)
        self.assertFalse(dialog.isVisible())
        MainWindow.show_shortcut_dialog(self.window)
        self.assertIs(self.window.shortcut_dialog, dialog)
        self.assertTrue(dialog.isVisible())
        dialog.close_button.click()
        self.assertFalse(dialog.isVisible())


if __name__ == '__main__':
    unittest.main()
