import os
import unittest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from qtpy.QtCore import QCoreApplication, QEvent, Qt
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QApplication

from ballontranslator.ui.config_card import ConfigCard


class ConfigCardTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.card = ConfigCard()
        self.switch = self.card.addSwitch('Name', 'Description')
        self.card.resize(400, 80)
        self.card.show()
        self.app.processEvents()

    def tearDown(self) -> None:
        self.card.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def test_clicking_a_row_or_its_switch_toggles_once(self) -> None:
        row = self.switch.parentWidget()
        changes = []
        self.switch.toggled.connect(changes.append)

        QTest.mouseClick(row, Qt.MouseButton.LeftButton)
        self.assertEqual(changes, [True])
        QTest.mouseClick(self.switch, Qt.MouseButton.LeftButton, pos=self.switch.rect().center())
        self.assertEqual(changes, [True, False])
        QTest.mouseClick(row, Qt.MouseButton.RightButton)
        self.assertEqual(changes, [True, False])

    def test_clicking_the_row_of_a_disabled_switch_does_nothing(self) -> None:
        self.switch.setEnabled(False)

        QTest.mouseClick(self.switch.parentWidget(), Qt.MouseButton.LeftButton)

        self.assertFalse(self.switch.isChecked())


if __name__ == '__main__':
    unittest.main()
