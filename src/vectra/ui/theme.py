"""Dark motion-capture studio theme."""

DARK_THEME = """
QWidget { background-color: #101216; color: #e5e7eb; font-family: Inter, 'Segoe UI', sans-serif; font-size: 10pt; }
QMainWindow, QDialog { background-color: #101216; }
QFrame#Panel, QGroupBox { background-color: #171a20; border: 1px solid #292e38; border-radius: 8px; }
QLabel#Muted { color: #858d9b; }
QLabel#SectionTitle { color: #aeb6c4; font-size: 9pt; font-weight: 700; letter-spacing: 1px; }
QPushButton { background-color: #252b35; border: 1px solid #343c49; border-radius: 6px; padding: 7px 12px; }
QPushButton:hover { background-color: #303947; border-color: #566277; }
QPushButton#Primary { background-color: #6d5dfc; border-color: #8175ff; color: white; font-weight: 700; }
QPushButton#Primary:hover { background-color: #8175ff; }
QPushButton#Danger { background-color: #51252b; border-color: #71323b; }
QCheckBox { spacing: 8px; }
QCheckBox::indicator { width: 17px; height: 17px; border: 1px solid #596477; border-radius: 4px; background-color: #11151b; }
QCheckBox::indicator:hover { border-color: #a5a0ff; }
QCheckBox::indicator:checked { background-color: #6d5dfc; border: 1px solid #a59cff; }
QCheckBox::indicator:unchecked:disabled { background-color: #191e26; border-color: #343c49; }
QCheckBox::indicator:checked:disabled { background-color: #49418f; border-color: #625aa5; }
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox { background-color: #11151b; border: 1px solid #303744; border-radius: 5px; padding: 6px; }
QListWidget, QTreeWidget, QTableWidget { background-color: #13161c; border: 1px solid #292e38; border-radius: 6px; }
QStatusBar { background-color: #15181e; color: #9ca5b4; border-top: 1px solid #292e38; }
QSplitter::handle { background-color: #292e38; width: 3px; }
QScrollArea { border: none; background: transparent; }
QScrollBar:vertical { background: #11151b; width: 10px; margin: 2px; border-radius: 5px; }
QScrollBar::handle:vertical { background: #3a4352; min-height: 28px; border-radius: 5px; }
QScrollBar::handle:vertical:hover { background: #59677d; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar:horizontal { background: #11151b; height: 10px; margin: 2px; border-radius: 5px; }
QScrollBar::handle:horizontal { background: #3a4352; min-width: 28px; border-radius: 5px; }
QPushButton:disabled, QComboBox:disabled { color: #687181; background: #1b2028; border-color: #292e38; }
QTextEdit, QPlainTextEdit { background: #0d1117; color: #dbe4f0; border: 1px solid #303744; border-radius: 6px; selection-background-color: #5145cd; }
QSlider::groove:horizontal { height: 4px; background: #303744; border-radius: 2px; }
QSlider::handle:horizontal { background: #8b80ff; width: 14px; margin: -5px 0; border-radius: 7px; }
QToolTip { background: #202630; color: #f3f4f6; border: 1px solid #465064; padding: 5px; }
"""
