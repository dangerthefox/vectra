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
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox { background-color: #11151b; border: 1px solid #303744; border-radius: 5px; padding: 6px; }
QListWidget, QTreeWidget, QTableWidget { background-color: #13161c; border: 1px solid #292e38; border-radius: 6px; }
QStatusBar { background-color: #15181e; color: #9ca5b4; border-top: 1px solid #292e38; }
QSplitter::handle { background-color: #292e38; width: 2px; }
"""
