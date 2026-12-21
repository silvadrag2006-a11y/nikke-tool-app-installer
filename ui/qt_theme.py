"""Reverse: 1999 'St. Pavlov Arcanist Terminal' Dark-Gold QSS Theme."""

from __future__ import annotations

PALETTE = {
    "bg": "#121316",
    "surface": "#181A20",
    "card": "#1E2129",
    "panel": "#252933",
    "border": "#3A362E",
    "gold": "#C5A059",
    "gold_bright": "#E5C158",
    "bronze": "#8C733F",
    "text": "#E2DDD5",
    "muted": "#9E9585",
    "green": "#22C55E",
    "amber": "#F59E0B",
    "red": "#EF4444",
}

REVERSE_1999_QSS = """
QMainWindow, QWidget {
    background-color: #121316;
    color: #E2DDD5;
    font-family: "Segoe UI", sans-serif;
    font-size: 12px;
}

QFrame#RibbonBar, QFrame#CardFrame, QFrame#FooterBar {
    background-color: #1A1C23;
    border: 1px solid #3A362E;
    border-radius: 6px;
}

QFrame#ViewportHost {
    background-color: #08090C;
    border: 1px solid #C5A059;
    border-radius: 6px;
}

QLabel#BrandTitle {
    color: #E5C158;
    font-family: "Georgia", "Times New Roman", serif;
    font-size: 15px;
    font-weight: bold;
    letter-spacing: 1px;
    background: transparent;
}

QLabel#SectionTitle {
    color: #C5A059;
    font-family: "Georgia", "Times New Roman", serif;
    font-size: 12px;
    font-weight: bold;
    letter-spacing: 1px;
    background: transparent;
}

QLabel#MutedText {
    color: #9E9585;
    background: transparent;
}

QLabel#BadgeGreen {
    background-color: #143322;
    color: #4ADE80;
    border: 1px solid #22C55E;
    border-radius: 4px;
    padding: 3px 8px;
    font-weight: bold;
    font-size: 11px;
}

QLabel#BadgeAmber {
    background-color: #3B270A;
    color: #FBBF24;
    border: 1px solid #F59E0B;
    border-radius: 4px;
    padding: 3px 8px;
    font-weight: bold;
    font-size: 11px;
}

QLabel#BadgeRed {
    background-color: #3B1214;
    color: #FCA5A5;
    border: 1px solid #EF4444;
    border-radius: 4px;
    padding: 3px 8px;
    font-weight: bold;
    font-size: 11px;
}

QLabel#BadgeNeutral {
    background-color: #252933;
    color: #E2DDD5;
    border: 1px solid #4A453B;
    border-radius: 4px;
    padding: 3px 8px;
    font-weight: bold;
    font-size: 11px;
}

QPushButton {
    background-color: #222631;
    color: #E2DDD5;
    border: 1px solid #6E5B36;
    border-radius: 4px;
    padding: 5px 11px;
    font-weight: 600;
}

QPushButton:hover {
    background-color: #2F3442;
    border-color: #E5C158;
    color: #FFFFFF;
}

QPushButton:pressed {
    background-color: #191C24;
}

QPushButton#GoldButton {
    background-color: #C5A059;
    color: #121316;
    border: 1px solid #E5C158;
    font-weight: bold;
}

QPushButton#GoldButton:hover {
    background-color: #E5C158;
}

QPushButton#GreenButton {
    background-color: #1B4D30;
    color: #DCFCE7;
    border: 1px solid #22C55E;
    font-weight: bold;
}

QPushButton#GreenButton:hover {
    background-color: #22C55E;
    color: #052E16;
}

QPushButton#DangerButton {
    background-color: #7F1D1D;
    color: #FFFFFF;
    border: 1px solid #EF4444;
    font-weight: bold;
}

QPushButton#DangerButton:hover {
    background-color: #EF4444;
}

QTabWidget::pane {
    border: 1px solid #3A362E;
    background-color: #14161B;
    border-radius: 5px;
    top: -1px;
}

QTabBar::tab {
    background-color: #1A1C23;
    color: #9E9585;
    border: 1px solid #2E2B25;
    border-bottom: none;
    border-top-left-radius: 5px;
    border-top-right-radius: 5px;
    padding: 7px 14px;
    margin-right: 3px;
    font-weight: 600;
}

QTabBar::tab:selected {
    background-color: #242731;
    color: #E5C158;
    border-color: #C5A059;
}

QTabBar::tab:hover:!selected {
    color: #E2DDD5;
    background-color: #20232C;
}

QLineEdit, QComboBox, QSpinBox {
    background-color: #101217;
    color: #E2DDD5;
    border: 1px solid #3F3A30;
    border-radius: 4px;
    padding: 4px 8px;
}

QLineEdit:focus, QComboBox:focus, QSpinBox:focus {
    border-color: #C5A059;
}

QComboBox QAbstractItemView {
    background-color: #1A1C23;
    color: #E2DDD5;
    selection-background-color: #C5A059;
    selection-color: #121316;
    border: 1px solid #C5A059;
}

QTextEdit, QPlainTextEdit {
    background-color: #0B0D11;
    color: #E2DDD5;
    border: 1px solid #2E2B25;
    border-radius: 4px;
    font-family: "Consolas", monospace;
    font-size: 11px;
    padding: 6px;
}

QTableWidget {
    background-color: #0E1015;
    alternate-background-color: #151820;
    color: #E2DDD5;
    gridline-color: #262932;
    border: 1px solid #2E2B25;
    border-radius: 4px;
    selection-background-color: #3D3320;
    selection-color: #E5C158;
}

QHeaderView::section {
    background-color: #1E2129;
    color: #C5A059;
    border: none;
    border-bottom: 1px solid #6E5B36;
    padding: 5px 8px;
    font-weight: bold;
}

QCheckBox {
    color: #E2DDD5;
    spacing: 6px;
    background: transparent;
}

QCheckBox::indicator {
    width: 15px;
    height: 15px;
    border: 1px solid #8C733F;
    border-radius: 3px;
    background-color: #101217;
}

QCheckBox::indicator:checked {
    background-color: #C5A059;
    border-color: #E5C158;
}

QScrollBar:vertical {
    background: #121316;
    width: 9px;
    margin: 0;
}

QScrollBar::handle:vertical {
    background: #3D3A32;
    border-radius: 4px;
    min-height: 24px;
}

QScrollBar::handle:vertical:hover {
    background: #C5A059;
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
}
"""
