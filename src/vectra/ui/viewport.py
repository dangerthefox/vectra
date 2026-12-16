"""Lightweight interactive-ready 2D projection of the live 3D skeleton."""
from __future__ import annotations
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QWidget


class SkeletonViewport(QWidget):
    """Draw a live skeleton, ground grid, and axis guide in the studio viewport."""
    BONES = (
        ("hip", "chest"), ("chest", "head"),
        ("chest", "left_shoulder"), ("left_shoulder", "left_elbow"),
        ("left_elbow", "left_hand"),
        ("chest", "right_shoulder"), ("right_shoulder", "right_elbow"),
        ("right_elbow", "right_hand"),
        ("hip", "left_knee"), ("left_knee", "left_foot"),
        ("hip", "right_knee"), ("right_knee", "right_foot"),
    )

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(320,240)
        self.setAutoFillBackground(False)
        self.joints: dict[str,list[float]] = {}

    def set_skeleton(self, joints: dict[str,list[float]]) -> None:
        self.joints = dict(joints)
        self.update()

    def paintEvent(self, event):
        painter=QPainter(self); painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(),QColor("#0b0e12"))
        w,h=self.width(),self.height()
        painter.setPen(QPen(QColor("#202936"),1))
        for i in range(-10,11):
            x=w/2+i*32
            painter.drawLine(int(x),int(h*.12),int(x),int(h*.92))
            y=h*.55+i*24
            painter.drawLine(int(w*.08),int(y),int(w*.92),int(y))
        painter.setPen(QPen(QColor("#4b5563"),1))
        painter.drawLine(int(w*.5),int(h*.08),int(w*.5),int(h*.92))
        painter.drawText(14,22,"WORLD SPACE  ·  LIVE SKELETON")
        if not self.joints:
            painter.setPen(QColor("#8993a4")); painter.drawText(self.rect(),Qt.AlignmentFlag.AlignCenter,"Waiting for reconstructed 3D joints")
            return
        values=list(self.joints.values())
        xs=[p[0] for p in values]; ys=[p[1] for p in values]
        cx=(min(xs)+max(xs))/2; span=max(max(xs)-min(xs),.8)
        scale=min(w*.58/span,h*.68/2.0)
        def screen(name):
            p=self.joints[name]
            return int(w*.5+(p[0]-cx)*scale),int(h*.82-(p[1]-.05)*scale)
        painter.setPen(QPen(QColor("#796cff"),4))
        for a,b in self.BONES:
            if a in self.joints and b in self.joints:
                painter.drawLine(*screen(a),*screen(b))
        for name,p in self.joints.items():
            x,y=screen(name)
            painter.setPen(Qt.PenStyle.NoPen); painter.setBrush(QColor("#63d7ff")); painter.drawEllipse(x-5,y-5,10,10)
            painter.setPen(QColor("#cbd5e1")); painter.drawText(x+8,y-5,name.replace("_"," "))
        painter.end()
