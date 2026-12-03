"""OpenGL 3D scene viewport for the live full-body skeleton."""
from __future__ import annotations

import numpy as np
from PySide6.QtGui import QVector3D
from pyqtgraph.opengl import GLGridItem, GLLinePlotItem, GLScatterPlotItem, GLViewWidget


class GLSkeletonViewport(GLViewWidget):
    """Orbitable 3D skeleton viewer with a floor grid and XYZ axes."""
    BONES = (("hip","chest"),("chest","head"),("chest","left_elbow"),
             ("left_elbow","left_hand"),("chest","right_elbow"),
             ("right_elbow","right_hand"),("hip","left_knee"),
             ("left_knee","left_foot"),("hip","right_knee"),
             ("right_knee","right_foot"))

    def __init__(self,parent=None):
        super().__init__(parent)
        self.setBackgroundColor((11,14,18,255))
        self.opts["distance"]=4.2
        self.opts["elevation"]=17
        self.opts["azimuth"]=42
        self.opts["center"]=QVector3D(0,0,1.0)
        grid=GLGridItem()
        grid.setSize(4,4,0)
        grid.setSpacing(.25,.25,.25)
        grid.setColor((48,58,72,110))
        self.addItem(grid)
        self._add_axis((1,0,0,1),(0,0,0),(1,0,0))
        self._add_axis((0,1,0,1),(0,0,0),(0,1,0))
        self._add_axis((0,0.65,1,1),(0,0,0),(0,0,1))
        self._bones=GLLinePlotItem(pos=np.zeros((0,3)),color=(.48,.42,1,1),width=3,antialias=True,mode="lines")
        self._points=GLScatterPlotItem(pos=np.zeros((0,3)),size=9,color=(.35,.82,1,1),pxMode=True)
        self.addItem(self._bones); self.addItem(self._points)
        self._labels: dict[str,list[float]]={}
        self._has_framed_skeleton = False

    def _add_axis(self,color,start,end):
        item=GLLinePlotItem(pos=np.asarray([start,end],dtype=float),color=color,width=2,antialias=True)
        self.addItem(item)

    def set_skeleton(self,joints: dict[str,list[float]]) -> None:
        self._labels=dict(joints)
        positions={name:np.asarray([point[0],point[2],point[1]],dtype=float)
                   for name,point in joints.items() if len(point)==3}
        line_points=[]
        for a,b in self.BONES:
            if a in positions and b in positions:
                line_points.extend((positions[a],positions[b]))
        self._bones.setData(pos=np.asarray(line_points,dtype=float).reshape(-1,3))
        points=np.asarray(list(positions.values()),dtype=float).reshape(-1,3)
        self._points.setData(pos=points)
        if points.size and not self._has_framed_skeleton:
            # Frame once on the first valid pose. Reframing every inference frame
            # makes the camera chase detector noise and appear to flicker or jump.
            self.frame_skeleton(points)

    def frame_skeleton(self, points: np.ndarray | None = None) -> None:
        """Explicitly frame the current skeleton without moving on every update."""
        if points is None:
            points = self._points.pos
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        if not points.size:
            return
        low = points.min(axis=0)
        high = points.max(axis=0)
        center = (low + high) / 2.0
        self.opts["center"] = QVector3D(float(center[0]), float(center[1]), float(center[2]))
        span = float(np.max(high - low))
        self.setCameraPosition(
            pos=QVector3D(float(center[0]), float(center[1]), float(center[2])),
            distance=max(2.0, span * 3.2),
        )
        self._has_framed_skeleton = True


def create_viewport(parent=None):
    """Create the real OpenGL viewport, falling back to the painter view if unavailable."""
    try:
        return GLSkeletonViewport(parent)
    except Exception:
        from vectra.ui.viewport import SkeletonViewport
        return SkeletonViewport(parent)
