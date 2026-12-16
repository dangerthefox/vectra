"""OpenGL 3D scene viewport for the live full-body skeleton."""
from __future__ import annotations

import numpy as np
from PySide6.QtGui import QVector3D
from pyqtgraph.opengl import GLGridItem, GLLinePlotItem, GLScatterPlotItem, GLViewWidget


class GLSkeletonViewport(GLViewWidget):
    """Orbitable 3D skeleton viewer with a floor grid and XYZ axes."""
    BONES = (
        ("hip", "chest"), ("chest", "head"),
        ("chest", "left_shoulder"), ("left_shoulder", "left_elbow"),
        ("left_elbow", "left_hand"),
        ("chest", "right_shoulder"), ("right_shoulder", "right_elbow"),
        ("right_elbow", "right_hand"),
        ("hip", "left_knee"), ("left_knee", "left_foot"),
        ("hip", "right_knee"), ("right_knee", "right_foot"),
    )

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

        # MediaPipe world landmarks are body-relative and their orientation is
        # not guaranteed to match the viewport's floor plane. Align the
        # hip-to-head direction with the viewport's +Z axis for display only.
        # The source joint data is never modified, so OSC/VMC tracker output
        # keeps its original calibrated coordinates.
        upper = positions.get("head", positions.get("chest"))
        lower = positions.get("hip")
        if upper is not None and lower is not None:
            up = upper - lower
            length = float(np.linalg.norm(up))
            if np.isfinite(length) and length > 1e-6:
                up /= length
                target = np.array([0.0, 0.0, 1.0])
                cross = np.cross(up, target)
                sine = float(np.linalg.norm(cross))
                cosine = float(np.clip(np.dot(up, target), -1.0, 1.0))
                if sine > 1e-8:
                    axis = cross / sine
                    skew = np.array([[0.0, -axis[2], axis[1]],
                                     [axis[2], 0.0, -axis[0]],
                                     [-axis[1], axis[0], 0.0]])
                    rotation = np.eye(3) + skew * sine + (skew @ skew) * (1.0 - cosine)
                    positions = {name: rotation @ point for name, point in positions.items()}
                elif cosine < 0.0:
                    # Exact 180-degree case: flip around the horizontal X axis.
                    rotation = np.diag([1.0, -1.0, -1.0])
                    positions = {name: rotation @ point for name, point in positions.items()}

        line_points=[]
        for a,b in self.BONES:
            if a in positions and b in positions:
                line_points.extend((positions[a],positions[b]))
        self._bones.setData(pos=np.asarray(line_points,dtype=float).reshape(-1,3))
        points=np.asarray(list(positions.values()),dtype=float).reshape(-1,3)
        self._points.setData(pos=points)
        if points.size:
            # Calibration world coordinates are not guaranteed to be near the
            # viewport's startup origin. Reframe around each live skeleton so
            # valid triangulated points cannot sit outside the initial camera view.
            low = points.min(axis=0)
            high = points.max(axis=0)
            center = (low + high) / 2.0
            # The center is the point the camera looks at. Do not also set
            # the camera position to that same point: that collapses the
            # view direction to a zero-length vector and can distort the scene.
            self.opts["center"] = QVector3D(
                float(center[0]), float(center[1]), float(center[2])
            )
            span = float(np.max(high - low))
            self.setCameraPosition(distance=max(2.0, span * 3.2))
            self._has_framed_skeleton = True


def create_viewport(parent=None):
    """Create the real OpenGL viewport, falling back to the painter view if unavailable."""
    try:
        return GLSkeletonViewport(parent)
    except Exception:
        from vectra.ui.viewport import SkeletonViewport
        return SkeletonViewport(parent)
