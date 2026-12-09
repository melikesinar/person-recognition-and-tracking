"""
Body height from a person's box, for a calibrated camera (Faz 5).

A box's pixel height says little on its own: the same person is 400 px tall
near the camera and 150 px far away. With the camera's projection matrix
P = K [R | t] (lens, position and angle, in centimetres) the real height can be
recovered:

    1. the feet (bottom centre of the box) stand on the floor (z = 0), so the
       floor homography H = P[:, (0, 1, 3)] maps them back to a floor point (X, Y);
    2. the top of the head is straight above that point at an unknown height Z;
       the image row of the box top gives one linear equation in Z.

The result is the height of the *box* (hair included, slightly more than body
height). It is only meaningful for a standing person whose whole body is
visible, so callers must check that (not cut by the frame border, not hidden
behind someone else, not sitting).
"""
from typing import Optional, Sequence

import numpy as np


def projection_matrix(K, rvec, tvec) -> np.ndarray:
    """3x4 camera matrix from intrinsics K (3x3), Rodrigues rotation and translation."""
    import cv2
    R, _ = cv2.Rodrigues(np.asarray(rvec, float).reshape(3, 1))
    return np.asarray(K, float).reshape(3, 3) @ np.column_stack([R, np.asarray(tvec, float).reshape(3)])


def floor_point(P: np.ndarray, u: float, v: float) -> np.ndarray:
    """Image pixel (u, v) on the floor -> floor coordinates (X, Y)."""
    H = P[:, [0, 1, 3]]
    p = np.linalg.solve(H, np.array([u, v, 1.0]))
    return p[:2] / p[2]


def height_at(P: np.ndarray, X: float, Y: float, v_top: float) -> float:
    """
    Height Z of the point above floor point (X, Y) that appears on image row v_top.
    Projection: v = (P1 . [X Y Z 1]) / (P2 . [X Y Z 1])  ->  linear in Z.
    """
    a1 = P[1, 0] * X + P[1, 1] * Y + P[1, 3]
    a2 = P[2, 0] * X + P[2, 1] * Y + P[2, 3]
    den = P[1, 2] - v_top * P[2, 2]
    if abs(den) < 1e-9:
        return float("nan")
    return float((v_top * a2 - a1) / den)


def box_height(P: np.ndarray, box: Sequence[float], foot_xy: Optional[Sequence[float]] = None) -> float:
    """
    Height (same unit as the calibration, usually cm) of the person in box [x1, y1, x2, y2].
    foot_xy: known floor position to use instead of the box bottom (for tests).
    """
    x1, y1, x2, y2 = box
    u = 0.5 * (x1 + x2)
    X, Y = foot_xy if foot_xy is not None else floor_point(P, u, y2)
    return height_at(P, X, Y, y1)


class HeightModel:
    """
    Height cue for the identity decisions (Faz 5).

    * Measures a box only when the camera is calibrated (Config.CAMERA_PROJECTIONS)
      and the box shows a standing person in full: not cut by the frame border,
      not overlapping anyone, tall enough in pixels, upright shape, plausible height.
    * Each camera's systematic error (a slightly wrong calibration makes everyone
      a few cm taller or shorter in that camera; measured on WILDTRACK: +2.2 /
      -1.9 / +0.3 cm) is removed without any labels: every camera's median of all
      measured people is shifted to the overall median.
    * A person's height is the median of their (corrected) samples. Two heights
      are compared with a soft penalty, not a hard rule: up to HEIGHT_TOLERANCE_CM
      is measurement noise, every cm beyond costs HEIGHT_PENALTY_PER_CM of the
      fused score. Measured on WILDTRACK, a hard "too different" rule caught only
      ~5% of look-alikes, while the soft penalty raised correct matches at a 1%
      wrong-match rate from 19.5% to ~24%.

    Samples are (camera_id, raw height cm); correction is applied when comparing,
    so samples taken before the camera offsets settled are still corrected later.
    """

    def __init__(self, keep_per_camera: int = 500):
        self.keep = keep_per_camera
        self._cam: dict = {}           # camera -> recent raw heights (all people)
        self._offset: dict = {}        # camera -> current offset (cm)

    # -------------------------------------------------------------- measuring

    def measure(self, camera_id, box, frame_shape, occluded: bool) -> Optional[float]:
        from utils.config import Config
        if not Config.HEIGHT_CUE_ENABLED or occluded:
            return None
        P = Config.CAMERA_PROJECTIONS.get(camera_id)
        if P is None:
            return None
        x1, y1, x2, y2 = (float(c) for c in box)
        fh, fw = frame_shape[:2]
        e = Config.HEIGHT_EDGE_MARGIN_PX
        bh, bw = y2 - y1, x2 - x1
        if x1 <= e or y1 <= e or x2 >= fw - e or y2 >= fh - e:
            return None                                 # cut by the frame border
        if bh < Config.HEIGHT_MIN_BOX_PX or bw <= 0 or bh / bw < Config.HEIGHT_MIN_ASPECT:
            return None                                 # too small, or not upright (sitting, bending)
        try:
            h = box_height(P, (x1, y1, x2, y2))
        except np.linalg.LinAlgError:
            return None
        lo, hi = Config.HEIGHT_RANGE_CM
        if not (lo <= h <= hi):
            return None
        self._remember(camera_id, h)
        return h

    def _remember(self, camera_id, h: float):
        from utils.config import Config
        samples = self._cam.setdefault(camera_id, [])
        samples.append(h)
        if len(samples) > self.keep:
            samples.pop(0)
        ready = {c: np.median(s) for c, s in self._cam.items() if len(s) >= Config.HEIGHT_OFFSET_MIN_SAMPLES}
        if len(ready) >= 2:
            overall = np.median(np.concatenate([self._cam[c] for c in ready]))
            self._offset = {c: float(m - overall) for c, m in ready.items()}

    # -------------------------------------------------------------- comparing

    def person_height(self, samples) -> Optional[float]:
        if not samples:
            return None
        return float(np.median([h - self._offset.get(c, 0.0) for c, h in samples]))

    def gap(self, a, b, min_a: int = 1, min_b: int = 1) -> Optional[float]:
        """|height(a) - height(b)| in cm, or None if either side has too few samples."""
        from utils.config import Config
        if not Config.HEIGHT_CUE_ENABLED or len(a or ()) < min_a or len(b or ()) < min_b:
            return None
        return abs(self.person_height(a) - self.person_height(b))

    @staticmethod
    def penalty(gap: Optional[float]) -> float:
        from utils.config import Config
        if gap is None:
            return 0.0
        return Config.HEIGHT_PENALTY_PER_CM * max(0.0, gap - Config.HEIGHT_TOLERANCE_CM)
