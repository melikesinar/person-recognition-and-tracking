"""
Faz 5 height cue tests on a synthetic calibrated camera whose answers are known.
Run:  python tests/test_faz5_height.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from utils.config import Config  # noqa: E402
from utils.height import HeightModel, box_height  # noqa: E402

FRAME = (1080, 1920, 3)


def camera(cx=0.0, cy=-1000.0, cz=300.0):
    """A 1920x1080 camera 3 m high, looking at the floor point (0, 0) from the given position (cm)."""
    K = np.array([[1000.0, 0, 960], [0, 1000.0, 540], [0, 0, 1]])
    C = np.array([cx, cy, cz])
    z = np.array([0.0, 0.0, 100.0]) - C
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    return K @ np.column_stack([R, -R @ C])


def person_box(P, X, Y, height, width_cm=50.0):
    """Image box of a standing person (feet at (X, Y), top of the head at `height`)."""
    def proj(p):
        q = P @ np.array([*p, 1.0])
        return q[:2] / q[2]
    foot, head = proj((X, Y, 0.0)), proj((X, Y, height))
    left, right = proj((X - width_cm / 2, Y, 0.0)), proj((X + width_cm / 2, Y, 0.0))
    half = abs(right[0] - left[0]) / 2
    return (foot[0] - half, head[1], foot[0] + half, foot[1])


def test_height_is_recovered_anywhere_in_view():
    P = camera()
    for X, Y, h in [(0, 0, 175), (-150, 200, 160), (120, -300, 190)]:
        got = box_height(P, person_box(P, X, Y, h))
        assert abs(got - h) < 1.0, (X, Y, h, got)


def test_only_suitable_boxes_are_measured():
    P = camera()
    Config.CAMERA_PROJECTIONS = {0: P}
    hm = HeightModel()
    ok = person_box(P, 0, 0, 175)
    assert hm.measure(0, ok, FRAME, occluded=False) is not None
    assert hm.measure(0, ok, FRAME, occluded=True) is None                  # overlapped by someone
    assert hm.measure(1, ok, FRAME, occluded=False) is None                 # camera not calibrated
    x1, y1, x2, y2 = ok
    assert hm.measure(0, (x1, 0, x2, y2), FRAME, occluded=False) is None    # cut by the top border
    sitting = (x1, y2 - 1.2 * (x2 - x1), x2, y2)                            # wide, low box
    assert hm.measure(0, sitting, FRAME, occluded=False) is None
    Config.HEIGHT_CUE_ENABLED = False
    assert hm.measure(0, ok, FRAME, occluded=False) is None                 # switched off
    Config.HEIGHT_CUE_ENABLED = True


def test_camera_offset_is_removed_without_labels():
    """Camera 0 reads everyone 4 cm too tall, camera 1 4 cm too short: the same person must match."""
    hm = HeightModel()
    rng = np.random.default_rng(0)
    people = rng.normal(172, 8, size=40)
    for h in people:
        hm._remember(0, h + 4)
        hm._remember(1, h - 4)
    a = [(0, 180.0 + 4)] * 3
    b = [(1, 180.0 - 4)] * 3
    assert hm.gap(a, b) < 1.0, hm.gap(a, b)
    raw = HeightModel()                                    # no camera statistics yet: 8 cm apart
    assert abs(raw.gap(a, b) - 8.0) < 1e-6


def test_soft_penalty():
    assert HeightModel.penalty(None) == 0.0
    assert HeightModel.penalty(4.0) == 0.0                          # within the noise
    assert abs(HeightModel.penalty(20.0) - 0.045) < 1e-9            # (20 - 5) * 0.003


def test_person_gallery_and_merge():
    from tracking.person_manager import PersonManager
    from database.vector_index import VectorIndex
    from database.async_writer import NullDBWriter
    db = {}
    pm = PersonManager(db, NullDBWriter(), VectorIndex())
    v = np.ones(512, np.float32) / np.sqrt(512)
    a = pm.enroll_person([v], heights=[(0, 160.0), (0, 161.0)])
    b = pm.enroll_person([v], heights=[(0, 162.0)])
    assert pm.height_gap(a, [(0, 185.0)]) is None          # fewer than HEIGHT_MIN_SAMPLES stored
    pm.add_heights(a, [(0, 160.0)])
    assert abs(pm.height_gap(a, [(0, 185.0)]) - 25.0) < 1e-6
    pm.merge_identities(a, b)
    assert len(db[a]["heights"]) == 4


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(tests)} tests passed")
