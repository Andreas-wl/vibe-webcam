"""Unit tests for gesture rules using synthetic hands. Run: python -m pytest -q  (or python test_gestures.py)"""
import math

import numpy as np

import gestures as gs


def make_hand(ext, wrist=(500, 500), up=(0, -1), size=100.0, thumb_dir=None):
    """Synthetic right-ish hand. ext = dict finger->bool. 'up' = finger direction."""
    up = np.array(up, float)
    up /= np.linalg.norm(up)
    side = np.array([-up[1], up[0]])
    w = np.array(wrist, float)
    lm = np.zeros((21, 3), np.float32)
    lm[0, :2] = w
    bases = {"index": -0.35, "middle": -0.1, "ring": 0.12, "pinky": 0.32}
    idx = {"index": gs.INDEX, "middle": gs.MIDDLE, "ring": gs.RING, "pinky": gs.PINKY}
    for f, off in bases.items():
        mcp = w + up * size + side * off * size
        seg = 0.35 * size
        if ext[f]:
            pts = [mcp + up * seg * k for k in (0, 1, 2, 3)]
        else:   # curl: goes up one segment then back down toward the palm
            pip = mcp + up * seg
            pts = [mcp, pip, pip - up * seg * 0.6 + side * 0.05 * size, mcp - up * seg * 0.3]
        for j, p in zip(idx[f], pts):
            lm[j, :2] = p
    # thumb on the -side (toward index)
    cmc = w + up * 0.25 * size - side * 0.3 * size
    if ext["thumb"]:
        d = np.array(thumb_dir, float) if thumb_dir is not None else (-side * 0.8 + up * 0.4)
        d /= np.linalg.norm(d)
        pts = [cmc + d * 0.3 * size * k for k in (0, 1, 2, 3)]
    else:   # tucked across the palm
        pts = [cmc, cmc + up * 0.25 * size, w + up * 0.7 * size - side * 0.05 * size,
               w + up * 0.75 * size + side * 0.1 * size]
    for j, p in zip(gs.THUMB, pts):
        lm[j, :2] = p
    return lm


def E(t, i, m, r, p):
    return {"thumb": t, "index": i, "middle": m, "ring": r, "pinky": p}


def test_single():
    assert gs.classify_single(make_hand(E(1, 1, 1, 1, 1))) == "open_palm"
    assert gs.classify_single(make_hand(E(0, 1, 1, 0, 0))) == "peace"
    assert gs.classify_single(make_hand(E(1, 1, 0, 0, 0))) == "pistol"
    assert gs.classify_single(make_hand(E(0, 0, 0, 0, 0))) == "fist"
    # thumbs up: fingers pointing sideways, thumb pointing up
    th = make_hand(E(1, 0, 0, 0, 0), up=(1, 0), thumb_dir=(0, -1))
    assert gs.classify_single(th) == "thumbs_up"


def test_sideways_pistol():
    h = make_hand(E(1, 1, 0, 0, 0), up=(1, 0), thumb_dir=(0, -1))
    assert gs.classify_single(h) == "pistol"


def test_clone_and_tiger():
    a = make_hand(E(0, 1, 1, 0, 0), wrist=(500, 500), up=(0, -1))
    b = make_hand(E(0, 1, 1, 0, 0), wrist=(420, 420), up=(1, 0))
    assert gs.classify_two_hand_heuristic(a, b) == "clone"
    c = make_hand(E(0, 1, 1, 0, 0), wrist=(560, 500), up=(0, -1))
    assert gs.classify_two_hand_heuristic(a, c) == "tiger"
    far = make_hand(E(0, 1, 1, 0, 0), wrist=(1200, 500), up=(0, -1))
    assert gs.classify_two_hand_heuristic(a, far) is None


def test_grip():
    a = make_hand(E(0, 0, 0, 0, 0), wrist=(500, 500))
    b = make_hand(E(1, 1, 1, 1, 1), wrist=(560, 480), up=(0, 1))
    assert gs.classify_two_hand_heuristic(a, b) == "grip"


def test_pistol_trigger_flick():
    trig = gs.PistolTrigger()
    h = make_hand(E(1, 1, 0, 0, 0), up=(1, 0), thumb_dir=(0, -1))
    assert not trig.update(h, now=0.0)
    # rotate pointing direction upward by ~50 degrees
    up = (math.cos(-0.9), math.sin(-0.9))
    h2 = make_hand(E(1, 1, 0, 0, 0), up=up, thumb_dir=(0, -1))
    assert trig.update(h2, now=0.1)
    assert not trig.update(h2, now=0.15)   # cooldown


def test_knn():
    import tempfile, os
    path = os.path.join(tempfile.mkdtemp(), "s.json")
    k = gs.SealKNN(path)
    a = make_hand(E(0, 1, 1, 0, 0), wrist=(500, 500))
    b = make_hand(E(0, 0, 0, 0, 0), wrist=(600, 500))
    c = make_hand(E(1, 1, 1, 1, 1), wrist=(600, 500))
    for _ in range(5):
        k.add("ox", [a, b])
        k.add("rabbit", [a, c])
    k.save()
    k2 = gs.SealKNN(path)
    # translated + scaled copy should still match
    a2, b2 = a.copy(), b.copy()
    a2[:, :2] = a2[:, :2] * 1.3 + 50
    b2[:, :2] = b2[:, :2] * 1.3 + 50
    assert k2.predict([a2, b2])[0] == "ox"
    assert k2.predict([c, a])[0] == "rabbit"


def test_matcher():
    m = gs.JutsuMatcher()
    assert m.push("ox", 0) is None
    assert m.push("rabbit", 0.5) is None
    assert m.push("monkey", 1.0) == "chidori"
    assert m.push("clone", 2.0) == "kage_bunshin"
    assert m.push("horse", 3.0) is None
    assert m.push("tiger", 3.5) == "katon"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
