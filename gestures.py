"""Gesture recognition from MediaPipe hand landmarks.

Landmarks are 21 points per hand, as an (21, 3) numpy array in PIXEL coords
(x, y, z) of the (already mirrored) frame.

Single-hand gestures use rules on finger geometry.
Two-hand seals (Naruto) use a few built-in heuristics plus an optional
kNN classifier trained on your own hands (record mode).
"""
from __future__ import annotations

import json
import math
import os
import time
from collections import deque

import numpy as np

WRIST = 0
THUMB = (1, 2, 3, 4)          # cmc, mcp, ip, tip
INDEX = (5, 6, 7, 8)          # mcp, pip, dip, tip
MIDDLE = (9, 10, 11, 12)
RING = (13, 14, 15, 16)
PINKY = (17, 18, 19, 20)


def _d(a, b):
    return float(np.linalg.norm(a[:2] - b[:2]))


def hand_size(lm):
    """Wrist -> middle MCP distance: a stable scale for one hand."""
    return max(_d(lm[WRIST], lm[MIDDLE[0]]), 1e-6)


def palm_center(lm):
    return lm[[WRIST, INDEX[0], MIDDLE[0], RING[0], PINKY[0]], :2].mean(axis=0)


def fingers_extended(lm):
    """Return dict finger -> bool (thumb, index, middle, ring, pinky)."""
    w = lm[WRIST]
    out = {}
    for name, (mcp, pip, dip, tip) in (("index", INDEX), ("middle", MIDDLE),
                                       ("ring", RING), ("pinky", PINKY)):
        # extended when the tip is clearly farther from the wrist than the PIP joint
        out[name] = _d(lm[tip], w) > _d(lm[pip], w) * 1.15
    s = hand_size(lm)
    t_tip, t_ip = lm[THUMB[3]], lm[THUMB[2]]
    away_from_palm = _d(t_tip, lm[INDEX[0]]) > 0.55 * s
    longer_than_ip = _d(t_tip, lm[PINKY[0]]) > _d(t_ip, lm[PINKY[0]]) * 1.05
    out["thumb"] = bool(away_from_palm and longer_than_ip)
    return out


def classify_single(lm):
    """Rule based single-hand gesture. Returns a name or None."""
    f = fingers_extended(lm)
    s = hand_size(lm)
    th, ix, md, rg, pk = f["thumb"], f["index"], f["middle"], f["ring"], f["pinky"]

    if th and ix and md and rg and pk:
        return "open_palm"
    if ix and md and not rg and not pk:
        return "peace"
    if th and ix and not md and not rg and not pk:
        return "pistol"
    if ix and not th and not md and not rg and not pk:
        return "point"
    if th and not ix and not md and not rg and not pk:
        # thumb must actually point up
        if lm[THUMB[3]][1] < lm[THUMB[1]][1] - 0.45 * s:
            return "thumbs_up"
        return None
    if not th and not ix and not md and not rg and not pk:
        return "fist"
    return None


def _dir(lm, finger):
    v = lm[finger[3], :2] - lm[finger[0], :2]
    n = np.linalg.norm(v)
    return v / n if n > 1e-6 else v


def classify_two_hand_heuristic(h1, h2):
    """Built-in seals that work without training.

    clone : both hands index+middle out, fingers crossed (~perpendicular)
    tiger : both hands index+middle out, pointing up together
    grip  : one fist, one open palm, close together (Chidori wrist grab)
    """
    s = (hand_size(h1) + hand_size(h2)) / 2
    if _d(palm_center(h1), palm_center(h2)) > 2.6 * s:
        return None
    f1, f2 = fingers_extended(h1), fingers_extended(h2)

    def two_fingers(f):
        return f["index"] and f["middle"] and not f["ring"] and not f["pinky"]

    if two_fingers(f1) and two_fingers(f2):
        d1, d2 = _dir(h1, INDEX), _dir(h2, INDEX)
        cos = abs(float(np.dot(d1, d2)))
        if cos < 0.6:           # > ~53 degrees apart -> crossed
            return "clone"
        if d1[1] < -0.6 and d2[1] < -0.6:   # both pointing up
            return "tiger"
        return None

    g1, g2 = classify_single(h1), classify_single(h2)
    if {g1, g2} == {"fist", "open_palm"}:
        return "grip"
    return None


# ---------------------------------------------------------------- kNN seals
SEAL_KEYS = {
    ord("1"): "tiger", ord("2"): "horse", ord("3"): "clone",
    ord("4"): "ox", ord("5"): "rabbit", ord("6"): "monkey",
    ord("7"): "snake", ord("8"): "ram", ord("9"): "dog",
}


def seal_feature(hands):
    """Translation/scale invariant feature of 1 or 2 hands (sorted by x)."""
    hands = sorted(hands, key=lambda h: h[WRIST][0])
    pts = np.concatenate([h[:, :2] for h in hands], axis=0).astype(np.float64)
    pts -= pts.mean(axis=0)
    rms = math.sqrt(float((pts ** 2).sum(axis=1).mean())) or 1.0
    return (pts / rms).ravel()


class SealKNN:
    def __init__(self, path, k=5, threshold=0.22):
        self.path = path
        self.k = k
        self.threshold = threshold   # mean per-point distance in normalized units
        self.samples = []            # list of (name, n_hands, feature)
        self.load()

    def load(self):
        self.samples = []
        if os.path.exists(self.path):
            with open(self.path, encoding="utf-8") as fh:
                data = json.load(fh)
            for name, items in data.items():
                for it in items:
                    self.samples.append((name, it["n"], np.array(it["f"])))

    def save(self):
        data = {}
        for name, n, f in self.samples:
            data.setdefault(name, []).append({"n": n, "f": [round(x, 4) for x in f.tolist()]})
        with open(self.path, "w", encoding="utf-8") as fh:
            json.dump(data, fh)

    def add(self, name, hands):
        self.samples.append((name, len(hands), seal_feature(hands)))

    def clear(self):
        self.samples = []
        if os.path.exists(self.path):
            os.remove(self.path)

    def counts(self):
        c = {}
        for name, _, _ in self.samples:
            c[name] = c.get(name, 0) + 1
        return c

    def predict(self, hands):
        n = len(hands)
        cands = [(name, f) for name, nn, f in self.samples if nn == n]
        if not cands:
            return None, None
        q = seal_feature(hands)
        npts = len(q) // 2
        dists = []
        for name, f in cands:
            d = np.linalg.norm((f - q).reshape(npts, 2), axis=1).mean()
            dists.append((float(d), name))
        dists.sort()
        top = dists[: self.k]
        if top[0][0] > self.threshold:
            return None, top[0][0]
        votes = {}
        for d, name in top:
            if d <= self.threshold * 1.5:
                votes[name] = votes.get(name, 0) + 1.0 / (d + 1e-3)
        best = max(votes, key=votes.get)
        return best, top[0][0]


# ---------------------------------------------------------------- stabilizer
class Stable:
    """Emit a label only after it was seen for `hold` frames AND `min_time` seconds.

    `changed` is True on the frame the stable label switches to a new non-None value.
    """

    def __init__(self, hold=3, min_time=0.45):
        self.hold = hold
        self.min_time = min_time
        self.cur = None
        self.count = 0
        self.cur_t = 0.0
        self.stable = None
        self.since = 0.0
        self.changed = False

    def update(self, label, now=None):
        now = time.time() if now is None else now
        self.changed = False
        if label == self.cur:
            self.count += 1
        else:
            self.cur, self.count, self.cur_t = label, 1, now
        if (label is not None and self.stable != label and self.count >= self.hold
                and now - self.cur_t >= self.min_time):
            self.stable = label
            self.since = now
            self.changed = True
        if label is None and self.count >= 2:
            self.stable = None
        return self.stable


class PistolTrigger:
    """Detect a 'shot' while holding the pistol gesture.

    Fires on either a quick upward flick of the index finger (recoil)
    or the thumb dropping onto the hand (hammer).
    """

    def __init__(self, cooldown=0.35):
        self.hist = deque(maxlen=12)
        self.cooldown = cooldown
        self.last = -1e9

    def update(self, lm, now=None):
        now = time.time() if now is None else now
        s = hand_size(lm)
        v = lm[INDEX[3], :2] - lm[INDEX[0], :2]
        v = v / (np.linalg.norm(v) + 1e-6)
        thumb_open = _d(lm[THUMB[3]], lm[INDEX[0]]) / s
        self.hist.append((now, v, thumb_open))
        if now - self.last < self.cooldown:
            return False
        for t, v0, th0 in self.hist:
            if now - t > 0.3:
                continue
            flick = (v[1] - v0[1]) < -0.45          # pointing rotated upward fast
            hammer = th0 > 0.75 and thumb_open < 0.45
            if flick or hammer:
                self.last = now
                self.hist.clear()
                return True
        return False

    def reset(self):
        self.hist.clear()


JUTSUS = {
    "kage_bunshin": [["clone"]],
    "katon": [["tiger"], ["horse", "tiger"], ["snake", "ram", "monkey", "dog", "horse", "tiger"]],
    "chidori": [["grip"], ["ox", "rabbit", "monkey"]],
}


class JutsuMatcher:
    """Matches the tail of the seal history against jutsu sequences.

    The history resets if more than `step_gap` seconds pass between two seals,
    so long sequences (6-7 seals) work as long as you keep going.
    """

    def __init__(self, jutsus=JUTSUS, step_gap=3.0):
        self.jutsus = jutsus
        self.step_gap = step_gap
        self.history = []        # (name, t)

    def push(self, seal, now=None):
        now = time.time() if now is None else now
        if self.history and now - self.history[-1][1] > self.step_gap:
            self.history = []
        if self.history and self.history[-1][0] == seal:
            return None
        self.history.append((seal, now))
        self.history = self.history[-12:]
        seq = [s for s, _ in self.history]
        # longest sequences first so multi-seal jutsus win
        best = None
        for name, variants in self.jutsus.items():
            for v in variants:
                if len(seq) >= len(v) and seq[-len(v):] == v:
                    if best is None or len(v) > best[1]:
                        best = (name, len(v))
        if best:
            self.history.clear()
            return best[0]
        return None

    def seals(self, now=None):
        now = time.time() if now is None else now
        if self.history and now - self.history[-1][1] > self.step_gap:
            return []
        return [s for s, _ in self.history]
