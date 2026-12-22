"""Air drawing 2.0 for NinjaCam.

* One Euro filter on the pen: steady when you hold still, no lag when you move fast.
* Catmull-Rom splines: smooth curves instead of a jagged polyline.
* Brushes: neon, fire, glitter, laser, lightning, chalk, ink (width follows the speed).
* Magic circles: draw a closed circle and it turns into a spinning seal circle.
* 3D mode: depth comes from how close your hand is to the camera, and when you stop drawing
  the drawing turns slowly like a sculpture (it snaps back to face you when you draw again).
* Persist mode: lines stay until you clear them.
"""
from __future__ import annotations

import colorsys
import math
import random

import cv2
import numpy as np

import effects as fx

BRUSHES = {
    "neon": "Neon (regnbåge)", "fire": "Eld", "glitter": "Glitter", "laser": "Laser",
    "lightning": "Blixt", "chalk": "Krita", "ink": "Tusch (pensel)",
}


class OneEuro:
    """One Euro filter (Casiez et al.): adaptive low-pass, little jitter and little lag."""

    def __init__(self, min_cutoff=1.0, beta=0.015, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x = self.dx = self.t = None

    @staticmethod
    def _alpha(dt, fc):
        tau = 1.0 / (2 * math.pi * fc)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        x = np.asarray(x, float)
        if self.x is None:
            self.x, self.dx, self.t = x, np.zeros_like(x), t
            return x
        dt = max(t - self.t, 1e-3)
        self.t = t
        a_d = self._alpha(dt, self.d_cutoff)
        self.dx = a_d * (x - self.x) / dt + (1 - a_d) * self.dx
        fc = self.min_cutoff + self.beta * float(np.linalg.norm(self.dx))
        a = self._alpha(dt, fc)
        self.x = a * x + (1 - a) * self.x
        return self.x


def rainbow(t):
    r, g, b = colorsys.hsv_to_rgb((t * 0.35) % 1.0, 0.85, 1.0)
    return (int(b * 255), int(g * 255), int(r * 255))


def catmull(P, n=3):
    """Uniform Catmull-Rom through points P (N,2) -> denser (M,2), plus the parameter u (M,) in
    'point index' units so other per-point attributes can be interpolated with np.interp."""
    N = len(P)
    if N < 3:
        return P.astype(np.float32), np.arange(N, dtype=np.float32)
    Q = np.vstack([P[:1], P, P[-1:]])
    P0, P1, P2, P3 = Q[:-3], Q[1:-2], Q[2:-1], Q[3:]
    t = (np.arange(n) / n)[None, :, None]
    C = 0.5 * (2 * P1[:, None] + (-P0 + P2)[:, None] * t + (2 * P0 - 5 * P1 + 4 * P2 - P3)[:, None] * t ** 2
               + (-P0 + 3 * P1 - 3 * P2 + P3)[:, None] * t ** 3)
    pts = np.vstack([C.reshape(-1, 2), P[-1:]])
    u = np.concatenate([(np.arange(N - 1)[:, None] + t[0, :, 0][None, :]).ravel(), [N - 1]])
    return pts.astype(np.float32), u.astype(np.float32)


class Canvas:
    MAX_POINTS = 2500

    def __init__(self):
        self.strokes: list[dict] = []
        self.cur = None
        self.circles: list[dict] = []
        self.brush = "neon"
        self.mode3d = False
        self.persist = False
        self.rot = 0.0              # 3D turntable angle
        self.last_down = -1e9
        self.reset_pen()

    # ------------------------------------------------------------ state
    def reset_pen(self):
        self.filt = OneEuro(1.0, 0.015)
        self.zfilt = OneEuro(0.6, 0.0)
        self.size_ref = None
        self.pos = None
        self.down = False
        self._end_stroke()

    def clear(self):
        self.strokes, self.circles, self.cur, self.rot = [], [], None, 0.0

    def next_brush(self):
        keys = list(BRUSHES)
        self.brush = keys[(keys.index(self.brush) + 1) % len(keys)]
        return self.brush

    @property
    def life(self):
        return 1e9 if self.persist else (9.0 if self.mode3d else 3.0)

    # ------------------------------------------------------------ input
    def pen(self, tip, hand_size, down, now, W):
        """Feed the raw fingertip. Returns the smoothed pen position."""
        p = self.filt(tip, now)
        if self.size_ref is None:
            self.size_ref = hand_size
        z = float(self.zfilt(np.array([-(hand_size / self.size_ref - 1.0) * W * 0.9]), now)[0])
        self.pos, self.down = p, down
        if not down:
            self._end_stroke()
            return p
        self.last_down = now
        st = self.cur
        if st is None or now - st["pts"][-1][3] > 0.35 or math.hypot(p[0] - st["pts"][-1][0],
                                                                     p[1] - st["pts"][-1][1]) > W * 0.2:
            self._end_stroke()
            st = self.cur = {"brush": self.brush, "pts": [], "seed": random.random() * 100}
            self.strokes.append(st)
        pts = st["pts"]
        if not pts:
            pts.append((float(p[0]), float(p[1]), z, now, 1.0))
        else:
            q = pts[-1]
            d = math.hypot(p[0] - q[0], p[1] - q[1])
            if d > 1.5:
                speed = d / max(now - q[3], 1e-3)                     # px/s
                w = float(np.clip(1.7 - speed / (W * 1.4), 0.35, 1.7))
                w = q[4] * 0.6 + w * 0.4                             # smooth the width
                pts.append((float(p[0]), float(p[1]), z, now, w))
        # memory cap (persist mode can collect a lot)
        total = sum(len(s["pts"]) for s in self.strokes)
        while total > self.MAX_POINTS and len(self.strokes) > 1:
            total -= len(self.strokes.pop(0)["pts"])
        return p

    def _end_stroke(self):
        st, self.cur = getattr(self, "cur", None), None
        if not st or len(st["pts"]) < 14:
            return
        P = np.array([q[:2] for q in st["pts"]])
        c = P.mean(axis=0)
        r = np.linalg.norm(P - c, axis=1)
        rm = r.mean()
        if rm < 25:
            return
        ang = np.unwrap(np.arctan2(P[:, 1] - c[1], P[:, 0] - c[0]))
        closed = np.linalg.norm(P[0] - P[-1]) < rm * 0.6
        if closed and r.std() / rm < 0.17 and abs(ang[-1] - ang[0]) > math.tau * 0.8:
            self.circles.append({"c": c, "r": rm, "t0": st["pts"][-1][3], "brush": st["brush"],
                                 "dir": 1 if ang[-1] > ang[0] else -1, "z": float(np.mean([q[2] for q in st["pts"]]))})
            self.strokes.remove(st)

    # ------------------------------------------------------------ 3D
    def _project(self, P, Z, center, now, W):
        """Turntable projection. P (N,2) screen, Z (N,) depth -> (N,2), scale (N,), shade (N,)."""
        cx, cy, cz = center
        th = self.rot
        dx, dy, dz = P[:, 0] - cx, P[:, 1] - cy, Z - cz
        c, s = math.cos(th), math.sin(th)
        xr = dx * c + dz * s
        zr = -dx * s + dz * c
        f = W * 1.3
        sc = f / np.maximum(f + (zr - dz), f * 0.3)       # identity when facing you (th = 0)
        out = np.stack([cx + xr * sc, cy + dy * sc], axis=1)
        shade = np.clip(1.0 - zr / (W * 0.9), 0.45, 1.25)
        return out, sc, shade

    # ------------------------------------------------------------ render
    def render(self, frame, glow, gscale, parts, now, dt):
        H, W = frame.shape[:2]
        life = self.life
        self.strokes = [s for s in self.strokes if s["pts"] and (s is self.cur or now - s["pts"][-1][3] < life)]
        self.circles = [c for c in self.circles if self.persist or now - c["t0"] < 5.0]

        center = None
        if self.mode3d and self.strokes:
            allp = np.array([q for s in self.strokes for q in s["pts"]], np.float64)
            center = (float(allp[:, 0].mean()), float(allp[:, 1].mean()), float(allp[:, 2].mean()))
            rmax = float(np.max(np.hypot(allp[:, 0] - center[0], allp[:, 1] - center[1]))) + 1
            if self.down or now - self.last_down < 0.9:   # face the user while drawing
                k = 2 * math.pi * round(self.rot / (2 * math.pi))
                self.rot += (k - self.rot) * min(1.0, dt * 8)
            else:
                self.rot += dt * 0.9
        elif not self.mode3d:
            self.rot = 0.0

        base = max(3.0, W / 150)
        for s in self.strokes:
            A = np.array(s["pts"], np.float64)               # float64: timestamps need the precision
            age = now - A[:, 3]
            K = np.clip((life - age) / 1.0, 0, 1)            # fade during the last second
            if not self.persist and not self.mode3d:
                K = np.minimum(K, 1.0)
            Z = A[:, 2].copy()
            Sh = np.ones(len(A), np.float32)
            Sc = np.ones(len(A), np.float32)
            P = A[:, :2]
            if center is not None:
                r = np.hypot(P[:, 0] - center[0], P[:, 1] - center[1]) / rmax
                Z = Z - (1 - r ** 2) * rmax * 0.55            # "inflate": the middle comes forward
                P, Sc, Sh = self._project(P, Z, (center[0], center[1], center[2] - rmax * 0.3), now, W)
            pts, u = catmull(P.astype(np.float32), 3)
            idx = np.arange(len(A))
            att = lambda v: np.interp(u, idx, v)   # noqa: E731
            BRUSH_FN[s["brush"]](frame, glow, gscale, parts, pts, att(K), att(Sc), att(Sh), att(A[:, 4]),
                                 att(A[:, 3]), base, now, s)
        for c in self.circles:
            draw_magic_circle(frame, glow, gscale, parts, c, now, W, self.persist)

    def draw_cursor(self, frame, now):
        if self.pos is None:
            return
        W = frame.shape[1]
        c = (int(self.pos[0]), int(self.pos[1]))
        r = max(6, W // 110)
        col = brush_color(self.brush, now)
        if self.down:
            cv2.circle(frame, c, r, col, -1, cv2.LINE_AA)
            cv2.circle(frame, c, r, (255, 255, 255), 2, cv2.LINE_AA)
        else:
            cv2.circle(frame, c, r + 4, (230, 230, 230), 2, cv2.LINE_AA)
            cv2.circle(frame, c, 3, col, -1, cv2.LINE_AA)


# ================================================================== brushes
def brush_color(brush, now):
    return {"neon": rainbow(now), "fire": (40, 150, 255), "glitter": (60, 215, 255), "laser": (60, 60, 255),
            "lightning": (255, 220, 160), "chalk": (235, 235, 235), "ink": (30, 30, 30)}[brush]


def _chunks(pts, n=6):
    """Yield (start, end) index ranges of ~n points, overlapping by one."""
    M = len(pts)
    for i in range(0, max(M - 1, 1), n):
        yield i, min(i + n + 1, M)


def _poly(img, pts, col, th, scale=1.0):
    p = (pts * scale).astype(np.int32)
    if len(p) >= 2:
        cv2.polylines(img, [p], False, col, max(1, int(th)), cv2.LINE_AA)


def _layers(P, K, S, base, n=6):
    """Chunk the stroke once: [(points, fade, scale, first index)] for multi-pass drawing."""
    out = []
    for a, b in _chunks(P, n):
        k = K[a:b].mean()
        if k > 0.02:
            out.append((P[a:b], k, S[a:b].mean(), a))
    return out


def b_neon(frame, glow, gs, parts, P, K, S, Sh, Wd, T, base, now, st):
    L = _layers(P, K, S, base)
    for seg, k, s, a in L:                                   # pass 1: glow + colour
        col = rainbow(T[a])
        th = base * k * s
        _poly(glow, seg, tuple(int(c * k * Sh[a]) for c in col), max(2, th * 3 * gs), gs)
        _poly(frame, seg, tuple(int(min(255, c * Sh[a])) for c in col), th)
    for seg, k, s, a in L:                                   # pass 2: hot white core
        th = base * k * s
        if th > 3:
            _poly(frame, seg, (255, 255, 255), th / 3)


def b_fire(frame, glow, gs, parts, P, K, S, Sh, Wd, T, base, now, st):
    L = _layers(P, K, S, base)
    for seg, k, s, a in L:
        th = base * k * s
        _poly(glow, seg, (int(20 * k), int(110 * k), int(255 * k)), max(2, th * 3.5 * gs), gs)
        _poly(frame, seg, (60, 190, 255), th)
    for seg, k, s, a in L:
        _poly(frame, seg, (200, 245, 255), max(1, base * k * s / 3))
    alive = np.nonzero(K > 0.3)[0]
    for i in random.sample(list(alive), min(len(alive), 5)):
        parts.emit("fire", P[i, 0], P[i, 1], n=1, speed=2.5, angle=-math.pi / 2, spread=1.0,
                   size=base * 2.2 * S[i], life=0.45)


def b_glitter(frame, glow, gs, parts, P, K, S, Sh, Wd, T, base, now, st):
    for a, b in _chunks(P):
        k, s = K[a:b].mean(), S[a:b].mean()
        if k <= 0.02:
            continue
        th = base * 0.6 * k * s
        _poly(glow, P[a:b], (int(40 * k), int(160 * k), int(220 * k)), max(2, th * 4 * gs), gs)
        _poly(frame, P[a:b], (90, 220, 255), th)
    rnd = random.Random(int(now * 12) + int(st["seed"]))
    for _ in range(min(len(P) // 6, 14)):                    # twinkling stars along the line
        i = rnd.randrange(len(P))
        if K[i] < 0.2:
            continue
        x, y = int(P[i, 0] + rnd.uniform(-8, 8)), int(P[i, 1] + rnd.uniform(-8, 8))
        r = base * rnd.uniform(0.7, 1.6) * K[i] * (0.6 + 0.4 * math.sin(now * 9 + i))
        if r < 1.5:
            continue
        star = np.array([(x + r * math.cos(a) * (1 if j % 2 == 0 else 0.28),
                          y + r * math.sin(a) * (1 if j % 2 == 0 else 0.28))
                         for j, a in enumerate(np.linspace(0, math.tau, 9)[:-1] - math.pi / 2)], np.int32)
        cv2.fillPoly(frame, [star], (235, 250, 255), cv2.LINE_AA)
        cv2.circle(glow, (int(x * gs), int(y * gs)), max(1, int(r * 0.8 * gs)), (120, 220, 255), -1)


def b_laser(frame, glow, gs, parts, P, K, S, Sh, Wd, T, base, now, st):
    L = _layers(P, K, S, base)
    for seg, k, s, a in L:
        th = base * k * s
        _poly(glow, seg, (int(30 * k), int(30 * k), int(255 * k)), max(2, th * 3 * gs), gs)
        _poly(frame, seg, (40, 40, 255), th * 0.9)
    for seg, k, s, a in L:
        _poly(frame, seg, (230, 230, 255), max(1, base * k * s * 0.35))


def b_lightning(frame, glow, gs, parts, P, K, S, Sh, Wd, T, base, now, st):
    step = 5
    for i in range(0, len(P) - step, step):
        k = K[i]
        if k <= 0.05:
            continue
        pts = fx.bolt(P[i], P[i + step], rough=0.35, depth=3)
        cv2.polylines(glow, [(pts * gs).astype(np.int32)], False, (int(255 * k), int(200 * k), int(120 * k)),
                      max(2, int(base * 1.2 * gs)), cv2.LINE_AA)
        cv2.polylines(frame, [pts], False, (255, 245, 225), max(1, int(base * 0.4 * k)), cv2.LINE_AA)
    if random.random() < 0.3 and len(P):
        i = random.randrange(len(P))
        parts.emit("spark", P[i, 0], P[i, 1], n=2, speed=8, size=3, life=0.2, color=(255, 220, 160))


def b_chalk(frame, glow, gs, parts, P, K, S, Sh, Wd, T, base, now, st):
    rnd = np.random.default_rng(int(st["seed"] * 1000))
    for j in range(3):                                       # a few jittered thin passes = chalky
        off = rnd.normal(0, base * 0.35, P.shape).astype(np.float32)
        for a, b in _chunks(P, 10):
            k = K[a:b].mean()
            if k <= 0.02:
                continue
            g = int(200 + 40 * k)
            _poly(frame, P[a:b] + off[a:b], (g, g, g), max(1, base * 0.35 * k * S[a:b].mean()))


def b_ink(frame, glow, gs, parts, P, K, S, Sh, Wd, T, base, now, st):
    segs = []
    for a, b in _chunks(P, 3):
        k = K[a:b].mean()
        if k > 0.02:
            segs.append((P[a:b], base * 1.3 * Wd[a:b].mean() * k * S[a:b].mean()))
    for seg, th in segs:                                         # light rim first, so it shows on dark bg
        _poly(frame, seg, (235, 235, 235), th + 3)
    for seg, th in segs:
        _poly(frame, seg, (20, 20, 25), th)
        r = max(1, int(th / 2))                                  # round joints
        cv2.circle(frame, tuple(seg[0].astype(int)), r, (20, 20, 25), -1, cv2.LINE_AA)


BRUSH_FN = {"neon": b_neon, "fire": b_fire, "glitter": b_glitter, "laser": b_laser,
            "lightning": b_lightning, "chalk": b_chalk, "ink": b_ink}


# ================================================================== magic circle
def draw_magic_circle(frame, glow, gs, parts, c, now, W, persist):
    age = now - c["t0"]
    k = min(1.0, age / 0.3) * (1.0 if persist else min(1.0, (5.0 - age) / 1.0))
    if k <= 0:
        return
    grow = 0.6 + 0.4 * min(1.0, age / 0.3)
    r = c["r"] * grow
    cx, cy = c["c"]
    col = brush_color(c["brush"], now) if c["brush"] not in ("ink", "chalk") else (120, 230, 255)
    colk = tuple(int(v * k) for v in col)
    th = max(2, int(W / 400))
    rot = age * 1.4 * c["dir"]
    C = (int(cx), int(cy))
    for rr, w in ((r, th + 1), (r * 0.86, th), (r * 0.5, th)):
        cv2.circle(frame, C, int(rr), col, w, cv2.LINE_AA)
        cv2.circle(glow, (int(cx * gs), int(cy * gs)), int(rr * gs), colk, max(2, int(w * 3 * gs)))
    for tri in (0, 1):                                        # hexagram, counter-rotating
        a0 = -rot * 0.7 + tri * math.pi / 3
        pts = np.array([(cx + r * 0.86 * math.cos(a0 + i * 2 * math.pi / 3),
                         cy + r * 0.86 * math.sin(a0 + i * 2 * math.pi / 3)) for i in range(3)], np.int32)
        cv2.polylines(frame, [pts], True, col, th, cv2.LINE_AA)
    for i in range(12):                                       # runes / ticks on the ring
        a = rot + i * math.tau / 12
        p0 = (int(cx + r * 0.88 * math.cos(a)), int(cy + r * 0.88 * math.sin(a)))
        p1 = (int(cx + r * 0.98 * math.cos(a)), int(cy + r * 0.98 * math.sin(a)))
        cv2.line(frame, p0, p1, col, th + 1, cv2.LINE_AA)
        if i % 3 == 0:
            q = (int(cx + r * 0.68 * math.cos(a + 0.26)), int(cy + r * 0.68 * math.sin(a + 0.26)))
            cv2.circle(frame, q, max(3, int(r * 0.05)), col, th, cv2.LINE_AA)
    if random.random() < 0.6 * k:
        a = random.uniform(0, math.tau)
        parts.emit("spark", cx + r * math.cos(a), cy + r * math.sin(a), n=2, speed=3, size=4, life=0.4, color=col)
    if age < 0.08:                                            # birth burst
        parts.emit("spark", cx, cy, n=40, speed=14, size=5, life=0.5, color=col)
