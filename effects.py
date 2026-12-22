"""Visual effects drawn on BGR frames with OpenCV/numpy."""
from __future__ import annotations

import math
import os
import random
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ------------------------------------------------------------------ text
_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\YuGothB.ttc", r"C:\Windows\Fonts\msgothic.ttc",
    r"C:\Windows\Fonts\meiryob.ttc", r"C:\Windows\Fonts\impact.ttf",
    r"C:\Windows\Fonts\arialbd.ttf",
]
_text_cache: dict = {}


def _font(size):
    for p in _FONT_CANDIDATES:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                pass
    return ImageFont.load_default()


def render_text(text, size, fill=(255, 255, 255), stroke=(0, 0, 0), stroke_w=6):
    """Render text (unicode ok) to a BGRA numpy image, cached."""
    key = (text, size, fill, stroke, stroke_w)
    if key in _text_cache:
        return _text_cache[key]
    font = _font(size)
    tmp = Image.new("RGBA", (10, 10))
    bbox = ImageDraw.Draw(tmp).textbbox((0, 0), text, font=font, stroke_width=stroke_w)
    w, h = bbox[2] - bbox[0] + 4, bbox[3] - bbox[1] + 4
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(img).text((2 - bbox[0], 2 - bbox[1]), text, font=font, fill=fill + (255,),
                             stroke_width=stroke_w, stroke_fill=stroke + (255,))
    arr = cv2.cvtColor(np.array(img), cv2.COLOR_RGBA2BGRA)
    _text_cache[key] = arr
    return arr


def blit(frame, rgba, cx, cy, scale=1.0, alpha=1.0, rot=0.0):
    """Alpha-blend a BGRA image centred on (cx, cy)."""
    img = rgba
    if scale != 1.0 or rot:
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), rot, scale)
        cos, sin = abs(M[0, 0]), abs(M[0, 1])
        nw, nh = int(h * sin + w * cos) + 2, int(h * cos + w * sin) + 2
        M[0, 2] += nw / 2 - w / 2
        M[1, 2] += nh / 2 - h / 2
        img = cv2.warpAffine(img, M, (nw, nh), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    h, w = img.shape[:2]
    x0, y0 = int(cx - w / 2), int(cy - h / 2)
    H, W = frame.shape[:2]
    xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + w, W), min(y0 + h, H)
    if xa >= xb or ya >= yb:
        return
    sub = img[ya - y0:yb - y0, xa - x0:xb - x0]
    a = (sub[:, :, 3:4].astype(np.float32) / 255.0) * alpha
    roi = frame[ya:yb, xa:xb]
    roi[:] = (roi * (1 - a) + sub[:, :, :3] * a).astype(np.uint8)


# ------------------------------------------------------------------ particles
class Particles:
    """Simple particle system. kinds: fire, smoke, spark, confetti, chakra."""

    def __init__(self):
        self.p = []

    def emit(self, kind, x, y, n=1, speed=3.0, spread=math.pi * 2, angle=0.0,
             size=8.0, life=1.0, color=None, gravity=0.0):
        for _ in range(n):
            a = angle + random.uniform(-spread / 2, spread / 2)
            sp = speed * random.uniform(0.4, 1.2)
            self.p.append({
                "k": kind, "x": x, "y": y, "vx": math.cos(a) * sp, "vy": math.sin(a) * sp,
                "s": size * random.uniform(0.6, 1.3), "life": life * random.uniform(0.6, 1.2),
                "age": 0.0, "c": color, "g": gravity, "rot": random.uniform(0, 360),
                "vr": random.uniform(-15, 15),
            })

    def update_draw(self, frame, glow, dt, gscale, only=None, skip=()):
        """Update + draw particles. `only`/`skip` select kinds, so the effect can be
        drawn in passes (e.g. smoke after the Kage Bunshin clones)."""
        H, W = frame.shape[:2]
        alive = []
        smoke = None
        for q in self.p:
            if (only is not None and q["k"] not in only) or q["k"] in skip:
                alive.append(q)
                continue
            q["age"] += dt
            if q["age"] >= q["life"]:
                continue
            f = dt * 30
            q["x"] += q["vx"] * f
            q["y"] += q["vy"] * f
            q["vy"] += q["g"] * f
            q["rot"] += q["vr"] * f
            t = q["age"] / q["life"]
            k = q["k"]
            if k == "fire":
                q["vx"] *= 0.97
                q["vy"] = q["vy"] * 0.97 - 0.25 * f
                r = q["s"] * (1 + t * 1.5)
                # white -> yellow -> orange -> red
                if t < 0.2:
                    col = (180, 240, 255)
                elif t < 0.5:
                    col = (40, 170, 255)
                elif t < 0.8:
                    col = (20, 80, 230)
                else:
                    col = (10, 20, 120)
                fade = (1 - t) * 0.4
                gx, gy = int(q["x"] * gscale), int(q["y"] * gscale)
                cv2.circle(glow, (gx, gy), max(1, int(r * gscale)),
                           tuple(int(c * fade) for c in col), -1)
                if t < 0.3:   # hot core, also on the (blurred) glow layer
                    cv2.circle(glow, (gx, gy), max(1, int(r * 0.4 * gscale)),
                               tuple(int(c * 0.25) for c in (150, 230, 255)), -1)
            elif k == "smoke":
                q["vx"] *= 0.94
                q["vy"] *= 0.94
                r = q["s"] * (1 + t * 2)
                if smoke is None:
                    smoke = np.zeros(glow.shape[:2], np.float32)
                a = 0.5 * (1 - t) ** 1.5
                cv2.circle(smoke, (int(q["x"] * gscale), int(q["y"] * gscale)),
                           max(1, int(r * gscale)), a, -1, cv2.LINE_AA)
            elif k == "spark":
                col = q["c"] or (255, 255, 255)
                fade = 1 - t
                cv2.circle(glow, (int(q["x"] * gscale), int(q["y"] * gscale)),
                           max(1, int(q["s"] * gscale)), tuple(int(c * fade) for c in col), -1)
                cv2.circle(frame, (int(q["x"]), int(q["y"])), max(1, int(q["s"] * 0.35)),
                           (255, 255, 255), -1, cv2.LINE_AA)
            elif k == "water":
                q["vx"] *= 0.97
                fade = 1 - t
                gx, gy = int(q["x"] * gscale), int(q["y"] * gscale)
                cv2.circle(glow, (gx, gy), max(1, int(q["s"] * 1.4 * gscale)),
                           (int(160 * fade), int(90 * fade), int(20 * fade)), -1)
                cv2.circle(frame, (int(q["x"]), int(q["y"])), max(1, int(q["s"] * (1 - 0.5 * t))),
                           (255, 215, 150), -1, cv2.LINE_AA)
                cv2.circle(frame, (int(q["x"] - q["s"] * 0.3), int(q["y"] - q["s"] * 0.3)),
                           max(1, int(q["s"] * 0.3)), (255, 255, 255), -1, cv2.LINE_AA)
            elif k == "sprite":                        # small image (q["c"] = BGRA), swaying
                fade = 1.0 if t < 0.8 else (1 - t) / 0.2
                blit(frame, q["c"], q["x"], q["y"], scale=q["s"] * H / 720, alpha=fade,
                     rot=25 * math.sin(q["age"] * 2.5 + q["rot"]))
                q["x"] += math.sin(q["age"] * 2 + q["rot"]) * 0.8 * f
            elif k == "confetti":
                q["vx"] *= 0.98
                col = q["c"] or (0, 200, 255)
                s = q["s"]
                ang = math.radians(q["rot"])
                w = abs(math.cos(ang)) * s + 2
                box = cv2.boxPoints(((q["x"], q["y"]), (w, s * 0.6), q["rot"]))
                cv2.fillPoly(frame, [box.astype(np.int32)], col, cv2.LINE_AA)
            alive.append(q)
        self.p = alive
        if smoke is not None:
            smoke = cv2.GaussianBlur(smoke, (0, 0), 10)
            smoke = np.clip(cv2.resize(smoke, (W, H)), 0, 1)
            if getattr(self, "_grey", None) is None or self._grey.shape != frame.shape:
                self._grey = np.full_like(frame, (215, 215, 220))
            grey = self._grey
            frame[:] = cv2.blendLinear(grey, frame, smoke, 1.0 - smoke)


# ------------------------------------------------------------------ lightning
def bolt(p0, p1, rough=0.25, depth=5):
    pts = [np.array(p0, float), np.array(p1, float)]
    for _ in range(depth):
        new = [pts[0]]
        for a, b in zip(pts[:-1], pts[1:]):
            m = (a + b) / 2
            d = b - a
            n = np.array([-d[1], d[0]])
            m = m + n * random.uniform(-rough, rough)
            new += [m, b]
        pts = new
    return np.array(pts, np.int32)


def draw_lightning(frame, glow, gscale, center, radius, n=8, color=(255, 210, 140)):
    cx, cy = center
    for _ in range(n):
        a = random.uniform(0, math.tau)
        r = radius * random.uniform(0.6, 1.4)
        end = (cx + math.cos(a) * r, cy + math.sin(a) * r)
        pts = bolt((cx, cy), end)
        g = (pts * gscale).astype(np.int32)
        cv2.polylines(glow, [g], False, color, max(2, int(6 * gscale)), cv2.LINE_AA)
        cv2.polylines(frame, [pts], False, (255, 245, 230), 2, cv2.LINE_AA)
        if random.random() < 0.4:   # fork
            mid = pts[len(pts) // 2]
            a2 = a + random.uniform(-0.8, 0.8)
            e2 = (mid[0] + math.cos(a2) * r * 0.5, mid[1] + math.sin(a2) * r * 0.5)
            p2 = bolt(mid, e2, depth=4)
            cv2.polylines(glow, [(p2 * gscale).astype(np.int32)], False, color, 2, cv2.LINE_AA)
            cv2.polylines(frame, [p2], False, (255, 240, 220), 1, cv2.LINE_AA)


def draw_rasengan(frame, glow, gscale, center, radius, t):
    cx, cy = int(center[0]), int(center[1])
    r = int(radius)
    cv2.circle(glow, (int(cx * gscale), int(cy * gscale)), int(r * 1.3 * gscale), (255, 160, 60), -1)
    # translucent body
    ov = frame.copy()
    cv2.circle(ov, (cx, cy), r, (255, 200, 120), -1, cv2.LINE_AA)
    cv2.addWeighted(ov, 0.45, frame, 0.55, 0, frame)
    for i in range(7):
        ang = (t * (380 + i * 70) + i * 51) % 360
        ax = (int(r * (0.95 - i * 0.07)), int(r * (0.35 + 0.08 * (i % 3))))
        cv2.ellipse(frame, (cx, cy), ax, ang, 0, 260, (255, 245, 225), 2, cv2.LINE_AA)
    cv2.circle(frame, (cx, cy), max(2, r // 4), (255, 255, 255), -1, cv2.LINE_AA)


def muzzle_flash(frame, glow, gscale, pos, direction, size):
    x, y = pos
    dx, dy = direction
    ang = math.atan2(dy, dx)
    pts = []
    for i in range(14):
        a = ang + (i - 7) * 0.22
        rr = size * (1.6 if i % 2 == 0 else 0.7) * (1.4 if abs(i - 7) < 2 else 1)
        pts.append((x + math.cos(a) * rr, y + math.sin(a) * rr))
    pts = [(x, y)] + pts
    poly = np.array(pts, np.int32)
    cv2.fillPoly(glow, [(poly * gscale).astype(np.int32)], (80, 200, 255))
    cv2.fillPoly(frame, [poly], (120, 230, 255), cv2.LINE_AA)
    cv2.circle(frame, (int(x), int(y)), int(size * 0.5), (255, 255, 255), -1, cv2.LINE_AA)


# ------------------------------------------------------------------ clones
def compose_clones(frame, mask, offsets):
    """Paste copies of the person (mask in 0..1) shifted/scaled behind the original.

    offsets: list of (dx_frac, scale, darken) drawn back-to-front.
    """
    H, W = frame.shape[:2]
    mask = np.ascontiguousarray(mask, dtype=np.float32)
    # clones are rendered at half resolution (they are darkened background figures)
    w, h = W // 2, H // 2
    fs = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
    ms = cv2.resize(mask, (w, h), interpolation=cv2.INTER_AREA)
    canvas = fs
    alpha = np.zeros((h, w), np.float32)
    for dx, sc, dark in offsets:
        M = np.float32([[sc, 0, w / 2 * (1 - sc) + dx * w], [0, sc, h * (1 - sc)]])
        cf = cv2.warpAffine(fs, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        cm = cv2.warpAffine(ms, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        cf = cv2.convertScaleAbs(cf, alpha=dark)
        canvas = cv2.blendLinear(cf, canvas, cm, 1.0 - cm)    # C++ per-pixel alpha blend
        np.maximum(alpha, cm, out=alpha)
    up = cv2.resize(canvas, (W, H))
    A = cv2.resize(alpha, (W, H))
    np.minimum(A, 1.0 - mask, out=A)        # never cover the real person
    out = cv2.blendLinear(up, frame, A, 1.0 - A)
    return out


class Shake:
    def __init__(self):
        self.until = 0.0
        self.amp = 0

    def start(self, amp=18, dur=0.25):
        self.amp, self.until = amp, time.time() + dur

    def apply(self, frame):
        rem = self.until - time.time()
        if rem <= 0:
            return frame
        a = self.amp * rem / 0.25
        dx, dy = random.uniform(-a, a), random.uniform(-a, a)
        M = np.float32([[1.04, 0, dx - frame.shape[1] * 0.02], [0, 1.04, dy - frame.shape[0] * 0.02]])
        return cv2.warpAffine(frame, M, (frame.shape[1], frame.shape[0]), borderMode=cv2.BORDER_REFLECT)


def effect_mask(after, before, thresh=28):
    """0..1 mask of where effects changed the image (computed at half resolution)."""
    H, W = after.shape[:2]
    a = cv2.resize(after, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    b = cv2.resize(before, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    d = cv2.absdiff(a, b).max(axis=2)
    m = (d > thresh).astype(np.uint8) * 255
    m = cv2.dilate(m, np.ones((5, 5), np.uint8))
    m = cv2.GaussianBlur(m, (0, 0), 3).astype(np.float32) / 255.0
    return cv2.resize(np.clip(m * 1.5, 0, 1), (W, H))


def draw_log(frame, center, length, thick, angle=0.0):
    """A cartoon wooden log (Kawarimi)."""
    cx, cy = center
    L, T = int(length), int(thick)
    w, h = L + T + 8, T + 8
    img = np.zeros((h, w, 4), np.uint8)
    body = (40, 90, 140, 255)          # BGR(A) brown
    dark = (25, 60, 100, 255)
    cv2.rectangle(img, (T // 2 + 4, 4), (T // 2 + 4 + L, 4 + T), body, -1)
    for i in range(5):                 # bark stripes
        y = 4 + int(T * (0.18 + 0.16 * i))
        cv2.line(img, (T // 2 + 10, y), (T // 2 + L - 10, y + random.randint(-2, 2)), dark, 2, cv2.LINE_AA)
    cv2.ellipse(img, (T // 2 + 4, 4 + T // 2), (T // 4, T // 2), 0, 90, 270, body, -1, cv2.LINE_AA)
    end = (T // 2 + 4 + L, 4 + T // 2)
    cv2.ellipse(img, end, (T // 4, T // 2), 0, 0, 360, (90, 160, 210, 255), -1, cv2.LINE_AA)
    for rr in (0.75, 0.5, 0.25):       # growth rings
        cv2.ellipse(img, end, (max(1, int(T // 4 * rr)), max(1, int(T // 2 * rr))), 0, 0, 360,
                    (50, 110, 160, 255), 2, cv2.LINE_AA)
    blit(frame, img, cx, cy, rot=angle)


# ------------------------------------------------------------------ hats
_hat_cache: dict = {}
HAT_BRIM_Y = 0.80          # brim line as a fraction of the hat image height


def kasa_image():
    """Conical straw hat (kasa / nón lá), BGRA, drawn once and cached."""
    if "kasa" in _hat_cache:
        return _hat_cache["kasa"]
    W, H = 900, 420
    by = int(H * HAT_BRIM_Y)
    apex = (W // 2, 24)
    rx, ry = 440, 40
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    straw, dark, edge = (226, 192, 128, 255), (176, 138, 78, 255), (120, 86, 40, 255)
    # body: cone + front half of the brim ellipse
    d.polygon([apex, (W // 2 - rx, by), (W // 2 + rx, by)], fill=straw)
    d.chord((W // 2 - rx, by - ry, W // 2 + rx, by + ry), 0, 180, fill=straw)
    # concentric woven bands
    for t in np.linspace(0.18, 0.96, 8):
        cx, cy = apex[0], apex[1] + (by - apex[1]) * t
        d.arc((cx - rx * t, cy - ry * t, cx + rx * t, cy + ry * t), 0, 180, fill=dark, width=3)
    # radial ribs from the apex to the brim
    for a in np.linspace(8, 172, 24):
        x = W // 2 + rx * np.cos(np.radians(a))
        y = by + ry * np.sin(np.radians(a))
        d.line([apex, (x, y)], fill=(190, 152, 92, 255), width=2)
    d.arc((W // 2 - rx, by - ry, W // 2 + rx, by + ry), 0, 180, fill=edge, width=6)
    d.line([(W // 2 - rx, by), apex, (W // 2 + rx, by)], fill=edge, width=4)
    arr = np.array(img).astype(np.float32)
    # light from the upper right: darken the left side a bit
    shade = np.linspace(0.72, 1.06, W)[None, :, None]
    arr[:, :, :3] = np.clip(arr[:, :, :3] * shade, 0, 255)
    out = arr.astype(np.uint8)[:, :, [2, 1, 0, 3]].copy()       # RGBA -> BGRA
    _hat_cache["kasa"] = out
    return out


HATS = {"kasa": kasa_image}


def draw_hat(frame, hat, eye_l, eye_r, mouth, strap=True, face_w=None):
    """Place a hat on the head given the two eye positions (image left/right).
    face_w (face box width) keeps the size right when the head is turned sideways."""
    img = HATS[hat]()
    el, er = np.array(eye_l, float), np.array(eye_r, float)
    v = er - el
    d = float(np.linalg.norm(v)) or 1.0
    ang = float(np.clip(np.arctan2(v[1], v[0]), -0.45, 0.45))   # eye line is noisy in profile
    if face_w:
        d = max(d, face_w * 0.42)
    up = np.array([np.sin(ang), -np.cos(ang)])
    mid = (el + er) / 2
    width = d * 4.4
    sc = width / img.shape[1]
    brim = mid + up * d * 1.15                     # brim sits on the forehead
    center = brim + up * (HAT_BRIM_Y - 0.5) * img.shape[0] * sc
    if strap and mouth is not None:                # chin strap
        chin = np.array(mouth, float) - up * d * 0.55
        side = np.array([np.cos(ang), np.sin(ang)])
        for s in (-1, 1):
            p = brim + side * s * d * 1.05
            cv2.line(frame, tuple(p.astype(int)), tuple(chin.astype(int)), (60, 90, 120), 2, cv2.LINE_AA)
    blit(frame, img, center[0], center[1], scale=sc, rot=-np.degrees(ang))
