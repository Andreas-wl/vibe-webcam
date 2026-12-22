"""NinjaCam extras: things you can trigger with voice commands (or the test buttons).

* Accessories ("wear:<name>") follow the face. One per slot (head / eyes / face), so you can
  combine e.g. a crown + sunglasses + mustache. Saying the word again takes it off.
* Filters ("filter:<name>") recolour the whole camera image. One at a time, toggled.
* Screen effects ("screen:<name>") are one-shot: rain of hearts, snow, BOOM, dramatic zoom ...
* Text ("text:<anything>") pops up your own text.
"""
from __future__ import annotations

import math
import random
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

import effects as fx

_cache: dict = {}


def cached(fn):
    def wrap():
        if fn.__name__ not in _cache:
            _cache[fn.__name__] = fn()
        return _cache[fn.__name__]
    wrap.__name__ = fn.__name__
    return wrap


def _bgra(img: Image.Image) -> np.ndarray:
    return np.array(img)[:, :, [2, 1, 0, 3]].copy()


def _new(w, h):
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    return img, ImageDraw.Draw(img)


def _bez(pts, n=60):
    """Points along a quadratic/cubic Bézier curve."""
    p = [np.array(q, float) for q in pts]
    out = []
    for t in np.linspace(0, 1, n):
        q = p[:]
        while len(q) > 1:
            q = [a * (1 - t) + b * t for a, b in zip(q[:-1], q[1:])]
        out.append(q[0])
    return out


def _stroke(d, pts, r0, r1, fill, n=70):
    """Tapered stroke: circles along a Bézier, radius r0 -> r1."""
    for i, c in enumerate(_bez(pts, n)):
        r = r0 + (r1 - r0) * i / (n - 1)
        d.ellipse((c[0] - r, c[1] - r, c[0] + r, c[1] + r), fill=fill)


def _star(cx, cy, r, k=0.45, n=5, rot=-90):
    pts = []
    for i in range(n * 2):
        rr = r if i % 2 == 0 else r * k
        a = math.radians(rot + i * 180 / n)
        pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    return pts


def _heart(cx, cy, s):
    pts = []
    for t in np.linspace(0, math.tau, 80):
        x = 16 * math.sin(t) ** 3
        y = 13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t)
        pts.append((cx + x * s, cy - y * s))
    return pts


# ================================================================== accessories
@cached
def crown():
    img, d = _new(600, 380)
    gold, dark, light = (245, 196, 40, 255), (160, 110, 10, 255), (255, 236, 140, 255)
    pts = [(40, 300), (40, 120), (150, 220), (210, 60), (300, 190), (390, 60), (450, 220), (560, 120), (560, 300)]
    d.polygon(pts, fill=gold, outline=dark)
    d.line(pts + [pts[0]], fill=dark, width=6)
    d.rounded_rectangle((30, 280, 570, 360), 14, fill=gold, outline=dark, width=6)
    d.line((50, 296, 550, 296), fill=light, width=5)
    for x, y in ((40, 120), (210, 60), (390, 60), (560, 120)):
        d.ellipse((x - 20, y - 20, x + 20, y + 20), fill=light, outline=dark, width=4)
    for x, col in ((140, (220, 30, 60, 255)), (300, (40, 90, 230, 255)), (460, (30, 170, 80, 255))):
        d.ellipse((x - 26, 294, x + 26, 346), fill=col, outline=dark, width=4)
        d.ellipse((x - 12, 302, x, 314), fill=(255, 255, 255, 200))
    return _bgra(img)


@cached
def party_hat():
    W, H = 380, 560
    img, d = _new(W, H)
    cone = [(190, 70), (30, 500), (350, 500)]
    stripes = Image.new("RGBA", (W, H))
    sd = ImageDraw.Draw(stripes)
    cols = [(255, 70, 150, 255), (60, 200, 255, 255), (255, 220, 50, 255), (120, 230, 110, 255)]
    for i, y in enumerate(range(-400, 900, 60)):
        sd.polygon([(0, y), (W, y - 200), (W, y - 140), (0, y + 60)], fill=cols[i % 4])
    mask = Image.new("L", (W, H))
    ImageDraw.Draw(mask).polygon(cone, fill=255)
    img.paste(stripes, (0, 0), mask)
    d.line(cone + [cone[0]], fill=(90, 30, 90, 255), width=5)
    for x in range(30, 350, 32):                     # paper fringe
        d.polygon([(x, 500), (x + 16, 540), (x + 32, 500)], fill=(255, 255, 255, 255), outline=(150, 150, 150, 255))
    for _ in range(14):                              # pompom
        a, r = random.uniform(0, math.tau), random.uniform(0, 34)
        x, y = 190 + r * math.cos(a), 52 + r * math.sin(a)
        d.ellipse((x - 22, y - 22, x + 22, y + 22), fill=(255, 240, 90, 255))
    return _bgra(img)


@cached
def wizard_hat():
    W, H = 760, 660
    img, d = _new(W, H)
    blue, dark = (50, 50, 150, 255), (25, 20, 80, 255)
    d.ellipse((20, 520, 740, 640), fill=blue, outline=dark, width=6)
    cone = _bez([(170, 580), (300, 300), (440, 40)], 30) + [(560, 20)] + _bez([(470, 90), (500, 330), (600, 580)], 30)
    d.polygon([tuple(p) for p in cone], fill=blue, outline=dark)
    d.chord((170, 540, 600, 620), 0, 180, fill=blue)
    d.polygon([(180, 520), (590, 520), (600, 575), (170, 575)], fill=(240, 190, 50, 255))
    for x, y, r in ((330, 300, 34), (430, 200, 24), (300, 430, 26), (470, 410, 30), (400, 110, 16)):
        d.polygon(_star(x, y, r), fill=(255, 230, 80, 255))
    d.ellipse((420, 300, 480, 360), fill=(255, 240, 160, 255))
    d.ellipse((436, 292, 496, 352), fill=blue)
    return _bgra(img)


@cached
def halo():
    W, H = 520, 180
    img, d = _new(W, H)
    glow, gd = _new(W, H)
    gd.ellipse((30, 40, 490, 140), outline=(255, 240, 150, 200), width=36)
    img.alpha_composite(glow.filter(ImageFilter.GaussianBlur(12)))
    d.ellipse((40, 50, 480, 130), outline=(255, 205, 60, 255), width=20)
    d.ellipse((50, 58, 470, 122), outline=(255, 245, 190, 255), width=5)
    return _bgra(img)


@cached
def horns():
    img, d = _new(660, 330)
    for s in (-1, 1):
        cx = 330 + s * 150
        pts = [(cx - s * 20, 320), (cx + s * 70, 200), (cx + s * 170, 20)]
        _stroke(d, pts, 52, 5, (150, 10, 20, 255))
        _stroke(d, [(p[0] - s * 10, p[1] - 4) for p in pts], 38, 3, (215, 40, 40, 255))
        _stroke(d, [(p[0] - s * 24, p[1] - 6) for p in pts], 8, 1, (255, 140, 130, 255))
    return _bgra(img)


@cached
def cat_ears():
    img, d = _new(660, 320)
    for s in (-1, 1):
        cx = 330 + s * 190
        outer = [(cx - 120, 310), (cx + s * 40, 10), (cx + 120, 310)]
        inner = [(cx - 70, 300), (cx + s * 30, 80), (cx + 70, 300)]
        d.polygon(outer, fill=(45, 40, 45, 255), outline=(15, 15, 15, 255))
        d.polygon(inner, fill=(255, 150, 190, 255))
    return _bgra(img)


@cached
def headband():
    W, H = 660, 190
    img, d = _new(W, H)
    d.rounded_rectangle((0, 50, W, 140), 30, fill=(30, 45, 110, 255), outline=(15, 20, 60, 255), width=4)
    d.rounded_rectangle((190, 22, 470, 168), 18, fill=(175, 185, 195, 255), outline=(80, 85, 95, 255), width=6)
    d.rounded_rectangle((200, 30, 460, 70), 14, fill=(215, 222, 230, 255))
    for x, y in ((212, 42), (448, 42), (212, 148), (448, 148)):
        d.ellipse((x - 8, y - 8, x + 8, y + 8), fill=(110, 115, 125, 255))
    pts = []                                          # engraved spiral
    for t in np.linspace(0, 3.2 * math.pi, 120):
        r = 6 + t * 5.5
        pts.append((330 + r * math.cos(t), 95 + r * math.sin(t) * 0.85))
    d.line(pts, fill=(70, 75, 85, 255), width=6, joint="curve")
    return _bgra(img)


@cached
def shades():
    img, d = _new(620, 210)
    lens = (15, 15, 20, 250)
    d.rounded_rectangle((20, 40, 290, 190), 60, fill=lens)
    d.rounded_rectangle((330, 40, 600, 190), 60, fill=lens)
    d.rectangle((0, 40, 620, 62), fill=(10, 10, 10, 255))
    d.line((280, 70, 340, 70), fill=(10, 10, 10, 255), width=14)
    for x0 in (60, 370):
        d.line((x0, 150, x0 + 70, 80), fill=(255, 255, 255, 120), width=14)
        d.line((x0 + 50, 160, x0 + 110, 100), fill=(255, 255, 255, 80), width=8)
    return _bgra(img)


@cached
def pixel_shades():
    rows = ["XXXXXXXXXXXXXXXXXXXXXXXXXXXXXX",
            "..XXXXXXXXXX....XXXXXXXXXX....",
            "..XXWWXXXXXX....XXWWXXXXXX....",
            "..XXXWWXXXXX....XXXWWXXXXX....",
            "...XXXXXXXX......XXXXXXXX.....",
            "....XXXXXX........XXXXXX......"]
    B = 22
    img, d = _new(len(rows[0]) * B, len(rows) * B)
    for y, row in enumerate(rows):
        for x, ch in enumerate(row):
            if ch != ".":
                d.rectangle((x * B, y * B, x * B + B - 1, y * B + B - 1),
                            fill=(255, 255, 255, 255) if ch == "W" else (0, 0, 0, 255))
    return _bgra(img)


@cached
def heart_glasses():
    img, d = _new(620, 240)
    for cx in (160, 460):
        d.polygon(_heart(cx, 120, 7.2), fill=(120, 10, 60, 255))
        d.polygon(_heart(cx, 118, 6.2), fill=(255, 70, 150, 235))
        d.ellipse((cx - 70, 50, cx - 40, 80), fill=(255, 255, 255, 160))
    d.line((265, 90, 355, 90), fill=(120, 10, 60, 255), width=12)
    return _bgra(img)


@cached
def mustache():
    img, d = _new(520, 200)
    col = (60, 35, 20, 255)
    for s in (-1, 1):
        _stroke(d, [(260, 70), (260 + s * 120, 70), (260 + s * 200, 160), (260 + s * 240, 60)], 40, 6, col)
    return _bgra(img)


@cached
def clown_nose():
    img, d = _new(220, 220)
    d.ellipse((10, 10, 210, 210), fill=(210, 20, 30, 255), outline=(140, 0, 10, 255), width=6)
    d.ellipse((50, 40, 100, 90), fill=(255, 190, 190, 220))
    return _bgra(img)


def _kasa():
    return fx.kasa_image()


#   name: (label, slot, image fn, anchor, width (x eye distance), dy (x d, upwards), ay (anchor row))
ACCESSORIES = {
    "kasa":       ("Stråhatt (kasa)",     "head", _kasa,         "brow", 4.4, 0.0,  fx.HAT_BRIM_Y),
    "crown":      ("Krona",               "head", crown,         "brow", 2.5, 0.3,  0.90),
    "party":      ("Partyhatt",           "head", party_hat,     "brow", 1.7, 0.25, 0.92),
    "wizard":     ("Trollkarlshatt",      "head", wizard_hat,    "brow", 3.8, 0.0,  0.88),
    "halo":       ("Gloria",              "head", halo,          "brow", 2.3, 1.6,  0.5),
    "horns":      ("Djävulshorn",         "head", horns,         "brow", 2.8, 0.2,  0.95),
    "cat":        ("Kattöron",            "head", cat_ears,      "brow", 3.0, 0.1,  0.95),
    "headband":   ("Ninjapannband",       "head", headband,      "brow", 3.3, -0.35, 0.5),
    "shades":     ("Solglasögon",         "eyes", shades,        "eyes", 2.4, 0.05, 0.42),
    "pixel":      ("Pixelglasögon",       "eyes", pixel_shades,  "eyes", 2.6, 0.05, 0.3),
    "hearts":     ("Hjärtglasögon",       "eyes", heart_glasses, "eyes", 2.5, 0.05, 0.45),
    "mustache":   ("Mustasch",            "face", mustache,      "lip",  1.9, 0.0,  0.38),
    "clown":      ("Clownnäsa",           "face", clown_nose,    "nose", 0.75, 0.0, 0.5),
}


# ------------------------------------------------------------------ 3D head pose
# Generic head model in mm, OpenCV camera axes (x right, y down, z away from the camera),
# origin at the nose tip. Points: eye L/R (image), nose, mouth, ear L/R (image).
FACE3D = np.float32([(-32, -38, 28), (32, -38, 28), (0, 0, 0), (0, 32, 12), (-75, -25, 100), (75, -25, 100)])
EYE_MM = 64.0
#            anchor point in the model (mm)          z of the accessory plane
ANCHOR3D = {"brow": (0, -38 - 1.15 * EYE_MM, 70), "eyes": (0, -38, 14), "nose": (0, 0, -6), "lip": (0, 17, 4)}
_pose = {"r": None, "t": None, "ok": 0}


def head_pose(head, shape):
    """solvePnP on the 6 face keypoints -> (rvec, tvec, K) or None. Smoothed between frames."""
    if len(head) < 7:
        return None
    H, W = shape[:2]
    pts = np.float32([head[0], head[1], head[4], head[2], head[5], head[6]])
    K = np.float32([[W, 0, W / 2], [0, W, H / 2], [0, 0, 1]])
    try:
        if _pose["r"] is not None:
            ok, r, t = cv2.solvePnP(FACE3D, pts, K, None, _pose["r"].copy(), _pose["t"].copy(), True,
                                    cv2.SOLVEPNP_ITERATIVE)
        else:
            ok, r, t = cv2.solvePnP(FACE3D, pts, K, None, flags=cv2.SOLVEPNP_EPNP)
            if ok:
                ok, r, t = cv2.solvePnP(FACE3D, pts, K, None, r, t, True, cv2.SOLVEPNP_ITERATIVE)
    except cv2.error:
        ok = False
    if not ok or t[2, 0] <= 0:
        _pose["r"] = None
        return None
    proj, _ = cv2.projectPoints(FACE3D, r, t, K, None)
    err = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - pts, axis=1)))
    face_w = float(head[3][0])
    R, _ = cv2.Rodrigues(r)
    fwd = R @ np.float32([0, 0, -1])                       # face normal, should point at the camera
    if err > face_w * 0.12 or fwd[2] > -0.25:              # bad fit or facing away
        _pose["r"] = None
        return None
    # the eye keypoints get unreliable when the head is turned, which shows up as a wrong tilt:
    # damp roll (tilt) with the turn, and keep pitch (nod) and yaw (turn) in a sane range
    ax, ay, az = cv2.RQDecomp3x3(R)[0]
    if abs(ay) > 40:                                       # strong profile: 6 keypoints are not enough
        _pose["r"] = None
        return None
    az = float(np.clip(az, -30, 30)) * max(0.0, 1 - max(0.0, abs(ay) - 20) / 25)
    ax = float(np.clip(ax, -20, 20))
    r = _euler_to_r(ax, ay, az)
    nx, ny = head[4]                                       # anchor the model's origin on the detected nose
    t = np.array([[(nx - W / 2) * t[2, 0] / W], [(ny - H / 2) * t[2, 0] / W], [t[2, 0]]])
    if _pose["r"] is not None:                             # smooth
        r = _pose["r"] * 0.5 + r * 0.5
        t = _pose["t"] * 0.5 + t * 0.5
    _pose["r"], _pose["t"] = r, t
    return r, t, K


def _warp_blit(frame, img, dst):
    """Perspective-warp a BGRA image onto the quad dst (4,2: TL, TR, BR, BL) and alpha blend."""
    H, W = frame.shape[:2]
    h, w = img.shape[:2]
    x0, y0 = np.floor(dst.min(axis=0)).astype(int)
    x1, y1 = np.ceil(dst.max(axis=0)).astype(int)
    xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    if xa >= xb or ya >= yb or (x1 - x0) > W * 3:
        return
    src = np.float32([(0, 0), (w, 0), (w, h), (0, h)])
    M = cv2.getPerspectiveTransform(src, (dst - [xa, ya]).astype(np.float32))
    out = cv2.warpPerspective(img, M, (xb - xa, yb - ya), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    a = out[:, :, 3:4].astype(np.float32) / 255.0
    roi = frame[ya:yb, xa:xb]
    roi[:] = (roi * (1 - a) + out[:, :, :3] * a).astype(np.uint8)


# how much of the head's left/right turn an accessory follows: flat things (glasses) follow it
# fully, round things (hats, a clown nose) mostly keep facing the camera like a real 3D object would.
YAW_K = {"head": 0.35, "eyes": 0.9, "face": 0.55, "clown": 0.0}


def _yaw_scaled(r, k):
    """Rotation vector with its yaw (turn left/right) scaled by k."""
    if k == 1.0:
        return r
    R, _ = cv2.Rodrigues(r)
    ax, ay, az = cv2.RQDecomp3x3(R)[0]
    return _euler_to_r(ax, ay * k, az)


def _euler_to_r(ax, ay, az):
    """Degrees -> rotation vector, R = Rz·Ry·Rx (the order cv2.RQDecomp3x3 uses)."""
    ax, ay, az = math.radians(ax), math.radians(ay), math.radians(az)
    cx, sx, cy, sy, cz, sz = math.cos(ax), math.sin(ax), math.cos(ay), math.sin(ay), math.cos(az), math.sin(az)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return cv2.Rodrigues(Rz @ Ry @ Rx)[0]


def draw_wear_3d(frame, wear, pose, now):
    r0, t, K = pose
    for slot in ("head", "eyes", "face"):                  # back to front
        name = wear.get(slot)
        if name not in ACCESSORIES:
            continue
        _, _, fn, anchor, wf, dy, ay = ACCESSORIES[name]
        img = fn()
        if name == "halo":
            dy += 0.08 * math.sin(now * 3)
        r = _yaw_scaled(r0, YAW_K.get(name, YAW_K[slot]))
        ax, ay0, az = ANCHOR3D[anchor]
        wmm = wf * EYE_MM
        hmm = wmm * img.shape[0] / img.shape[1]
        cy = ay0 - dy * EYE_MM - (ay - 0.5) * hmm
        quad = np.float32([(ax - wmm / 2, cy - hmm / 2, az), (ax + wmm / 2, cy - hmm / 2, az),
                           (ax + wmm / 2, cy + hmm / 2, az), (ax - wmm / 2, cy + hmm / 2, az)])
        dst, _ = cv2.projectPoints(quad, r, t, K, None)
        dst = dst.reshape(-1, 2)
        if name == "kasa":                                 # chin strap
            brim_y = ay0 - dy * EYE_MM
            ends = np.float32([(-1.05 * EYE_MM, brim_y, az), (1.05 * EYE_MM, brim_y, az), (0, 32 + 0.55 * EYE_MM, 30)])
            e, _ = cv2.projectPoints(ends, r, t, K, None)
            e = e.reshape(-1, 2).astype(int)
            for i in (0, 1):
                cv2.line(frame, tuple(e[i]), tuple(e[2]), (60, 90, 120), 2, cv2.LINE_AA)
        _warp_blit(frame, img, dst)


def draw_wear(frame, wear: dict, head, now):
    """Accessories in 3D (perspective, follows head turns) when the head pose is reliable,
    otherwise the flat 2D placement below."""
    pose = head_pose(head, frame.shape)
    if pose is not None:
        draw_wear_3d(frame, wear, pose, now)
        _pose["ok"] = 1
        return
    _pose["ok"] = 0
    draw_wear_2d(frame, wear, head, now)


def draw_wear_2d(frame, wear: dict, head, now):
    """Draw every worn accessory. head = [eye_l, eye_r, mouth, (face_w, 0), nose, ear_l, ear_r]."""
    el, er, mouth = (np.array(head[i], float) for i in range(3))
    face_w = float(head[3][0])
    nose = np.array(head[4], float) if len(head) > 4 else (el + er) / 2 * 0.4 + mouth * 0.6
    v = er - el
    d = max(float(np.linalg.norm(v)), face_w * 0.42, 1.0)
    ang = float(np.clip(np.arctan2(v[1], v[0]), -0.45, 0.45))
    up = np.array([math.sin(ang), -math.cos(ang)])
    side = np.array([math.cos(ang), math.sin(ang)])
    mid = (el + er) / 2
    for slot in ("face", "eyes", "head"):
        name = wear.get(slot)
        if name not in ACCESSORIES:
            continue
        _, _, fn, anchor, wf, dy, ay = ACCESSORIES[name]
        img = fn()
        if name == "halo":
            dy += 0.08 * math.sin(now * 3)
        base = {"brow": mid + up * d * 1.15, "eyes": mid, "nose": nose,
                "lip": nose * 0.45 + mouth * 0.55}[anchor]
        p = base + up * d * dy
        sc = d * wf / img.shape[1]
        if name == "kasa":                           # chin strap
            chin = mouth - up * d * 0.55
            for s in (-1, 1):
                q = p + side * s * d * 1.05
                cv2.line(frame, tuple(q.astype(int)), tuple(chin.astype(int)), (60, 90, 120), 2, cv2.LINE_AA)
        c = p + up * (ay - 0.5) * img.shape[0] * sc
        fx.blit(frame, img, c[0], c[1], scale=sc, rot=-math.degrees(ang))


# ================================================================== filters
_fcache: dict = {}


def _vignette(shape, strength=0.6, cx=0.5, cy=0.5, rx=0.75, ry=0.85):
    key = ("vig", shape[:2], strength, round(cx, 2), round(cy, 2), rx, ry)
    if key not in _fcache:
        if len(_fcache) > 40:
            _fcache.clear()
        H, W = shape[:2]
        y, x = np.ogrid[:H, :W]
        r = np.sqrt(((x / W - cx) / rx) ** 2 + ((y / H - cy) / ry) ** 2)
        v = (np.clip(1 - strength * r ** 2, 0, 1) * 255).astype(np.uint8)
        _fcache[key] = cv2.merge([v, v, v])
    return _fcache[key]


def _vig(frame, strength):
    return cv2.multiply(frame, _vignette(frame.shape, strength), scale=1 / 255)


SEPIA = np.float32([[0.131, 0.534, 0.272], [0.168, 0.686, 0.349], [0.189, 0.769, 0.393]])


# ------------------------------------------------------------------ 3D camera modes
# Everything heavy runs at half resolution (HS) and is scaled up: the 3D looks rely on shape and
# light, not on pixel detail, and this keeps each mode at ~15-30 ms per frame.
HS = 2
_bg = {"plate": None}


def _bg_plate(small, ms):
    """Learn an empty background (half-res): where nobody stands, blend the camera into a stored
    plate. Used to fill in behind you when you and the background are moved apart."""
    p = _bg["plate"]
    if p is None or p.shape != small.shape:
        p = _bg["plate"] = small.astype(np.float32)
    w = (ms < 0.25).astype(np.float32)[:, :, None] * 0.12
    p += (small - p) * w
    return p.astype(np.uint8)


def _roll(img, dx):
    """Integer horizontal shift with edge replication (fast)."""
    dx = int(round(dx))
    if dx == 0:
        return img
    out = np.empty_like(img)
    if dx > 0:
        out[:, dx:] = img[:, :-dx]
        out[:, :dx] = img[:, :1]
    else:
        out[:, :dx] = img[:, -dx:]
        out[:, dx:] = img[:, -1:]
    return out


def _shift(img, dx, dy=0.0, zoom=1.0):
    H, W = img.shape[:2]
    M = np.float32([[zoom, 0, dx + W / 2 * (1 - zoom)], [0, zoom, dy + H / 2 * (1 - zoom)]])
    return cv2.warpAffine(img, M, (W, H), borderMode=cv2.BORDER_REPLICATE)


def _comp(fg, bg, m):
    return cv2.blendLinear(fg, bg, m, 1.0 - m)


def _up(img, W, H):
    return cv2.resize(img, (W, H), interpolation=cv2.INTER_LINEAR)


def _grid_floor(shape, now):
    """Dark sci-fi room with a moving perspective grid (hologram background), half-res."""
    H, W = shape[:2]
    img = np.zeros(shape, np.uint8)
    img[:] = (28, 12, 6)
    hz = int(H * 0.52)
    vp = (W // 2, hz)
    col = (255, 190, 60)
    for i in range(-14, 15):
        x = int(W / 2 + i * W * 0.09)
        cv2.line(img, vp, (W // 2 + (x - W // 2) * 6, H * 4), col, 1, cv2.LINE_AA)
    for k in range(14):
        z = (k + (now * 1.2) % 1.0) / 14
        y = int(hz + (H - hz) * z ** 2.2)
        a = 0.25 + 0.75 * z
        cv2.line(img, (0, y), (W, y), tuple(int(c * a) for c in col), 1, cv2.LINE_AA)
    return cv2.add(img, cv2.GaussianBlur(img, (0, 0), 3))


def apply_3d(name, frame, now, ctx):
    H, W = frame.shape[:2]
    m = ctx["mask"]()
    small = cv2.resize(frame, (W // HS, H // HS), interpolation=cv2.INTER_AREA)
    ms = cv2.resize(m, (W // HS, H // HS), interpolation=cv2.INTER_AREA)
    if name == "portrait":                                   # blurred background, like a phone portrait mode
        q = cv2.resize(small, (W // 8, H // 8), interpolation=cv2.INTER_AREA)
        bg = _up(cv2.GaussianBlur(q, (0, 0), 2.5), W, H)
        return _comp(frame, cv2.convertScaleAbs(bg, alpha=0.85), m)
    plate = _bg_plate(small, ms)
    if name == "anaglyph":                                   # red/cyan 3D: you pop out of the screen
        p, b = W * 0.011, W * 0.006 / HS
        bgL, bgR = _up(_roll(plate, -b), W, H), _up(_roll(plate, b), W, H)
        L = _comp(_roll(frame, p), bgL, _roll(m, p))
        R = _comp(_roll(frame, -p), bgR, _roll(m, -p))
        return cv2.merge([R[:, :, 0], R[:, :, 1], cv2.cvtColor(L, cv2.COLOR_BGR2GRAY)])
    if name == "parallax":                                   # background moves against your head = depth
        hp = ctx.get("head") or (W / 2, H * 0.4)
        ox, oy = (hp[0] - W / 2) / W, (hp[1] - H * 0.4) / H
        st = _bg.setdefault("par", np.zeros(2))
        st += (np.array([ox, oy]) - st) * 0.3
        w2, h2 = W // HS, H // HS
        bg = _shift(plate, -st[0] * w2 * 0.22, -st[1] * h2 * 0.12, zoom=1.18)
        bg = cv2.GaussianBlur(bg, (0, 0), 1.2)
        bg = cv2.multiply(bg, _vignette(bg.shape, 0.55), scale=1 / 255)
        shadow = cv2.GaussianBlur(_shift(ms, w2 * 0.02, h2 * 0.015), (0, 0), 6)    # soft drop shadow
        bg = cv2.multiply(bg, cv2.merge([1 - shadow * 0.45] * 3), dtype=cv2.CV_8U)
        return _comp(frame, _up(bg, W, H), m)
    if name == "hologram":
        g = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
        holo = cv2.merge([g, cv2.convertScaleAbs(g, alpha=0.92), cv2.convertScaleAbs(g, alpha=0.3)])
        h2 = holo.shape[0]
        y = int((now * 80) % h2)
        holo[max(0, y - 3):y + 3] = cv2.add(holo[max(0, y - 3):y + 3], (60, 60, 20, 0))
        if random.random() < 0.15:                           # glitch band
            y0 = random.randint(0, h2 - 15)
            holo[y0:y0 + 12] = np.roll(holo[y0:y0 + 12], random.randint(-15, 15), axis=1)
        mu = (ms * 255).astype(np.uint8)
        edge = cv2.dilate(cv2.Canny(mu, 60, 160), np.ones((2, 2), np.uint8))
        e3 = cv2.merge([edge, edge, edge // 3])
        holo = cv2.add(cv2.add(holo, cv2.GaussianBlur(e3, (0, 0), 3)), e3)
        flick = 0.78 + 0.12 * math.sin(now * 23) + random.uniform(-0.04, 0.04)
        out = _comp(holo, _grid_floor(small.shape, now), np.clip(ms * flick, 0, 1))
        out = cv2.add(out, cv2.GaussianBlur(cv2.multiply(holo, cv2.merge([ms * 0.35] * 3), dtype=cv2.CV_8U), (0, 0), 5))
        out = _up(out, W, H)
        out[::3] = cv2.convertScaleAbs(out[::3], alpha=0.55)            # scanlines at full res
        return out
    return frame


FILTERS_3D = {"anaglyph": "3D-glasögon (röd/cyan)", "parallax": "3D-djup (parallax)",
              "hologram": "Hologram", "portrait": "Porträttläge (suddig bakgrund)"}


def apply_filter(name, frame, now, ctx=None):
    H, W = frame.shape[:2]
    if name in FILTERS_3D and ctx is not None:
        return apply_3d(name, frame, now, ctx)
    if name == "noir":
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        g = cv2.convertScaleAbs(g, alpha=1.35, beta=-30)
        return _vig(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR), 0.7)
    if name == "sepia":
        s = cv2.transform(frame, SEPIA)
        return _vig(s, 0.45)
    if name == "comic":
        small = cv2.resize(frame, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
        col = cv2.medianBlur(small, 7)
        col = (col // 56) * 56 + 40
        hsv = cv2.cvtColor(col, cv2.COLOR_BGR2HSV)
        hsv[:, :, 1] = cv2.convertScaleAbs(hsv[:, :, 1], alpha=1.5)
        col = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        g = cv2.medianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), 5)
        edge = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 5)
        out = cv2.bitwise_and(col, col, mask=edge)
        return cv2.resize(out, (W, H), interpolation=cv2.INTER_LINEAR)
    if name == "thermal":
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        g = cv2.GaussianBlur(cv2.equalizeHist(g), (0, 0), 3)
        return cv2.applyColorMap(g, cv2.COLORMAP_INFERNO)
    if name == "neon":
        small = cv2.resize(frame, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
        e = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0), 40, 110)
        e = cv2.dilate(e, np.ones((2, 2), np.uint8))
        hue = np.full_like(e, int(now * 40) % 180)
        hue = (hue.astype(np.int16) + (np.arange(e.shape[1])[None, :] // 6)).astype(np.uint8) % 180
        col = cv2.cvtColor(cv2.merge([hue, np.full_like(e, 255), e]), cv2.COLOR_HSV2BGR)
        glow = cv2.GaussianBlur(col, (0, 0), 4)
        out = cv2.add(cv2.add(col, glow), cv2.add(glow, (small * 0.18).astype(np.uint8)))
        return cv2.resize(out, (W, H), interpolation=cv2.INTER_LINEAR)
    if name == "pixel":
        b = max(8, W // 80)
        small = cv2.resize(frame, (W // b, H // b), interpolation=cv2.INTER_AREA)
        small = (small // 32) * 32 + 16
        return cv2.resize(small, (W, H), interpolation=cv2.INTER_NEAREST)
    if name == "glitch":
        out = frame.copy()
        k = 6 + int(10 * abs(math.sin(now * 7)))
        out[:, :, 2] = np.roll(frame[:, :, 2], k, axis=1)
        out[:, :, 0] = np.roll(frame[:, :, 0], -k, axis=1)
        for _ in range(random.randint(0, 6)):
            y = random.randint(0, H - 20)
            h = random.randint(4, 40)
            out[y:y + h] = np.roll(out[y:y + h], random.randint(-80, 80), axis=1)
        if random.random() < 0.08:
            out = cv2.bitwise_not(out)
        return out
    if name == "vhs":
        out = cv2.blur(frame, (3, 3))
        out[:, :, 2] = np.roll(out[:, :, 2], 5, axis=1)
        out[:, :, 0] = np.roll(out[:, :, 0], -3, axis=1)
        out[::3] = cv2.multiply(out[::3], (0.7, 0.7, 0.7, 0))
        y = int((now * 90) % (H + 60)) - 30
        if 0 <= y < H - 12:
            band = out[y:y + 12]
            out[y:y + 12] = cv2.add(np.roll(band, 12, axis=1), np.full_like(band, 40))
        noise = np.random.randint(0, 22, (H // 4, W // 4, 1), np.uint8)
        n = cv2.resize(noise, (W, H), interpolation=cv2.INTER_NEAREST)
        out = cv2.add(out, cv2.merge([n, n, n]))
        sc = H / 720
        cv2.putText(out, "PLAY >", (int(40 * sc), int(70 * sc)), cv2.FONT_HERSHEY_SIMPLEX, 1.4 * sc,
                    (255, 255, 255), max(2, int(3 * sc)), cv2.LINE_AA)
        cv2.putText(out, time.strftime("%b %d %Y  %H:%M").upper(), (int(40 * sc), H - int(40 * sc)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1 * sc, (255, 255, 255), max(2, int(3 * sc)), cv2.LINE_AA)
        return out
    if name == "dream":
        soft = cv2.resize(cv2.GaussianBlur(cv2.resize(frame, (W // 4, H // 4)), (0, 0), 3), (W, H))
        out = cv2.addWeighted(frame, 0.6, soft, 0.6, 10)
        return cv2.addWeighted(out, 0.85, np.full_like(out, (200, 170, 255)), 0.15, 0)
    if name == "rainbow":
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        h = hsv[:, :, 0].astype(np.int16) + int(now * 60) % 180 + (np.arange(W)[None, :] // 8)
        hsv[:, :, 0] = (h % 180).astype(np.uint8)
        hsv[:, :, 1] = np.maximum(hsv[:, :, 1], 120)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    if name == "invert":
        return cv2.bitwise_not(frame)
    return frame


FILTERS = {
    "noir": "Film noir (svartvitt)", "sepia": "Gammalt foto (sepia)", "comic": "Serietidning",
    "thermal": "Värmekamera", "neon": "Neonkonturer", "pixel": "Pixel / retrospel",
    "glitch": "Glitch", "vhs": "VHS-band", "dream": "Drömsk", "rainbow": "Regnbåge", "invert": "Negativ",
    **FILTERS_3D,
}


# ================================================================== screen effects
@cached
def spr_heart():
    img, d = _new(80, 76)
    d.polygon(_heart(40, 36, 2.2), fill=(230, 30, 80, 255), outline=(140, 0, 40, 255))
    d.ellipse((18, 16, 30, 28), fill=(255, 200, 220, 200))
    return _bgra(img)


@cached
def spr_snow():
    img, d = _new(60, 60)
    for k in range(6):
        a = k * math.pi / 3
        x, y = 30 + 26 * math.cos(a), 30 + 26 * math.sin(a)
        d.line((30, 30, x, y), fill=(255, 255, 255, 240), width=4)
        for f in (0.55,):
            bx, by = 30 + 26 * f * math.cos(a), 30 + 26 * f * math.sin(a)
            for s in (-1, 1):
                d.line((bx, by, bx + 9 * math.cos(a + s * 0.8), by + 9 * math.sin(a + s * 0.8)),
                       fill=(255, 255, 255, 240), width=3)
    return _bgra(img)


@cached
def spr_bill():
    img, d = _new(120, 60)
    d.rectangle((2, 2, 118, 58), fill=(110, 180, 110, 255), outline=(30, 90, 40, 255), width=4)
    d.ellipse((42, 10, 78, 50), fill=(160, 215, 150, 255), outline=(30, 90, 40, 255), width=3)
    d.text((53, 14), "$", fill=(30, 90, 40, 255), font=fx._font(28))
    return _bgra(img)


@cached
def spr_star():
    img, d = _new(70, 70)
    d.polygon(_star(35, 37, 32), fill=(255, 220, 40, 255), outline=(200, 130, 0, 255))
    return _bgra(img)


SCREENS = {
    "hearts": "Hjärtregn", "snow": "Snöfall", "money": "Pengaregn", "stars": "Stjärnexplosion",
    "boom": "BOOM!", "zoom": "Dramatisk zoom", "flash": "Blixtljus", "quake": "Jordbävning",
    "storm": "Åskstorm", "spotlight": "Strålkastare", "digital": "Digitalt regn",
}
SCREEN_DUR = {"hearts": 4, "snow": 9, "money": 4, "stars": 1.5, "boom": 1.2, "zoom": 2.6, "flash": 0.5,
              "quake": 2.0, "storm": 3.5, "spotlight": 5, "digital": 5}
FALL = {"hearts": (spr_heart, 2), "snow": (spr_snow, 3), "money": (spr_bill, 2)}


class Screen:
    """One-shot full-screen effects."""

    def __init__(self):
        self.active: dict = {}       # name -> {"start", "end", ...}

    def start(self, name, now, shape, parts, shake, texts, head_pt):
        H, W = shape[:2]
        self.active[name] = {"start": now, "end": now + SCREEN_DUR[name]}
        if name == "boom":
            shake.start(40, 0.6)
            cx, cy = W / 2, H / 2
            parts.emit("fire", cx, cy, n=140, speed=24, size=40, life=0.9)
            parts.emit("spark", cx, cy, n=60, speed=30, size=6, life=0.6, color=(80, 200, 255))
            parts.emit("smoke", cx, cy, n=30, speed=10, size=70, life=1.4)
            img = fx.render_text("BOOM!", 150, fill=(255, 190, 40), stroke=(150, 20, 0), stroke_w=12)
            texts.append((now, now + 1.3, img, cx, cy * 0.75, "pop"))
        elif name == "stars":
            cx, cy = head_pt if head_pt is not None else (W / 2, H / 2)
            parts.emit("sprite", cx, cy, n=40, speed=22, size=0.9, life=1.5, color=spr_star(), gravity=0.6)
        elif name == "quake":
            self.active[name]["next"] = now
        elif name == "digital":
            cols = W // 22 + 1
            self.active[name]["drops"] = [[random.uniform(-H, 0), random.uniform(8, 22)] for _ in range(cols)]

    def need_head(self):
        return any(k in self.active for k in ("zoom", "spotlight", "stars"))

    def pre(self, frame, glow, gscale, parts, shake, now, dt):
        """Called with the other effects (before particles are drawn)."""
        H, W = frame.shape[:2]
        tints = []
        for name, st in list(self.active.items()):
            if now > st["end"]:
                del self.active[name]
                continue
            age = now - st["start"]
            if name in FALL and age < SCREEN_DUR[name] - 1.5:
                fn, n = FALL[name]
                for _ in range(n):
                    if random.random() < 0.7:
                        parts.emit("sprite", random.uniform(0, W), -40, n=1, speed=5 if name != "snow" else 3,
                                   angle=math.pi / 2, spread=0.5, size=0.8 if name != "snow" else 0.6,
                                   life=5 if name != "snow" else 8, color=fn(), gravity=0.08 if name != "snow" else 0.0)
                if name == "snow":
                    tints.append(((255, 235, 220), 0.12))
            elif name == "quake" and now >= st["next"]:
                shake.start(28, 0.3)
                st["next"] = now + 0.25
            elif name == "storm":
                tints.append(((90, 30, 10), 0.35))
                if random.random() < 0.12:
                    x0 = random.uniform(0, W)
                    p1 = (x0 + random.uniform(-W * 0.2, W * 0.2), random.uniform(H * 0.5, H))
                    pts = fx.bolt((x0, 0), p1, rough=0.2, depth=6)
                    cv2.polylines(glow, [(pts * gscale).astype(np.int32)], False, (255, 220, 180), 6, cv2.LINE_AA)
                    cv2.polylines(frame, [pts], False, (255, 255, 255), 3, cv2.LINE_AA)
                    st["flash"] = now
                if now - st.get("flash", -9) < 0.12:
                    tints.append(((255, 240, 230), 0.45))
            elif name == "digital":
                sc = H / 720
                for i, dr in enumerate(st["drops"]):
                    dr[0] += dr[1] * dt * 30
                    if dr[0] > H + 300:
                        dr[0] = random.uniform(-200, 0)
                    x = i * 22
                    for j in range(12):
                        y = int(dr[0] - j * 24 * sc)
                        if 0 < y < H:
                            ch = chr(random.choice((random.randint(48, 57), random.randint(65, 90))))
                            g = 255 if j == 0 else int(220 * (1 - j / 12))
                            cv2.putText(frame, ch, (x, y), cv2.FONT_HERSHEY_PLAIN, 1.5 * sc,
                                        (180, 255, 180) if j == 0 else (0, g, 0), 2, cv2.LINE_AA)
                tints.append(((0, 60, 0), 0.15))
        return tints

    def post(self, frame, now, head_pt):
        """Camera-like effects applied on top of everything (zoom, spotlight, flash)."""
        H, W = frame.shape[:2]
        cx, cy = head_pt if head_pt is not None else (W / 2, H * 0.45)
        st = self.active.get("spotlight")
        if st:
            k = min(1.0, (now - st["start"]) / 0.4, (st["end"] - now) / 0.5)
            v = _vignette(frame.shape, 1.0, cx / W, cy / H, 0.2, 0.34)[:, :, 0].astype(np.float32) / 255
            v = 1 - k * (1 - np.clip(v * 1.3, 0.08, 1))
            v8 = (v * 255).astype(np.uint8)
            frame[:] = cv2.multiply(frame, cv2.merge([v8, v8, v8]), scale=1 / 255)
        st = self.active.get("zoom")
        if st:
            t = (now - st["start"]) / SCREEN_DUR["zoom"]
            z = 1 + 0.9 * (min(1, t / 0.15) if t < 0.8 else max(0, (1 - t) / 0.2))
            M = np.float32([[z, 0, cx - z * cx + (W / 2 - cx) * (z - 1) / z],
                            [0, z, cy - z * cy + (H / 2 - cy) * (z - 1) / z]])
            frame[:] = cv2.warpAffine(frame, M, (W, H), borderMode=cv2.BORDER_REFLECT)
            if t < 0.8:
                cv2.addWeighted(np.full_like(frame, (0, 0, 120)), 0.12, frame, 0.88, 0, frame)
        st = self.active.get("flash")
        if st:
            a = max(0.0, 1 - (now - st["start"]) / SCREEN_DUR["flash"])
            cv2.addWeighted(np.full_like(frame, 255), a * 0.9, frame, 1 - a * 0.9, 0, frame)
        return frame


# ================================================================== catalog for the UI
def actions(jutsus):
    A = []
    for k, (label, slot, *_) in ACCESSORIES.items():
        A.append({"id": f"wear:{k}", "name": f"{label} (på/av)", "group": "🎩 Accessoarer"})
    A.append({"id": "wear:off", "name": "Ta av alla accessoarer", "group": "🎩 Accessoarer"})
    A.append({"id": "draw:toggle", "name": "Ritläge (på/av)", "group": "✍️ Rita"})
    A.append({"id": "draw:clear", "name": "Sudda ritningen", "group": "✍️ Rita"})
    A.append({"id": "draw:brush", "name": "Nästa pensel", "group": "✍️ Rita"})
    A.append({"id": "draw:3d", "name": "3D-ritning (på/av)", "group": "✍️ Rita"})
    A.append({"id": "draw:persist", "name": "Behåll ritningen (på/av)", "group": "✍️ Rita"})
    import drawing
    for k, label in drawing.BRUSHES.items():
        A.append({"id": f"draw:brush:{k}", "name": f"Pensel: {label}", "group": "✍️ Rita"})
    for k, label in FILTERS.items():
        if k in FILTERS_3D:
            continue
        A.append({"id": f"filter:{k}", "name": f"{label} (på/av)", "group": "🎨 Filter"})
    for k, label in FILTERS_3D.items():
        A.append({"id": f"filter:{k}", "name": f"{label} (på/av)", "group": "🕶️ 3D-lägen"})
    A.append({"id": "filter:off", "name": "Filter av", "group": "🎨 Filter"})
    for k, label in SCREENS.items():
        A.append({"id": f"screen:{k}", "name": label, "group": "✨ Skärmeffekter"})
    for k, v in jutsus.items():
        A.append({"id": f"jutsu:{k}", "name": f"{v['kanji']} {v['roma'].title()}", "group": "🥷 Jutsus"})
    A += [{"id": "fx:bang", "name": "BANG!", "group": "✨ Skärmeffekter"},
          {"id": "fx:confetti", "name": "Konfetti", "group": "✨ Skärmeffekter"},
          {"id": "text:", "name": "Visa egen text …", "group": "💬 Text"}]
    return A
