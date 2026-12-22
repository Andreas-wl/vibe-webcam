"""On-camera seal HUD: shows the hand signs you hit, top-right of the image.

Drawn on the output frame, so it is also visible in Discord/Zoom.
"""
from __future__ import annotations

import time

import numpy as np
from PIL import Image, ImageDraw

import effects as fx
import handsigns

# key -> (kanji, romaji). Our own two-hand rules get fitting kanji.
LABELS = {t[0]: (t[1], t[2]) for t in handsigns.SIGNS if t}
LABELS.update({"clone": ("十", "Bunshin"), "grip": ("握", "Grepp")})

TILE_W, TILE_H, GAP, MARGIN = 74, 88, 8, 18
STYLES = {
    #          background RGBA        border RGBA           kanji RGB
    "done":    ((18, 20, 28, 200),    (255, 150, 50, 255),  (255, 180, 80)),
    "pending": ((18, 20, 28, 120),    (140, 140, 150, 160), (200, 200, 210)),
    "jutsu":   ((70, 50, 10, 230),    (255, 215, 90, 255),  (255, 230, 120)),
}
_tiles: dict = {}


def _tile(key, style):
    """BGRA image of one seal tile (cached)."""
    ck = (key, style)
    if ck in _tiles:
        return _tiles[ck]
    kanji, roma = LABELS.get(key, (key[:2], key))
    bg, border, kcol = STYLES[style]
    img = Image.new("RGBA", (TILE_W, TILE_H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((1, 1, TILE_W - 2, TILE_H - 2), radius=12, fill=bg, outline=border, width=3)
    k = fx.render_text(kanji, 40, fill=kcol, stroke=(0, 0, 0), stroke_w=3)
    r = fx.render_text(roma, 15, fill=(235, 235, 240), stroke=(0, 0, 0), stroke_w=2)
    arr = np.array(img)[:, :, [2, 1, 0, 3]].copy()          # RGBA -> BGRA
    fx.blit(arr[:, :, :3], k, TILE_W / 2, 36)
    fx.blit(arr[:, :, :3], r, TILE_W / 2, TILE_H - 16)
    # blit() blends colour only; make the text area opaque
    arr[:, :, 3] = np.maximum(arr[:, :, 3], (arr[:, :, :3].max(axis=2) > 200).astype(np.uint8) * 255)
    _tiles[ck] = arr
    return arr


def best_progress(history, jutsus):
    """(jutsu_key, done, total) for the jutsu whose sequence you are furthest into."""
    best = None
    for name, j in jutsus.items():
        for seq in j["seqs"]:
            for k in range(min(len(seq), len(history)), 0, -1):
                if seq[:k] == history[-k:]:
                    if best is None or k > best[1] or (k == best[1] and len(seq) < best[2]):
                        best = (name, k, len(seq))
                    break
    return best


class SealHud:
    def __init__(self, step_gap=3.0):
        self.step_gap = step_gap
        self.added = {}            # index in history -> time it appeared (pop animation)
        self.flash = None          # (seals, jutsu, t) after a jutsu fired

    def jutsu_fired(self, seals, jutsu, now=None):
        self.flash = (list(seals), jutsu, time.time() if now is None else now)

    def draw(self, frame, history, pending, jutsus, now=None):
        """history: [(seal, t)], pending: (seal, 0..1 progress) or None."""
        now = time.time() if now is None else now
        H, W = frame.shape[:2]
        tiles = []                 # (key, style, t_added)
        line = None
        alpha = 1.0
        if self.flash and now - self.flash[2] < 1.8:
            seals, jutsu, t = self.flash
            tiles = [(s, "jutsu", t) for s in seals]
            line = (jutsus[jutsu]["kanji"] + " !", (255, 215, 90))
            alpha = 1.0 if now - t < 1.3 else (1.8 - (now - t)) / 0.5
        else:
            self.flash = None
            if history:
                age = now - history[-1][1]
                if age < self.step_gap:
                    alpha = 1.0 if age < self.step_gap - 0.6 else (self.step_gap - age) / 0.6
                    tiles = [(s, "done", t) for s, t in history[-6:]]
                    prog = best_progress([s for s, _ in history], jutsus)
                    if prog:
                        name, k, n = prog
                        line = (f"{jutsus[name]['kanji']}  {k}/{n}", (255, 190, 90))
            if pending and (not tiles or pending[0] != tiles[-1][0]):
                tiles = tiles[-5:] + [(pending[0], "pending", None)]
                alpha = max(alpha, 0.9)
        if not tiles or alpha <= 0:
            return
        n = len(tiles)
        x_right = W - MARGIN
        y = MARGIN + TILE_H / 2
        for i, (key, style, t_add) in enumerate(tiles):
            cx = x_right - (n - 1 - i) * (TILE_W + GAP) - TILE_W / 2
            sc = 1.0
            if style == "done" and t_add is not None and now - t_add < 0.25:
                p = (now - t_add) / 0.25
                sc = 0.6 + 0.55 * p - 0.15 * p * p * 4 * (p > 0.5)       # quick pop
            if style == "jutsu":
                sc = 1.0 + 0.08 * np.sin((now - t_add) * 14)
            fx.blit(frame, _tile(key, style), cx, y, scale=max(sc, 0.5), alpha=alpha)
            if style == "pending":   # hold progress bar under the tile
                p = max(0.0, min(1.0, pending[1]))
                x0, x1 = int(cx - TILE_W / 2 + 8), int(cx + TILE_W / 2 - 8)
                yb = int(y + TILE_H / 2 + 6)
                frame[yb:yb + 5, x0:x1] = (frame[yb:yb + 5, x0:x1] * 0.5).astype(np.uint8)
                frame[yb:yb + 5, x0:x0 + int((x1 - x0) * p)] = (80, 230, 120)
        if line:
            img = fx.render_text(line[0], 26, fill=line[1], stroke=(0, 0, 0), stroke_w=4)
            fx.blit(frame, img, x_right - img.shape[1] / 2, y + TILE_H / 2 + 26, alpha=alpha)
