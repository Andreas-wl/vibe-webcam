"""Render NinjaCam effects headless (no camera, no window) and save a contact sheet.

Each SET is a comma-separated list of actions (same ids as voice commands / the Extras card);
sets are separated by ';'. Every set gets its own tile and a timing line.

    python tools/render_check.py --image photo.jpg --sets "wear:crown,wear:shades;filter:hologram"
    python tools/render_check.py --camera 1 --sets "screen:hearts;jutsu:katon" --frames 20
    python tools/render_check.py --sets "draw:demo"          # synthetic hand draws with every brush

Action ids: wear:<accessory>, filter:<filter or 3D mode>, screen:<effect>, jutsu:<name>,
fx:bang|confetti, text:<anything>, draw:demo (special: draws with a synthetic hand).
Without --image/--camera a plain synthetic frame is used (no face -> accessories won't show).
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def load_frame(a):
    if a.image:
        img = cv2.imread(a.image)
        if img is None:
            sys.exit(f"cannot read {a.image}")
        return cv2.resize(img, (1280, 720))
    if a.camera is not None:
        cap = cv2.VideoCapture(a.camera, cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(3, 1280)
        cap.set(4, 720)
        img = None
        for _ in range(15):
            ok, f = cap.read()
            if ok:
                img = f
        cap.release()
        if img is None or img.mean() < 2:
            sys.exit("camera gave no (or a black) image - is it in use or covered?")
        return cv2.flip(cv2.resize(img, (1280, 720)), 1)
    y, x = np.mgrid[0:720, 0:1280]
    g = (40 + 60 * (x / 1280) + 40 * (y / 720)).astype(np.uint8)
    return cv2.merge([g, (g * 0.9).astype(np.uint8), (g * 0.8).astype(np.uint8)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image")
    ap.add_argument("--camera", type=int)
    ap.add_argument("--sets", required=True)
    ap.add_argument("--frames", type=int, default=12, help="frames to simulate per set")
    ap.add_argument("--out", default="render_check.jpg")
    a = ap.parse_args()

    import ninja_cam as nc
    from test_gestures import make_hand, E

    base = load_frame(a)
    app = nc.App(argparse.Namespace(no_hud=True))
    app.voice.running = False
    tiles, fps = [], 15.0
    for spec in [s.strip() for s in a.sets.split(";") if s.strip()]:
        app.wear, app.filter, app.screen.active, app.active = {}, None, {}, {}
        app.parts.p.clear()
        app.texts.clear()
        app.canvas.clear()
        t = time.time()
        times = []
        out = base
        if spec == "draw:demo":
            import drawing
            app.canvas.persist = True
            app.set_draw_mode(True, "R")
            for bi, b in enumerate(drawing.BRUSHES):
                app.canvas.brush = b
                for i in range(28):
                    x, y = 560 + i * 22, 80 + bi * 92 + 28 * math.sin(i / 3)
                    app.update_draw_mode([("R", make_hand(E(0, 1, 0, 0, 0), wrist=(x, y + 160), size=110))], t, True)
                    s = time.perf_counter()
                    out = app.draw(base.copy(), [], t, 1 / fps)
                    times.append(time.perf_counter() - s)
                    t += 1 / fps
                for _ in range(3):
                    app.update_draw_mode([("R", make_hand(E(0, 0, 0, 0, 0), wrist=(560, 300), size=110))], t, True)
                    out = app.draw(base.copy(), [], t, 1 / fps)
                    t += 1 / fps
            app.set_draw_mode(False)
            app.canvas.persist = False
        else:
            for act in [x.strip() for x in spec.split(",") if x.strip()]:
                app.run_action(act, base.shape)
            for i in range(a.frames):
                s = time.perf_counter()
                out = app.draw(base.copy(), [], t + i / fps, 1 / fps)
                times.append(time.perf_counter() - s)
        ms = np.median(times[2:] or times) * 1000
        print(f"{spec:50s} {ms:6.1f} ms/frame (draw only)")
        tile = cv2.resize(out, (640, 360))
        cv2.putText(tile, spec[:60], (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(tile, spec[:60], (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
    while len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)])
    cv2.imwrite(a.out, sheet)
    print("saved", a.out)


if __name__ == "__main__":
    main()
