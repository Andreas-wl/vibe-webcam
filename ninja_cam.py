"""NinjaCam - webcam -> hand gestures -> effects -> virtual camera.

Run:  .venv\\Scripts\\python ninja_cam.py
Then pick "OBS Virtual Camera" as camera in Discord / Zoom / Teams / OBS.

Keys (in the preview window):
  q / Esc  quit                 h  toggle HUD (HUD is never sent to the virtual cam)
  m        toggle mirror        d  toggle hand-skeleton debug
  1-9      record a seal for ~1.5 s while you hold it
           (1 tiger 2 horse 3 clone 4 ox 5 rabbit 6 monkey 7 snake 8 ram 9 dog)
  0        delete all recorded seals
  z/x/c    test: Kage Bunshin / Katon / Chidori
"""
from __future__ import annotations

import argparse
import colorsys
import math
import os
import random
import sys
import queue
import time
from collections import deque

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

import drawing
import effects as fx
import extras
import gestures as gs

HERE = os.path.dirname(os.path.abspath(__file__))
HAND_MODEL = os.path.join(HERE, "models", "hand_landmarker.task")
SEG_MODEL = os.path.join(HERE, "models", "selfie_segmenter.tflite")
FACE_MODEL = os.path.join(HERE, "models", "blaze_face_short_range.tflite")
SEALS_FILE = os.path.join(HERE, "seals.json")

DET_W = 640          # detection resolution width
GLOW = 0.5           # glow layer scale

# Every jutsu: banner, effect type, duration, banner colour (RGB) and the seal sequences
# that trigger it. Sequences come from the classic hand-sign orders (see the model's
# setting/jutsu.csv). "clone" and "grip" are our own two-hand rules (not in the model).
JUTSUS = {
    "kage_bunshin": dict(kanji="影分身の術", roma="KAGE BUNSHIN NO JUTSU!", fx="clones", dur=8.0,
                         col=(255, 255, 255), seqs=[["clone"], ["ram", "snake", "tiger"]]),
    "katon": dict(kanji="火遁・豪火球の術", roma="KATON: GOUKAKYUU NO JUTSU!", fx="fire", dur=3.5,
                  col=(255, 170, 40), seqs=[["snake", "ram", "monkey", "boar", "horse", "tiger"],
                                            ["snake", "tiger", "monkey", "boar", "horse", "tiger"],
                                            ["horse", "tiger"]]),
    "housenka": dict(kanji="火遁・鳳仙花の術", roma="KATON: HOUSENKA NO JUTSU!", fx="fire_small", dur=3.0,
                     col=(255, 120, 60), seqs=[["rat", "tiger", "dog", "ox", "hare", "tiger"]]),
    "ryuuka": dict(kanji="火遁・龍火の術", roma="KATON: RYUUKA NO JUTSU!", fx="fire", dur=3.5,
                   col=(255, 80, 40), seqs=[["snake", "dragon", "hare", "tiger"]]),
    "chidori": dict(kanji="千鳥", roma="CHIDORI!", fx="lightning", dur=6.0,
                    col=(150, 210, 255), seqs=[["grip"], ["ox", "hare", "monkey"]]),
    "suiranha": dict(kanji="水遁・水乱波", roma="SUITON: SUIRANHA!", fx="water", dur=3.0,
                     col=(90, 180, 255), seqs=[["dragon", "tiger", "hare"]]),
    "suikoudan": dict(kanji="水遁・水鮫弾の術", roma="SUITON: SUIKOUDAN NO JUTSU!", fx="water", dur=3.5,
                      col=(60, 150, 255), seqs=[["tiger", "ox", "dragon", "hare", "bird", "dragon", "ram"]]),
    "kuchiyose": dict(kanji="口寄せの術", roma="KUCHIYOSE NO JUTSU!", fx="summon", dur=2.5,
                      col=(255, 230, 200), seqs=[["dog", "boar", "bird", "monkey", "ram"]]),
    "kawarimi": dict(kanji="変わり身の術", roma="KAWARIMI NO JUTSU!", fx="substitution", dur=3.0,
                     col=(230, 200, 150), seqs=[["ram", "boar", "ox", "dog", "snake"]]),
}
GESTURE_NAMES = {"pistol": "Pistol", "open_palm": "Rasengan", "peace": "Peace", "point": "Peka",
                 "thumbs_up": "Tummen upp", "fist": "Eldnäve"}
JUTSU_DUR = {k: v["dur"] for k, v in JUTSUS.items()}

HAND_CONN = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
             (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18),
             (18, 19), (19, 20), (0, 17)]


def camera_names():
    """DirectShow device names in index order (empty list if unavailable)."""
    try:
        from pygrabber.dshow_graph import FilterGraph
        return FilterGraph().get_input_devices()
    except Exception:  # noqa: BLE001
        return []


def find_camera(w, h, max_idx=4):
    """Pick the first real (non-virtual) camera.

    Virtual cameras (OBS Virtual Camera = our own output, Elgato placeholder, ...)
    must never be used as input, so they are skipped by name.
    """
    names = camera_names()
    if names:
        for i, n in enumerate(names):
            print(f"[kamera] index {i}: {n.encode('ascii', 'replace').decode()}")
        for i, n in enumerate(names):
            if "virtual" not in n.lower():
                return i
    # fallback: probe by frame rate
    for i in range(max_idx):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if not cap.isOpened():
            continue
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        ok, _ = cap.read()
        t = time.time()
        for _ in range(3):
            ok, _ = cap.read() if ok else (False, None)
        dt = time.time() - t
        cap.release()
        print(f"[kamera] index {i}: {'ok' if ok else 'fel'}, {3 / max(dt, 1e-3):.1f} fps")
        if ok and dt < 0.9:
            return i
    sys.exit("[fel] Hittade ingen fungerande kamera. Ange --camera N.")


def open_camera(idx, w, h, fps):
    if idx < 0:
        idx = find_camera(w, h)
    print(f"[kamera] använder index {idx}")
    cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
    open_camera.last_index = idx
    if not cap.isOpened():
        cap = cv2.VideoCapture(idx)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    cap.set(cv2.CAP_PROP_FPS, fps)
    ok, frame = cap.read()
    if not ok or frame is None:
        cap.release()
        sys.exit(f"[fel] Kunde inte läsa från kamera {idx}. Används den av en annan app "
                 f"(Teams/Discord/webbläsare)? Stäng den och försök igen.")
    return cap, frame


def open_vcam(w, h, fps):
    """Returns (camera or None, error message or None)."""
    try:
        import pyvirtualcam
        cam = pyvirtualcam.Camera(w, h, fps, fmt=pyvirtualcam.PixelFormat.BGR)
        print(f"[vcam] Skickar till virtuell kamera: {cam.device}")
        return cam, None
    except Exception as e:  # noqa: BLE001
        print(f"[vcam] Ingen virtuell kamera ({e}).\n"
              f"       Installera OBS Studio (winget install OBSProject.OBSStudio) för att "
              f"skicka vidare till Discord/Zoom. Kör bara förhandsvisning nu.")
        return None, str(e).splitlines()[0]


class App:
    def __init__(self, args):
        self.args = args
        self.mirror = True
        self.hud = not args.no_hud
        self.debug = False
        hopts = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=HAND_MODEL),
            running_mode=vision.RunningMode.VIDEO, num_hands=2,
            min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5)
        self.hands = vision.HandLandmarker.create_from_options(hopts)
        self.seg = None
        self.ts = 0
        self.knn = gs.SealKNN(SEALS_FILE)
        self.seal_stable = gs.Stable(hold=3, min_time=0.25)
        try:
            import handsigns
            self.signdet = handsigns.HandSignDetector(score_th=0.6)
            print("[sigill] förtränad handsign-modell laddad")
        except Exception as e:  # noqa: BLE001
            self.signdet = None
            print(f"[sigill] kunde inte ladda handsign-modellen: {e}")
        self.sign_live = None       # (key, score, box) from the model, this frame
        self.cur_frame = None
        self._frame_i = 0
        self.enabled = True         # master switch for gesture effects (key g / space)
        import seal_hud
        self.seal_hud = seal_hud.SealHud()
        self.show_seal_hud = True   # seal tiles in the top-right corner (also sent to Discord)
        # ---- hats + voice commands
        self.wear = {}              # slot -> accessory, e.g. {"head": "kasa", "eyes": "shades"}
        self.filter = None          # active camera filter (extras.FILTERS)
        self.screen = extras.Screen()
        self.face = None            # lazily created MediaPipe face detector
        self.face_ts = 0
        self.head = None            # smoothed (eye_l, eye_r, mouth)
        self.voice_q = queue.Queue()
        import voice
        self.voice = voice.VoiceListener(lambda phrase, action: self.voice_q.put((phrase, action)))
        self.voice.start()
        self.matcher = gs.JutsuMatcher({k: v["seqs"] for k, v in JUTSUS.items()}, step_gap=3.0)
        self.single_stable = {}
        self.triggers = {}
        self.parts = fx.Particles()
        self.shake = fx.Shake()
        self.active = {}            # jutsu -> dict(start, end, ...)
        self.flashes = []           # (until, pos, dir, size)
        self.canvas = drawing.Canvas()   # air drawing (draw mode)
        self.pen_up_n = 0           # frames the index finger has been bent (pen-up debounce)
        self.brush_since = None     # when ✌️ (= next brush) started in draw mode
        self.draw_mode = False      # pen follows the index finger of draw_hand
        self.draw_hand = None
        self.pen = None             # (tip xy, pen_down) this frame, or None
        self.arm = {}               # hand key -> (gesture, since, start tip) while arming draw mode
        self.draw_fist = None       # time the fist (= stop drawing) started
        self.draw_lost = None       # time the drawing hand disappeared
        self.texts = []             # (start, until, rgba, x, y)
        self.last_confetti = 0.0
        self.recording = None       # (name, frames_left)
        self.last_hands = []
        self.last_seal_center = None
        self.status = ""
        self.stats = {"frames": 0, "hands": 0, "gestures": {}, "jutsus": {}}
        self.events = deque(maxlen=14)      # (time, text) shown in the UI
        self.vcam = None
        self.vcam_err = None
        self.current_gestures = {}
        self.fps = 0.0
        self.cam_index = None

    def log(self, text):
        self.events.appendleft((time.time(), text))

    # ------------------------------------------------------------ detection
    def detect(self, frame, ts_ms):
        H, W = frame.shape[:2]
        small = cv2.resize(frame, (DET_W, int(H * DET_W / W)))
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        self.ts = max(self.ts + 1, ts_ms)
        res = self.hands.detect_for_video(img, self.ts)
        out = []
        for i, lms in enumerate(res.hand_landmarks):
            arr = np.array([[p.x * W, p.y * H, p.z * W] for p in lms], np.float32)
            # ignore hands that are cut off by the frame edge (e.g. resting on the keyboard)
            inside = ((arr[:, 0] > W * 0.01) & (arr[:, 0] < W * 0.99) &
                      (arr[:, 1] > H * 0.01) & (arr[:, 1] < H * 0.97)).mean()
            if inside < 0.95:
                continue
            label = res.handedness[i][0].category_name if res.handedness else str(i)
            out.append((label + str(i), arr))
        return out

    def segment(self, frame):
        if self.seg is None:
            sopts = vision.ImageSegmenterOptions(
                base_options=mp_python.BaseOptions(model_asset_path=SEG_MODEL),
                running_mode=vision.RunningMode.VIDEO, output_confidence_masks=True)
            self.seg = vision.ImageSegmenter.create_from_options(sopts)
        H, W = frame.shape[:2]
        small = cv2.resize(frame, (DET_W, int(H * DET_W / W)))
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        self.seg_ts = max(getattr(self, "seg_ts", 0) + 1, self.ts)
        res = self.seg.segment_for_video(img, self.seg_ts)
        m = res.confidence_masks[0].numpy_view().astype(np.float32)
        m = cv2.GaussianBlur(m, (0, 0), 1.5)          # blur at detection size (cheap)
        m = np.clip((m - 0.3) / 0.4, 0, 1)
        return cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR)

    def person_mask(self, frame):
        """Segmentation mask, plus an ellipse around the tracked head so the face is never lost
        (the selfie model can miss a dark, side-on head)."""
        self._mask_n = getattr(self, "_mask_n", 0) + 1         # segment every 2nd frame, reuse in between
        if self._mask_n % 2 == 0 and getattr(self, "_mask", None) is not None and self._mask.shape == frame.shape[:2]:
            m = self._mask
        else:
            m = self._mask = self.segment(frame)
        if self.head is not None:
            H, W = m.shape
            fw = float(self.head[3][0])
            c = (self.head[0] + self.head[1]) / 2 * 0.5 + self.head[4] * 0.5
            el = np.zeros((H // 4, W // 4), np.float32)
            cv2.ellipse(el, (int(c[0] / 4), int(c[1] / 4)), (int(fw * 0.62 / 4), int(fw * 0.85 / 4)), 0, 0, 360, 1.0, -1)
            el = cv2.resize(cv2.GaussianBlur(el, (0, 0), 3), (W, H))
            m = np.maximum(m, el)
        return m

    # ------------------------------------------------------------ logic
    def trigger_jutsu(self, name, now, frame_shape):
        H, W = frame_shape[:2]
        center = self.last_seal_center if self.last_seal_center is not None else (W / 2, H / 2)
        j = JUTSUS[name]
        for other in [k for k, v in self.active.items() if JUTSUS[k]["fx"] == j["fx"]]:
            del self.active[other]          # one effect of each type at a time
        self.active[name] = {"start": now, "end": now + j["dur"], "center": center}
        self.stats["jutsus"][name] = self.stats["jutsus"].get(name, 0) + 1
        kanji, roma = j["kanji"], j["roma"]
        col = j["col"]
        self.texts.append((now, now + 2.4, fx.render_text(kanji, 110, fill=col), W / 2, H * 0.16, "pop"))
        self.texts.append((now, now + 2.4, fx.render_text(roma, 46, fill=(255, 255, 255)), W / 2, H * 0.29, "pop"))
        if j["fx"] == "clones":
            for dx in (-0.47, -0.25, 0.25, 0.47):
                self.parts.emit("smoke", W / 2 + dx * W, H * 0.55, n=30, speed=9, size=45, life=0.9)
        elif j["fx"] == "summon":
            self.parts.emit("smoke", W / 2, H * 0.85, n=120, speed=22, angle=-math.pi / 2, spread=2.6,
                            size=70, life=1.6)
            self.shake.start(22, 0.4)
        elif j["fx"] == "substitution":
            cx, cy = W / 2, H * 0.5
            self.parts.emit("smoke", cx, cy, n=90, speed=14, size=60, life=1.2)
            self.active[name]["log_y"] = -H * 0.3
            self.active[name]["log_v"] = 0.0
        print(f"[jutsu] {name}")
        self.log(f"Jutsu: {roma}")

    def track_head(self, frame):
        """Eye + mouth positions (smoothed) from the MediaPipe face detector."""
        if self.face is None:
            fo = vision.FaceDetectorOptions(
                base_options=mp_python.BaseOptions(model_asset_path=FACE_MODEL),
                running_mode=vision.RunningMode.VIDEO, min_detection_confidence=0.5)
            self.face = vision.FaceDetector.create_from_options(fo)
        H, W = frame.shape[:2]
        small = cv2.resize(frame, (DET_W, int(H * DET_W / W)))
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        self.face_ts = max(self.face_ts + 1, self.ts)
        res = self.face.detect_for_video(img, self.face_ts)
        if not res.detections:
            return self.head
        det = max(res.detections, key=lambda d: d.bounding_box.width)
        kp = [np.array([k.x * W, k.y * H]) for k in det.keypoints]
        e1, e2 = sorted(kp[:2], key=lambda p: p[0])          # left / right in the image
        bw = det.bounding_box.width * W / DET_W                 # face width (full-res px)
        a1, a2 = sorted(kp[4:6], key=lambda p: p[0])         # ear tragions, left / right in the image
        cur = np.array([e1, e2, kp[3], [bw, 0.0], kp[2], a1, a2])
        self.head = cur if self.head is None else self.head * 0.45 + cur * 0.55
        return self.head

    def run_action(self, action, shape, source=""):
        """Run a voice/UI action: hat:<name> toggles a hat, jutsu/effect names trigger them."""
        kind, _, arg = action.partition(":")
        if kind == "hat":                                   # old name for accessories
            kind = "wear"
        if kind == "wear":
            if arg == "off":
                self.wear = {}
                self.log(f"{source}Accessoarer av")
            elif arg in extras.ACCESSORIES:
                label, slot = extras.ACCESSORIES[arg][:2]
                if self.wear.get(slot) == arg:
                    del self.wear[slot]
                    self.log(f"{source}{label} av")
                else:
                    self.wear[slot] = arg
                    self.log(f"{source}{label} på")
        elif kind == "filter":
            if arg == "off" or self.filter == arg:
                self.filter = None
                self.log(f"{source}Filter av")
            elif arg in extras.FILTERS:
                self.filter = arg
                self.log(f"{source}Filter: {extras.FILTERS[arg]}")
        elif kind == "screen" and arg in extras.SCREENS:
            H, W = shape[:2]
            hp = self.head_point() if arg == "stars" else None
            self.screen.start(arg, time.time(), shape, self.parts, self.shake, self.texts, hp)
            self.log(f"{source}{extras.SCREENS[arg]}")
        elif kind == "text" and arg.strip():
            H, W = shape[:2]
            col = random.choice([(80, 230, 255), (255, 120, 255), (120, 255, 140), (255, 200, 90), (90, 160, 255)])
            img = fx.render_text(arg.strip()[:60], int(H * 0.11), fill=col, stroke=(20, 20, 20), stroke_w=8)
            if img.shape[1] > W * 0.92:
                img = cv2.resize(img, None, fx=W * 0.92 / img.shape[1], fy=W * 0.92 / img.shape[1])
            now = time.time()
            self.texts.append((now, now + 2.8, img, W / 2, H * 0.2, "pop"))
            self.log(f"{source}Text: {arg.strip()[:60]}")
        elif kind == "draw":
            cv = self.canvas
            if arg == "clear":
                cv.clear()
                self.log(f"{source}Ritning suddad")
            elif arg == "brush":
                self.show_brush(cv.next_brush(), source)
            elif arg.startswith("brush:") and arg[6:] in drawing.BRUSHES:
                cv.brush = arg[6:]
                self.show_brush(cv.brush, source)
            elif arg == "3d":
                cv.mode3d = not cv.mode3d
                self.log(f"{source}3D-ritning {'på' if cv.mode3d else 'av'}")
            elif arg == "persist":
                cv.persist = not cv.persist
                self.log(f"{source}Behåll ritningen {'på' if cv.persist else 'av'}")
            else:
                self.set_draw_mode(not self.draw_mode, None, source)
        elif kind in ("jutsu", "fx"):
            self.test_effect(arg, shape)
            self.log(f"{source}{arg}")

    def show_brush(self, brush, source=""):
        """Log + pop the brush name next to the pen."""
        name = drawing.BRUSHES[brush]
        self.log(f"{source}Pensel: {name}")
        p = self.canvas.pos
        if p is not None:
            now = time.time()
            img = fx.render_text(f"✎ {name}", 40, fill=(255, 255, 255), stroke=(30, 30, 30), stroke_w=5)
            self.texts.append((now, now + 1.2, img, p[0], p[1] - 60, "pop"))

    def head_point(self):
        """Face centre (between eyes and nose) from the last tracked head, or None."""
        if self.head is None:
            return None
        return tuple(((self.head[0] + self.head[1]) / 2 * 0.5 + self.head[4] * 0.5).tolist())

    def fx_active(self, kind):
        """The active jutsu entry with effect type `kind` (or None)."""
        for k, v in self.active.items():
            if JUTSUS[k]["fx"] == kind:
                return v
        return None

    def update_logic(self, hands, now, frame_shape):
        H, W = frame_shape[:2]
        lms = [lm for _, lm in hands]

        # ---- recording mode
        if self.recording and lms:
            name, left = self.recording
            self.knn.add(name, lms)
            left -= 1
            self.recording = (name, left) if left > 0 else None
            if not self.recording:
                self.knn.save()
                self.status = f"Sparade sigill '{name}' ({self.knn.counts().get(name, 0)} prov)"
                self.log(self.status)
            return

        # ---- seals (two hands, or trained one-hand seals)
        seal = None
        two_close = False
        if len(lms) == 2:
            s = (gs.hand_size(lms[0]) + gs.hand_size(lms[1])) / 2
            two_close = np.linalg.norm(gs.palm_center(lms[0]) - gs.palm_center(lms[1])) < 2.8 * s
        # 1) pretrained hand-sign model on the whole frame (every 2nd frame)
        self._frame_i += 1
        if self.signdet is not None and self.cur_frame is not None and self._frame_i % 2 == 0:
            res = self.signdet.detect(self.cur_frame)
            self.sign_live = res[0] if res else None
        if self.sign_live is not None:
            seal = self.sign_live[0]
            x0, y0, x1, y1 = self.sign_live[2]
            self.last_seal_center = ((x0 + x1) / 2, (y0 + y1) / 2)
        # 2) our own two-hand rules for seals the model does not know (clone cross, wrist grip)
        if seal is None and len(lms) == 2:
            seal = gs.classify_two_hand_heuristic(lms[0], lms[1])
            if seal == "tiger":
                seal = None             # the model handles tiger now
        # 3) optional: seals you recorded yourself (only if any exist)
        if seal is None and lms and self.knn.samples:
            seal, _ = self.knn.predict(lms)
        st = self.seal_stable.update(seal, now)
        if seal is not None and lms and self.sign_live is None:
            self.last_seal_center = tuple(np.mean([gs.palm_center(l) for l in lms], axis=0))
        if st is not None and self.seal_stable.changed and self.enabled:
            self.log(f"Sigill: {st}")
            before = self.matcher.seals(now)
            jutsu = self.matcher.push(st, now)
            if jutsu:
                self.seal_hud.jutsu_fired(before + [st], jutsu, now)
                self.trigger_jutsu(jutsu, now, frame_shape)

        # ---- draw mode: the pen follows the index finger of the drawing hand
        self.update_draw_mode(hands, now, seal is None and not two_close and self.enabled)

        # ---- single-hand gestures (not while making seals)
        self.current_gestures = {}
        if seal is None and not two_close and self.enabled:
            for key, lm in hands:
                if self.draw_mode and key == self.draw_hand:
                    continue                                  # the drawing hand triggers nothing else
                g = gs.classify_single(lm)
                stb = self.single_stable.setdefault(key, gs.Stable(hold=3, min_time=0.45))
                sg = stb.update(g, now)
                if sg:
                    self.current_gestures[key] = (sg, lm, stb.since)
                    self.stats["gestures"][sg] = self.stats["gestures"].get(sg, 0) + 1
                    if stb.changed:
                        self.log(f"Gest: {GESTURE_NAMES.get(sg, sg)}")
                        self.stats.setdefault("onsets", {})
                        self.stats["onsets"][sg] = self.stats["onsets"].get(sg, 0) + 1
        for k in list(self.single_stable):
            if k not in dict(hands):
                del self.single_stable[k]

    ARM_POINT = 0.5         # hold ☝️ this long to start drawing
    ARM_ANGLE = 1.0         # or hold the thumb+index "angle" (L) still this long

    def set_draw_mode(self, on, hand=None, source=""):
        self.draw_mode, self.draw_hand = on, hand
        self.pen, self.draw_fist, self.draw_lost, self.brush_since = None, None, None, None
        self.pen_up_n = 0
        self.canvas.reset_pen()
        self.arm = {}
        self.log(f"{source}Ritläge {'på' if on else 'av'}")

    def update_draw_mode(self, hands, now, allowed):
        self.pen = None
        if self.draw_mode:
            hd = dict(hands)
            if self.draw_hand not in hd and hands and (self.draw_hand is None or len(hands) == 1):
                self.draw_hand = hands[0][0]                  # adopt a hand (voice-started or label flip)
            lm = hd.get(self.draw_hand)
            if lm is None and self.draw_hand is None:
                return                                        # started by voice, waiting for a hand
            if lm is None:
                self.draw_lost = self.draw_lost or now
                if now - self.draw_lost > 1.5:
                    self.set_draw_mode(False)
                return
            self.draw_lost = None
            g = gs.classify_single(lm)
            if g == "open_palm":                              # open hand 🖐 held = stop drawing
                self.draw_fist = self.draw_fist or now
                if now - self.draw_fist > 0.6:
                    self.set_draw_mode(False)
                    return
            else:
                self.draw_fist = None
            if g == "peace":                                  # ✌️ held = next brush (pen up meanwhile)
                self.brush_since = self.brush_since or now
                if now - self.brush_since > 0.5:
                    self.brush_since = now + 1e6               # once per ✌️
                    self.want_brush = True
                down = False
            else:
                self.brush_since = None
                ext = gs.fingers_extended(lm)["index"]
                self.pen_up_n = 0 if ext else self.pen_up_n + 1
                down = self.pen_up_n < 2                       # ignore a single bent frame
            self.pen = (lm[gs.INDEX[3], :2].astype(float), bool(down), gs.hand_size(lm))
            return
        if not allowed:
            self.arm = {}
            return
        for key, lm in hands:
            g = gs.classify_single(lm)
            tip = lm[gs.INDEX[3], :2].astype(float)
            a = self.arm.get(key)
            if g not in ("point", "pistol"):
                self.arm.pop(key, None)
                continue
            if a is None or a[0] != g:
                self.arm[key] = (g, now, tip)
                continue
            if g == "pistol" and np.linalg.norm(tip - a[2]) > gs.hand_size(lm) * 0.35:
                self.arm[key] = (g, now, tip)                 # the angle must be held still
                continue
            if now - a[1] >= (self.ARM_POINT if g == "point" else self.ARM_ANGLE):
                self.set_draw_mode(True, key)
                return
        for k in list(self.arm):
            if k not in dict(hands):
                del self.arm[k]

    def arm_progress(self, now):
        """[(tip, 0..1)] for hands that are arming draw mode (for the progress ring)."""
        out = []
        for g, since, tip in self.arm.values():
            need = self.ARM_POINT if g == "point" else self.ARM_ANGLE
            t = (now - since) / need
            if t > 0.15:
                out.append((tip, min(1.0, t)))
        return out

    # ------------------------------------------------------------ drawing
    def draw(self, frame, hands, now, dt):
        H, W = frame.shape[:2]
        glow = np.zeros((int(H * GLOW), int(W * GLOW), 3), np.uint8)
        lms = [lm for _, lm in hands]
        cam = frame.copy() if (self.wear or self.screen.need_head() or self.filter in extras.FILTERS_3D) else None
        if self.filter:
            src = frame.copy()
            ctx = {"mask": lambda: self.person_mask(src), "head": self.head_point()}
            frame[:] = extras.apply_filter(self.filter, frame, now, ctx)

        # Kage Bunshin: remember the clean frame. Clones are made AFTER the local effects
        # are drawn, so every clone also holds its own Rasengan / Chidori / fire etc.
        kb = self.fx_active("clones")
        raw = frame.copy() if kb else None
        tints = []          # full-screen colour tints, applied after cloning

        # --- single hand gestures
        for key, (g, lm, since) in getattr(self, "current_gestures", {}).items():
            s = gs.hand_size(lm)
            if g == "pistol":
                tip = lm[gs.INDEX[3], :2]
                d = tip - lm[gs.INDEX[0], :2]
                d = d / (np.linalg.norm(d) + 1e-6)
                trig = self.triggers.setdefault(key, gs.PistolTrigger())
                if trig.update(lm, now):
                    self.flashes.append((now + 0.12, tuple(tip + d * s * 0.3), tuple(d), s * 0.9))
                    self.shake.start(16)
                    self.parts.emit("spark", tip[0], tip[1], n=25, speed=14, angle=math.atan2(d[1], d[0]),
                                    spread=1.0, size=6, life=0.35, color=(80, 200, 255))
                    self.parts.emit("smoke", tip[0], tip[1], n=6, speed=2, size=14, life=0.8)
                    rot = random.uniform(-15, 15)
                    bang = fx.render_text("BANG!", 90, fill=(40, 230, 255), stroke=(0, 0, 160), stroke_w=8)
                    self.texts.append((now, now + 0.7, bang, tip[0] + d[0] * s * 1.6,
                                       tip[1] + d[1] * s * 1.6 - s * 0.6, ("rot", rot)))
                    self.stats["gestures"]["BANG"] = self.stats["gestures"].get("BANG", 0) + 1
                    self.log("BANG!")
            elif g == "open_palm":
                c = gs.palm_center(lm)
                charge = min(1.0, (now - since) / 1.2)
                r = s * (0.35 + 0.55 * charge)
                fx.draw_rasengan(frame, glow, GLOW, c, r, now)
                if random.random() < 0.8:
                    a = random.uniform(0, math.tau)
                    self.parts.emit("spark", c[0] + math.cos(a) * r * 1.3, c[1] + math.sin(a) * r * 1.3,
                                    n=2, speed=2, angle=a + math.pi / 2, spread=0.4, size=4, life=0.3,
                                    color=(255, 200, 120))
            elif g == "peace":
                for tip_i in (gs.INDEX[3], gs.MIDDLE[3]):
                    p = lm[tip_i]
                    col = tuple(int(v) for v in cv2.cvtColor(
                        np.uint8([[[int(now * 90 + tip_i * 20) % 180, 200, 255]]]), cv2.COLOR_HSV2BGR)[0, 0])
                    self.parts.emit("spark", p[0], p[1], n=2, speed=3, size=5, life=0.6, color=col)
            elif g == "thumbs_up":
                if now - self.last_confetti > 1.5:
                    self.last_confetti = now
                    p = lm[gs.THUMB[3]]
                    for _ in range(80):
                        col = tuple(int(v) for v in cv2.cvtColor(
                            np.uint8([[[random.randint(0, 179), 220, 255]]]), cv2.COLOR_HSV2BGR)[0, 0])
                        self.parts.emit("confetti", p[0], p[1], n=1, speed=16, angle=-math.pi / 2,
                                        spread=2.2, size=14, life=2.0, color=col, gravity=0.5)
                    self.texts.append((now, now + 1.2, fx.render_text("NICE!", 80, fill=(80, 255, 120)),
                                       p[0], p[1] - s * 1.8, "pop"))
            elif g == "fist":
                c = gs.palm_center(lm)
                self.parts.emit("fire", c[0] + random.uniform(-s * 0.5, s * 0.5), c[1] - s * 0.2,
                                n=4, speed=2, angle=-math.pi / 2, spread=1.2, size=s * 0.18, life=0.7)

        # --- draw mode: the index finger is a pen (drawing.py)
        if getattr(self, "want_brush", False):
            self.want_brush = False
            self.show_brush(self.canvas.next_brush())
        if self.pen is not None:
            tip, down, hsize = self.pen
            self.canvas.pen(tip, hsize, down, now, W)
        else:
            self.canvas.pos = None
            self.canvas.down = False
            self.canvas._end_stroke()
        self.canvas.render(frame, glow, GLOW, self.parts, now, dt)
        if self.pen is not None:
            self.canvas.draw_cursor(frame, now)
        for tip, t in self.arm_progress(now):           # arming ring around the fingertip
            c = (int(tip[0]), int(tip[1]))
            r = max(14, W // 50)
            cv2.circle(frame, c, r, (60, 60, 60), 3, cv2.LINE_AA)
            cv2.ellipse(frame, c, (r, r), -90, 0, int(360 * t), (80, 255, 140), 4, cv2.LINE_AA)

        # --- Fire (Katon / Ryuuka)
        kt = self.fx_active("fire")
        if kt:
            if lms:
                c = np.mean([gs.palm_center(l) for l in lms], axis=0)
                kt["center"] = (float(c[0]), float(c[1]))
            cx, cy = kt["center"]
            age = now - kt["start"]
            if age < kt["end"] - kt["start"] - 0.8:
                grow = min(1.0, age / 1.0)
                self.parts.emit("fire", cx, cy, n=int(12 + 18 * grow), speed=6 + 12 * grow,
                                size=18 + 40 * grow, life=0.9)
            tints.append(((0, 90, 255), 0.12))

        # --- Housenka: many small fireballs flying out in all directions
        hs = self.fx_active("fire_small")
        if hs:
            if lms:
                c = np.mean([gs.palm_center(l) for l in lms], axis=0)
                hs["center"] = (float(c[0]), float(c[1]))
            cx, cy = hs["center"]
            if now - hs["start"] < 2.2 and random.random() < 0.5:
                a = random.uniform(0, math.tau)
                hs.setdefault("balls", []).append([cx, cy, math.cos(a) * 14, math.sin(a) * 10 - 4, now])
            for bl in hs.get("balls", []):
                bl[0] += bl[2] * dt * 30
                bl[1] += bl[3] * dt * 30
                self.parts.emit("fire", bl[0], bl[1], n=4, speed=1.5, size=16, life=0.5)
                bx, by = int(bl[0]), int(bl[1])
                cv2.circle(glow, (int(bx * GLOW), int(by * GLOW)), int(44 * GLOW), (40, 140, 255), -1)
                cv2.circle(frame, (bx, by), 20, (90, 200, 255), -1, cv2.LINE_AA)
                cv2.circle(frame, (bx, by), 10, (210, 245, 255), -1, cv2.LINE_AA)
            hs["balls"] = [b for b in hs.get("balls", []) if now - b[4] < 1.5]
            tints.append(((0, 70, 255), 0.08))

        # --- Water (Suiton)
        wt = self.fx_active("water")
        if wt:
            if lms:
                c = np.mean([gs.palm_center(l) for l in lms], axis=0)
                wt["center"] = (float(c[0]), float(c[1]))
            cx, cy = wt["center"]
            if now - wt["start"] < wt["end"] - wt["start"] - 0.8:
                for _ in range(3):
                    self.parts.emit("water", cx, cy, n=12, speed=20, angle=random.uniform(0, math.tau),
                                    spread=0.5, size=9, life=1.0, gravity=0.6)
            tints.append(((255, 140, 40), 0.12))

        # --- Kuchiyose: smoke column + shake handled at trigger; add rising sparks
        sm = self.fx_active("summon")
        if sm and now - sm["start"] < 1.2:
            self.parts.emit("smoke", W / 2 + random.uniform(-W * 0.3, W * 0.3), H * 0.95, n=6,
                            speed=10, angle=-math.pi / 2, spread=0.8, size=55, life=1.4)

        # --- Kawarimi: you vanish in smoke and a log drops in your place
        sb = self.fx_active("substitution")
        if sb:
            age = now - sb["start"]
            if age < 2.4:
                # you vanish: cover the person with thick smoke
                hide = self.segment(frame) * (0.92 * min(1.0, age / 0.15) * min(1.0, (2.4 - age) / 0.4))
                if not hasattr(self, "_smoke_bg") or self._smoke_bg.shape != frame.shape:
                    nz = np.random.randint(185, 235, (frame.shape[0] // 16, frame.shape[1] // 16), np.uint8)
                    nz = cv2.resize(cv2.GaussianBlur(nz, (0, 0), 1.5), (frame.shape[1], frame.shape[0]),
                                    interpolation=cv2.INTER_CUBIC)
                    self._smoke_bg = cv2.merge([nz, nz, (nz.astype(np.int16) + 5).clip(0, 255).astype(np.uint8)])
                hide = cv2.GaussianBlur(hide, (0, 0), 9)
                frame[:] = cv2.blendLinear(self._smoke_bg, frame, hide, 1.0 - hide)
            if age < 2.2:
                self.parts.emit("smoke", W / 2 + random.uniform(-W * 0.12, W * 0.12),
                                H * 0.5 + random.uniform(-H * 0.2, H * 0.2), n=3, speed=3, size=70, life=1.0)
            sb["log_v"] += 2.2 * dt * 30
            sb["log_y"] += sb["log_v"] * dt * 30
            floor = H * 0.62
            if sb["log_y"] > floor:
                sb["log_y"], sb["log_v"] = floor, -sb["log_v"] * 0.35
            if age < 2.6:
                fx.draw_log(frame, (W / 2, sb["log_y"]), W * 0.32, H * 0.13, angle=8)

        # --- Chidori
        ch = self.fx_active("lightning")
        if ch:
            if lms:
                # follow the most open hand
                best = max(lms, key=lambda l: sum(gs.fingers_extended(l).values()))
                ch["center"] = tuple(float(v) for v in gs.palm_center(best))
                ch["size"] = gs.hand_size(best)
            s = ch.get("size", W * 0.08)
            fx.draw_lightning(frame, glow, GLOW, ch["center"], s * 2.2, n=9)
            cv2.circle(glow, tuple((np.array(ch["center"]) * GLOW).astype(int)), int(s * 0.9 * GLOW),
                       (255, 220, 160), -1)
            if random.random() < 0.3:
                tints.append(((255, 200, 120), 0.10))
            self.parts.emit("spark", ch["center"][0], ch["center"][1], n=4, speed=12, size=4,
                            life=0.25, color=(255, 220, 160))

        # --- hat on the head (drawn before the clones, so the clones wear it too)
        if cam is not None:
            self.track_head(cam)
        if self.wear and self.head is not None:
            extras.draw_wear(frame, self.wear, self.head, now)
        tints += self.screen.pre(frame, glow, GLOW, self.parts, self.shake, now, dt)

        # --- muzzle flashes
        self.flashes = [f for f in self.flashes if f[0] > now]
        for _, pos, d, size in self.flashes:
            fx.muzzle_flash(frame, glow, GLOW, pos, d, size)

        # --- particles (all but smoke) + glow composite
        self.parts.update_draw(frame, glow, dt, GLOW, skip=("smoke",))
        g = cv2.GaussianBlur(glow, (0, 0), 7)
        cv2.add(frame, cv2.resize(g, (W, H)), frame)

        # --- clones: person + everything the effects drew, copied to each clone
        if kb:
            person = self.segment(raw)
            mask = np.maximum(person, fx.effect_mask(frame, raw))
            frame[:] = fx.compose_clones(frame, mask, [(-0.47, 0.82, 0.8), (0.47, 0.82, 0.8),
                                                       (-0.25, 0.92, 0.9), (0.25, 0.92, 0.9)])

        # --- smoke and tints are drawn once, on top of everything
        self.parts.update_draw(frame, glow, dt, GLOW, only=("smoke",))
        for col, a in tints:
            cv2.addWeighted(np.full_like(frame, col), a, frame, 1 - a, 0, frame)
        if self.screen.active:
            self.screen.post(frame, now, self.head_point())

        # --- end of jutsus
        for name in list(self.active):
            if now > self.active[name]["end"]:
                if JUTSUS[name]["fx"] == "clones":
                    for dx in (-0.47, -0.25, 0.25, 0.47):
                        self.parts.emit("smoke", W / 2 + dx * W, H * 0.55, n=30, speed=9, size=45, life=0.9)
                del self.active[name]

        # --- texts
        alive = []
        for item in self.texts:
            start, until, rgba, x, y, mode = item
            if now > until:
                continue
            t = (now - start) / (until - start)
            alpha = 1.0 if t < 0.75 else (1 - t) / 0.25
            if mode == "pop":
                sc = 0.4 + 0.6 * min(1, t / 0.12) + (0.15 * math.sin(min(1, t / 0.12) * math.pi))
                fx.blit(frame, rgba, x, y, scale=sc, alpha=alpha)
            else:
                fx.blit(frame, rgba, x, y, scale=0.8 + 0.4 * min(1, t / 0.1), alpha=alpha, rot=mode[1])
            alive.append(item)
        self.texts = alive

        return self.shake.apply(frame)

    def draw_seal_hud(self, out, now):
        stb = self.seal_stable
        pending = None
        if stb.cur is not None and stb.cur != stb.stable and self.enabled:
            pending = (stb.cur, (now - stb.cur_t) / max(stb.min_time, 1e-3))
        hist = self.matcher.history if self.matcher.seals(now) else []
        self.seal_hud.draw(out, hist, pending, JUTSUS, now)

    def draw_sign_box(self, img):
        import handsigns
        key, score, (x0, y0, x1, y1) = self.sign_live
        info = next(t for t in handsigns.SIGNS if t and t[0] == key)
        cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), (40, 160, 255), 3)
        lab = fx.render_text(f"{info[1]} {info[2]} {int(score * 100)}%", 34, fill=(255, 200, 80),
                             stroke=(0, 0, 0), stroke_w=4)
        fx.blit(img, lab, (x0 + x1) / 2, max(y0 - 24, 24))

    def draw_hud(self, out, hands, fps, text=True):
        if self.debug:
            for _, lm in hands:
                for a, b in HAND_CONN:
                    cv2.line(out, tuple(lm[a, :2].astype(int)), tuple(lm[b, :2].astype(int)), (0, 255, 0), 2)
                for pt in lm[:, :2].astype(int):
                    cv2.circle(out, tuple(pt), 4, (0, 200, 255), -1)
        if not self.hud or not text:
            return
        g = ", ".join(v[0] for v in getattr(self, "current_gestures", {}).values()) or "-"
        onoff = "PÅ" if self.enabled else "AV"
        lines = [f"FPS {fps:4.1f} | gester {onoff} | händer {len(hands)} | gest: {g} | "
                 f"sigill: {self.seal_stable.stable or '-'}",
                 "sekvens: " + " > ".join(self.matcher.seals())]
        if self.recording:
            lines.append(f"SPELAR IN '{self.recording[0]}' ... {self.recording[1]} kvar - håll tecknet!")
        elif self.status:
            lines.append(self.status)
        c = self.knn.counts()
        if c:
            lines.append("tränade: " + ", ".join(f"{k}:{v}" for k, v in sorted(c.items())))
        lines.append("q avsluta | g/mellanslag gester på/av | h HUD | m spegel | d skelett | "
                     "1-9 spela in sigill | 0 rensa | z/x/c test")
        for i, ln in enumerate(lines):
            y = 28 + i * 26
            cv2.putText(out, ln, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(out, ln, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

    def handle_key(self, k, now, shape):
        if k in (ord("q"), 27):
            return False
        if k == ord("h"):
            self.hud = not self.hud
        elif k == ord("m"):
            self.mirror = not self.mirror
        elif k == ord("d"):
            self.debug = not self.debug
        elif k in (ord("g"), ord(" ")):
            self.enabled = not self.enabled
            self.status = "Gester PÅ" if self.enabled else "Gester AV (effekter pausade)"
        elif k in gs.SEAL_KEYS:
            self.recording = (gs.SEAL_KEYS[k], 40)
            self.status = ""
        elif k == ord("0"):
            self.knn.clear()
            self.status = "Alla inspelade sigill raderade"
        elif k == ord("z"):
            self.trigger_jutsu("kage_bunshin", now, shape)
        elif k == ord("x"):
            self.trigger_jutsu("katon", now, shape)
        elif k == ord("c"):
            self.trigger_jutsu("chidori", now, shape)
        return True

    def test_effect(self, name, shape):
        H, W = shape[:2]
        now = time.time()
        if name in JUTSU_DUR:
            self.trigger_jutsu(name, now, shape)
        elif name == "bang":
            tip, d, s = np.array([W * 0.5, H * 0.5]), np.array([1.0, 0.0]), W * 0.08
            self.flashes.append((now + 0.12, tuple(tip), tuple(d), s * 0.9))
            self.shake.start(16)
            self.parts.emit("spark", tip[0], tip[1], n=25, speed=14, angle=0, spread=1.0, size=6,
                            life=0.35, color=(80, 200, 255))
            bang = fx.render_text("BANG!", 90, fill=(40, 230, 255), stroke=(0, 0, 160), stroke_w=8)
            self.texts.append((now, now + 0.7, bang, W * 0.62, H * 0.38, ("rot", -8)))
            self.log("Test: BANG!")
        elif name == "confetti":
            for _ in range(80):
                col = tuple(int(v) for v in cv2.cvtColor(
                    np.uint8([[[random.randint(0, 179), 220, 255]]]), cv2.COLOR_HSV2BGR)[0, 0])
                self.parts.emit("confetti", W / 2, H * 0.7, n=1, speed=18, angle=-math.pi / 2,
                                spread=2.2, size=14, life=2.0, color=col, gravity=0.5)
            self.texts.append((now, now + 1.2, fx.render_text("NICE!", 80, fill=(80, 255, 120)),
                               W / 2, H * 0.35, "pop"))
            self.log("Test: konfetti")

    def handle_cmd(self, cmd, arg, shape):
        if cmd == "toggle":
            if arg in ("enabled", "mirror", "debug", "show_seal_hud"):
                setattr(self, arg, not getattr(self, arg))
                self.log(f"{arg}: {'på' if getattr(self, arg) else 'av'}")
        elif cmd == "test":
            self.test_effect(arg, shape)
        elif cmd == "record" and arg in gs.SEAL_KEYS.values():
            self.recording = (arg, 40)
            self.log(f"Spelar in sigill '{arg}' – håll tecknet!")
        elif cmd == "clear_seals":
            self.knn.clear()
            self.log("Alla inspelade sigill raderade")
        elif cmd == "voice_set":
            self.voice.set_commands(arg)
            self.log(f"Röstkommandon sparade ({len(self.voice.commands)} st)")
        elif cmd == "voice_toggle":
            self.voice.enabled = not self.voice.enabled
            self.log("Mikrofon " + ("på" if self.voice.enabled else "av"))
        elif cmd == "action":
            self.run_action(str(arg), shape)
        elif cmd == "vcam_retry":
            self.want_vcam_retry = True
        elif cmd == "quit":
            self.want_quit = True

    def status_dict(self, hands):
        now = time.time()
        return {
            "fps": round(self.fps, 1),
            "camera": getattr(self, "cam_name", self.cam_index),
            "enabled": self.enabled, "show_seal_hud": self.show_seal_hud, "mirror": self.mirror, "debug": self.debug,
            "vcam": {"ok": self.vcam is not None,
                     "device": getattr(self.vcam, "device", None),
                     "error": self.vcam_err},
            "hands": len(hands),
            "gestures": sorted({v[0] for v in self.current_gestures.values()}),
            "seal": self.seal_stable.stable,
            "sign_live": ({"key": self.sign_live[0], "score": round(self.sign_live[1], 2)}
                          if self.sign_live else None),
            "signs_model": self.signdet is not None,
            "sequence": self.matcher.seals(),
            "active": {k: round(v["end"] - now, 1) for k, v in self.active.items()},
            "recording": list(self.recording) if self.recording else None,
            "trained": self.knn.counts(),
            "events": [[round(now - t, 1), txt] for t, txt in self.events],
            "voice": self.voice.status(),
            "wear": [extras.ACCESSORIES[v][0] for v in self.wear.values()],
            "filter": extras.FILTERS.get(self.filter),
            "active_actions": [f"wear:{v}" for v in self.wear.values()] + ([f"filter:{self.filter}"] if self.filter else [])
                              + (["draw:toggle"] if self.draw_mode else [])
                              + [f"draw:brush:{self.canvas.brush}"]
                              + (["draw:3d"] if self.canvas.mode3d else [])
                              + (["draw:persist"] if self.canvas.persist else []),
            "draw_mode": self.draw_mode,
            "brush": drawing.BRUSHES[self.canvas.brush],
        }

    # ------------------------------------------------------------ main loop
    def run(self):
        a = self.args
        if a.image:
            still = cv2.imread(a.image)
            if still is None:
                sys.exit(f"[fel] kan inte läsa {a.image}")
            still = cv2.resize(still, (a.width, a.height))
            cap = None
            frame = still.copy()
        else:
            cap, frame = open_camera(a.camera, a.width, a.height, a.fps)
            self.cam_index = getattr(open_camera, "last_index", a.camera)
            nm = camera_names()
            self.cam_name = nm[self.cam_index] if 0 <= self.cam_index < len(nm) else f"index {self.cam_index}"
        H, W = frame.shape[:2]
        print(f"[kamera] {W}x{H}")
        if not a.no_vcam:
            self.vcam, self.vcam_err = open_vcam(W, H, a.fps)
        else:
            self.vcam_err = "avstängd (--no-vcam)"
        vcam = self.vcam
        shared = None
        if not a.no_ui:
            import webbrowser
            import webui
            shared = webui.Shared()
            import handsigns
            shared.config = {
                "jutsus": [{"key": k, "kanji": v["kanji"], "roma": v["roma"], "fx": v["fx"],
                            "seqs": v["seqs"]} for k, v in JUTSUS.items()],
                "signs": [{"key": t[0], "kanji": t[1], "roma": t[2], "sv": t[3]}
                          for t in handsigns.SIGNS if t],
                "actions": extras.actions(JUTSUS),
            }
            webui.start_server(shared, a.port)
            url = f"http://127.0.0.1:{a.port}/"
            print(f"[ui] Kontrollpanel: {url}")
            if not a.no_browser:
                webbrowser.open(url)
        self.want_quit = False
        self.want_vcam_retry = False
        if a.window:
            cv2.namedWindow("NinjaCam", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("NinjaCam", 960, 540)
        for j in a.force or []:
            self.trigger_jutsu(j, time.time(), frame.shape)

        t0 = last = time.time()
        fps = 0.0
        n = 0
        try:
            while True:
                if cap is not None:
                    ok, frame = cap.read()
                    if not ok:
                        print("[fel] tappade kameran")
                        break
                else:
                    frame = still.copy()
                if self.mirror:
                    frame = cv2.flip(frame, 1)
                now = time.time()
                dt = min(now - last, 0.1)
                last = now
                fps = fps * 0.9 + (1 / max(dt, 1e-3)) * 0.1
                self.fps = fps
                while not self.voice_q.empty():
                    phrase, action = self.voice_q.get()
                    self.run_action(action, frame.shape, source=f'🎤 "{phrase}" → ')
                if shared is not None:
                    while not shared.cmds.empty():
                        self.handle_cmd(*shared.cmds.get(), frame.shape)
                    if self.want_quit:
                        break
                    if self.want_vcam_retry:
                        self.want_vcam_retry = False
                        if self.vcam is None:
                            self.vcam, self.vcam_err = open_vcam(W, H, a.fps)
                            vcam = self.vcam
                            self.log("Virtuell kamera: " + ("ansluten" if vcam else "hittades inte"))
                hands = self.detect(frame, int((now - t0) * 1000))
                self.stats["hands"] += len(hands)
                self.cur_frame = frame
                self.update_logic(hands, now, frame.shape)
                out = self.draw(frame, hands, now, dt)
                if self.show_seal_hud:
                    self.draw_seal_hud(out, now)
                if vcam is not None:
                    vcam.send(out)
                n += 1
                if a.save_dir and n % a.save_every == 0:
                    os.makedirs(a.save_dir, exist_ok=True)
                    cv2.imwrite(os.path.join(a.save_dir, f"frame_{n:05d}.jpg"), out)
                if shared is not None:
                    prev = out
                    if self.debug or self.sign_live:
                        prev = out.copy()
                    if self.debug:
                        self.draw_hud(prev, hands, fps, text=False)
                    if self.sign_live:
                        self.draw_sign_box(prev)
                    small = cv2.resize(prev, (960, int(960 * H / W)))
                    ok_j, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    shared.publish(jpg.tobytes(), self.status_dict(hands))
                if a.window:
                    prev = out.copy()
                    self.draw_hud(prev, hands, fps)
                    cv2.imshow("NinjaCam", prev)
                    k = cv2.waitKey(1) & 0xFF
                    if k != 255 and not self.handle_key(k, now, frame.shape):
                        break
                    if cv2.getWindowProperty("NinjaCam", cv2.WND_PROP_VISIBLE) < 1:
                        break
                elif a.image:
                    time.sleep(1 / a.fps)
                if a.frames and n >= a.frames:
                    break
        finally:
            el = time.time() - t0
            self.stats["frames"] = n
            print(f"[stats] {n} frames på {el:.1f}s = {n / max(el, 1e-3):.1f} fps | {self.stats}")
            if cap is not None:
                cap.release()
            self.voice.running = False
            if vcam is not None:
                vcam.close()
            if shared is not None:
                shared.running = False
                with shared.cond:
                    shared.cond.notify_all()
            cv2.destroyAllWindows()


def main():
    p = argparse.ArgumentParser(description="NinjaCam")
    p.add_argument("--camera", type=int, default=-1, help="kameraindex (-1 = välj automatiskt)")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--no-vcam", action="store_true", help="skicka inte till virtuell kamera")
    p.add_argument("--window", action="store_true", help="visa även OpenCV-fönster med tangentkommandon")
    p.add_argument("--no-ui", action="store_true", help="ingen webbkontrollpanel")
    p.add_argument("--no-browser", action="store_true", help="öppna inte webbläsaren automatiskt")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-hud", action="store_true")
    p.add_argument("--frames", type=int, default=0, help="avsluta efter N frames (test)")
    p.add_argument("--image", help="använd en stillbild i stället för kameran (test)")
    p.add_argument("--force", nargs="*", choices=list(JUTSU_DUR), help="starta jutsu direkt (test)")
    p.add_argument("--save-dir", help="spara var N:e utframe hit (test)")
    p.add_argument("--save-every", type=int, default=10)
    a = p.parse_args()
    missing = [m for m in (HAND_MODEL, SEG_MODEL, FACE_MODEL) if not os.path.exists(m)]
    if missing:
        sys.exit("Modeller saknas: " + ", ".join(os.path.basename(m) for m in missing)
                 + "\nKör först:  python tools/download_models.py")
    App(a).run()


if __name__ == "__main__":
    main()
