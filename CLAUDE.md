# CLAUDE.md – NinjaCam (vibe-webcam)

Webcam → hand/face tracking → effects → **virtual camera** (OBS Virtual Camera) for Discord/Zoom/Teams,
with a local web control panel. Naruto hand signs trigger jutsus, gestures trigger effects, and
voice commands trigger anything (accessories, filters, 3D modes, screen effects, drawing).

The user writes in **Swedish**. All user-facing text (UI, log lines, README, CLI help) is Swedish.
Code, comments and this file are English.

## Run / test

```bash
python -m venv .venv && .venv/Scripts/pip install -r requirements.txt   # once
.venv/Scripts/python tools/download_models.py                            # once, ~80 MB into models/
.venv/Scripts/python ninja_cam.py            # or start.bat – opens http://localhost:8765
.venv/Scripts/python test_gestures.py        # unit tests (gesture rules, stabilizers, jutsu matcher)
.venv/Scripts/python tools/render_check.py --sets "wear:crown;filter:hologram;draw:demo" --image some.jpg
.venv/Scripts/python tools/live.py status    # talk to the running app (status / action / grab / try)
```

Useful app flags: `--no-browser`, `--no-vcam`, `--window` (OpenCV window + keys), `--image FILE`
(still image instead of camera), `--frames N` (exit after N frames), `--force katon` (start a jutsu).

Windows 11, Python 3.13, MediaPipe **Tasks API 1.5** (there is no `mp.solutions` – don't use it).

## Architecture

| File | Role |
|---|---|
| `ninja_cam.py` | `App`: camera, detection, logic, `draw()` pipeline, actions, status, main loop, CLI |
| `gestures.py` | Finger rules → single-hand gestures (`pistol`, `point`, `peace`, `open_palm`, `thumbs_up`, `fist`), two-hand heuristics, `Stable` time-based debouncer, `PistolTrigger`, `JutsuMatcher` |
| `handsigns.py` | YOLOX-Nano ONNX hand-sign detector (12 zodiac seals + extras), runs every 2nd frame |
| `effects.py` | Low-level drawing: `render_text`, `blit`, `Particles` (fire/smoke/spark/water/confetti/sprite), lightning, Rasengan, clones compositing, `Shake`, kasa hat image |
| `extras.py` | Voice/UI actions: `ACCESSORIES` (3D head pose via solvePnP, 2D fallback), `FILTERS` + `FILTERS_3D` (anaglyph, parallax, hologram, portrait), `SCREENS` one-shot effects, `actions()` catalog for the UI |
| `drawing.py` | Air drawing: One Euro pen filter, Catmull-Rom strokes, 7 brushes, magic circles, 3D turntable |
| `seal_hud.py` | Top-right HUD of the seals you made (visible in the virtual camera) |
| `voice.py` | `VoiceListener` thread: Vosk offline STT, grammar mode when all words are known, fires every command phrase in an utterance once; persists `voice.json` |
| `webui.py` | stdlib HTTP server: `GET /` (ui.html), `/status`, `/config`, `/stream.mjpg`; `POST /cmd {"cmd","arg"}` |
| `ui.html` | Single-file control panel (tabs: Kontrollpanel, Handsigns, Effektkatalog), vanilla JS |
| `tools/` | `download_models.py`, `render_check.py` (headless render + timings), `live.py` (drive running app) |

### Frame pipeline (`App.run` → per frame)
1. Read camera (picked **by name** via pygrabber; names containing "virtual" are skipped), mirror.
2. `detect()` hands (MediaPipe, VIDEO mode) → `update_logic()`: hand-sign model, seal stabilizer →
   `JutsuMatcher` → `trigger_jutsu`; draw-mode arming/pen; single-hand gestures (`Stable`).
3. `draw(frame, hands, now, dt)` — order matters:
   filter (incl. 3D modes) → gesture effects → canvas (air drawing) → jutsu effects → head tracking +
   accessories → screen effects (pre) → muzzle flashes → particles + glow composite → **clones**
   (copy everything drawn so far) → smoke + tints → screen effects (post: zoom/spotlight/flash) →
   texts → shake.
4. Seal HUD on the output → `pyvirtualcam.send` → 960 px JPEG for the web preview.
5. Commands from the web UI (`shared.cmds`) and voice (`voice_q`) are applied in the main loop.

### Actions (one id format everywhere: voice commands, Extras buttons, `/cmd action`)
`wear:<accessory>|off` · `filter:<filter|3d-mode>|off` · `screen:<effect>` · `jutsu:<key>` ·
`fx:bang|confetti` · `text:<free text>` · `draw:toggle|clear|brush|brush:<name>|3d|persist`.
`App.run_action()` dispatches; `extras.actions(JUTSUS)` builds the grouped list the UI shows.

## How to add things (see the `add-effect` skill for step-by-step)
- **Accessory**: draw a BGRA image fn in `extras.py` (`@cached`), add a row to `ACCESSORIES`
  (label, slot head/eyes/face, fn, anchor brow/eyes/nose/lip, width × eye distance, dy, anchor row).
  Optionally `YAW_K` for how much it follows head turns. UI + voice pick it up automatically.
- **Filter**: branch in `apply_filter` + entry in `FILTERS`. Needs the person mask/head? Put it in
  `FILTERS_3D` and implement in `apply_3d` (gets `ctx["mask"]()`, `ctx["head"]`).
- **Screen effect**: `SCREENS` + `SCREEN_DUR`, start logic in `Screen.start`, per-frame in `pre`/`post`.
- **Brush**: function `b_<name>` in `drawing.py`, register in `BRUSHES` + `BRUSH_FN` + `brush_color`.
- **Jutsu**: entry in `JUTSUS` (kanji, roma, fx, dur, col, seqs) – the UI reads it from `/config`.
- **Gesture**: rule in `gestures.classify_single`, name in `GESTURE_NAMES`, effect in `draw()`,
  card in `ui.html` (`GESTURES` list). Add a test in `test_gestures.py`.

## Gotchas (learned the hard way)
- MediaPipe VIDEO mode needs **strictly increasing timestamps per task** – each task keeps its own
  counter (`seg_ts`, `face_ts`).
- `fx.render_text(fill=...)` takes **RGB**; everything else in OpenCV is BGR(A).
- Store wall-clock timestamps in **float64** (float32 rounds `time.time()` to ~2 min).
- `/cmd` body is `{"cmd": ..., "arg": ...}` – the key is `arg`.
- `status.events` is newest-first.
- Pen-up in draw mode = bent finger/fist; **exit** draw mode = open hand (fist would conflict).
- The selfie segmenter can miss a dark, side-on person; `App.person_mask` adds a head ellipse.
- 3D head pose from 6 BlazeFace points is unreliable beyond ~40° yaw → falls back to 2D.
- The camera can return black frames when another app holds it; check `img.mean()`.
- Many `cv2.line` calls are slow: draw polylines in chunks (see `drawing._layers`).

## Performance budget
Target ≥ 15 fps at 1280×720 on CPU. Baseline loop ≈ 16 fps; `draw()` alone should stay ≲ 25 ms.
Heavy work runs at half/quarter resolution (glow layer, clones, 3D modes) and segmentation is reused
every other frame. Always measure with `tools/render_check.py` after adding an effect.

## Verification habits
- After any `ui.html` change: extract the `<script>` and run `node --check` on it.
- Render new effects with `tools/render_check.py` and **look at the image**.
- UI screenshots: headless Edge
  `msedge --headless=new --disable-gpu --window-size=1500,1500 --screenshot=out.png http://localhost:8765/`.
- Live checks with `tools/live.py try <action> out.jpg` (it undoes the action afterwards).

## Rules
- **Anything triggered on the running app is broadcast** to the virtual camera (Discord etc.).
  Undo test actions; never leave effects on.
- `voice.json` holds the user's personal trigger words – never commit it, don't overwrite it in
  tests (back it up and restore).
- Models are downloaded, never committed (`models/` is git-ignored).
- Git/GitHub: always use the `gh` CLI.
- Don't build features around stereotypes (e.g. hats tied to an ethnicity via a trigger word);
  keep actions generic and let the user choose their own words.
