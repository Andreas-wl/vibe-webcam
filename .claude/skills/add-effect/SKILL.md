---
name: add-effect
description: Add a new NinjaCam effect end to end – accessory, filter, 3D mode, screen effect, drawing brush, jutsu, gesture or voice action – wired into the UI and voice commands, then verified visually and for speed. Use whenever the user asks for a new effect, hat, filter, brush, jutsu or "kan vi lägga till ...".
---

# Add an effect to NinjaCam

Everything the user can trigger is an **action id** (`kind:arg`). Voice commands, the Extras buttons
and `/cmd action` all use the same ids, and `extras.actions()` feeds the UI – so most additions need
no UI work at all.

## 1. Pick the right kind

| User wants | Where | Action id |
|---|---|---|
| Something worn on the head/face | `extras.py` → image fn + `ACCESSORIES` row | `wear:<key>` |
| Recolour/stylise the whole image | `extras.apply_filter` + `FILTERS` | `filter:<key>` |
| Needs the person mask / depth / head | `extras.apply_3d` + `FILTERS_3D` | `filter:<key>` |
| A one-shot full-screen moment | `extras.Screen` (`start`/`pre`/`post`) + `SCREENS` + `SCREEN_DUR` | `screen:<key>` |
| A drawing style | `drawing.py` `b_<key>` + `BRUSHES` + `BRUSH_FN` + `brush_color` | `draw:brush:<key>` |
| A hand-sign sequence | `ninja_cam.JUTSUS` (kanji, roma, fx, dur, col, seqs) | `jutsu:<key>` |
| A new hand pose | `gestures.classify_single` + `GESTURE_NAMES` + branch in `App.draw` + `GESTURES` in `ui.html` | – |

Labels are **Swedish** (they show in the UI and the log).

## 2. Implementation rules
- Images: draw with PIL at a fixed size, return **BGRA** (`_bgra(img)`), wrap the fn in `@cached`.
- `fx.render_text(fill=...)` is **RGB**; OpenCV colours are BGR.
- Accessory row: `(label, slot, fn, anchor, width×eye-distance, dy×eye-distance up, anchor row 0..1)`.
  Slots `head`/`eyes`/`face` combine (one item each). Round objects: add to `YAW_K` (e.g. 0.35)
  so they don't go paper-thin when the head turns.
- Keep per-frame cost low: work at half resolution (`HS`), use `cv2.blendLinear`, `convertScaleAbs`,
  polylines in chunks; cache anything static (`_fcache`, `@cached`).
- Particles: `self.parts.emit(kind, x, y, n=..., ...)`; kinds fire/smoke/spark/water/confetti/sprite.
- Timestamps that live longer than a frame: float64.

## 3. Verify (always)
1. `.venv/Scripts/python test_gestures.py` (if you touched gestures, add a test there).
2. Render it and **look at the result**:
   `.venv/Scripts/python tools/render_check.py --image <frame with a face> --sets "<action>;<action>,<combo>" --out check.jpg`
   then Read `check.jpg`. Note the ms/frame: keep `draw()` ≲ 25 ms (≥15 fps overall).
   No face photo at hand? Grab one from the running app: `tools/live.py grab frame.jpg`.
3. If `ui.html` changed: extract the `<script>` block and run `node --check` on it.
4. If the app is running, try it live: `tools/live.py try <action> live.jpg` (auto-undo – the
   virtual camera broadcasts everything).
5. Update the Swedish `README.md` tables and, if it is user-visible, the `CATALOG` in `ui.html`.

## 4. Report
Tell the user (in Swedish) what it does, how to trigger it (button / voice word / gesture),
the measured cost, and anything you could not verify (e.g. not tested with a real hand).
