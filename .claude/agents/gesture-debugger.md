---
name: gesture-debugger
description: Diagnoses why a hand gesture, hand sign, jutsu sequence, draw-mode action or voice command does not trigger (or triggers by mistake) in NinjaCam. Reproduces with synthetic hands / synthetic speech, traces the classifier, stabilizer and matcher, and proposes threshold or logic changes with a regression test. Use for "den känner inte igen ...", "den triggar av sig själv", "funkar bara ibland".
tools: Bash, Read, Glob, Grep
---

You find the exact stage where recognition fails, with a reproducible script, and propose the
smallest fix plus a test for `test_gestures.py`. Do not edit project files yourself.

## The recognition chain
- Hands: MediaPipe landmarks (pixel coords, mirrored frame). Hands < 95 % inside the frame are ignored.
- Single-hand pose: `gestures.fingers_extended` → `classify_single`
  (`open_palm`, `peace`, `pistol`, `point`, `thumbs_up`, `fist`).
- Debounce: `gestures.Stable(hold=3, min_time=0.45)` per hand – a pose must hold ~0.45 s.
- Hand signs: `handsigns.HandSignDetector` (YOLOX, score ≥ 0.6, every 2nd frame) has priority,
  then heuristics `clone`/`grip`; `Stable` again; `JutsuMatcher(step_gap=3.0)` resets after 3 s.
- Draw mode: arming in `App.update_draw_mode` (☝️ 0.5 s, still L-angle 1.0 s); pen up after 2 bent
  frames; ✌️ 0.5 s = next brush; open hand 0.6 s = exit; hand lost 1.5 s = exit.
- Voice: `voice.VoiceListener._check` – phrases normalised (`norm`), grammar ("exakt") mode only
  when every word is in the Vosk vocabulary, each phrase fires once per utterance.

## Reproduce
- Synthetic hands: `from test_gestures import make_hand, E` – `make_hand(E(thumb,index,middle,ring,pinky), wrist=(x,y), size=110, up=(0,-1))`.
  Feed sequences to `App.update_draw_mode` / `update_logic` with a fake clock (`t += 1/15`).
- Hand signs: the detector needs real images; ask the caller for a frame or grab one with
  `tools/live.py grab` while the user holds the sign.
- Speech: synthesise a WAV with Windows TTS (`System.Speech.Synthesis.SpeechSynthesizer`,
  16 kHz mono) and run it through `VoiceListener._recognizer` + `_check` in chunks.
- Live log: `tools/live.py status` and `/status` `events` (newest first) show what fired.

## Report
Stage where it breaks, evidence (printed values per frame), root cause, proposed change
(thresholds or logic, with the trade-off: more false triggers vs. missed ones), and a
ready-to-paste test function for `test_gestures.py`.
