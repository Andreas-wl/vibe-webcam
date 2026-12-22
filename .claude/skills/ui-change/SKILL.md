---
name: ui-change
description: Change the NinjaCam web control panel (ui.html / webui.py) safely – new cards, buttons, tabs, status fields or catalog entries – and verify with a syntax check and a headless screenshot. Use for any request about the page, panel, buttons, "sidan", "kortet" or what the UI shows.
---

# Change the control panel

`ui.html` is one self-contained file (CSS + vanilla JS, no build step). `webui.py` serves it fresh
on every request, so UI-only changes need **no app restart** – just reload the page.

## Data the page gets
- `GET /config` (once): `jutsus`, `signs`, `actions` (grouped list from `extras.actions()`).
- `GET /status` (polled): fps, camera, vcam, gestures, sequence, `events` (newest first), `voice`
  (enabled, heard, level, unknown, mode, commands), `wear`, `filter`, `draw_mode`, `brush`,
  `active_actions` (ids that are currently on → highlight buttons).
- `POST /cmd` with `{"cmd": ..., "arg": ...}` – handled in `App.handle_cmd`.
  New status fields go in `App.status_dict`; new commands in `App.handle_cmd`
  (those two need an app restart).

## Conventions
- All visible text in **Swedish**. Emoji icons are fine and used throughout.
- Reuse existing classes: `.card`, `.row`, `.grid`, `.tag`, `.sw` (switch), `button.primary`.
- Escape user text with `esc()` before putting it in `innerHTML` (voice phrases are user input).
- Buttons for actions: `data-act="<action id>"` + `cmd("action", id)`; the Extras card is
  generated from `CONFIG.actions`, so new actions appear automatically.

## Verify
```bash
sed -n '/<script>/,/<\/script>/p' ui.html | sed '1d;$d' > /tmp/ui.js && node --check /tmp/ui.js
```
Then screenshot with headless Edge (see the `run-app` skill) and Read the PNG. Crop to the part
you changed if the page is long. For interaction tests, drive the page over the Chrome DevTools
protocol (`--remote-debugging-port`) with Python `websockets` and `Runtime.evaluate` – that is how
the voice-command save race was found and fixed.
