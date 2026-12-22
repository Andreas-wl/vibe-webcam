---
name: run-app
description: Start, restart, check, screenshot or stop the running NinjaCam app and its control panel (http://localhost:8765). Use when the user says "starta", "öppna den igen", "kör appen", asks whether it is running, or when a change must be checked in the real app.
---

# Run NinjaCam

## Is it running?
```bash
curl -s -m 2 localhost:8765/status >/dev/null && echo running || echo stopped
.venv/Scripts/python tools/live.py status
```

## Start (detached – survives tool time limits)
Background shell jobs get killed after their time limit, so launch it in its own window:
```powershell
Start-Process -FilePath "<repo>\start.bat" -WorkingDirectory "<repo>"
```
`start.bat` runs `.venv\Scripts\python.exe ninja_cam.py` and opens the browser. Pass flags through,
e.g. `start.bat --no-browser`. Wait ~20 s (models load), then check `/status` (`fps`, `vcam.ok`).

If it exits immediately with "Modeller saknas": run `.venv/Scripts/python tools/download_models.py`.

## Restart (after code changes – the running process does not reload)
```bash
.venv/Scripts/python tools/live.py cmd quit      # graceful stop
```
then start again as above. Tell the user to reload the page (Ctrl+F5) and to switch the
microphone on again (it always starts off). Their voice words persist in `voice.json`.

## Look at it
- Output frame: `.venv/Scripts/python tools/live.py grab frame.jpg` → Read the image.
- Control panel screenshot (headless Edge):
  `"C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe" --headless=new --disable-gpu --window-size=1500,1500 --virtual-time-budget=4000 --screenshot=<abs path>.png http://localhost:8765/`
- Try an action live and undo it: `tools/live.py try filter:hologram out.jpg`.

## Troubleshooting
- Black frames (`mean` ≈ 0): another app holds the camera or the lens is covered.
- Discord shows nothing: Discord must be fully restarted after OBS Virtual Camera appears;
  choose **OBS Virtual Camera** in Settings → Voice & Video.
- Camera index changes: the app picks the camera **by name** and skips names with "virtual".
- Port busy: another instance is running – stop it first (two instances fight over the camera).

**Remember:** whatever you trigger is broadcast to the virtual camera. Undo test actions.
