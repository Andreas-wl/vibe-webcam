"""Talk to a running NinjaCam (http://localhost:8765).

    python tools/live.py status                 # fps, camera, vcam, active stuff
    python tools/live.py action wear:crown      # run an action (same ids as voice commands)
    python tools/live.py cmd toggle mirror      # any /cmd: toggle|test|action|voice_toggle|...
    python tools/live.py grab out.jpg           # save the current output frame (MJPEG preview)
    python tools/live.py try "filter:hologram" out.jpg   # action, wait 2.5 s, grab, undo

Note: everything you trigger is also sent to the virtual camera (Discord/Zoom) - undo it after.
"""
from __future__ import annotations

import json
import sys
import time
import urllib.request

URL = "http://localhost:8765"


def cmd(c, arg=None):
    req = urllib.request.Request(f"{URL}/cmd", json.dumps({"cmd": c, "arg": arg}).encode(),
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=5).read().decode()


def status():
    return json.load(urllib.request.urlopen(f"{URL}/status", timeout=5))


def grab(path):
    import cv2
    import numpy as np
    r = urllib.request.urlopen(f"{URL}/stream.mjpg", timeout=10)
    buf = b""
    while True:
        buf += r.read(8192)
        a = buf.find(b"\xff\xd8")
        b = buf.find(b"\xff\xd9", a)
        if a >= 0 and b > 0:
            img = cv2.imdecode(np.frombuffer(buf[a:b + 2], np.uint8), 1)
            cv2.imwrite(path, img)
            return img


def main(argv):
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return
    op = argv[0]
    if op == "status":
        s = status()
        keep = ("fps", "camera", "vcam", "wear", "filter", "draw_mode", "brush", "active_actions")
        print(json.dumps({k: s.get(k) for k in keep}, ensure_ascii=False, indent=1))
        print("voice:", json.dumps({k: s["voice"].get(k) for k in ("enabled", "mode", "commands")}, ensure_ascii=False))
    elif op == "action":
        print(cmd("action", argv[1]))
    elif op == "cmd":
        print(cmd(argv[1], argv[2] if len(argv) > 2 else None))
    elif op == "grab":
        img = grab(argv[1])
        print("saved", argv[1], img.shape, "mean", round(float(img.mean()), 1))
    elif op == "try":
        act, path = argv[1], argv[2]
        cmd("action", act)
        time.sleep(2.5)
        grab(path)
        print("fps", status()["fps"])
        kind = act.split(":")[0]
        if kind in ("wear", "hat"):
            cmd("action", "wear:off")
        elif kind == "filter":
            cmd("action", "filter:off")
        elif act.startswith("draw:") and act not in ("draw:clear",):
            cmd("action", act)            # toggles back
        print("saved", path, "(undone)")
    else:
        print(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
