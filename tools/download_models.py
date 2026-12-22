"""Download the ML models NinjaCam needs into ./models (they are not stored in git).

    python tools/download_models.py           # everything (~80 MB)
    python tools/download_models.py --no-voice  # skip the 40 MB speech model

Sources:
  * MediaPipe hand landmarker, selfie segmenter, BlazeFace (Google, Apache-2.0)
  * YOLOX-Nano Naruto hand-sign detector from Kazuhito00/NARUTO-HandSignDetection (MIT)
  * Vosk small English speech model (Alpha Cephei, Apache-2.0)
"""
from __future__ import annotations

import argparse
import io
import os
import sys
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, "models")

MP = "https://storage.googleapis.com/mediapipe-models"
HS = "https://raw.githubusercontent.com/Kazuhito00/NARUTO-HandSignDetection/main"
FILES = {
    "hand_landmarker.task": f"{MP}/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
    "selfie_segmenter.tflite": f"{MP}/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite",
    "blaze_face_short_range.tflite":
        f"{MP}/face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite",
    "handsign/yolox_nano.onnx": f"{HS}/model/yolox/yolox_nano.onnx",
    "handsign/labels.csv": f"{HS}/setting/labels.csv",
    "handsign/jutsu.csv": f"{HS}/setting/jutsu.csv",
    "handsign/LICENSE": f"{HS}/LICENSE",
}
VOSK = ("vosk/vosk-model-small-en-us-0.15",
        "https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip")


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "ninjacam-setup"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-voice", action="store_true", help="skip the Vosk speech model")
    ap.add_argument("--force", action="store_true", help="download again even if present")
    a = ap.parse_args()

    for rel, url in FILES.items():
        dst = os.path.join(MODELS, rel)
        if os.path.exists(dst) and not a.force:
            print(f"ok     {rel}")
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        print(f"get    {rel} ...", end="", flush=True)
        data = fetch(url)
        with open(dst, "wb") as fh:
            fh.write(data)
        print(f" {len(data) / 1e6:.1f} MB")

    if not a.no_voice:
        rel, url = VOSK
        dst = os.path.join(MODELS, rel)
        if os.path.isdir(dst) and not a.force:
            print(f"ok     {rel}")
        else:
            print(f"get    {rel} (40 MB zip) ...", end="", flush=True)
            data = fetch(url)
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                z.extractall(os.path.join(MODELS, "vosk"))
            print(" done")
    print("Models ready in", MODELS)


if __name__ == "__main__":
    sys.exit(main())
