"""Pretrained Naruto hand-sign detector.

Model: YOLOX-Nano from Kazuhito00/NARUTO-HandSignDetection (MIT license),
stored in models/handsign/. Detects the 12 zodiac seals + Mizunoe + Gassho
on the whole (BGR) camera frame, no training needed.
"""
from __future__ import annotations

import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "models", "handsign", "yolox_nano.onnx")

# model class id (+1, index 0 = None) -> our key, kanji, romaji, Swedish name
SIGNS = [
    None,
    ("rat", "子", "Ne", "Råtta"),
    ("ox", "丑", "Ushi", "Oxe"),
    ("tiger", "寅", "Tora", "Tiger"),
    ("hare", "卯", "U", "Hare"),
    ("dragon", "辰", "Tatsu", "Drake"),
    ("snake", "巳", "Mi", "Orm"),
    ("horse", "午", "Uma", "Häst"),
    ("ram", "未", "Hitsuji", "Bagge"),
    ("monkey", "申", "Saru", "Apa"),
    ("bird", "酉", "Tori", "Fågel"),
    ("dog", "戌", "Inu", "Hund"),
    ("boar", "亥", "I", "Vildsvin"),
    ("gassho", "祈", "Gasshō", "Handflator ihop"),
    None,                                   # "Unknown"
    ("mizunoe", "壬", "Mizunoe", "Mizunoe"),
]


class HandSignDetector:
    def __init__(self, model_path=MODEL, input_size=416, score_th=0.6, nms_th=0.45):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        self.size = input_size
        self.score_th = score_th
        self.nms_th = nms_th
        # YOLOX decoding grids
        grids, strides = [], []
        for s in (8, 16, 32):
            n = input_size // s
            xv, yv = np.meshgrid(np.arange(n), np.arange(n))
            grids.append(np.stack((xv, yv), 2).reshape(-1, 2))
            strides.append(np.full((n * n, 1), s))
        self.grids = np.concatenate(grids).astype(np.float32)
        self.strides = np.concatenate(strides).astype(np.float32)

    def detect(self, frame):
        """Returns list of (key, score, (x1, y1, x2, y2)) sorted by score, best first."""
        H, W = frame.shape[:2]
        r = min(self.size / H, self.size / W)
        pad = np.full((self.size, self.size, 3), 114, np.uint8)
        rs = cv2.resize(frame, (int(W * r), int(H * r)), interpolation=cv2.INTER_LINEAR)
        pad[:rs.shape[0], :rs.shape[1]] = rs
        x = np.ascontiguousarray(pad.transpose(2, 0, 1), dtype=np.float32)[None]
        out = self.sess.run(None, {self.inp: x})[0][0]
        xy = (out[:, :2] + self.grids) * self.strides
        wh = np.exp(out[:, 2:4]) * self.strides
        scores_all = out[:, 4:5] * out[:, 5:]
        cls = scores_all.argmax(1)
        score = scores_all[np.arange(len(cls)), cls]
        keep = score > self.score_th
        if not keep.any():
            return []
        xy, wh, cls, score = xy[keep], wh[keep], cls[keep], score[keep]
        boxes = np.concatenate([xy - wh / 2, wh], 1) / r          # x, y, w, h
        idx = cv2.dnn.NMSBoxes(boxes.tolist(), score.tolist(), self.score_th, self.nms_th)
        res = []
        for i in np.array(idx).reshape(-1):
            info = SIGNS[int(cls[i]) + 1] if int(cls[i]) + 1 < len(SIGNS) else None
            if info is None:
                continue
            x0, y0, w, h = boxes[i]
            res.append((info[0], float(score[i]), (float(x0), float(y0), float(x0 + w), float(y0 + h))))
        res.sort(key=lambda t: -t[1])
        return res
