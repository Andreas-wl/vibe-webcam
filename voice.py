"""Offline voice commands with Vosk (nothing leaves the computer).

You choose the words/phrases yourself in the control panel. When every word is
in the model's vocabulary we restrict recognition to exactly those phrases
(grammar mode = fast and accurate); otherwise we fall back to free recognition
and look for the phrase in the text.
"""
from __future__ import annotations

import json
import os
import queue
import re
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "models", "vosk", "vosk-model-small-en-us-0.15")
CONFIG_FILE = os.path.join(HERE, "voice.json")


def norm(text):
    return re.sub(r"[^a-z0-9åäöéü' ]+", " ", text.lower()).split()


class VoiceListener(threading.Thread):
    def __init__(self, on_command):
        super().__init__(daemon=True)
        self.on_command = on_command          # called with (phrase, action) from this thread
        self.enabled = False
        self.running = True
        self.state = "av"
        self.error = None
        self.heard = ""
        self.heard_t = 0.0
        self.level = 0.0
        self.unknown = []                     # words missing from the vocabulary
        self.commands = self._load()          # [{"phrase": str, "action": str}]
        self._dirty = True
        self._fired = set()          # (phrase, n) already fired in the current utterance
        self._model = None

    # ------------------------------------------------------------ config
    def _load(self):
        try:
            with open(CONFIG_FILE, encoding="utf-8") as fh:
                data = json.load(fh)
            return [c for c in data.get("commands", []) if c.get("phrase") and c.get("action")]
        except (OSError, ValueError):
            return []

    def set_commands(self, cmds):
        clean = []
        for c in cmds or []:
            phrase = " ".join(norm(str(c.get("phrase", ""))))
            if phrase and c.get("action"):
                clean.append({"phrase": phrase, "action": str(c["action"])})
        self.commands = clean
        with open(CONFIG_FILE, "w", encoding="utf-8") as fh:
            json.dump({"commands": clean}, fh, ensure_ascii=False, indent=2)
        self._dirty = True

    # ------------------------------------------------------------ recognizer
    def _recognizer(self, rate):
        import vosk
        if self._model is None:
            vosk.SetLogLevel(-1)
            self.state = "laddar modell…"
            self._model = vosk.Model(MODEL_DIR)
        phrases = [c["phrase"] for c in self.commands]
        words = {w for p in phrases for w in p.split()}
        self.unknown = sorted(w for w in words if self._model.vosk_model_find_word(w) < 0)
        if phrases and not self.unknown:
            rec = vosk.KaldiRecognizer(self._model, rate, json.dumps(phrases + ["[unk]"]))
            self.mode = "exakt"
        else:
            rec = vosk.KaldiRecognizer(self._model, rate)
            self.mode = "fri"
        self._dirty = False
        self._fired = set()
        return rec

    def _check(self, text, rec, final=False):
        """Fire every command phrase in the current utterance once per occurrence.
        Partial results grow as you speak, so we count how many times each phrase has
        appeared and only fire the new ones. Several commands in one breath all work."""
        words = norm(text)
        joined = " " + " ".join(words) + " "
        hits = []
        for c in self.commands:
            ph = f" {c['phrase']} "
            n, i = 0, joined.find(ph)
            while i >= 0:
                hits.append((i, n, c))
                n += 1
                i = joined.find(ph, i + len(ph) - 1)
        for pos, n, c in sorted(hits, key=lambda h: h[0]):        # in spoken order
            key = (c["phrase"], n)
            if key not in self._fired:
                self._fired.add(key)
                self.on_command(c["phrase"], c["action"])
        if final:
            self._fired = set()                                    # next utterance starts fresh

    # ------------------------------------------------------------ thread
    def run(self):
        import sounddevice as sd
        while self.running:
            if not self.enabled:
                self.state, self.level = "av", 0.0
                time.sleep(0.2)
                continue
            try:
                dev = sd.query_devices(kind="input")
                rate = int(dev["default_samplerate"])
                audio = queue.Queue()

                def cb(indata, frames, t, status):
                    audio.put(bytes(indata))

                rec = None
                with sd.RawInputStream(samplerate=rate, blocksize=rate // 8, dtype="int16",
                                       channels=1, callback=cb):
                    self.error = None
                    while self.running and self.enabled:
                        if rec is None or self._dirty:
                            rec = self._recognizer(rate)
                        self.state = f"lyssnar ({dev['name']})"
                        try:
                            data = audio.get(timeout=0.5)
                        except queue.Empty:
                            continue
                        samples = np.frombuffer(data, np.int16).astype(np.float32)
                        self.level = float(min(1.0, np.sqrt((samples ** 2).mean()) / 6000))
                        if rec.AcceptWaveform(data):
                            text = json.loads(rec.Result()).get("text", "")
                            if text and text != "[unk]":
                                self.heard, self.heard_t = text, time.time()
                            self._check(text, rec, final=True)
                        else:
                            part = json.loads(rec.PartialResult()).get("partial", "")
                            if part and part != "[unk]":
                                self.heard, self.heard_t = part, time.time()
                            self._check(part, rec)
            except Exception as e:  # noqa: BLE001
                self.error = str(e)
                self.state = "fel"
                time.sleep(2)

    def status(self):
        return {
            "enabled": self.enabled, "state": self.state, "error": self.error,
            "heard": self.heard if time.time() - self.heard_t < 4 else "",
            "level": round(self.level, 2), "unknown": self.unknown,
            "mode": getattr(self, "mode", None), "commands": self.commands,
        }
