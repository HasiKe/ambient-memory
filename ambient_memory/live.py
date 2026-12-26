"""Live capture: microphone (or raw PCM) -> voice activity detection -> transcript in the store.

Design rules, kept deliberately small and visible:

* Audio is processed in memory in short utterances and never written to disk.
* Silence is dropped immediately. While paused, incoming audio is thrown away unprocessed.
* ``pause`` / ``resume`` / ``status`` work through two small files in a control directory,
  so another terminal, a hotkey or a tray script can use them. ``status.json`` is the
  recording indicator: anything can watch it and show a light.

The VAD here is a plain energy gate with hysteresis. It needs no model and no extra
dependency; it is meant as a cheap first filter in front of Whisper (which has its own VAD).
The core (:class:`Segmenter`, :class:`Control`) uses only the standard library.
"""
import array
import json
import math
import os
import shutil
import subprocess
import time

SAMPLE_RATE = 16000
FRAME_MS = 30
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000
FRAME_BYTES = FRAME_SAMPLES * 2  # 16-bit mono

DEFAULT_CONTROL_DIR = os.path.expanduser("~/.local/share/ambient-memory/control")


def rms(frame):
    """Root mean square of a 16-bit little-endian mono frame (0 .. 32768)."""
    a = array.array("h")
    a.frombytes(frame[: len(frame) // 2 * 2])
    if not a:
        return 0.0
    return math.sqrt(sum(x * x for x in a) / len(a))


class Segmenter:
    """Cut a stream of 30 ms frames into utterances with start/stop hysteresis.

    Speech starts after ``start_frames`` loud frames in a row (a little of the audio just
    before is kept so the first syllable is not cut) and ends after ``hangover_ms`` of quiet.
    Utterances shorter than ``min_ms`` are dropped as clicks; longer than ``max_s`` are split.
    ``feed`` returns finished ``(start_time, pcm_bytes)`` utterances (usually zero or one).
    """

    def __init__(self, threshold=500.0, start_frames=3, hangover_ms=700, min_ms=300, max_s=30.0,
                 preroll_frames=6):
        self.threshold = threshold
        self.start_frames = start_frames
        self.hang = max(1, hangover_ms // FRAME_MS)
        self.min_frames = max(1, min_ms // FRAME_MS)
        self.max_frames = int(max_s * 1000 // FRAME_MS)
        self.preroll_frames = preroll_frames
        self.reset()

    def reset(self):
        self._pre = []       # recent quiet frames
        self._loud = 0       # consecutive loud frames while idle
        self._frames = None  # frames of the running utterance
        self._quiet = 0
        self._t0 = 0.0

    @property
    def in_speech(self):
        return self._frames is not None

    def _finish(self):
        frames, t0 = self._frames, self._t0
        trimmed = len(frames) - self._quiet if self._quiet < len(frames) else len(frames)
        keep = frames[: trimmed + 2]  # keep a short tail
        self._frames = None
        self._quiet = 0
        self._pre = []
        if trimmed < self.min_frames:
            return []
        return [(t0, b"".join(keep))]

    def feed(self, frame, now):
        """Add one frame; ``now`` is the unix time at the end of the frame."""
        loud = rms(frame) >= self.threshold
        if self._frames is None:
            if loud:
                self._loud += 1
                self._pre.append(frame)
                if self._loud >= self.start_frames:
                    self._frames = list(self._pre)
                    self._t0 = now - len(self._frames) * FRAME_MS / 1000
                    self._quiet = 0
                    self._pre = []
                    self._loud = 0
                return []
            self._loud = 0
            self._pre.append(frame)
            self._pre = self._pre[-self.preroll_frames:]
            return []
        self._frames.append(frame)
        self._quiet = 0 if loud else self._quiet + 1
        if self._quiet >= self.hang or len(self._frames) >= self.max_frames:
            return self._finish()
        return []

    def flush(self):
        if self._frames is not None:
            return self._finish()
        return []


class Control:
    """Pause switch and recording indicator, as plain files in one private directory."""

    def __init__(self, directory=DEFAULT_CONTROL_DIR):
        self.dir = directory
        os.makedirs(self.dir, mode=0o700, exist_ok=True)
        self._pause = os.path.join(self.dir, "paused")
        self._status = os.path.join(self.dir, "status.json")

    def paused(self):
        return os.path.exists(self._pause)

    def pause(self):
        with open(self._pause, "w") as f:
            f.write(str(int(time.time())))

    def resume(self):
        try:
            os.unlink(self._pause)
        except FileNotFoundError:
            pass

    def write_status(self, state, **extra):
        """``state`` is ``recording``, ``paused`` or ``stopped``. Written atomically."""
        data = {"state": state, "pid": os.getpid(), "updated": int(time.time()), **extra}
        tmp = self._status + ".tmp"
        with open(tmp, "w") as f:
            json.dump(data, f)
        os.replace(tmp, self._status)

    def read_status(self, max_age=15):
        """Return the status dict; a stale ``recording`` entry (crashed process) reads as stopped."""
        try:
            with open(self._status) as f:
                data = json.load(f)
        except (FileNotFoundError, ValueError):
            return {"state": "stopped"}
        if data.get("state") != "stopped" and time.time() - data.get("updated", 0) > max_age:
            data["state"] = "stopped"
            data["stale"] = True
        return data


def arecord_source(device=None):
    """Yield 30 ms frames from ``arecord`` (ALSA). Raises if arecord is missing."""
    exe = shutil.which("arecord")
    if not exe:
        raise RuntimeError("arecord not found; install alsa-utils or use --source stdin")
    cmd = [exe, "-q", "-f", "S16_LE", "-r", str(SAMPLE_RATE), "-c", "1", "-t", "raw"]
    if device:
        cmd += ["-D", device]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        yield from stream_frames(proc.stdout)
    finally:
        proc.terminate()
        proc.wait()


def stream_frames(fileobj):
    """Yield whole 30 ms frames from a binary stream of 16 kHz mono S16_LE audio."""
    while True:
        buf = fileobj.read(FRAME_BYTES)
        if not buf:
            return
        while len(buf) < FRAME_BYTES:
            more = fileobj.read(FRAME_BYTES - len(buf))
            if not more:
                return
            buf += more
        yield buf


def run_live(store, frames, transcribe, control, segmenter=None, speaker="unknown", clock=time.time,
             max_seconds=None, on_event=None, status_every=5.0):
    """Main loop. ``transcribe(pcm_bytes) -> [text, ...]``. Returns the number of stored segments.

    Stops when ``frames`` ends or ``max_seconds`` of audio were read (useful for tests).
    """
    seg = segmenter or Segmenter()
    emit = on_event or (lambda *a: None)
    stored = 0
    n = 0
    last_status = 0.0
    control.write_status("recording" if not control.paused() else "paused", stored=stored)
    try:
        for frame in frames:
            n += 1
            now = clock()
            if now - last_status >= status_every:
                control.write_status("paused" if control.paused() else "recording", stored=stored)
                last_status = now
            if control.paused():
                if seg.in_speech or seg._pre:
                    seg.reset()  # drop everything buffered, never process it
                continue
            for t0, pcm in seg.feed(frame, now):
                for text in transcribe(pcm):
                    text = text.strip()
                    if text:
                        store.add(t0, text, speaker=speaker, duration=len(pcm) / 2 / SAMPLE_RATE,
                                  source="live")
                        stored += 1
                        emit("stored", text)
            if max_seconds is not None and n * FRAME_MS / 1000 >= max_seconds:
                break
        if not control.paused():
            for t0, pcm in seg.flush():
                for text in transcribe(pcm):
                    if text.strip():
                        store.add(t0, text.strip(), speaker=speaker,
                                  duration=len(pcm) / 2 / SAMPLE_RATE, source="live")
                        stored += 1
    finally:
        control.write_status("stopped", stored=stored)
    return stored


def whisper_transcriber(model_size="tiny", language=None, device="cpu", compute_type="int8"):
    """Build a ``transcribe(pcm_bytes)`` function backed by faster-whisper (loaded once)."""
    try:
        import numpy as np
        from faster_whisper import WhisperModel
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("faster-whisper is not installed; use: pip install 'ambient-memory[audio]'") from e
    model = WhisperModel(model_size, device=device, compute_type=compute_type)

    def transcribe(pcm):
        samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        segments, _ = model.transcribe(samples, language=language, vad_filter=True)
        return [s.text for s in segments]

    return transcribe
