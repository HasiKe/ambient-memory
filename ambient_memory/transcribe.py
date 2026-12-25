"""Transcribe an audio file into the store (optional dependency: faster-whisper)."""
import time


def transcribe_file(store, path, start=None, model_size="tiny", language=None,
                    speaker="unknown", device="cpu", compute_type="int8"):
    """Transcribe ``path`` locally and store one segment per recognised phrase.

    ``start`` is the unix time at which the recording began (default: now).
    Returns ``(segments_stored, audio_seconds, wall_seconds)``.
    """
    try:
        from faster_whisper import WhisperModel
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("faster-whisper is not installed; use: pip install 'ambient-memory[audio]'") from e
    start = time.time() if start is None else start
    t0 = time.time()
    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    segments, info = model.transcribe(path, language=language, vad_filter=True)
    n = 0
    for seg in segments:
        text = seg.text.strip()
        if text:
            store.add(start + seg.start, text, speaker=speaker,
                      duration=seg.end - seg.start, source=str(path))
            n += 1
    return n, float(info.duration), time.time() - t0
