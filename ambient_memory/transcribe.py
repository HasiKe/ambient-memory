"""Transcribe an audio file into the store (optional dependency: faster-whisper).

With ``diarize=True`` the speech is also split by speaker (optional extra ``speakers``):
people with an enrolled voice profile get their name, everyone else ``speaker_1``,
``speaker_2``, ... for this recording.
"""
import time

from . import speakers


def transcribe_file(store, path, start=None, model_size="tiny", language=None,
                    speaker="unknown", device="cpu", compute_type="int8", diarize=False,
                    speaker_models=None, threshold=speakers.DEFAULT_THRESHOLD,
                    margin=speakers.DEFAULT_MARGIN, num_speakers=-1):
    """Transcribe ``path`` locally and store one segment per recognised phrase.

    ``start`` is the unix time at which the recording began (default: now).
    Returns ``(segments_stored, audio_seconds, wall_seconds)``.
    With ``diarize``, ``speaker`` is ignored and each segment gets the speaker whose turn
    overlaps it most; ``speaker_models`` may pass an already loaded ``SpeakerModels``.
    """
    try:
        from faster_whisper import WhisperModel
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("faster-whisper is not installed; use: pip install 'ambient-memory[audio]'") from e
    start = time.time() if start is None else start
    t0 = time.time()
    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    segments, info = model.transcribe(path, language=language, vad_filter=True)
    items = [(s.start, s.end, s.text.strip()) for s in segments]
    items = [it for it in items if it[2]]
    labels = [(speaker, None)] * len(items)
    if diarize and items:
        labels = label_segments(path, [(a, b) for a, b, _ in items], store, speaker_models,
                                threshold, margin, num_speakers, fallback=speaker)
    for (s_start, s_end, text), (who, score) in zip(items, labels):
        store.add(start + s_start, text, speaker=who, duration=s_end - s_start,
                  source=str(path), speaker_score=score)
    return len(items), float(info.duration), time.time() - t0


def label_segments(path, spans, store, speaker_models=None, threshold=speakers.DEFAULT_THRESHOLD,
                   margin=speakers.DEFAULT_MARGIN, num_speakers=-1, fallback="unknown"):
    """Speaker label and match score for each ``(start, end)`` span of an audio file."""
    from . import speaker_audio
    sm = speaker_models or speaker_audio.SpeakerModels(num_speakers=num_speakers)
    samples = speaker_audio.load_audio(path)
    turns = sm.diarize(samples)
    named, info = speaker_audio.label_turns(sm, samples, turns, store.get_profiles(), threshold, margin)
    who = speakers.assign_speakers(spans, named)
    out = []
    for w in who:
        if w is None:
            out.append((fallback, None))
        else:
            out.append((w, round(info[w]["score"], 3) if info[w]["known"] else None))
    return out
