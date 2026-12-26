"""Audio side of speaker recognition: voice vectors and "who spoke when".

Needs the optional extra ``pip install 'ambient-memory[speakers]'`` (sherpa-onnx, numpy)
and the two models from ``ambient-memory models fetch``. Runs on the CPU, locally.
"""
import wave

from . import models, speakers

SAMPLE_RATE = 16000
MIN_ENROLL_SECONDS = 3.0
MAX_CLUSTER_SECONDS = 30.0   # how much of one speaker's speech is used for the match


def _need_sherpa():
    try:
        import sherpa_onnx
    except ImportError as e:
        raise RuntimeError(
            "sherpa-onnx is not installed; use: pip install 'ambient-memory[speakers]'") from e
    return sherpa_onnx


def load_audio(path):
    """Return 16 kHz mono float32 samples in [-1, 1].

    16-bit PCM WAV is read directly; any other format or rate goes through PyAV
    (installed with the ``audio`` extra)."""
    import numpy as np
    try:
        with wave.open(path, "rb") as w:
            ok = w.getsampwidth() == 2
            rate, channels, frames = w.getframerate(), w.getnchannels(), w.readframes(w.getnframes())
    except (wave.Error, EOFError):
        ok = False
    if ok:
        x = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
        if channels > 1:
            x = x.reshape(-1, channels).mean(axis=1)
        if rate != SAMPLE_RATE:
            n = max(int(len(x) * SAMPLE_RATE / rate), 1)
            x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
        return np.ascontiguousarray(x, dtype=np.float32)
    try:
        from faster_whisper.audio import decode_audio
    except ImportError as e:
        raise RuntimeError(
            f"cannot read {path}: not a 16-bit WAV and PyAV is missing "
            "(pip install 'ambient-memory[audio]')") from e
    return decode_audio(path, sampling_rate=SAMPLE_RATE)


class SpeakerModels:
    """Loads the embedding extractor and the diarizer once and reuses them."""

    def __init__(self, num_threads=2, threshold=0.5, num_speakers=-1, base=None):
        self.sherpa = _need_sherpa()
        self.embedding_model = models.require("embedding", base)
        self.segmentation_model = models.require("segmentation", base)
        self.num_threads = num_threads
        self.cluster_threshold = threshold
        self.num_speakers = num_speakers
        self._extractor = None
        self._diarizer = None

    @property
    def model_name(self):
        return "3dspeaker-eres2net-en-voxceleb-16k"

    def _ext(self):
        if self._extractor is None:
            s = self.sherpa
            self._extractor = s.SpeakerEmbeddingExtractor(s.SpeakerEmbeddingExtractorConfig(
                model=self.embedding_model, num_threads=self.num_threads))
        return self._extractor

    def embed(self, samples):
        """Voice vector (list of floats) for a stretch of speech."""
        ext = self._ext()
        stream = ext.create_stream()
        stream.accept_waveform(SAMPLE_RATE, samples)
        stream.input_finished()
        if not ext.is_ready(stream):
            raise ValueError("audio too short to describe a voice")
        return [float(v) for v in ext.compute(stream)]

    def diarize(self, samples):
        """Who spoke when, with anonymous cluster ids: ``[(start, end, cluster_id), ...]``."""
        if self._diarizer is None:
            s = self.sherpa
            cfg = s.OfflineSpeakerDiarizationConfig(
                segmentation=s.OfflineSpeakerSegmentationModelConfig(
                    pyannote=s.OfflineSpeakerSegmentationPyannoteModelConfig(model=self.segmentation_model),
                    num_threads=self.num_threads),
                embedding=s.SpeakerEmbeddingExtractorConfig(
                    model=self.embedding_model, num_threads=self.num_threads),
                clustering=s.FastClusteringConfig(
                    num_clusters=self.num_speakers, threshold=self.cluster_threshold),
                min_duration_on=0.3, min_duration_off=0.5)
            self._diarizer = s.OfflineSpeakerDiarization(cfg)
        result = self._diarizer.process(samples).sort_by_start_time()
        return [(float(r.start), float(r.end), int(r.speaker)) for r in result]


def enroll_embedding(sm, samples):
    """Voice vector for an enrolment recording. Rejects clips that are too short."""
    seconds = len(samples) / SAMPLE_RATE
    if seconds < MIN_ENROLL_SECONDS:
        raise ValueError(f"enrolment audio is {seconds:.1f}s long; need at least {MIN_ENROLL_SECONDS:.0f}s of speech")
    return sm.embed(samples)


def label_turns(sm, samples, turns, profiles, threshold=speakers.DEFAULT_THRESHOLD,
                margin=speakers.DEFAULT_MARGIN):
    """Name each diarized cluster: a profile name if the voice is recognised, else ``speaker_N``.

    Returns ``(named_turns, info)``: ``named_turns`` is ``[(start, end, name), ...]`` and ``info``
    maps each name to ``{"score": best_match_score, "known": bool, "seconds": speech_length}``.
    """
    import numpy as np
    by_cluster = {}
    for start, end, cid in turns:
        by_cluster.setdefault(cid, []).append((start, end))
    first_seen = sorted(by_cluster, key=lambda c: by_cluster[c][0][0])
    cluster_name, info = {}, {}
    taken = {p["name"] for p in profiles}
    for cid in first_seen:
        spans, got, parts = by_cluster[cid], 0.0, []
        for start, end in sorted(spans, key=lambda s: s[0] - s[1]):  # longest turns first
            if got >= MAX_CLUSTER_SECONDS:
                break
            parts.append(samples[int(start * SAMPLE_RATE):int(end * SAMPLE_RATE)])
            got += end - start
        name, score = None, 0.0
        if parts and profiles:
            try:
                emb = sm.embed(np.concatenate(parts))
                name, score, _ = speakers.match(emb, profiles, threshold, margin)
            except ValueError:
                pass  # too little speech to judge: stays anonymous
        cluster_name[cid] = name
        info[cid] = {"score": score, "seconds": sum(e - s for s, e in spans)}
    anon = speakers.anonymous_names([c for c in first_seen if cluster_name[c] is None], taken)
    final, result_info = {}, {}
    for cid in first_seen:
        name = cluster_name[cid] or anon[cid]
        # two clusters can match the same profile (one voice split in two): they share the name
        final[cid] = name
        prev = result_info.get(name)
        known = cluster_name[cid] is not None
        entry = {"score": info[cid]["score"], "known": known, "seconds": info[cid]["seconds"]}
        if prev:
            entry["seconds"] += prev["seconds"]
            entry["score"] = max(entry["score"], prev["score"])
        result_info[name] = entry
    named = [(s, e, final[c]) for s, e, c in turns]
    return named, result_info
