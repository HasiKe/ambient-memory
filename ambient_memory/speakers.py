"""Speaker logic that needs no audio libraries: voice-profile matching and labelling.

A *profile* is the average voice vector (embedding) of a person who agreed to be
recognised. An embedding is a list of floats produced by a speaker model (see
``speaker_audio``). Everything here works on plain lists, standard library only,
so it can be tested without any model.
"""
import math
from datetime import datetime

# Scores are cosine similarities. The defaults were tuned on a handful of synthetic
# voices with the 3D-Speaker ERes2Net model and are NOT a validated operating point:
# same voice scored 0.7 to 0.85, clearly different voices below 0.25, but two
# similar-sounding voices reached 0.5 to 0.65. Check them with your own voice.
DEFAULT_THRESHOLD = 0.55
DEFAULT_MARGIN = 0.08


def normalize(v):
    n = math.sqrt(sum(x * x for x in v))
    if n == 0:
        raise ValueError("cannot normalise an all-zero voice vector")
    return [x / n for x in v]


def cosine(a, b):
    if len(a) != len(b):
        raise ValueError(f"voice vectors differ in size ({len(a)} vs {len(b)}): different model?")
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0 or nb == 0:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


def merge_profile(old, old_samples, new):
    """Fold a new sample into an existing profile (running mean of unit vectors)."""
    old_n, new_n = normalize(old), normalize(new)
    k = max(int(old_samples), 1)
    return normalize([(o * k + n) / (k + 1) for o, n in zip(old_n, new_n)])


def match(embedding, profiles, threshold=DEFAULT_THRESHOLD, margin=DEFAULT_MARGIN):
    """Who does this voice belong to? Returns ``(name_or_None, best_score, runner_up_score)``.

    A name is only returned if the best score reaches ``threshold`` AND beats the
    runner-up by ``margin``; an unclear voice stays anonymous rather than being
    pinned on the wrong person. Profiles of another vector size are skipped.
    """
    scored = []
    for p in profiles:
        vec = p["embedding"]
        if len(vec) == len(embedding):
            scored.append((cosine(embedding, vec), p["name"]))
    if not scored:
        return None, 0.0, 0.0
    scored.sort(reverse=True)
    best, name = scored[0]
    second = scored[1][0] if len(scored) > 1 else -1.0
    if best >= threshold and best - second >= margin:
        return name, best, max(second, 0.0)
    return None, best, max(second, 0.0)


def assign_speakers(segments, turns, min_overlap=0.0):
    """Give each transcript segment the speaker whose turn overlaps it most.

    ``segments``: ``[(start, end), ...]`` in seconds; ``turns``: ``[(start, end, speaker), ...]``.
    Returns one ``speaker`` (or ``None`` when nothing overlaps) per segment, in order.
    A segment that spans two speakers gets the one with the larger share; it is not split.
    """
    out = []
    for s_start, s_end in segments:
        share = {}
        for t_start, t_end, who in turns:
            ov = min(s_end, t_end) - max(s_start, t_start)
            if ov > min_overlap:
                share[who] = share.get(who, 0.0) + ov
        out.append(max(share, key=lambda w: (share[w], str(w))) if share else None)
    return out


def anonymous_names(order, taken=()):
    """Names for unrecognised voices: ``speaker_1``, ``speaker_2``, ... in order of first appearance.

    ``order`` is a list of cluster ids; ids that already got a real name are not passed in.
    Names in ``taken`` (e.g. a profile literally called ``speaker_1``) are skipped.
    """
    names, n = {}, 0
    taken = set(taken)
    for cid in order:
        if cid in names:
            continue
        n += 1
        while f"speaker_{n}" in taken:
            n += 1
        names[cid] = f"speaker_{n}"
    return names


def format_who(groups):
    """Text for "who said it": one block per speaker, most matches first."""
    if not groups:
        return "no matches"
    lines = []
    for g in groups:
        n = g["matches"]
        lines.append(f"{g['speaker']}: {n} match{'es' if n != 1 else ''}")
        for r in g["examples"]:
            when = datetime.fromtimestamp(r["ts"]).strftime("%Y-%m-%d %H:%M:%S")
            lines.append(f"  [{when}] {r['text']}")
    return "\n".join(lines)
