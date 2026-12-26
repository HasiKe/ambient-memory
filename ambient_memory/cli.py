"""Command line interface: import a transcript, search it, show recent lines, forget."""
import argparse
import json
import os
import sys
import time
from datetime import datetime

from . import __version__, speakers as spk
from .store import Store

DEFAULT_DB = os.path.expanduser("~/.local/share/ambient-memory/memory.db")


def fmt(r):
    t = datetime.fromtimestamp(r["ts"]).strftime("%Y-%m-%d %H:%M:%S")
    return f"[{t}] {r['speaker']}: {r['text']}"


def import_json(store, path, start):
    """Import a transcript: ``[{"start": sec, "end": sec, "speaker": "A", "text": "..."}]``.

    ``start`` is the unix time that second 0 of the transcript corresponds to.
    The whole file is validated first, so a broken file imports nothing.
    """
    with open(path, encoding="utf-8") as f:
        items = json.load(f)
    if not isinstance(items, list):
        raise ValueError("the file must contain a JSON list of segments")
    rows = []
    for n, it in enumerate(items, 1):
        try:
            begin = float(it["start"])
            end = float(it.get("end", begin))
            text = str(it["text"])
            if not text.strip():
                raise ValueError("empty text")
            rows.append((start + begin, text, str(it.get("speaker", "unknown")), max(0.0, end - begin)))
        except (KeyError, TypeError, ValueError, AttributeError) as e:
            raise ValueError(f"segment {n}: need numeric 'start' and non-empty 'text' ({e})") from e
    source = os.path.basename(path)
    for ts, text, speaker, duration in rows:
        store.add(ts, text, speaker, duration, source)
    return len(rows)


def build_parser():
    p = argparse.ArgumentParser(prog="ambient-memory", description="Local, query-only conversation memory.")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument("--db", default=DEFAULT_DB, help="database file (default: %(default)s)")
    sub = p.add_subparsers(dest="cmd", required=True)

    i = sub.add_parser("import", help="import a transcript JSON file")
    i.add_argument("file")
    i.add_argument("--start", type=float, default=None, help="unix time of second 0 (default: now)")

    t = sub.add_parser("transcribe", help="transcribe an audio file locally (needs the [audio] extra)")
    t.add_argument("file")
    t.add_argument("--model", default="tiny", help="whisper model size (default: tiny)")
    t.add_argument("--language", default=None)
    t.add_argument("--speaker", default="unknown")
    t.add_argument("--start", type=float, default=None, help="unix time the recording began (default: now)")
    t.add_argument("--diarize", action="store_true",
                   help="label who speaks (needs the [speakers] extra and 'models fetch')")
    t.add_argument("--num-speakers", type=int, default=-1, help="number of speakers if known (default: detect)")
    t.add_argument("--threshold", type=float, default=spk.DEFAULT_THRESHOLD,
                   help="minimum voice match score to use a profile name (default: %(default)s)")
    t.add_argument("--margin", type=float, default=spk.DEFAULT_MARGIN,
                   help="required lead over the second-best profile (default: %(default)s)")
    s = sub.add_parser("search", help="keyword search")
    s.add_argument("query")
    s.add_argument("--speaker")
    s.add_argument("--since-minutes", type=float, help="only the last N minutes")
    s.add_argument("--limit", type=int, default=20)

    w = sub.add_parser("who", help="who said it: keyword matches grouped by speaker")
    w.add_argument("query")
    w.add_argument("--since-minutes", type=float)
    w.add_argument("--per-speaker", type=int, default=3)

    m = sub.add_parser("models", help="speaker models: list, fetch (the only command that uses the network)")
    m.add_argument("action", choices=["list", "fetch", "path"])

    e = sub.add_parser("enroll", help="create or extend a speaker profile from a short recording of that person")
    e.add_argument("name")
    e.add_argument("file", help="audio of only this person speaking, at least 3 seconds")
    e.add_argument("--consent", action="store_true",
                   help="confirm that this person agreed to have a voice profile stored (required)")
    e.add_argument("--add", action="store_true", help="add to an existing profile instead of replacing it")

    sp = sub.add_parser("speakers", help="profiles and speaker labels")
    spsub = sp.add_subparsers(dest="action", required=True)
    spsub.add_parser("list", help="profiles and the speakers found in the store")
    x = spsub.add_parser("rename", help="relabel stored segments, e.g. speaker_1 -> anna")
    x.add_argument("old"); x.add_argument("new")
    x = spsub.add_parser("remove", help="delete a voice profile (stored segments stay)")
    x.add_argument("name")
    x = spsub.add_parser("forget", help="delete all stored segments of one speaker")
    x.add_argument("name")

    d = sub.add_parser("diarize", help="show who speaks when in an audio file (nothing is stored)")
    d.add_argument("file")
    d.add_argument("--num-speakers", type=int, default=-1)
    d.add_argument("--threshold", type=float, default=spk.DEFAULT_THRESHOLD)
    d.add_argument("--margin", type=float, default=spk.DEFAULT_MARGIN)

    i = sub.add_parser("identify", help="score one recording against all profiles (nothing is stored)")
    i.add_argument("file")

    lv = sub.add_parser("live", help="live capture with VAD, pause switch and recording indicator")
    lv.add_argument("action", choices=["start", "pause", "resume", "status"])
    lv.add_argument("--control-dir", default=None, help="pause/status directory (default: next to the database)")
    lv.add_argument("--source", choices=["arecord", "stdin"], default="arecord",
                    help="arecord = ALSA microphone, stdin = raw 16 kHz mono S16_LE (default: %(default)s)")
    lv.add_argument("--device", default=None, help="ALSA device for arecord, e.g. plughw:0,0")
    lv.add_argument("--model", default="tiny")
    lv.add_argument("--language", default=None)
    lv.add_argument("--speaker", default="unknown")
    lv.add_argument("--threshold", type=float, default=500.0, help="VAD loudness gate, 0-32768 (default: %(default)s)")
    lv.add_argument("--max-seconds", type=float, default=None, help="stop after this much audio (tests)")

    r = sub.add_parser("recent", help="show the last N minutes")
    r.add_argument("--minutes", type=float, default=10)
    r.add_argument("--speaker")

    f = sub.add_parser("forget", help="delete stored segments")
    f.add_argument("--all", action="store_true", help="delete everything")
    f.add_argument("--last-minutes", type=float, help="delete the last N minutes")
    f.add_argument("--older-than-days", type=float, help="delete everything older than N days (retention)")
    f.add_argument("--profiles", action="store_true", help="with --all: also delete all voice profiles")
    return p


def cmd_models(action):
    from . import models
    if action == "path":
        print(models.models_dir())
    elif action == "list":
        print(f"models directory: {models.models_dir()}")
        for key, title, lic, ready in models.status():
            print(f"{key}: {'ready' if ready else 'missing'}  {title}  [{lic}]")
    else:
        for key in models.MODELS:
            path = models.fetch(key)
            print(f"{key}: ready at {path}  [{models.MODELS[key].license}]")
    return 0


def _speaker_models(**kw):
    from .speaker_audio import SpeakerModels
    return SpeakerModels(**kw)


def cmd_enroll(st, a):
    from . import speaker_audio as sa
    if not a.consent:
        print("error: a voice profile is biometric data; enrol only people who agreed, "
              "then repeat with --consent", file=sys.stderr)
        return 2
    sm = _speaker_models()
    emb = sa.enroll_embedding(sm, sa.load_audio(a.file))
    old = next((p for p in st.get_profiles() if p["name"] == a.name.strip()), None)
    if old and a.add:
        emb = spk.merge_profile(old["embedding"], old["samples"], emb)
        samples = old["samples"] + 1
    else:
        if old:
            print(f"replacing existing profile '{a.name.strip()}' (use --add to extend it)")
        emb, samples = spk.normalize(emb), 1
    st.put_profile(a.name, emb, samples, model=sm.model_name)
    print(f"profile '{a.name.strip()}' stored ({samples} sample{'s' if samples != 1 else ''})")
    return 0


def cmd_speakers(st, a):
    if a.action == "list":
        profiles = st.get_profiles(with_embedding=False)
        print("voice profiles:" if profiles else "voice profiles: none")
        for p in profiles:
            print(f"  {p['name']}  ({p['samples']} sample{'s' if p['samples'] != 1 else ''}, "
                  f"{datetime.fromtimestamp(p['updated']).strftime('%Y-%m-%d')})")
        found = st.speakers()
        print("speakers in the store:" if found else "speakers in the store: none")
        for r in found:
            print(f"  {r['speaker']}  {r['segments']} segment{'s' if r['segments'] != 1 else ''}")
    elif a.action == "rename":
        print(st.rename_speaker(a.old, a.new), "segments relabelled")
    elif a.action == "remove":
        n = st.delete_profile(a.name)
        print("profile deleted" if n else f"no profile named '{a.name}'")
        return 0 if n else 1
    elif a.action == "forget":
        print(st.forget_speaker(a.name), "deleted")
    return 0


def cmd_diarize(st, a):
    from . import speaker_audio as sa
    sm = _speaker_models(num_speakers=a.num_speakers)
    samples = sa.load_audio(a.file)
    named, info = sa.label_turns(sm, samples, sm.diarize(samples), st.get_profiles(), a.threshold, a.margin)
    for start, end, who in named:
        print(f"{start:7.2f} - {end:7.2f}  {who}")
    for who, i in info.items():
        tag = f"recognised, score {i['score']:.2f}" if i["known"] else f"unknown, best score {i['score']:.2f}"
        print(f"{who}: {i['seconds']:.1f}s of speech, {tag}")
    return 0


def cmd_identify(st, a):
    from . import speaker_audio as sa
    profiles = st.get_profiles()
    if not profiles:
        print("no voice profiles yet; create one with: ambient-memory enroll NAME FILE --consent")
        return 1
    sm = _speaker_models()
    emb = sm.embed(sa.load_audio(a.file))
    for score, name in sorted(((spk.cosine(emb, p["embedding"]), p["name"]) for p in profiles
                               if len(p["embedding"]) == len(emb)), reverse=True):
        print(f"{name}: {score:.2f}")
    return 0


def cmd_live(a):
    from . import live
    ctl = live.Control(a.control_dir or os.path.join(os.path.dirname(os.path.abspath(a.db)), "control"))
    if a.action == "pause":
        ctl.pause()
        print("paused: running capture discards audio from now on")
    elif a.action == "resume":
        ctl.resume()
        print("resumed")
    elif a.action == "status":
        s = ctl.read_status()
        state = "paused" if s["state"] != "stopped" and ctl.paused() else s["state"]
        print(f"state: {state}" + (f" (pid {s['pid']}, {s.get('stored', 0)} segments stored)"
                                    if s["state"] != "stopped" else ""))
        return 0 if state == "recording" else 1
    return 0


def run_live_cmd(st, a):
    from . import live
    ctl = live.Control(a.control_dir or os.path.join(os.path.dirname(os.path.abspath(a.db)), "control"))
    frames = live.stream_frames(sys.stdin.buffer) if a.source == "stdin" else live.arecord_source(a.device)
    transcribe = live.whisper_transcriber(a.model, a.language)
    print("RECORDING (local only). Pause: ambient-memory live pause. Stop: Ctrl+C.", file=sys.stderr)
    try:
        n = live.run_live(st, frames, transcribe, ctl, live.Segmenter(threshold=a.threshold),
                          speaker=a.speaker, max_seconds=a.max_seconds,
                          on_event=lambda kind, text: print(f"  {text}", file=sys.stderr))
    except KeyboardInterrupt:
        n = None
    print("stopped" + (f", {n} segments stored" if n is not None else ""), file=sys.stderr)
    return 0


def main(argv=None):
    a = build_parser().parse_args(argv)
    try:
        if a.cmd == "live" and a.action != "start":
            return cmd_live(a)
        with Store(a.db) as st:
            if a.cmd == "live":
                return run_live_cmd(st, a)
            if a.cmd == "import":
                n = import_json(st, a.file, a.start if a.start is not None else time.time())
                print(f"{n} segments imported")
            elif a.cmd == "transcribe":
                from .transcribe import transcribe_file
                n, dur, wall = transcribe_file(
                    st, a.file, a.start, a.model, a.language, a.speaker, diarize=a.diarize,
                    threshold=a.threshold, margin=a.margin, num_speakers=a.num_speakers)
                print(f"{n} segments stored ({dur:.1f}s audio in {wall:.1f}s)")
            elif a.cmd == "models":
                return cmd_models(a.action)
            elif a.cmd == "enroll":
                return cmd_enroll(st, a)
            elif a.cmd == "speakers":
                return cmd_speakers(st, a)
            elif a.cmd == "diarize":
                return cmd_diarize(st, a)
            elif a.cmd == "identify":
                return cmd_identify(st, a)
            elif a.cmd == "who":
                since = time.time() - a.since_minutes * 60 if a.since_minutes is not None else None
                print(spk.format_who(st.who_said(a.query, since=since, per_speaker=max(a.per_speaker, 1))))
            elif a.cmd == "search":
                since = time.time() - a.since_minutes * 60 if a.since_minutes is not None else None
                for row in st.search(a.query, a.speaker, since=since, limit=a.limit):
                    print(fmt(row))
            elif a.cmd == "recent":
                for row in st.recent(a.minutes, a.speaker):
                    print(fmt(row))
            elif a.cmd == "forget":
                if a.all:
                    print(st.forget(), "deleted")
                    if a.profiles:
                        gone = [p["name"] for p in st.get_profiles(with_embedding=False)]
                        for name in gone:
                            st.delete_profile(name)
                        print(len(gone), "voice profiles deleted")
                    elif st.get_profiles(with_embedding=False):
                        print("voice profiles were kept; add --profiles to delete them too")
                elif a.last_minutes is not None:
                    print(st.forget(since=time.time() - a.last_minutes * 60), "deleted")
                elif a.older_than_days is not None:
                    print(st.purge_older_than(a.older_than_days), "deleted")
                else:
                    print("forget needs --all, --last-minutes N or --older-than-days N", file=sys.stderr)
                    return 2
    except (OSError, ValueError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
