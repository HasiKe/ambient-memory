"""Command line interface: import a transcript, search it, show recent lines, forget."""
import argparse
import json
import os
import sys
import time
from datetime import datetime

from . import __version__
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
    s = sub.add_parser("search", help="keyword search")
    s.add_argument("query")
    s.add_argument("--speaker")
    s.add_argument("--since-minutes", type=float, help="only the last N minutes")
    s.add_argument("--limit", type=int, default=20)

    r = sub.add_parser("recent", help="show the last N minutes")
    r.add_argument("--minutes", type=float, default=10)
    r.add_argument("--speaker")

    f = sub.add_parser("forget", help="delete stored segments")
    f.add_argument("--all", action="store_true", help="delete everything")
    f.add_argument("--last-minutes", type=float, help="delete the last N minutes")
    f.add_argument("--older-than-days", type=float, help="delete everything older than N days (retention)")
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    try:
        with Store(a.db) as st:
            if a.cmd == "import":
                n = import_json(st, a.file, a.start if a.start is not None else time.time())
                print(f"{n} segments imported")
            elif a.cmd == "transcribe":
                from .transcribe import transcribe_file
                n, dur, wall = transcribe_file(st, a.file, a.start, a.model, a.language, a.speaker)
                print(f"{n} segments stored ({dur:.1f}s audio in {wall:.1f}s)")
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
