"""CLI: import a JSON transcript, search, recent, forget."""
import argparse, json, os, sys, time
from datetime import datetime
from .store import Store

DEFAULT_DB = os.path.expanduser("~/.local/share/ambient-memory/memory.db")


def fmt(r):
    t = datetime.fromtimestamp(r["ts"]).strftime("%Y-%m-%d %H:%M:%S")
    return f"[{t}] {r['speaker']}: {r['text']}"


def import_json(store, path, start):
    """Transcript JSON: [{"start": sec, "end": sec, "speaker": "A", "text": "..."}]"""
    with open(path, encoding="utf-8") as f:
        items = json.load(f)
    for it in items:
        store.add(start + float(it["start"]), it["text"], it.get("speaker", "unknown"),
                  float(it.get("end", it["start"])) - float(it["start"]), os.path.basename(path))
    return len(items)


def main(argv=None):
    p = argparse.ArgumentParser(prog="ambient-memory")
    p.add_argument("--db", default=DEFAULT_DB)
    sub = p.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("import"); i.add_argument("file"); i.add_argument("--start", type=float, default=None)
    s = sub.add_parser("search"); s.add_argument("query"); s.add_argument("--speaker"); s.add_argument("--limit", type=int, default=20)
    r = sub.add_parser("recent"); r.add_argument("--minutes", type=float, default=10); r.add_argument("--speaker")
    f = sub.add_parser("forget"); f.add_argument("--all", action="store_true"); f.add_argument("--last-minutes", type=float)
    a = p.parse_args(argv)
    if a.db != ":memory:":
        os.makedirs(os.path.dirname(a.db), exist_ok=True)
    st = Store(a.db)
    if a.cmd == "import":
        n = import_json(st, a.file, a.start if a.start is not None else time.time())
        print(f"{n} segments imported")
    elif a.cmd == "search":
        for r_ in st.search(a.query, a.speaker, limit=a.limit): print(fmt(r_))
    elif a.cmd == "recent":
        for r_ in st.recent(a.minutes, a.speaker): print(fmt(r_))
    elif a.cmd == "forget":
        if a.all: print(st.forget(), "deleted")
        elif a.last_minutes: print(st.forget(since=time.time() - a.last_minutes * 60), "deleted")
        else: print("use --all or --last-minutes N", file=sys.stderr); return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
