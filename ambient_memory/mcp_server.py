"""MCP server: lookup-only tools. Nothing is ever pushed into an agent's context;
the agent has to ask. Optional dependency: mcp (pip install 'ambient-memory[mcp]')."""
import os
import time
from datetime import datetime

from . import speakers
from .store import Store

DEFAULT_DB = os.path.expanduser("~/.local/share/ambient-memory/memory.db")


def _fmt(r):
    t = datetime.fromtimestamp(r["ts"]).strftime("%Y-%m-%d %H:%M:%S")
    return f"[{t}] {r['speaker']}: {r['text']}"


def search_text(store, query, speaker=None, since_minutes=None, limit=20):
    since = time.time() - since_minutes * 60 if since_minutes is not None else None
    rows = store.search(query, speaker, since=since, limit=min(max(int(limit), 1), 100))
    return "\n".join(_fmt(r) for r in rows) or "no matches"


def recent_text(store, minutes=10, speaker=None):
    rows = store.recent(minutes, speaker)
    return "\n".join(_fmt(r) for r in rows) or "nothing in that time range"


def who_text(store, query, since_minutes=None, per_speaker=3):
    since = time.time() - since_minutes * 60 if since_minutes is not None else None
    groups = store.who_said(query, since=since, per_speaker=min(max(int(per_speaker), 1), 10))
    return speakers.format_who(groups)


def speakers_text(store):
    """Names and activity only. Voice profiles (biometric data) are never returned."""
    rows = store.speakers()
    if not rows:
        return "no speakers yet"
    def day(ts):
        return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M")
    return "\n".join(f"{r['speaker']}: {r['segments']} segment{'s' if r['segments'] != 1 else ''}, "
                     f"{day(r['first_ts'])} to {day(r['last_ts'])}" for r in rows)


def build_server(db_path=None):
    from mcp.server.fastmcp import FastMCP
    path = db_path or os.environ.get("AMBIENT_MEMORY_DB", DEFAULT_DB)
    mcp = FastMCP("ambient-memory")

    @mcp.tool()
    def search_conversations(query: str, speaker: str = "", since_minutes: float = 0,
                             limit: int = 20) -> str:
        """Keyword search in past conversations (newest first). Optional speaker and
        look-back window in minutes (0 = no limit)."""
        with Store(path) as st:
            return search_text(st, query, speaker or None, since_minutes or None, limit)

    @mcp.tool()
    def recent_conversations(minutes: float = 10, speaker: str = "") -> str:
        """What was said in the last N minutes, oldest first."""
        with Store(path) as st:
            return recent_text(st, minutes, speaker or None)

    @mcp.tool()
    def who_said(query: str, since_minutes: float = 0, per_speaker: int = 3) -> str:
        """Who said it? Keyword matches grouped by speaker (most matches first), with a few
        of the newest snippets per speaker. since_minutes 0 = no limit."""
        with Store(path) as st:
            return who_text(st, query, since_minutes or None, per_speaker)

    @mcp.tool()
    def list_speakers() -> str:
        """Speakers found in the conversations: name, number of segments, first and last time."""
        with Store(path) as st:
            return speakers_text(st)

    return mcp


def main():
    build_server().run()


if __name__ == "__main__":
    main()
