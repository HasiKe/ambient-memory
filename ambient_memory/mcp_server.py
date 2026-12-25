"""MCP server: lookup-only tools. Nothing is ever pushed into an agent's context;
the agent has to ask. Optional dependency: mcp (pip install 'ambient-memory[mcp]')."""
import os
import time
from datetime import datetime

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

    return mcp


def main():
    build_server().run()


if __name__ == "__main__":
    main()
