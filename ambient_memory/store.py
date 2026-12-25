"""SQLite + FTS5 store for transcript segments. Python standard library only."""
import os
import sqlite3
import time

SCHEMA = """
CREATE TABLE IF NOT EXISTS segments(
  id INTEGER PRIMARY KEY,
  ts REAL NOT NULL,          -- unix start time of the segment
  duration REAL NOT NULL DEFAULT 0,
  speaker TEXT NOT NULL DEFAULT 'unknown',
  text TEXT NOT NULL,
  source TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS segments_ts ON segments(ts);
CREATE VIRTUAL TABLE IF NOT EXISTS segments_fts USING fts5(
  text, content='segments', content_rowid='id', tokenize='unicode61 remove_diacritics 2');
CREATE TRIGGER IF NOT EXISTS seg_ai AFTER INSERT ON segments BEGIN
  INSERT INTO segments_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS seg_ad AFTER DELETE ON segments BEGIN
  INSERT INTO segments_fts(segments_fts, rowid, text) VALUES('delete', old.id, old.text);
END;
"""


class Store:
    """A single-file transcript store. Use ``Store()`` for an in-memory one (tests)."""

    def __init__(self, path=":memory:"):
        if path != ":memory:":
            _create_private(path)
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        try:
            self.db.executescript(SCHEMA)
        except sqlite3.OperationalError as e:  # e.g. SQLite built without FTS5
            self.db.close()
            raise RuntimeError(f"cannot initialise the store ({e}); SQLite with FTS5 is required") from e

    def close(self):
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def add(self, ts, text, speaker="unknown", duration=0.0, source=""):
        """Store one segment. ``ts`` is the unix start time (UTC seconds)."""
        if not str(text).strip():
            raise ValueError("text must not be empty")
        cur = self.db.execute(
            "INSERT INTO segments(ts,duration,speaker,text,source) VALUES(?,?,?,?,?)",
            (ts, duration, speaker, text, source))
        self.db.commit()
        return cur.lastrowid

    def search(self, query, speaker=None, since=None, until=None, limit=20):
        """Keyword search. Each word is quoted so user input cannot break FTS syntax."""
        words = [w.replace('"', "") for w in query.split()]
        words = [w for w in words if w]
        if not words:
            return []
        match = " ".join(f'"{w}"' for w in words)
        sql = ("SELECT s.* FROM segments_fts f JOIN segments s ON s.id=f.rowid "
               "WHERE segments_fts MATCH ?")
        args = [match]
        if speaker:
            sql += " AND s.speaker=?"; args.append(speaker)
        if since is not None:
            sql += " AND s.ts>=?"; args.append(since)
        if until is not None:
            sql += " AND s.ts<=?"; args.append(until)
        sql += " ORDER BY s.ts DESC LIMIT ?"; args.append(limit)
        return [dict(r) for r in self.db.execute(sql, args)]

    def recent(self, minutes=10, speaker=None, now=None, limit=200):
        now = time.time() if now is None else now
        sql = "SELECT * FROM segments WHERE ts>=? AND ts<=?"
        args = [now - minutes * 60, now]
        if speaker:
            sql += " AND speaker=?"; args.append(speaker)
        sql += " ORDER BY ts ASC LIMIT ?"; args.append(limit)
        return [dict(r) for r in self.db.execute(sql, args)]

    def forget(self, since=None, until=None):
        """Delete segments in a time range (both None = everything). Returns count."""
        sql, args = "DELETE FROM segments WHERE 1=1", []
        if since is not None:
            sql += " AND ts>=?"; args.append(since)
        if until is not None:
            sql += " AND ts<=?"; args.append(until)
        n = self.db.execute(sql, args).rowcount
        self.db.commit()
        return n

    def purge_older_than(self, days, now=None):
        now = time.time() if now is None else now
        return self.forget(until=now - days * 86400)


def _create_private(path):
    """Create the database file (and its directory) readable by the owner only.

    Transcripts are private by nature, so the file is never created world-readable.
    An existing file keeps whatever permissions its owner gave it.
    """
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, mode=0o700, exist_ok=True)
    if not os.path.exists(path):
        os.close(os.open(path, os.O_CREAT | os.O_WRONLY, 0o600))
