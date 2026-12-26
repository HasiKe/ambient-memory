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
  source TEXT NOT NULL DEFAULT '',
  speaker_score REAL          -- voice match score of the label, NULL when set by hand
);
CREATE INDEX IF NOT EXISTS segments_ts ON segments(ts);
CREATE TABLE IF NOT EXISTS speaker_profiles(
  name TEXT PRIMARY KEY,
  embedding BLOB NOT NULL,   -- float32 voice vector, never leaves this file
  dim INTEGER NOT NULL,
  samples INTEGER NOT NULL DEFAULT 1,
  model TEXT NOT NULL DEFAULT '',
  created REAL NOT NULL,
  updated REAL NOT NULL
);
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
            self._migrate()
        except sqlite3.OperationalError as e:  # e.g. SQLite built without FTS5
            self.db.close()
            raise RuntimeError(f"cannot initialise the store ({e}); SQLite with FTS5 is required") from e

    def _migrate(self):
        """Bring a database created by an older version up to date."""
        cols = {r["name"] for r in self.db.execute("PRAGMA table_info(segments)")}
        if "speaker_score" not in cols:
            self.db.execute("ALTER TABLE segments ADD COLUMN speaker_score REAL")
            self.db.commit()

    def close(self):
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def add(self, ts, text, speaker="unknown", duration=0.0, source="", speaker_score=None):
        """Store one segment. ``ts`` is the unix start time (UTC seconds)."""
        if not str(text).strip():
            raise ValueError("text must not be empty")
        cur = self.db.execute(
            "INSERT INTO segments(ts,duration,speaker,text,source,speaker_score) VALUES(?,?,?,?,?,?)",
            (ts, duration, speaker, text, source, speaker_score))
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

    def speakers(self):
        """Who appears in the store: name, number of segments, first and last time."""
        rows = self.db.execute(
            "SELECT speaker, COUNT(*) AS segments, MIN(ts) AS first_ts, MAX(ts) AS last_ts "
            "FROM segments GROUP BY speaker ORDER BY segments DESC, speaker")
        return [dict(r) for r in rows]

    def who_said(self, query, since=None, until=None, per_speaker=3, limit=100):
        """Group keyword matches by speaker: ``[{speaker, matches, examples}]``, most matches first.

        ``examples`` holds at most ``per_speaker`` newest hits, so the answer stays small.
        """
        by = {}
        for r in self.search(query, since=since, until=until, limit=limit):
            by.setdefault(r["speaker"], []).append(r)
        out = [{"speaker": sp, "matches": len(rows), "examples": rows[:per_speaker]}
               for sp, rows in by.items()]
        out.sort(key=lambda g: (-g["matches"], g["speaker"]))
        return out

    def rename_speaker(self, old, new):
        """Relabel stored segments, e.g. ``speaker_1`` -> ``anna``. Returns the count."""
        new = str(new).strip()
        if not new:
            raise ValueError("new speaker name must not be empty")
        n = self.db.execute("UPDATE segments SET speaker=? WHERE speaker=?", (new, old)).rowcount
        self.db.commit()
        return n

    def forget_speaker(self, name):
        """Delete every segment of one speaker. Returns the count."""
        n = self.db.execute("DELETE FROM segments WHERE speaker=?", (name,)).rowcount
        self.db.commit()
        return n

    def put_profile(self, name, embedding, samples=1, model="", now=None):
        """Insert or replace a speaker profile. ``embedding`` is a list of floats."""
        from array import array
        name = str(name).strip()
        if not name:
            raise ValueError("profile name must not be empty")
        now = time.time() if now is None else now
        blob = array("f", embedding).tobytes()
        self.db.execute(
            "INSERT INTO speaker_profiles(name,embedding,dim,samples,model,created,updated) "
            "VALUES(?,?,?,?,?,?,?) ON CONFLICT(name) DO UPDATE SET embedding=excluded.embedding, "
            "dim=excluded.dim, samples=excluded.samples, model=excluded.model, updated=excluded.updated",
            (name, blob, len(embedding), samples, model, now, now))
        self.db.commit()

    def get_profiles(self, with_embedding=True):
        """All profiles as dicts; ``embedding`` is a list of floats (omitted if not wanted)."""
        from array import array
        out = []
        for r in self.db.execute("SELECT * FROM speaker_profiles ORDER BY name"):
            d = dict(r)
            blob = d.pop("embedding")
            if with_embedding:
                a = array("f"); a.frombytes(blob); d["embedding"] = list(a)
            out.append(d)
        return out

    def delete_profile(self, name):
        n = self.db.execute("DELETE FROM speaker_profiles WHERE name=?", (name,)).rowcount
        self.db.commit()
        return n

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
