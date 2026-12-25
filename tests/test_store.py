import io, json, os, stat, tempfile, unittest
from contextlib import redirect_stderr, redirect_stdout
from ambient_memory.store import Store
from ambient_memory import cli


class T(unittest.TestCase):
    def setUp(self):
        self.s = Store()
        self.s.add(1000, "Wir treffen uns morgen um acht am Bahnhof", "A")
        self.s.add(1060, "Ich bringe den Laptop mit", "B")
        self.s.add(5000, "Das Wetter wird schlecht", "A")

    def test_search_and_filters(self):
        self.assertEqual(len(self.s.search("Bahnhof")), 1)
        self.assertEqual(len(self.s.search("laptop", speaker="B")), 1)
        self.assertEqual(self.s.search("laptop", speaker="A"), [])
        self.assertEqual(len(self.s.search("Bahnhof", since=2000)), 0)

    def test_diacritics_and_injection(self):
        self.s.add(6000, "Über Käse", "A")
        self.assertEqual(len(self.s.search("uber kase")), 1)
        self.assertEqual(self.s.search('" OR *'), [])  # no FTS syntax error

    def test_recent_and_forget(self):
        self.assertEqual(len(self.s.recent(minutes=2, now=1100)), 2)
        self.assertEqual(self.s.forget(until=2000), 2)
        self.assertEqual(self.s.search("Bahnhof"), [])  # FTS index cleaned too
        self.assertEqual(self.s.purge_older_than(1, now=10**9), 1)

    def test_cli_import(self):
        with tempfile.TemporaryDirectory() as d:
            j = os.path.join(d, "t.json")
            with open(j, "w") as f:
                json.dump([{"start": 0, "end": 2, "speaker": "A", "text": "Testsatz Kaffee"}], f)
            db = os.path.join(d, "m.db")
            self.assertEqual(cli.main(["--db", db, "import", j, "--start", "100"]), 0)
            with Store(db) as st:
                self.assertEqual(len(st.search("kaffee")), 1)

    def test_database_is_private(self):
        with tempfile.TemporaryDirectory() as d:
            db = os.path.join(d, "sub", "m.db")
            Store(db).close()
            self.assertEqual(stat.S_IMODE(os.stat(db).st_mode) & 0o077, 0)
            self.assertEqual(stat.S_IMODE(os.stat(os.path.dirname(db)).st_mode) & 0o077, 0)

    def test_empty_text_is_rejected(self):
        with self.assertRaises(ValueError):
            self.s.add(1, "   ")

    def test_broken_import_imports_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            j = os.path.join(d, "bad.json")
            with open(j, "w") as f:
                json.dump([{"start": 0, "text": "gut"}, {"start": "x", "text": "kaputt"}], f)
            db = os.path.join(d, "m.db")
            with redirect_stderr(io.StringIO()):
                self.assertEqual(cli.main(["--db", db, "import", j]), 1)
            with Store(db) as st:
                self.assertEqual(st.recent(minutes=10**7, now=10**10), [])

    def test_forget_requires_a_choice_and_accepts_zero(self):
        with tempfile.TemporaryDirectory() as d:
            db = os.path.join(d, "m.db")
            with redirect_stderr(io.StringIO()):
                self.assertEqual(cli.main(["--db", db, "forget"]), 2)
            with redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(["--db", db, "forget", "--last-minutes", "0"]), 0)

    def test_example_file_imports_and_is_searchable(self):
        example = os.path.join(os.path.dirname(__file__), "..", "examples", "meeting.json")
        with tempfile.TemporaryDirectory() as d:
            db = os.path.join(d, "m.db")
            with redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(["--db", db, "import", example, "--start", "1000"]), 0)
            with Store(db) as st:
                self.assertEqual(len(st.search("invoice")), 1)
                self.assertEqual(len(st.search("monday", speaker="speaker_1")), 1)


if __name__ == "__main__":
    unittest.main()
