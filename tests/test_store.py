import json, os, tempfile, unittest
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
            json.dump([{"start": 0, "end": 2, "speaker": "A", "text": "Testsatz Kaffee"}], open(j, "w"))
            db = os.path.join(d, "m.db")
            self.assertEqual(cli.main(["--db", db, "import", j, "--start", "100"]), 0)
            self.assertEqual(len(Store(db).search("kaffee")), 1)


if __name__ == "__main__":
    unittest.main()
