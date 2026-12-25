import time
import unittest

from ambient_memory.mcp_server import recent_text, search_text
from ambient_memory.store import Store


class McpTextTests(unittest.TestCase):
    def setUp(self):
        self.st = Store()
        now = time.time()
        self.st.add(now - 120, "Der Termin ist am Freitag", speaker="anna")
        self.st.add(now - 60, "Ich bringe den Kuchen mit", speaker="ben")

    def test_search_hit_and_miss(self):
        self.assertIn("Freitag", search_text(self.st, "Termin"))
        self.assertEqual(search_text(self.st, "Banane"), "no matches")

    def test_search_speaker_filter(self):
        self.assertEqual(search_text(self.st, "Kuchen", speaker="anna"), "no matches")

    def test_recent_order(self):
        out = recent_text(self.st, 10).splitlines()
        self.assertIn("anna", out[0]); self.assertIn("ben", out[1])

    def test_limit_is_clamped(self):
        self.assertIn("Kuchen", search_text(self.st, "Kuchen", limit=-5))


if __name__ == "__main__":
    unittest.main()
