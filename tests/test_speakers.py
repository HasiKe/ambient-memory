import math
import os
import random
import sqlite3
import stat
import tempfile
import unittest

from ambient_memory import speakers
from ambient_memory.store import Store


def voice(seed, dim=16):
    """A synthetic 'voice vector': random but fixed per seed."""
    r = random.Random(seed)
    return [r.uniform(-1, 1) for _ in range(dim)]


def near(vec, seed, noise=0.15):
    r = random.Random(seed)
    return [x + r.uniform(-noise, noise) for x in vec]


class MatchTests(unittest.TestCase):
    def setUp(self):
        self.profiles = [{"name": "anna", "embedding": voice(1)}, {"name": "ben", "embedding": voice(2)}]

    def test_cosine_basics(self):
        self.assertAlmostEqual(speakers.cosine([1, 0], [1, 0]), 1.0)
        self.assertAlmostEqual(speakers.cosine([1, 0], [0, 1]), 0.0)
        self.assertAlmostEqual(speakers.cosine([1, 0], [-1, 0]), -1.0)
        self.assertEqual(speakers.cosine([0, 0], [1, 1]), 0.0)

    def test_cosine_rejects_different_sizes(self):
        with self.assertRaises(ValueError):
            speakers.cosine([1, 2], [1, 2, 3])

    def test_recognises_known_voice(self):
        name, score, second = speakers.match(near(voice(1), 9), self.profiles)
        self.assertEqual(name, "anna")
        self.assertGreater(score, 0.9)
        self.assertLess(second, score)

    def test_unknown_voice_stays_anonymous(self):
        name, score, _ = speakers.match(voice(77), self.profiles)
        self.assertIsNone(name)

    def test_ambiguous_voice_is_not_pinned_on_someone(self):
        # exactly between two profiles: best score may be high, but the lead is too small
        a, b = speakers.normalize(voice(1)), speakers.normalize(voice(1)[:])
        profiles = [{"name": "x", "embedding": a}, {"name": "y", "embedding": near(a, 5, 0.01)}]
        name, score, second = speakers.match(a, profiles, threshold=0.5, margin=0.08)
        self.assertIsNone(name)
        self.assertGreater(score, 0.9)
        self.assertGreater(second, 0.9)

    def test_threshold_applies(self):
        name, _, _ = speakers.match(near(voice(1), 9), self.profiles, threshold=1.01)
        self.assertIsNone(name)

    def test_no_profiles_and_foreign_dimension(self):
        self.assertEqual(speakers.match(voice(1), []), (None, 0.0, 0.0))
        other = [{"name": "old", "embedding": voice(1, dim=8)}]  # profile from another model
        self.assertEqual(speakers.match(voice(1), other), (None, 0.0, 0.0))

    def test_merge_profile_is_a_running_mean(self):
        a, b = speakers.normalize(voice(1)), speakers.normalize(voice(2))
        m = speakers.merge_profile(a, 1, b)
        self.assertAlmostEqual(math.sqrt(sum(x * x for x in m)), 1.0)
        self.assertAlmostEqual(speakers.cosine(m, a), speakers.cosine(m, b), places=6)
        m3 = speakers.merge_profile(m, 2, a)  # a counts twice now
        self.assertGreater(speakers.cosine(m3, a), speakers.cosine(m3, b))

    def test_normalize_rejects_zero(self):
        with self.assertRaises(ValueError):
            speakers.normalize([0, 0])


class AssignTests(unittest.TestCase):
    def test_largest_overlap_wins(self):
        turns = [(0, 5, "anna"), (5, 10, "ben")]
        got = speakers.assign_speakers([(0.5, 4.5), (4.0, 8.0), (6, 9)], turns)
        self.assertEqual(got, ["anna", "ben", "ben"])

    def test_no_overlap_gives_none(self):
        self.assertEqual(speakers.assign_speakers([(20, 22)], [(0, 5, "anna")]), [None])

    def test_split_turns_of_one_speaker_add_up(self):
        turns = [(0, 2, "a"), (2.5, 4, "b"), (4.5, 6, "a")]
        self.assertEqual(speakers.assign_speakers([(0, 6)], turns), ["a"])

    def test_anonymous_names_in_order_and_skip_taken(self):
        self.assertEqual(speakers.anonymous_names([7, 3, 7]), {7: "speaker_1", 3: "speaker_2"})
        self.assertEqual(speakers.anonymous_names([0, 1], taken={"speaker_1"}),
                         {0: "speaker_2", 1: "speaker_3"})


class StoreSpeakerTests(unittest.TestCase):
    def setUp(self):
        self.st = Store()
        self.st.add(1000, "We should pay the invoice on Monday", "anna", speaker_score=0.8)
        self.st.add(1100, "The invoice is already paid", "ben")
        self.st.add(1200, "Another invoice question", "anna")
        self.st.add(1300, "Nothing about money", "speaker_1")

    def test_speakers_summary(self):
        rows = {r["speaker"]: r for r in self.st.speakers()}
        self.assertEqual(rows["anna"]["segments"], 2)
        self.assertEqual(rows["anna"]["first_ts"], 1000)
        self.assertEqual(rows["anna"]["last_ts"], 1200)
        self.assertEqual(self.st.speakers()[0]["speaker"], "anna")

    def test_who_said_groups_and_limits(self):
        groups = self.st.who_said("invoice", per_speaker=1)
        self.assertEqual([g["speaker"] for g in groups], ["anna", "ben"])
        self.assertEqual(groups[0]["matches"], 2)
        self.assertEqual(len(groups[0]["examples"]), 1)
        self.assertEqual(groups[0]["examples"][0]["ts"], 1200)  # newest first
        self.assertEqual(self.st.who_said("banana"), [])

    def test_score_is_kept(self):
        row = self.st.search("Monday")[0]
        self.assertEqual(row["speaker_score"], 0.8)
        self.assertIsNone(self.st.search("paid")[0]["speaker_score"])

    def test_rename_and_forget_speaker(self):
        self.assertEqual(self.st.rename_speaker("speaker_1", "carl"), 1)
        self.assertEqual(len(self.st.search("money", speaker="carl")), 1)
        with self.assertRaises(ValueError):
            self.st.rename_speaker("carl", "  ")
        self.assertEqual(self.st.forget_speaker("anna"), 2)
        self.assertEqual(self.st.search("Monday"), [])  # search index cleaned as well

    def test_format_who(self):
        text = speakers.format_who(self.st.who_said("invoice"))
        self.assertIn("anna: 2 matches", text)
        self.assertIn("ben: 1 match\n", text)
        self.assertEqual(speakers.format_who([]), "no matches")


class ProfileStoreTests(unittest.TestCase):
    def test_roundtrip_replace_and_delete(self):
        st = Store()
        st.put_profile("anna", [0.5, 0.25, -1.0], samples=1, model="m1", now=10)
        st.put_profile("anna", [1.0, 2.0, 3.0], samples=2, model="m1", now=20)
        (p,) = st.get_profiles()
        self.assertEqual(p["embedding"], [1.0, 2.0, 3.0])
        self.assertEqual((p["samples"], p["dim"], p["created"], p["updated"]), (2, 3, 10, 20))
        self.assertNotIn("embedding", st.get_profiles(with_embedding=False)[0])
        self.assertEqual(st.delete_profile("anna"), 1)
        self.assertEqual(st.delete_profile("anna"), 0)

    def test_empty_name_rejected(self):
        with self.assertRaises(ValueError):
            Store().put_profile("  ", [1.0])

    def test_profiles_survive_forgetting_segments(self):
        st = Store()
        st.add(1, "hello there", "anna")
        st.put_profile("anna", [1.0, 0.0])
        st.forget()
        self.assertEqual(len(st.get_profiles()), 1)

    def test_database_with_profiles_is_private(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "sub", "m.db")
            with Store(path) as st:
                st.put_profile("anna", [1.0, 0.0])
            self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(os.stat(os.path.dirname(path)).st_mode), 0o700)


class MigrationTests(unittest.TestCase):
    def test_old_database_gets_the_new_column(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "old.db")
            db = sqlite3.connect(path)
            db.executescript("""
                CREATE TABLE segments(id INTEGER PRIMARY KEY, ts REAL NOT NULL, duration REAL NOT NULL DEFAULT 0,
                  speaker TEXT NOT NULL DEFAULT 'unknown', text TEXT NOT NULL, source TEXT NOT NULL DEFAULT '');
                CREATE VIRTUAL TABLE segments_fts USING fts5(
                  text, content='segments', content_rowid='id', tokenize='unicode61 remove_diacritics 2');
                CREATE TRIGGER seg_ai AFTER INSERT ON segments BEGIN
                  INSERT INTO segments_fts(rowid, text) VALUES (new.id, new.text);
                END;
                INSERT INTO segments(ts,text,speaker) VALUES(5,'old line about tea','anna');
            """)
            db.commit(); db.close()
            with Store(path) as st:
                self.assertIsNone(st.search("tea")[0]["speaker_score"])
                st.add(6, "new line", "ben", speaker_score=0.9)
                self.assertEqual(st.search("new")[0]["speaker_score"], 0.9)


if __name__ == "__main__":
    unittest.main()
