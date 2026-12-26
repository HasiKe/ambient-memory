"""End to end with real models and synthetic speech. Skipped unless everything is available:

* the ``speakers`` extra (sherpa-onnx, numpy) and the models from ``ambient-memory models fetch``
* AMBIENT_MEMORY_TEST_AUDIO pointing at the output of tools/make_test_audio.py
"""
import json
import os
import unittest

from ambient_memory import models, speakers

AUDIO = os.environ.get("AMBIENT_MEMORY_TEST_AUDIO", "")
try:
    import numpy  # noqa: F401
    import sherpa_onnx  # noqa: F401
    HAVE = (models.is_ready("embedding") and models.is_ready("segmentation")
            and os.path.exists(os.path.join(AUDIO, "conv.wav")))
except ImportError:
    HAVE = False


@unittest.skipUnless(HAVE, "needs sherpa-onnx, fetched models and AMBIENT_MEMORY_TEST_AUDIO")
class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from ambient_memory import speaker_audio as sa
        cls.sa = sa
        cls.sm = sa.SpeakerModels()
        cls.conv = sa.load_audio(os.path.join(AUDIO, "conv.wav"))
        with open(os.path.join(AUDIO, "truth.json"), encoding="utf-8") as f:
            cls.truth = json.load(f)
        cls.emb = {n: sa.enroll_embedding(cls.sm, sa.load_audio(os.path.join(AUDIO, f"enroll_{n}.wav")))
                   for n in ("anna", "ben", "carl")}

    def profiles(self, *names):
        return [{"name": n, "embedding": speakers.normalize(self.emb[n])} for n in names]

    def labels(self, profiles):
        named, info = self.sa.label_turns(self.sm, self.conv, self.sm.diarize(self.conv), profiles)
        got = speakers.assign_speakers([(t["start"], t["end"]) for t in self.truth], named)
        return got, info

    def test_voices_are_told_apart(self):
        a, b, c = (self.emb[n] for n in ("anna", "ben", "carl"))
        self.assertGreater(speakers.cosine(a, a), 0.99)
        self.assertLess(speakers.cosine(a, b), 0.4)
        self.assertLess(speakers.cosine(a, c), 0.4)
        self.assertLess(speakers.cosine(b, c), 0.4)

    def test_everyone_enrolled_gets_their_name(self):
        got, info = self.labels(self.profiles("anna", "ben", "carl"))
        self.assertEqual(got, [t["speaker"] for t in self.truth])
        self.assertTrue(all(i["known"] for i in info.values()))

    def test_unenrolled_voice_stays_anonymous(self):
        got, info = self.labels(self.profiles("anna", "ben"))
        self.assertEqual(got[:4], ["anna", "ben", "anna", "ben"])
        self.assertEqual(got[4], "speaker_1")
        self.assertEqual(got[5], "anna")
        self.assertFalse(info["speaker_1"]["known"])

    def test_no_profiles_gives_three_anonymous_speakers(self):
        got, _ = self.labels([])
        self.assertEqual(len(set(got)), 3)
        self.assertEqual(got[0], got[2])
        self.assertEqual(got[1], got[3])
        self.assertTrue(all(g.startswith("speaker_") for g in got))


if __name__ == "__main__":
    unittest.main()
