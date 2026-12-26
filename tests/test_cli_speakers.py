import io
import os
import tempfile
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

from ambient_memory import cli, speaker_audio, speakers
from ambient_memory.mcp_server import speakers_text, who_text
from ambient_memory.store import Store

try:
    import numpy as np
except ImportError:  # the core is standard library only
    np = None

VOICES = {"anna": [1.0, 0.1, 0.0, 0.0], "ben": [0.0, 1.0, 0.1, 0.0], "carl": [0.0, 0.0, 1.0, 0.1]}


class FakeModels:
    """Stands in for SpeakerModels: a chunk of audio filled with value v 'sounds like' voice v."""
    model_name = "fake"

    def embed(self, samples):
        if len(samples) < 8:
            raise ValueError("audio too short to describe a voice")
        key = {1: "anna", 2: "ben", 3: "carl"}[int(round(float(np.mean(samples)) * 10))]
        return list(VOICES[key])


def run(db, *argv):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = cli.main(["--db", db, *argv])
    return rc, out.getvalue(), err.getvalue()


class CliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = os.path.join(self.tmp.name, "m.db")
        self.sec4 = [0.0] * (16000 * 4)

    def enroll(self, name, *extra):
        with mock.patch.object(cli, "_speaker_models", return_value=mock.Mock(
                model_name="fake", embed=lambda s: list(VOICES[name]))), \
             mock.patch.object(speaker_audio, "load_audio", return_value=self.sec4):
            return run(self.db, "enroll", name, "x.wav", *extra)

    def test_enroll_needs_consent_and_stores_nothing_without_it(self):
        rc, _, err = self.enroll("anna")
        self.assertEqual(rc, 2)
        self.assertIn("--consent", err)
        with Store(self.db) as st:
            self.assertEqual(st.get_profiles(), [])

    def test_enroll_then_add_then_replace(self):
        self.assertEqual(self.enroll("anna", "--consent")[0], 0)
        with Store(self.db) as st:
            (p,) = st.get_profiles()
            self.assertEqual((p["name"], p["samples"], p["model"]), ("anna", 1, "fake"))
        rc, out, _ = self.enroll("anna", "--consent", "--add")
        self.assertIn("2 samples", out)
        rc, out, _ = self.enroll("anna", "--consent")
        self.assertIn("replacing", out)
        self.assertIn("1 sample)", out)

    def test_short_enrolment_audio_is_rejected(self):
        with mock.patch.object(cli, "_speaker_models", return_value=mock.Mock()), \
             mock.patch.object(speaker_audio, "load_audio", return_value=[0.0] * 16000):
            rc, _, err = run(self.db, "enroll", "anna", "x.wav", "--consent")
        self.assertEqual(rc, 1)
        self.assertIn("at least 3s", err)

    def test_speakers_list_rename_remove_forget(self):
        self.enroll("anna", "--consent")
        with Store(self.db) as st:
            st.add(1000, "tea at five", "speaker_1")
            st.add(1010, "coffee at six", "speaker_2")
        self.assertIn("anna", run(self.db, "speakers", "list")[1])
        self.assertIn("speaker_1  1 segment", run(self.db, "speakers", "list")[1])
        self.assertIn("1 segments relabelled", run(self.db, "speakers", "rename", "speaker_1", "anna")[1])
        self.assertIn("anna: 1 match", run(self.db, "who", "tea")[1])
        self.assertIn("1 deleted", run(self.db, "speakers", "forget", "speaker_2")[1])
        self.assertEqual(run(self.db, "search", "coffee")[1], "")
        self.assertEqual(run(self.db, "speakers", "remove", "anna")[0], 0)
        self.assertEqual(run(self.db, "speakers", "remove", "anna")[0], 1)

    def test_forget_all_keeps_profiles_unless_asked(self):
        self.enroll("anna", "--consent")
        with Store(self.db) as st:
            st.add(1000, "tea at five", "anna")
        rc, out, _ = run(self.db, "forget", "--all")
        self.assertIn("kept", out)
        with Store(self.db) as st:
            self.assertEqual(len(st.get_profiles()), 1)
        rc, out, _ = run(self.db, "forget", "--all", "--profiles")
        self.assertIn("1 voice profiles deleted", out)
        with Store(self.db) as st:
            self.assertEqual(st.get_profiles(), [])

    def test_who_with_no_hit(self):
        self.assertEqual(run(self.db, "who", "nothing")[1].strip(), "no matches")

    def test_models_path_and_list_do_not_need_the_network(self):
        with mock.patch.dict(os.environ, {"AMBIENT_MEMORY_MODELS": self.tmp.name}):
            self.assertEqual(run(self.db, "models", "path")[1].strip(), self.tmp.name)
            out = run(self.db, "models", "list")[1]
        self.assertIn("segmentation: missing", out)
        self.assertIn("embedding: missing", out)


class McpTextTests(unittest.TestCase):
    def test_who_and_speakers_text_never_contain_voice_data(self):
        st = Store()
        now = time.time()
        st.add(now - 120, "The invoice arrived", "anna")
        st.add(now - 60, "I paid the invoice", "ben")
        st.put_profile("anna", [0.123456, 0.654321])
        out = who_text(st, "invoice")
        self.assertIn("anna: 1 match", out)
        self.assertIn("ben: 1 match", out)
        self.assertEqual(who_text(st, "banana"), "no matches")
        self.assertEqual(who_text(st, "invoice", since_minutes=1.5).count("match"), 1)
        sp = speakers_text(st)
        self.assertIn("anna: 1 segments", sp)
        self.assertNotIn("0.1234", sp + out)
        self.assertEqual(speakers_text(Store()), "no speakers yet")


@unittest.skipIf(np is None, "numpy not installed")
class LabelTurnsTests(unittest.TestCase):
    def audio(self, *chunks):
        """Synthetic 'recording': one second per chunk, filled with the chunk's voice value."""
        return np.concatenate([np.full(16000, v / 10.0, dtype=np.float32) for v in chunks])

    def setUp(self):
        self.profiles = [{"name": n, "embedding": v} for n, v in VOICES.items() if n != "carl"]

    def test_known_and_unknown_voices(self):
        samples = self.audio(1, 2, 3, 1)
        turns = [(0, 1, 5), (1, 2, 8), (2, 3, 2), (3, 4, 5)]  # cluster ids are arbitrary
        named, info = speaker_audio.label_turns(FakeModels(), samples, turns, self.profiles)
        self.assertEqual([n for _, _, n in named], ["anna", "ben", "speaker_1", "anna"])
        self.assertTrue(info["anna"]["known"])
        self.assertFalse(info["speaker_1"]["known"])
        self.assertEqual(info["anna"]["seconds"], 2.0)

    def test_without_profiles_everyone_is_anonymous_in_order_of_appearance(self):
        samples = self.audio(2, 1, 2)
        named, _ = speaker_audio.label_turns(FakeModels(), samples, [(0, 1, 7), (1, 2, 3), (2, 3, 7)], [])
        self.assertEqual([n for _, _, n in named], ["speaker_1", "speaker_2", "speaker_1"])

    def test_anonymous_name_does_not_collide_with_a_profile(self):
        profiles = [{"name": "speaker_1", "embedding": [0.0, 0.0, 0.0, 1.0]}]
        named, _ = speaker_audio.label_turns(FakeModels(), self.audio(2), [(0, 1, 0)], profiles)
        self.assertEqual(named[0][2], "speaker_2")

    def test_too_little_speech_stays_anonymous(self):
        samples = np.full(4, 0.1, dtype=np.float32)
        named, info = speaker_audio.label_turns(FakeModels(), samples, [(0, 4 / 16000, 0)], self.profiles)
        self.assertEqual(named[0][2], "speaker_1")

    def test_one_voice_split_in_two_clusters_shares_the_name(self):
        samples = self.audio(1, 1)
        named, info = speaker_audio.label_turns(FakeModels(), samples, [(0, 1, 0), (1, 2, 1)], self.profiles)
        self.assertEqual({n for _, _, n in named}, {"anna"})
        self.assertEqual(info["anna"]["seconds"], 2.0)


class AudioLoaderTests(unittest.TestCase):
    @unittest.skipIf(np is None, "numpy not installed")
    def test_load_wav_mono_and_resample(self):
        import wave
        with tempfile.TemporaryDirectory() as d:
            for rate in (16000, 8000):
                p = os.path.join(d, f"t{rate}.wav")
                with wave.open(p, "wb") as w:
                    w.setnchannels(2); w.setsampwidth(2); w.setframerate(rate)
                    w.writeframes(np.full(rate * 2, 16384, dtype="<i2").tobytes())  # 1 s stereo
                x = speaker_audio.load_audio(p)
                self.assertEqual(x.dtype, np.float32)
                self.assertAlmostEqual(len(x) / 16000, 1.0, places=2)
                self.assertAlmostEqual(float(x.mean()), 0.5, places=2)


if __name__ == "__main__":
    unittest.main()
