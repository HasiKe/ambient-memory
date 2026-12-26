import io
import math
import os
import struct
import tempfile
import unittest

from ambient_memory import live
from ambient_memory.store import Store


def tone(frames, amp=8000):
    out = bytearray()
    for i in range(frames * live.FRAME_SAMPLES):
        out += struct.pack("<h", int(amp * math.sin(i / 8)))
    return bytes(out)


def silence(frames):
    return bytes(frames * live.FRAME_BYTES)


def split(pcm):
    return list(live.stream_frames(io.BytesIO(pcm)))


class SegmenterTest(unittest.TestCase):
    def run_seg(self, pcm, **kw):
        seg = live.Segmenter(**kw)
        out, t = [], 1000.0
        for f in split(pcm):
            t += live.FRAME_MS / 1000
            out += seg.feed(f, t)
        return out + seg.flush()

    def test_two_utterances(self):
        out = self.run_seg(silence(20) + tone(30) + silence(40) + tone(20) + silence(40))
        self.assertEqual(len(out), 2)
        self.assertGreater(out[1][0], out[0][0])

    def test_pure_silence_gives_nothing(self):
        self.assertEqual(self.run_seg(silence(100)), [])

    def test_short_click_dropped(self):
        self.assertEqual(self.run_seg(silence(20) + tone(3) + silence(40)), [])

    def test_long_speech_is_split(self):
        out = self.run_seg(tone(200), max_s=2.0)
        self.assertGreaterEqual(len(out), 3)

    def test_utterance_keeps_start(self):
        out = self.run_seg(silence(20) + tone(30) + silence(40))
        self.assertEqual(len(out), 1)
        # roughly 30 loud frames plus preroll and tail, not the whole recording
        self.assertLess(len(out[0][1]) // live.FRAME_BYTES, 45)


class ControlTest(unittest.TestCase):
    def test_pause_resume_and_status(self):
        with tempfile.TemporaryDirectory() as d:
            c = live.Control(os.path.join(d, "ctl"))
            self.assertEqual(c.read_status()["state"], "stopped")
            self.assertFalse(c.paused())
            c.pause()
            self.assertTrue(c.paused())
            c.resume()
            self.assertFalse(c.paused())
            c.resume()  # twice is fine
            c.write_status("recording")
            self.assertEqual(c.read_status()["state"], "recording")
            self.assertEqual(oct(os.stat(c.dir).st_mode & 0o777), "0o700")

    def test_stale_status_reads_as_stopped(self):
        with tempfile.TemporaryDirectory() as d:
            c = live.Control(d)
            c.write_status("recording")
            self.assertEqual(c.read_status(max_age=-1)["state"], "stopped")


class RunLiveTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ctl = live.Control(self.tmp.name)
        self.store = Store(":memory:")
        self.calls = []

    def tearDown(self):
        self.tmp.cleanup()

    def fake(self, pcm):
        self.calls.append(len(pcm))
        return ["hallo welt"]

    def test_stores_text_with_live_source(self):
        pcm = silence(20) + tone(30) + silence(40)
        n = live.run_live(self.store, split(pcm), self.fake, self.ctl)
        self.assertEqual(n, 1)
        rows = self.store.search("hallo")
        self.assertEqual(rows[0]["source"], "live")
        self.assertEqual(self.ctl.read_status()["state"], "stopped")

    def test_paused_audio_is_never_processed(self):
        self.ctl.pause()
        pcm = silence(10) + tone(30) + silence(40)
        n = live.run_live(self.store, split(pcm), self.fake, self.ctl)
        self.assertEqual(n, 0)
        self.assertEqual(self.calls, [])

    def test_pause_mid_speech_discards_buffer(self):
        frames = split(silence(10) + tone(30) + silence(40))

        def gen():
            for i, f in enumerate(frames):
                if i == 25:
                    self.ctl.pause()
                yield f

        n = live.run_live(self.store, gen(), self.fake, self.ctl)
        self.assertEqual((n, self.calls), (0, []))

    def test_resume_records_again(self):
        self.ctl.pause()
        self.ctl.resume()
        n = live.run_live(self.store, split(silence(10) + tone(30) + silence(40)), self.fake, self.ctl)
        self.assertEqual(n, 1)

    def test_status_shows_paused(self):
        self.ctl.pause()
        live.run_live(self.store, split(silence(5)), self.fake, self.ctl, status_every=0)
        # run ended, final state is stopped; the pause flag itself stays set
        self.assertTrue(self.ctl.paused())


class CliLiveTest(unittest.TestCase):
    def test_pause_resume_status_commands(self):
        from ambient_memory import cli
        with tempfile.TemporaryDirectory() as d:
            db = os.path.join(d, "m.db")
            base = ["--db", db, "live"]
            self.assertEqual(cli.main(base + ["status"]), 1)
            self.assertEqual(cli.main(base + ["pause"]), 0)
            self.assertTrue(os.path.exists(os.path.join(d, "control", "paused")))
            self.assertEqual(cli.main(base + ["resume"]), 0)
            self.assertFalse(os.path.exists(os.path.join(d, "control", "paused")))


if __name__ == "__main__":
    unittest.main()
