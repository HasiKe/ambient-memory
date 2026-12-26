import hashlib
import io
import os
import stat
import tarfile
import tempfile
import unittest
from unittest import mock

from ambient_memory import models
from ambient_memory.models import Model


def make_tar(path, files, extra=None):
    with tarfile.open(path, "w:bz2") as tf:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
        if extra:
            tf.addfile(*extra)


class Fixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = os.path.join(self.tmp.name, "models")

    def sha(self, data):
        return hashlib.sha256(data).hexdigest()


class RegistryTests(unittest.TestCase):
    def test_every_model_is_pinned_and_licensed(self):
        for m in models.MODELS.values():
            self.assertRegex(m.sha256, r"^[0-9a-f]{64}$")
            self.assertTrue(m.license)
            self.assertTrue(m.url.startswith("https://github.com/"))
            if m.archive:
                self.assertRegex(m.inner_sha256, r"^[0-9a-f]{64}$")

    def test_default_dir_is_outside_any_repo(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("AMBIENT_MEMORY_MODELS", None)
            self.assertIn(os.path.join(".cache", "ambient-memory"), models.models_dir())

    def test_env_override(self):
        with mock.patch.dict(os.environ, {"AMBIENT_MEMORY_MODELS": "/tmp/xyz"}):
            self.assertEqual(models.models_dir(), "/tmp/xyz")


class VerifyTests(Fixture):
    def test_verify_file(self):
        p = os.path.join(self.tmp.name, "a.bin")
        with open(p, "wb") as f:
            f.write(b"abc")
        self.assertTrue(models.verify_file(p, self.sha(b"abc").upper()))
        self.assertFalse(models.verify_file(p, self.sha(b"abd")))
        self.assertFalse(models.verify_file(p + ".missing", self.sha(b"abc")))

    def test_require_explains_what_to_do(self):
        with self.assertRaisesRegex(RuntimeError, "models fetch"):
            models.require("embedding", self.base)


class SafeExtractTests(Fixture):
    def test_extracts_regular_files(self):
        arc = os.path.join(self.tmp.name, "a.tar.bz2")
        make_tar(arc, {"top/model.onnx": b"data"})
        dest = os.path.join(self.tmp.name, "out")
        os.mkdir(dest)
        models.safe_extract(arc, dest)
        with open(os.path.join(dest, "top", "model.onnx"), "rb") as f:
            self.assertEqual(f.read(), b"data")

    def test_rejects_path_traversal(self):
        arc = os.path.join(self.tmp.name, "evil.tar.bz2")
        make_tar(arc, {"../escape.txt": b"x"})
        dest = os.path.join(self.tmp.name, "out")
        os.mkdir(dest)
        with self.assertRaisesRegex(ValueError, "unsafe"):
            models.safe_extract(arc, dest)
        self.assertFalse(os.path.exists(os.path.join(self.tmp.name, "escape.txt")))

    def test_rejects_symlinks(self):
        arc = os.path.join(self.tmp.name, "link.tar.bz2")
        link = tarfile.TarInfo("top/link")
        link.type = tarfile.SYMTYPE
        link.linkname = "/etc/passwd"
        make_tar(arc, {}, extra=(link,))
        dest = os.path.join(self.tmp.name, "out")
        os.mkdir(dest)
        with self.assertRaisesRegex(ValueError, "unsupported"):
            models.safe_extract(arc, dest)


class FetchTests(Fixture):
    def fake(self, key, data, archive=False, inner=None):
        kw = dict(key=key, title="fake", url=f"https://github.com/x/{key}.bin", sha256=self.sha(data),
                  license="MIT", upstream="x", size_mb=1)
        if archive:
            kw.update(archive=True, inner_path="top/m.onnx", inner_sha256=self.sha(inner))
        return Model(**kw)

    def opener_for(self, payload):
        calls = []

        def opener(url):
            calls.append(url)
            return io.BytesIO(payload)
        return opener, calls

    def test_fetch_plain_file_verifies_and_is_private(self):
        data = b"onnx-bytes"
        with mock.patch.dict(models.MODELS, {"t": self.fake("t", data)}):
            opener, calls = self.opener_for(data)
            path = models.fetch("t", self.base, opener=opener, log=lambda *_: None)
            self.assertTrue(models.is_ready("t", self.base))
            self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(os.stat(self.base).st_mode), 0o700)
            models.fetch("t", self.base, opener=opener, log=lambda *_: None)
            self.assertEqual(len(calls), 1)  # already valid: no second download
            self.assertEqual(os.listdir(self.base), ["t.bin"])  # no temp leftovers

    def test_hash_mismatch_keeps_nothing(self):
        with mock.patch.dict(models.MODELS, {"t": self.fake("t", b"good")}):
            opener, _ = self.opener_for(b"tampered")
            with self.assertRaisesRegex(RuntimeError, "hash mismatch"):
                models.fetch("t", self.base, opener=opener, log=lambda *_: None)
            self.assertEqual(os.listdir(self.base), [])
            self.assertFalse(models.is_ready("t", self.base))

    def test_fetch_archive(self):
        inner = b"model-bytes"
        arc = os.path.join(self.tmp.name, "a.tar.bz2")
        make_tar(arc, {"top/m.onnx": inner, "top/README.md": b"hi"})
        with open(arc, "rb") as f:
            payload = f.read()
        m = self.fake("t", payload, archive=True, inner=inner)
        with mock.patch.dict(models.MODELS, {"t": m}):
            opener, _ = self.opener_for(payload)
            path = models.fetch("t", self.base, opener=opener, log=lambda *_: None)
            self.assertEqual(path, os.path.join(self.base, "top", "m.onnx"))
            self.assertTrue(models.is_ready("t", self.base))

    def test_archive_with_wrong_inner_file_is_discarded(self):
        arc = os.path.join(self.tmp.name, "a.tar.bz2")
        make_tar(arc, {"top/m.onnx": b"swapped"})
        with open(arc, "rb") as f:
            payload = f.read()
        m = self.fake("t", payload, archive=True, inner=b"expected")
        with mock.patch.dict(models.MODELS, {"t": m}):
            with self.assertRaisesRegex(RuntimeError, "pinned hash"):
                models.fetch("t", self.base, opener=self.opener_for(payload)[0], log=lambda *_: None)
            self.assertEqual(os.listdir(self.base), [])

    def test_refuses_other_hosts_and_plain_http(self):
        for url in ("http://github.com/x", "https://evil.example/x", "file:///etc/passwd"):
            m = Model(key="t", title="t", url=url, sha256="0" * 64, license="x", upstream="x", size_mb=1)
            with mock.patch.dict(models.MODELS, {"t": m}):
                with self.assertRaisesRegex(ValueError, "refusing"):
                    models.fetch("t", self.base, opener=self.opener_for(b"")[0])


if __name__ == "__main__":
    unittest.main()
