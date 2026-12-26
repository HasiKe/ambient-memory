"""Speaker models: where they live, where they come from, and how they are verified.

Models are never part of the repository or the package. They are downloaded only when
you run ``ambient-memory models fetch``, from the official release of the model
exporter, into a private directory outside the project. Every file is checked against
a pinned SHA-256 before it is used. The licences are listed in ``docs/models.md``.
"""
import hashlib
import os
import shutil
import tarfile
import tempfile
import urllib.parse
import urllib.request
from dataclasses import dataclass

ALLOWED_HOSTS = ("github.com", "huggingface.co")
_BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download"


@dataclass(frozen=True)
class Model:
    key: str            # "segmentation" or "embedding"
    title: str
    url: str
    sha256: str         # of the downloaded file
    license: str
    upstream: str       # where the model comes from
    size_mb: int
    archive: bool = False
    inner_path: str = ""     # for archives: the file to use after extraction
    inner_sha256: str = ""   # ... and its pinned hash


MODELS = {
    "segmentation": Model(
        key="segmentation",
        title="pyannote segmentation 3.0 (ONNX export by sherpa-onnx, int8)",
        url=f"{_BASE}/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2",
        # The release page publishes no digest for this file; this hash was recorded
        # when the file was first fetched and is pinned from then on.
        sha256="24615ee884c897d9d2ba09bb4d30da6bb1b15e685065962db5b02e76e4996488",
        license="MIT (CNRS)",
        upstream="https://huggingface.co/pyannote/segmentation-3.0",
        size_mb=7, archive=True,
        inner_path="sherpa-onnx-pyannote-segmentation-3-0/model.int8.onnx",
        inner_sha256="d582f4b4c6b48205de7e0643c57df0df5615a3c176189be3fc461e9d18827b5d",
    ),
    "embedding": Model(
        key="embedding",
        title="3D-Speaker ERes2Net, English VoxCeleb, 16 kHz (ONNX export by sherpa-onnx)",
        url=f"{_BASE}/speaker-recongition-models/3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx",
        sha256="c4947caf150b8502fdd75bbe4089b971ab1ec42e90ee3ba547faca2cde44d9ee",
        license="Apache-2.0 (ModelScope model card; code: modelscope/3D-Speaker)",
        upstream="https://github.com/modelscope/3D-Speaker",
        size_mb=26,
    ),
}


def models_dir():
    """``$AMBIENT_MEMORY_MODELS`` or ``~/.cache/ambient-memory/models`` (always outside the repo)."""
    return os.path.abspath(os.path.expanduser(
        os.environ.get("AMBIENT_MEMORY_MODELS", "~/.cache/ambient-memory/models")))


def _file_name(m):
    return m.inner_path if m.archive else os.path.basename(urllib.parse.urlparse(m.url).path)


def model_path(key, base=None):
    """Absolute path of a model file (it may not exist yet)."""
    return os.path.join(base or models_dir(), _file_name(MODELS[key]))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify_file(path, expected):
    """True if the file exists and its SHA-256 equals ``expected``."""
    return os.path.isfile(path) and sha256_file(path) == expected.lower()


def is_ready(key, base=None):
    """True if the model file is present and matches its pinned hash."""
    m = MODELS[key]
    return verify_file(model_path(key, base), m.inner_sha256 if m.archive else m.sha256)


def require(key, base=None):
    """Path of a verified model, or a RuntimeError that says what to run."""
    if not is_ready(key, base):
        raise RuntimeError(
            f"speaker model '{key}' is missing or does not match its pinned hash; "
            f"run: ambient-memory models fetch")
    return model_path(key, base)


def safe_extract(archive, dest):
    """Extract a tar.bz2 that may come from the network: regular files and folders only,
    nothing outside ``dest``. Raises ValueError otherwise."""
    root = os.path.realpath(dest)
    with tarfile.open(archive, "r:bz2") as tf:
        members = tf.getmembers()
        for mem in members:
            target = os.path.realpath(os.path.join(root, mem.name))
            if not (target == root or target.startswith(root + os.sep)):
                raise ValueError(f"unsafe path in archive: {mem.name}")
            if not (mem.isfile() or mem.isdir()):
                raise ValueError(f"unsupported entry in archive: {mem.name}")
        for mem in members:
            mem.mode = 0o700 if mem.isdir() else 0o600
            mem.uid = mem.gid = 0
            mem.uname = mem.gname = ""
        try:
            tf.extractall(root, members=members, filter="data")
        except TypeError:  # Python without extraction filters: entries were checked above
            tf.extractall(root, members=members)


def _check_url(url):
    p = urllib.parse.urlparse(url)
    if p.scheme != "https" or p.hostname not in ALLOWED_HOSTS:
        raise ValueError(f"refusing to download from {url}")


def _ensure_private_dir(path):
    os.makedirs(path, mode=0o700, exist_ok=True)


def fetch(key, base=None, opener=None, log=print):
    """Download one model (if it is not already present and valid) and verify it.

    ``opener(url)`` returns a binary file-like object; the default is ``urllib``.
    Returns the path of the model file. Nothing is kept if the hash does not match.
    """
    m = MODELS[key]
    base = base or models_dir()
    if is_ready(key, base):
        return model_path(key, base)
    _check_url(m.url)
    _ensure_private_dir(base)
    opener = opener or (lambda url: urllib.request.urlopen(url, timeout=60))
    with tempfile.TemporaryDirectory(dir=base, prefix=".fetch-") as tmp:
        part = os.path.join(tmp, "download")
        log(f"downloading {m.title} (~{m.size_mb} MB) from {m.url}")
        with opener(m.url) as src, open(part, "wb") as out:
            shutil.copyfileobj(src, out)
        got = sha256_file(part)
        if got != m.sha256:
            raise RuntimeError(f"hash mismatch for {key}: expected {m.sha256}, got {got}; file discarded")
        if m.archive:
            stage = os.path.join(tmp, "x")
            _ensure_private_dir(stage)
            safe_extract(part, stage)
            top = m.inner_path.split("/")[0]
            inner = os.path.join(stage, m.inner_path)
            if not verify_file(inner, m.inner_sha256):
                raise RuntimeError(f"extracted {m.inner_path} does not match its pinned hash; discarded")
            dest = os.path.join(base, top)
            if os.path.exists(dest):
                shutil.rmtree(dest)  # our own, hash-mismatching leftovers inside the models dir
            shutil.move(os.path.join(stage, top), dest)
        else:
            os.chmod(part, 0o600)
            shutil.move(part, model_path(key, base))
    return model_path(key, base)


def status(base=None):
    """``[(key, title, license, ready)]`` for ``models list``."""
    return [(m.key, m.title, m.license, is_ready(m.key, base)) for m in MODELS.values()]
