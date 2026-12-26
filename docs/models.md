# Speaker models and licences

`ambient-memory` ships **no models**. Speaker recognition needs two small ONNX models, which
`ambient-memory models fetch` downloads on request (this is the only command that touches the
network) into `~/.cache/ambient-memory/models` (override with `AMBIENT_MEMORY_MODELS`). The
directory is created with mode 700 and the files with mode 600. It lies outside the repository,
so a model can never end up in Git by accident.

Safety checks in `fetch`:

- Only `https://` URLs on `github.com` or `huggingface.co` are accepted.
- Each download is compared with a **pinned SHA-256**; on a mismatch nothing is kept.
- Archives are unpacked only if they contain regular files and folders below the target
  directory (no absolute paths, no `..`, no links), and the extracted model file is checked
  against its own pinned hash.
- After that, a model is used only if its file still matches the pinned hash.

| Role | Model | Source file (official release) | Licence | Size | SHA-256 (file) |
| --- | --- | --- | --- | --- | --- |
| speech and speaker-turn detection | pyannote **segmentation-3.0**, ONNX export by sherpa-onnx, int8 | `k2-fsa/sherpa-onnx`, release `speaker-segmentation-models`, `sherpa-onnx-pyannote-segmentation-3-0.tar.bz2` | MIT (copyright CNRS, text in the archive's `LICENSE`) | 7 MB | `24615ee8…6488` (archive), `d582f4b4…7b5d` (`model.int8.onnx`) |
| voice vector (speaker embedding) | **3D-Speaker ERes2Net**, English, VoxCeleb, 16 kHz | `k2-fsa/sherpa-onnx`, release `speaker-recongition-models` (sic), `3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx` | Apache-2.0 (ModelScope model card `iic/speech_eres2net_sv_en_voxceleb_16k`; code `modelscope/3D-Speaker` is Apache-2.0) | 26 MB | `c4947caf…9ee` |

The full hashes are in `ambient_memory/models.py`. The embedding hash equals the digest GitHub
publishes for that release asset. For the segmentation archive the release shows no digest, so
its hash was recorded on first download and is pinned from then on (trust on first use).

Runtime library: [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) (Apache-2.0), installed
with `pip install 'ambient-memory[speakers]'`. Its PyPI wheel works fully offline.

## Caveats about the licences

- pyannote's segmentation model is MIT, but the upstream repository on Hugging Face is "gated"
  (you must accept a contact-information form to download it there). The sherpa-onnx release
  redistributes the MIT-licensed export without that form. This project downloads that export
  and nothing from the gated page.
- The VoxCeleb data the embedding model was trained on has its own research-oriented terms.
  The model card states Apache-2.0 for the weights; if you plan commercial use, read the
  [3D-Speaker repository](https://github.com/modelscope/3D-Speaker) and VoxCeleb terms yourself.
  This is not legal advice.
- Models looked at and **not** used: the Rev "reverb" diarization models and the NVIDIA
  Nemotron diarization models (both are larger, and their licences were not checked in detail;
  Reverb is reported to be non-commercial), and the WeSpeaker VoxCeleb models (CC-BY-4.0 on
  Hugging Face, would be usable; the 3D-Speaker model was smaller and already worked in tests).
  Switching later is a registry change in `models.py`.

## Test audio

Tests never use recordings of real people. `tools/make_test_audio.py` creates synthetic
conversations with a text-to-speech model, which is a developer-only dependency and not part of
the package:

- **Kokoro v1.0 multi-language, int8** (Kokoro-82M exported by sherpa-onnx), Apache-2.0,
  103 MB, release `tts-models`, `kokoro-int8-multi-lang-v1_0.tar.bz2`,
  SHA-256 `72c34723…0653`. Its phonemizer data (`espeak-ng-data` inside the archive) is
  GPL-3-licensed data from eSpeak NG; it is only read while generating audio on your machine
  and is not distributed by this project.

```sh
# one time, in a scratch directory outside the repo
mkdir -p ~/.cache/ambient-memory/models && cd ~/.cache/ambient-memory/models
curl -LO https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kokoro-int8-multi-lang-v1_0.tar.bz2
echo "72c347230107ef8a31098ec4d468a605244beef5f1ed00db97efa13518800653  kokoro-int8-multi-lang-v1_0.tar.bz2" | sha256sum -c
tar xjf kokoro-int8-multi-lang-v1_0.tar.bz2
python tools/make_test_audio.py ~/.cache/ambient-memory/models/kokoro-int8-multi-lang-v1_0 /tmp/ambient-test-audio
AMBIENT_MEMORY_TEST_AUDIO=/tmp/ambient-test-audio python -m unittest tests.test_integration_speakers -v
```

Without that variable (and without the speaker models), the end-to-end test is skipped and the
rest of the suite runs with the standard library only (a few tests use numpy if it is installed).

## What was measured (honest numbers)

On one machine (4 CPU cores, no GPU), with six synthetic sentences from three synthetic voices
(21 s of audio, 3 s enrolment clips): all six sentences were attributed to the right voice, an
unenrolled voice stayed `speaker_1`. Diarization plus labelling of the 21 s clip took about
10 s wall time (models loading included). Same-voice scores were 0.7 to 0.9, different voices
0.0 to 0.25, but two similar-sounding synthetic voices reached 0.5 to 0.65 against each other.
That is why a name is only given if the best score reaches 0.55 **and** leads the second-best
profile by 0.08. These defaults come from a handful of synthetic voices. They are not a
validated operating point for real people, microphones, rooms or accents.
