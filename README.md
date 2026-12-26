# ambient-memory

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Status: pre-alpha](https://img.shields.io/badge/status-pre--alpha-orange.svg)

**Give your AI agent a memory of what was said, without giving it your life.**

Voice assistants are forgetful. You talk to one, and it has no idea what you were discussing with someone five minutes earlier, so you have to explain it all again. `ambient-memory` is a local conversation memory that fixes this the careful way:

- It keeps a searchable, speaker-labelled transcript of conversations **on your own machine**.
- Your agent **never receives it automatically**. There is no ambient context and nothing is pushed into prompts.
- When the agent needs to know what was said earlier, it **asks**: "what did we decide about the invoice twenty minutes ago?" It gets back a few matching snippets, and nothing else.

Lookup, not surveillance. Works with any agent that can call a command line tool or an MCP server.

> **Status: pre-alpha.** The storage and query core, offline transcription of audio files, speaker recognition and a lookup-only MCP server work today (see below). Live capture (`ambient-memory live start`) exists but is only tested with replayed synthetic speech. See the [roadmap](#roadmap).

## What works today

A local store with full-text search, driven from the command line. Transcripts come in as JSON (for example produced by Whisper or WhisperX), and you search them with speaker and time filters.

```sh
pip install .            # from a clone of this repository; needs Python 3.10+ with SQLite FTS5

ambient-memory import examples/meeting.json
ambient-memory search invoice
ambient-memory search monday --speaker speaker_1
ambient-memory recent --minutes 30
ambient-memory forget --last-minutes 30
```

```text
$ ambient-memory search invoice
[2026-12-25 12:00:00] me: Did you get the invoice from the garage yet?
```

Without installing, `python -m ambient_memory ...` does the same.

**Transcript format** (`examples/meeting.json` is a complete, invented example). `start` and `end` are seconds from the beginning of the recording; `--start <unix time>` says when that was (default: now).

```json
[
  {"start": 0.0, "end": 4.2, "speaker": "me", "text": "Did you get the invoice from the garage yet?"},
  {"start": 4.6, "end": 8.9, "speaker": "speaker_1", "text": "Yes, it came this morning."}
]
```

**Commands**

| Command | What it does |
| --- | --- |
| `import FILE [--start T]` | Add a transcript. The whole file is checked first, a broken file imports nothing. |
| `search QUERY [--speaker S] [--since-minutes N] [--limit N]` | Keyword search. Case and accents are ignored (`uber` finds `Über`). Input can never break the query syntax. |
| `recent [--minutes N] [--speaker S]` | The last N minutes in time order. |
| `forget --all` / `--last-minutes N` / `--older-than-days N` | Delete. The search index is cleaned too, nothing lingers. |

The database defaults to `~/.local/share/ambient-memory/memory.db`, is created readable by you only (file mode 600, directory 700), and is a single SQLite file you can inspect, back up or delete yourself. Override with `--db PATH`.

## How it will fit together

```text
 microphone ──► VAD ──► speech-to-text ──► speaker labels ──► SQLite + FTS5
                (drop      (on-device        (anonymous         ▲
                silence)    Whisper)          clusters)         │ read-only
                                                           CLI / MCP tools
                                                                ▲
                                                           your AI agent
                                                          (asks, on demand)
```

1. **capture**: microphone (or an audio file) to 16 kHz mono chunks.
2. **vad**: voice activity detection. Silence is dropped immediately and never stored.
3. **asr**: on-device Whisper (faster-whisper or whisper.cpp) with timestamps.
4. **diarization**: who said what. Speakers are anonymous clusters (`speaker_1`, ...) per recording. People who agreed to it can enrol a short voice sample and are then recognised by name; everyone else stays anonymous.
5. **store**: SQLite with an FTS5 index. Raw audio is deleted after transcription by default.
6. **query**: read-only CLI and MCP server on top of the store.
7. **control**: pause and resume, status, purge, and a visible indicator while recording.

Building blocks being evaluated: [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx), [faster-whisper](https://github.com/SYSTRAN/faster-whisper), [WhisperX](https://github.com/m-bain/whisperX), [pyannote](https://github.com/pyannote/pyannote-audio). Related projects with a different scope: [Omi](https://github.com/BasedHardware/omi), [screenpipe](https://github.com/mediar-ai/screenpipe), [WhisperLiveKit](https://github.com/QuentinFuxa/WhisperLiveKit).

### Planned query tools (MCP and CLI, read-only)

- `search(query, since?, until?, speaker?, limit?)` returns snippets with time, speaker and text.
- `who_said(query, since?)` groups the matches by speaker ("who talked about the invoice?").
- `list_speakers()` returns names with segment counts. Voice profiles are never returned.
- `around(timestamp, window_minutes)` returns the conversation near a point in time.
- `recent(minutes, speaker?)` returns the last N minutes.
- `status()` returns recording state, store size and oldest entry.

There is deliberately no bulk export, results are capped per call, and every call will be written to an audit log. The agent does its own summarising from the snippets it gets back.

## Privacy and consent

This tool records speech. Treat that seriously.

- **Local only.** No cloud, no telemetry, no network access in the core.
- **Lookup only.** Nothing is injected into an agent's context. Access is a deliberate request that can be logged.
- **You stay in control.** A hard pause switch, a visible recording indicator, a retention limit (default planned: 30 days), and deletion by time range, speaker or everything.
- **Consent.** Recording other people without their knowledge may be illegal or need their consent, depending on where you live. This project is meant for your own space and for conversations where everyone knows. Using it lawfully is your responsibility.
- **Test data** in this repository is invented. Never commit real recordings or transcripts of other people. `.gitignore` excludes databases and audio files for that reason.

## Live capture

```sh
ambient-memory live start            # microphone via ALSA arecord, prints RECORDING on stderr
ambient-memory live pause            # from another terminal or a hotkey: audio is discarded unprocessed
ambient-memory live resume
ambient-memory live status           # exit code 0 only while recording
```

Audio is cut into utterances by a simple loudness gate (`--threshold`), transcribed in memory
and never written to disk. `control/status.json` next to the database is the recording
indicator (`recording`, `paused`, `stopped`); a tray icon or LED script can watch it. A crashed
process reads as `stopped` after 15 seconds. `--source stdin` takes raw 16 kHz mono S16_LE,
for example `ffmpeg -i x.wav -ar 16000 -ac 1 -f s16le - | ambient-memory live start --source stdin`.
Replayed files are stamped with the time they are processed. Live speaker labels are not wired in yet.

## Roadmap

- [x] Concept and architecture
- [x] Store: SQLite with FTS5, search with speaker and time filters, retention, deletion
- [x] CLI: import, search, recent, forget
- [x] Transcribe an audio file with on-device Whisper and import it
- [x] Speaker labels (diarization) and opt-in voice profiles, "who said what" search
- [x] MCP server with the read-only tools above
- [ ] Audit log of every lookup
- [ ] Evaluate speaker recognition on real, consented recordings and tune the thresholds
- [x] Live capture with energy VAD, pause switch and recording indicator (`live`; microphone via `arecord`, tested with replayed synthetic speech, not yet with a real microphone)
- [ ] Optional encryption at rest (SQLCipher)
- [ ] Packaging on PyPI

## Development

```sh
python -m unittest discover -s tests -v
```

The core uses only the Python standard library. A few tests use numpy when it is installed, and one end-to-end test with real models and synthetic speech runs only on request (see [docs/models.md](docs/models.md#test-audio)). The tests are verified on Python 3.12; a GitHub Actions workflow for 3.10 to 3.13 is included. Issues and pull requests are welcome, especially about privacy design, speaker recognition and agent integrations. If you add a feature, add a test, and keep test data invented.

## License

[Apache-2.0](LICENSE)

## Audio and speaker recognition (optional extras)

```sh
pip install -e '.[audio,mcp,speakers]'      # faster-whisper, MCP server, sherpa-onnx
ambient-memory models fetch                  # ~33 MB, pinned hashes, see docs/models.md

ambient-memory enroll anna anna_sample.wav --consent     # a few seconds of only Anna speaking
ambient-memory transcribe meeting.wav --language en --diarize
ambient-memory who invoice                   # keyword matches grouped by speaker
ambient-memory-mcp                           # MCP server (stdio)
```

```text
$ ambient-memory who monday
anna: 1 match
  [2026-12-26 01:28:12] That is more than they, we should call them on Monday.
```

| Command | What it does |
| --- | --- |
| `models list` / `fetch` / `path` | Show, download (the only network use) and locate the speaker models. |
| `transcribe FILE [--diarize] [--num-speakers N]` | Local Whisper (CPU). With `--diarize` every segment gets the speaker whose turn overlaps it most: an enrolled name or `speaker_1`, `speaker_2`, ... |
| `enroll NAME FILE --consent [--add]` | Create a voice profile from at least 3 seconds of one person talking. `--add` averages in another sample. |
| `speakers list` / `rename OLD NEW` / `remove NAME` / `forget NAME` | See profiles and who is in the store, relabel `speaker_1` to a real name afterwards, delete a profile, delete a speaker's segments. |
| `diarize FILE` / `identify FILE` | Look at who speaks when, or score a recording against all profiles. Nothing is stored. |
| `who QUERY` | Keyword matches grouped by speaker. |
| `forget --all --profiles` | Delete everything including voice profiles (`--all` alone keeps profiles). |

How it works: [pyannote segmentation 3.0](docs/models.md) finds who speaks when, a
[3D-Speaker ERes2Net](docs/models.md) model turns speech into a voice vector, and a profile is the
average of such vectors. A voice gets a name only if its cosine score reaches 0.55 and leads the
second-best profile by 0.08, otherwise it stays `speaker_N`. Everything runs locally on the CPU
through [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx). Licences, hashes and measured
results are in [docs/models.md](docs/models.md).

**Known limits.** The thresholds were tuned on a few synthetic voices and are not validated on
real people, microphones or rooms. Overlapping speech is not separated, a transcript segment that
spans two speakers gets the one who speaks longer, and unrecognised voices are anonymous per
recording (`speaker_1` in one file is not linked to `speaker_1` in another). Voice recognition can
be wrong: treat a label as a hint, not as proof. The `av>=14,<16` pin works around a faster-whisper
incompatibility with PyAV 19.

### Voice profiles are biometric data

- A profile is a vector of numbers inside your database file (mode 600, directory 700). It is
  never sent anywhere, never returned by the MCP tools, and the models run offline.
- **Enrol only people who agreed.** `enroll` refuses to run without `--consent` for that reason.
  In many places (for example under the EU GDPR) voice recognition of a person needs their explicit
  consent, and they must be able to have the profile deleted: `ambient-memory speakers remove NAME`.
- Recognition is opt-in per person. Without a profile, nobody is identified, only separated.
