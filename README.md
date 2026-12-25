# ambient-memory

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Status: pre-alpha](https://img.shields.io/badge/status-pre--alpha-orange.svg)

**Give your AI agent a memory of what was said, without giving it your life.**

Voice assistants are forgetful. You talk to one, and it has no idea what you were discussing with someone five minutes earlier, so you have to explain it all again. `ambient-memory` is a local conversation memory that fixes this the careful way:

- It keeps a searchable, speaker-labelled transcript of conversations **on your own machine**.
- Your agent **never receives it automatically**. There is no ambient context and nothing is pushed into prompts.
- When the agent needs to know what was said earlier, it **asks**: "what did we decide about the invoice twenty minutes ago?" It gets back a few matching snippets, and nothing else.

Lookup, not surveillance. Works with any agent that can call a command line tool or an MCP server.

> **Status: pre-alpha.** The storage and query core works today (see below). Live microphone capture, speech recognition, speaker recognition and the MCP server are designed but **not built yet**. See the [roadmap](#roadmap).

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
4. **diarization**: who said what. Speakers are anonymous clusters (`speaker_1`, ...). You can enrol your own voice once to get the label `me`. Other people stay anonymous.
5. **store**: SQLite with an FTS5 index. Raw audio is deleted after transcription by default.
6. **query**: read-only CLI and MCP server on top of the store.
7. **control**: pause and resume, status, purge, and a visible indicator while recording.

Building blocks being evaluated: [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx), [faster-whisper](https://github.com/SYSTRAN/faster-whisper), [WhisperX](https://github.com/m-bain/whisperX), [pyannote](https://github.com/pyannote/pyannote-audio). Related projects with a different scope: [Omi](https://github.com/BasedHardware/omi), [screenpipe](https://github.com/mediar-ai/screenpipe), [WhisperLiveKit](https://github.com/QuentinFuxa/WhisperLiveKit).

### Planned query tools (MCP and CLI, read-only)

- `search(query, since?, until?, speaker?, limit?)` returns snippets with time, speaker and text.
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

## Roadmap

- [x] Concept and architecture
- [x] Store: SQLite with FTS5, search with speaker and time filters, retention, deletion
- [x] CLI: import, search, recent, forget
- [ ] Transcribe an audio file with on-device Whisper and import it
- [ ] Speaker labels (diarization), optional enrolment of your own voice
- [ ] MCP server with the read-only tools above and an audit log
- [ ] Live microphone with VAD, pause switch and recording indicator
- [ ] Optional encryption at rest (SQLCipher)
- [ ] Packaging on PyPI

## Development

```sh
python -m unittest discover -s tests -v
```

The core uses only the Python standard library. The tests are verified on Python 3.12; a GitHub Actions workflow for 3.10 to 3.13 is included. Issues and pull requests are welcome, especially about privacy design, speaker recognition and agent integrations. If you add a feature, add a test, and keep test data invented.

## License

[Apache-2.0](LICENSE)

## Optional extras (step 3, work in progress)

```
pip install -e '.[audio,mcp]'
ambient-memory transcribe meeting.wav --speaker anna --language en   # local faster-whisper, CPU
ambient-memory-mcp                                                   # MCP server (stdio): search_conversations, recent_conversations
```

Everything stays on the machine. The MCP tools only answer queries; nothing is pushed into the agent's context. Speaker diarization is not implemented yet (the `--speaker` label is set by hand). The `av>=14,<16` pin works around a faster-whisper incompatibility with PyAV 19.
