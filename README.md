# ambient-memory

Local, agent-independent conversation memory. A background service listens to a microphone, transcribes speech on-device and stores it with speaker labels. An AI agent never receives this data automatically. It can only look things up on demand through a query tool (MCP server).

Status: concept / design draft (step 1). No code yet. Nothing is published.

## Goals

- Everything stays on the user's machine. No cloud, no telemetry.
- Lookup only: the agent gets no ambient context. It asks, e.g. "what was said about the invoice 20 minutes ago?" and receives matching snippets.
- Agent-agnostic: exposed as an MCP server and a plain CLI, so any agent or script can use it.
- Privacy by design: visible recording state, pause switch, retention limit, deletion on request.

Non-goals: cloud sync, wearables, screen capture, identifying people by name from voice without explicit enrollment.

## Components

1. capture: microphone (or audio file in the prototype) to 16 kHz mono chunks.
2. vad: voice activity detection (e.g. Silero VAD via sherpa-onnx). Silence is dropped immediately and never stored.
3. asr: on-device Whisper (faster-whisper / whisper.cpp), word timestamps.
4. diarization: speaker embeddings and clustering (sherpa-onnx or pyannote). Speakers are anonymous clusters (speaker_1, ...). The owner can enroll their own voice once to get the label "me". Others stay anonymous.
5. store: SQLite with FTS5 full-text index. Raw audio is deleted after transcription by default (option to keep for N hours).
6. query: MCP server and CLI on top of the store, read-only.
7. control: pause/resume, status, purge. A small tray or CLI indicator shows when recording is active.

Building blocks to evaluate: sherpa-onnx, faster-whisper, WhisperX, pyannote. Related projects (different scope): Omi, screenpipe, WhisperLiveKit.

## Data model (SQLite)

- sessions(id, started_at, ended_at, source)
- speakers(id, label, is_owner, created_at)
- segments(id, session_id, speaker_id, start_ts, end_ts, text, confidence)
- segments_fts(text) as FTS5 content table over segments
- settings(key, value): retention_days, keep_audio_hours, paused
- audit(ts, action, detail): who queried what (agent, query, result count)

Timestamps are stored in UTC, shown in the user's timezone.

## Query interface (MCP tools, read-only)

- search(query, since?, until?, speaker?, limit?) returns snippets with time, speaker, text.
- around(timestamp, window_minutes) returns the conversation near a time.
- recent(minutes, speaker?) returns the last N minutes.
- summarize(since, until, topic?) returns a short summary built from retrieved segments (the agent does the summarizing, the tool only returns the text).
- status() returns recording state, store size, oldest entry.

No tool writes or exports in bulk. Result size is capped per call. Every call is written to the audit table.

## Privacy and consent

- Local only. The store is a single file with user-only permissions; optional disk encryption (SQLCipher) later.
- Visible indicator while recording, and a hard pause switch (CLI and hotkey) that stops capture entirely.
- Retention: default 30 days, then segments are deleted automatically.
- Delete on request: purge by time range, by speaker, or everything.
- Consent notice: recording other people may be illegal or require consent depending on jurisdiction. The README and first-run message say so clearly. The tool is meant for the owner's own space and conversations where everyone knows.
- Optional: do not store segments from speakers that are not enrolled (store only the owner's side).
- Test data: synthetic or own recordings only, never recordings of third parties.

## Roadmap

1. Concept and architecture (this file).
2. Prototype: audio file in, diarized transcript in SQLite, MCP tool and CLI to query.
3. Live microphone with VAD, pause switch and indicator.
4. License (MIT or Apache-2.0, to be decided by the owner), English docs, packaging. Publishing only after explicit approval.

## Open questions

- Hardware: current host has 4 cores, no GPU. Whisper small/base on CPU is realistic for near-real-time? To be measured in step 2.
- Where to record: one room mic vs. phone/laptop client streaming to the server.
- License choice and project name.
