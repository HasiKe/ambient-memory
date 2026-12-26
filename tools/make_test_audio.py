"""Create synthetic test conversations with text-to-speech (no real people involved).

Developer tool, not part of the package. Needs sherpa-onnx (the ``speakers`` extra) and the
Kokoro v1.0 multi-language int8 TTS model (Apache-2.0), see docs/models.md for the exact
download and hash. Usage:

    python tools/make_test_audio.py KOKORO_DIR OUT_DIR

Writes enroll_anna.wav, enroll_ben.wav, enroll_carl.wav (one voice each), conv.wav (a
21 second conversation between the three) and truth.json (who says what, when).
Run the integration test with:  AMBIENT_MEMORY_TEST_AUDIO=OUT_DIR python -m unittest tests.test_integration_speakers
"""
import json
import os
import sys
import wave

import numpy as np
import sherpa_onnx

VOICES = {"anna": 3, "ben": 15, "carl": 26}  # Kokoro v1.0 speaker ids: af_heart, am_liam, bm_lewis
ENROLL = ("Hello, my name is {n} and I am recording a short sample of my voice "
          "so the memory can recognise me later.")
CONVERSATION = [
    ("anna", "Did you get the invoice from the garage yet?"),
    ("ben", "Yes, it came this morning and the total is four hundred euros."),
    ("anna", "That is more than they quoted. We should call them on Monday."),
    ("ben", "Agreed. I will ask about the brake pads as well."),
    ("carl", "Sorry to interrupt, but the delivery for the kitchen arrives on Thursday."),
    ("anna", "Thanks Carl, then we need to keep the afternoon free."),
]


def main(kokoro, out):
    m = kokoro.rstrip("/") + "/"
    tts = sherpa_onnx.OfflineTts(sherpa_onnx.OfflineTtsConfig(model=sherpa_onnx.OfflineTtsModelConfig(
        kokoro=sherpa_onnx.OfflineTtsKokoroModelConfig(
            model=m + "model.int8.onnx", voices=m + "voices.bin", tokens=m + "tokens.txt",
            lexicon=m + "lexicon-us-en.txt", data_dir=m + "espeak-ng-data", dict_dir=m + "dict",
            lang="en-us"),
        num_threads=4)))

    def say(text, who):
        a = tts.generate(text, sid=VOICES[who], speed=1.0)
        x = np.array(a.samples, dtype=np.float32)
        n = int(len(x) * 16000 / a.sample_rate)
        return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)

    def write(path, x):
        with wave.open(path, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
            w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())

    os.makedirs(out, exist_ok=True)
    for who in VOICES:
        write(os.path.join(out, f"enroll_{who}.wav"), say(ENROLL.format(n=who.capitalize()), who))
    parts, truth, t = [], [], 0.0
    gap = np.zeros(int(0.8 * 16000), dtype=np.float32)
    for who, text in CONVERSATION:
        x = say(text, who)
        truth.append({"start": round(t, 2), "end": round(t + len(x) / 16000, 2), "speaker": who, "text": text})
        parts += [x, gap]
        t += len(x) / 16000 + 0.8
    write(os.path.join(out, "conv.wav"), np.concatenate(parts))
    with open(os.path.join(out, "truth.json"), "w", encoding="utf-8") as f:
        json.dump(truth, f, indent=1)
    print(f"wrote {out} ({t:.1f}s conversation)")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
