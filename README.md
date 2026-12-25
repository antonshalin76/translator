# Translator

Linux desktop service for full-duplex speech-to-speech translation in live calls using PipeWire/PulseAudio, a Rust control daemon, a Python Gemini Live sidecar, and a Tauri desktop UI.

An [audio-only Android app](apps/translator-android/README.md) also supports live translation of speech picked up by the phone's microphone.

The microphone uses [Live Translate voice replication](https://ai.google.dev/gemini-api/docs/live-translate#choosing-a-voice) by default. It follows the speaker's intonation in one session. Selecting a saved clone adds a separate synthesis step. Incoming sessions use the preset Kore voice.

[Pocket TTS English](docs/pocket-tts.md) can speak outgoing translations in your own voice on Linux or ARM64 Android. The reference and synthesis stay on the device. Gemini Live still needs the network for translation.

With both directions enabled, the first ready direction can start while the other connects. If one desktop direction exhausts its retries, the other continues. Toggle the failed direction to reconnect it. A shared sidecar failure can still affect both directions.

On Linux, incoming translation waits for a routed application. When that route disappears, conflicts or becomes unavailable, the daemon closes the incoming Gemini Live session. It resumes with the latest settings once routing succeeds again. The route check runs every two seconds. Silence on a connected stream still counts as audio, and an enabled microphone continues independently. Press Stop to end both directions and prevent automatic resumption.

See the [latency measurements and remaining acceptance checks](docs/duplex-latency.md).

[Local speech detection](docs/vad.md) estimates how much background audio could be skipped. It never holds or drops frames. On continuous 20 ms inputs, Translator can boost a faint reply after a quiet interval for Gemini. Original playback levels and automatic source pauses stay unchanged.

The experimental [Zoom voices mode](apps/translator-zoom/README.md) distinguishes up to three voices locally on Linux and Android. Each voice uses a separate translation session. Overlapping speech may be assigned to the wrong voice.

## How It Works

Translator translates both directions concurrently via Google Gemini Live Translate (`gemini-4-live-translate` through `google-genai>=3.6.1`, `v1beta`):

- **Input audio:** continuous 16 kHz mono s16le PCM streamed from the physical microphone and routed call playback (`Translator_Remote_In`). Each direction shows the latest language detected by Gemini in place of `Авто`. The selected target stays fixed. Participants sharing a mixed input have one indicator.
- **Output audio:** native 24 kHz mono s16le translated speech from Gemini played to `Translator_Virtual_Mic` (for the call peer) and headphones (with independent original/translation mix levels).
- **Optional microphone voice clone:** when `VOICE_ID` is configured in `.env` and toggled on for `microphone`, translation text cascades inside the sidecar through Gemini Voice Replication (`gemini-3.8-flash-lite-tts` default or `gemini-3.8-flash-tts`), keeping the stored voice's 1-year TTL renewed automatically via startup check + monthly `translator-voice-keepalive.timer`.
- **Controls:** BCP-47 `target_language` per direction (20 supported languages, defaults `microphone -> en`, `speaker -> ru`), `echo_target_language` (default `false`), and optional `microphone` voice clone + TTS model selector.
- **Synchronized video channel (v0.2.0):**
  - Outgoing virtual camera (`Translator_Camera` on `/dev/video42` via `v4l2loopback`) with zero-latency passthrough when lip-sync is off, adaptive FPS/resolution scaling, and optional `MuseTalk 1.5` (`TAESD` + compiled UNet/VAE, cached reference latent, 30 s GPU Whisper, `MediaPipe` LiteRT jaw blending) driven by 24 kHz translated PCM streamed over authenticated `0600` UDS `video.sock`.
  - Incoming delayed call monitor (`Translator Monitor`, zero-CUDA) synchronized to speaker translation latency across selectable X11 windows, mouse-selected screen regions, or V4L2/OBS devices. The monitor captures the chosen window's own pixels (works even when covered), mouse selections bind to the window under them so the crop follows the window, and an absolute screen region is used only when the selection is not inside a window.
- **Cloud egress:** audio always leaves the machine for Gemini Live API inference (`audio_leaves_machine: true`). Video frames stay local on the host.

## Architecture

```text
Tauri desktop UI
  -> loopback HTTP control API
  -> Rust translator-daemon
       -> PipeWire/Pulse virtual endpoints and app routing
       -> Python translator-sidecar over authenticated UDS gRPC
            -> Google Gemini Live API (gemini-4-live-translate, v1beta)
```

The daemon owns audio routing and device selection. The Python sidecar owns Gemini Live WebSocket streaming and transparent `goAway` / `sessionResumption` reconnects. The UI is a control plane and receives debug text only when `debug_text_enabled` is explicitly enabled.

## Requirements

- Ubuntu 24.04 (or comparable Linux desktop) with PipeWire and PulseAudio compatibility (`pactl`, `pw-link`, `wpctl`).
- Rust 1.88+, Python 3.12 with `uv`, Bun, and `protobuf-compiler`.
- Google AI Studio / Gemini API key configured in `.env` (`GEMINI_API_KEY=...`).
- Optional video channel: `v4l2loopback-dkms`, `v4l-utils`, `x11-utils`, `python3-tk` (mouse region picker), `ffmpeg`, and an NVIDIA CUDA GPU for MuseTalk 1.5 lip-sync.

## Development & Validation

Clone the repository and run from the repository root:

```bash
git clone https://github.com/antonshalin76/translator.git
cd translator
cp .env.example .env  # set GEMINI_API_KEY=...

cargo fmt --all -- --check
RUST_TEST_THREADS=1 cargo test --workspace

(cd sidecar && uv sync --locked --all-groups && uv run pytest -v)
(cd video && uv sync --locked && uv run python -m unittest discover -s tests -v)
(cd apps/translator-ui && bun install --frozen-lockfile && bun test src/*.test.ts && bun run build)

PYTHONPATH=sidecar sidecar/.venv/bin/python -m unittest \
  tests.test_task1_boundaries \
  tests.test_task8_ui_controls \
  tests.test_task9_desktop_run_mode \
  tests.test_gemini_live_contract

# Live Gemini Live Translate UDS smoke test (requires GEMINI_API_KEY in .env or env)
./scripts/translator-gemini-live-smoke
# Optional bidirectional speech samples (16 kHz mono s16le PCM):
# ./scripts/translator-gemini-live-smoke --ru-pcm path/to/ru.s16le --en-pcm path/to/en.s16le
```

## Desktop Service

Run from the repository root:

```bash
cargo build --release -p translator-daemon
(cd apps/translator-ui && bun run build)
cargo build --release -p translator-ui --features custom-protocol
./scripts/translator-desktop install
# Optional one-time persistent v4l2loopback setup (/dev/video42 Translator_Camera):
sudo ./scripts/translator-desktop video-setup
./scripts/translator-desktop video-setup --check

translator up
translator status
translator logs 120
translator down
```

## Privacy & Security

- Loopback-only HTTP control API with `0600`/`0700` runtime token auth.
- `debug_text` and `debug_capture` are separate opt-in toggles, off by default.
- Never commit `.env` or `GEMINI_API_KEY`, and never log raw spoken audio, transcripts, or credentials.

## License

MIT. Copyright (c) 2026 Anton Shalin.

Maintainer: Anton Shalin <anton.shalin@gmail.com>.
