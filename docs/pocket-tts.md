# Pocket TTS English

Pocket is an optional outgoing voice for English translations. The model
is [Kyutai Pocket TTS 4.0.1](https://github.com/kyutai-labs/pocket-tts/releases/tag/v4.0.1)
with the full English checkpoint. Gemini Live still receives microphone audio
for translation. The application synthesizes the translated transcript locally.
The private reference, voice state and synthesized PCM stay on the device
until the call sends the translated audio to its participants. The incoming
direction continues using its own language, volume and Kore voice.

When the local voice is idle, it can start synthesizing during the existing
250 ms wait after sentence punctuation. Audio stays private until the text
is confirmed. New text, an interruption or a broken connection invalidates
the draft. The worker drains superseded audio without playing it. Incomplete
phrases still wait up to 1.6 seconds. The Android jitter buffer retains its
320 ms minimum.

## Linux

Use the existing TTS environment and the same local WAV as Qwen. Install the
dependencies from the repository root. Download the two files after accepting
the [model terms](https://huggingface.co/kyutai/pocket-tts) and signing in to
Hugging Face. Run the following commands with the same state directory as the
daemon. For external storage a symlink from the default cache directory works.

```bash
umask 077
(cd tts && uv sync --locked)
state="${XDG_STATE_HOME:-$HOME/.local/state}/translator"
export HF_HOME="${TRANSLATOR_POCKET_TTS_CACHE_DIR:-$state/pocket-tts}"
tts/.venv/bin/hf download kyutai/pocket-tts languages/english/model.safetensors \
  --revision db04f0e653473e5c7333c69686ac92b7460b0c1d
tts/.venv/bin/hf download kyutai/pocket-tts-without-voice-cloning languages/english/tokenizer.json \
  --revision 00eac05ed3d16bdc3f6b5d598874019c34a89214
```

After the daemon restarts, choose English in the microphone panel, select
Pocket TTS and enable Voice Clone. Record or import a reference if needed.
On Linux the worker prefers CUDA on the measured NVIDIA GeForce RTX 4080
Laptop GPU. Other devices use four CPU threads. If CUDA fails during startup
or before the first audio chunk, the worker loads a fresh CPU model from
the same local cache. After audio starts, an error ends synthesis to avoid
replaying words. The worker prepares the voice in memory and reuses it until
the reference changes. Changing to a different language while Pocket
is active asks for confirmation to turn off the clone. Cancelling leaves
English and the clone selected. Returning to English allows enabling it again.

## ARM64 Android debug build

The optional build uses a native Rust worker with [ptts](https://github.com/gradium-ai/xn-ptts)
and two CPU threads. It uses the full architecture and quantizes weights to
Q8 in memory. The APK contains the executable only. Models and personal data
are provisioned separately. The default build and x86 emulator omit this voice.
Use the [Android build settings](../apps/translator-android/README.md#build-and-test)
for Google sign-in and the broker, plus a Linux x86-64 NDK installation.

```bash
rustup target add aarch64-linux-android
export ANDROID_NDK_HOME="$ANDROID_HOME/ndk/27.1.12297006"
(cd apps/translator-android && ./gradlew -Ppocket :app:assembleDebug :app:assembleDebugAndroidTest)
adb install -r -t apps/translator-android/app/build/outputs/apk/debug/app-debug.apk
```

Prepare the private model directory once, using the cache from the Linux
steps. The one tensor rename follows Kyutai's [Rust weight mapping](https://github.com/kyutai-labs/pocket-tts/blob/v4.0.1/rust/src/weights.rs).
The tokenizer comes from the shared ungated tokenizer repository. The actual
checkpoint must support voice cloning.

```bash
tts/.venv/bin/python - <<'PY'
import os
import shutil
from pathlib import Path
from safetensors.torch import load_file, save_file

cache = Path(os.environ["HF_HOME"])
out = cache / "translator-en"
out.mkdir(mode=0o700)
hub = cache / "hub"
model = hub / "models--kyutai--pocket-tts/snapshots/db04f0e653473e5c7333c69686ac92b7460b0c1d/languages/english"
tokenizer = hub / "models--kyutai--pocket-tts-without-voice-cloning/snapshots/00eac05ed3d16bdc3f6b5d598874019c34a89214/languages/english"
weights = load_file(model / "model.safetensors")
weights["flow_lm.condition_provider.conditioners.speaker_wavs.sink"] = weights.pop("flow_lm.bos_before_voice")
save_file(weights, out / "model.safetensors")
shutil.copyfile(tokenizer / "tokenizer.json", out / "tokenizer.json")
shutil.copyfile("apps/translator-android/pocket/config.json", out / "config.json")
PY
```

Use a dedicated authorized USB device and your own 3–30 second mono PCM16
WAV at 24 kHz. The following first-install procedure uses Android's debuggable
app identity and refuses to overwrite existing files. The app stores them in
its private no-backup directory. No computer connection is needed afterwards.
Uninstalling Translator or clearing its data deletes this copy.

```bash
set -e
adb shell run-as com.translator.audio mkdir -p -m 700 no_backup/pocket
for file in config.json tokenizer.json model.safetensors reference.wav; do
  src="$HF_HOME/translator-en/$file"
  if [ "$file" = reference.wav ]; then src="$state/voice-clone/reference.wav"; fi
  adb shell -T "run-as com.translator.audio sh -c 'umask 077; set -C; cat > no_backup/pocket/$file'" < "$src"
  adb exec-out run-as com.translator.audio cat "no_backup/pocket/$file" | cmp -s "$src" -
done
```

Select **Microphone → English → Pocket TTS** in Translator or use the sound
settings in an embedded call. Choose another voice before leaving English.
The original app login remains in place during an APK update.

## Verification

The device test requires the prepared model and profile. It uses fixed
phrases, consumes PCM in memory, verifies the next generation after
interruption, and reports timings and levels. It opens no microphone or call.

```bash
(cd apps/translator-android/pocket && cargo test --locked --release)
(cd tts && .venv/bin/python -m pytest -q)
adb install -r -t apps/translator-android/app/build/outputs/apk/androidTest/debug/app-debug-androidTest.apk
adb shell am instrument -w -r -e pocket true -e class com.translator.audio.PocketVoiceTest \
  com.translator.audio.test/androidx.test.runner.AndroidJUnitRunner
adb uninstall com.translator.audio.test
```

Each device timing row gives the phrase index, milliseconds to buffered PCM,
elapsed synthesis time, audio duration, maximum producer delay relative to
playback in milliseconds, peak magnitude, and clipped sample count. A timing
test alone cannot establish perceived voice similarity or live call quality.
Add `-e latency true` to measure the time from terminal punctuation to the
first buffered frame. The test alternates an already confirmed phrase
supplied after 250 ms with the same phrase supplied immediately and confirmed
by the live idle timer. It reports both timings in milliseconds.
