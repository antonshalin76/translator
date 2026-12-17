# Zoom voices (experimental)

Translator listens to the playback stream you choose. Voice matching runs on
your device. Participants can keep using Zoom as usual. No Zoom developer
account, meeting bot, shared link, or additional server is needed.

## What you hear

The first clear 1.536-second segment establishes an anonymous voice profile.
For a strong match the first 768 ms can go to Gemini immediately. The second
half can confirm a continuation together with the full window. Switching to
another speaker needs a strong match on that half. When no early match was
sent, the classifier uses the full 1.536-second segment. Connection setup
overlaps initial recognition. Unclassified audio stays on the device.
Each of up to three voices has its own Gemini Live Translate session, source-language
indicator and playback. Two translated replies can play at the same time.
A short reply, a voice change mid-segment, noise or simultaneous speech can
be skipped or attributed to the wrong voice. Unknown voices beyond three
profiles can be missed. This method cannot recover separate words from overlapping speech.
Matching adds up to one segment of buffering plus inference and network time.

Get consent before starting. The selected stream can include notifications
or another tab in the same browser. Speech, including any misattributed
speech, goes to Gemini. Each active session can incur charges. Turning off
a channel is a playback and routing control, **not a privacy filter** for a
specific person. Translator keeps the matching profiles in memory for the
current run and writes no audio or transcript files.

## Linux

Use Node.js 24.5+ with npm, Bash, curl, sha256sum, and PulseAudio or
PipeWire's PulseAudio service with pactl and parec. Run as your normal
desktop user. Use your existing GEMINI_API_KEY in the repository .env file
or in the environment. From the repository root run

```bash
cd apps/translator-zoom
npm ci
npm start
```

The first launch downloads the pinned model. A local page opens in the
default browser. If it does not open, use the file URL from the terminal.
The launcher is private to your account. Do not share it. The player only
listens on loopback. The Gemini key remains in the Node process.

1. Turn off the ordinary incoming translation in Translator to avoid
   duplicate translations. The outgoing microphone can stay on.
2. Join audio in Zoom. Refresh the stream list, select the playback stream
   for Zoom, choose a default translation language and press **Start translation**.
   Prefer a dedicated Zoom client or browser so unrelated sounds stay out.
3. Voices appear as people speak. Change any voice's language or levels
   during the call. The original slider controls a delayed copy, initially
   silent. Zoom's own playback remains under Zoom's control. Use headphones.
4. Press **Stop** or close the tab to release the capture. A disappearing or
   moved source stops capture. Refresh and choose it again. Press Ctrl+C in
   the terminal to shut down the player and remove its launcher.

Use `npm test` for the local checks. They fetch six checksum-pinned public
speech samples, exercise the native classifier and use a local WebSocket
fixture for Gemini. No key or meeting is required for the tests.

## Android

In [Translator for Android](../translator-android/README.md) open Zoom under
**Call with translation**. Join browser audio, enable **Hear**, then select
the option to distinguish voices in the incoming consent dialog. This mode
uses the phone's own model and existing sign-in. All voices share the incoming
target and volume controls. Changing the target resets the voice numbers.
Update the [token broker](../translator-token-broker/README.md) for the
four-channel startup budget. Starting another call or changing languages
before the budget refills can delay new channels. While connecting, only
the last three segments are buffered. Earlier speech can be missed.
Only audio exposed by the embedded Zoom Web App as a WebRTC receiver is
available. If the meeting or client does not provide it, this mode cannot
translate the call. The standalone Zoom app is outside this route.

## Model and runtime

Both clients use [sherpa-onnx 2.0.4](https://github.com/k2-fsa/sherpa-onnx/releases/tag/v2.0.4)
and the WeSpeaker team's [VoxCeleb ResNet34-LM](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM)
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The
[ONNX export and examples](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models)
are used unchanged. The thresholds are experimental and were checked on a
small three-voice example, not calibrated for every language or device.
See [the asset script](../../scripts/translator-zoom-assets) for exact hashes.
