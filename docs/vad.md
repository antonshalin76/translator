# Speech detection and quiet replies

## What reaches Gemini

The regular Linux sidecar and Android microphone and media capture send
20 ms frames in capture order. A separate level adjustment can lift a
faint reply after 1.5 seconds of near silence. Each direction analyzes
the current frame and sends it on the existing schedule. No audio waits
for a decision. Early frames go through at their original level.

The first weak onset opens a single 160 ms detection window. The signal
must vary in power across complete frames and show a peaked, periodic
waveform. A partial first frame alone cannot establish modulation.
Gain ramps up to 8× for at most three seconds, falls on a stronger
signal or 240 ms of quiet, and resets on a capture gap of a second.
This heuristic can miss quiet speech or boost speech-like background
sounds. It adds no packets and makes no decisions about ending a turn.

Only the copy for translation changes. Local playback, the original
microphone mix, activity checks and speaker identification use the source.
Incoming WebView audio and separate Zoom voices use different frame sizes
and keep their existing signal path. The outgoing web-call microphone
uses the same 20 ms path as other microphone capture. Disabling the
observer below affects measurement only.

## Rollout plan

1. Observe each direction independently. Keep the original audio, translation,
   mixing, recovery and playback timing unchanged. Count accepted audio once,
   including when a queued frame succeeds on a new connection.
2. Compare the candidate with continuous delivery offline. Include quiet speech,
   short replies, overlapping speakers, silence, clicks, hiss and fan noise.
   Replay the same PCM on Linux and Android. Exercise dropped analysis frames,
   failed model loading, connection replacement, turn boundaries and stop.
3. Compare with actual input transcription activity. A transcription arriving
   during predicted inactivity warrants investigation. It can represent a late
   result from earlier speech. The count alone cannot establish word loss.
   A marker before the first scored window, during lost coverage or while a
   Linux SDK or Zoom WebSocket write is unresolved counts only toward total events. Each
   discontinuity requires a new full window. A Zoom slot collects only a
   count until its first accepted audio. A slot with no audio starts no worker.
   Only accepted samples advance the projected interval. Delays in processing
   a marker cannot insert silence. A short Zoom session drains accepted audio
   in the background even if its worker is still starting when the slot closes.
4. Keep audio suppression disabled until paired live tests show fewer transmitted
   audio tokens without new missing words, duplicates, audible gaps or clicks.
   Compare translation accuracy and p50/p95 latency separately during continuous
   speech and on the first reply after a long pause. Include the cost of opening
   a new session and sending buffered audio. Run both directions together.

## What the estimate means

Each observer runs Silero VAD v6 on the CPU. A second-order 80 Hz high-pass
filter removes low frequencies only from the analysis copy. Input is mono
16 kHz signed PCM. Every 512 samples the model uses 64 previous samples and
its own recurrent state. Neither is shared across channels.

At probability 0.5 or higher the candidate would include up to 480 ms of prior
audio and continue for three seconds after the latest detection. Overlapping
intervals count once. The history represents already captured audio. It cannot
eliminate the time needed to recognize speech. Missing analysis and discarded
work must be excluded from any estimate of savings.

This version leaves transmission under the control of the existing source
and connection lifecycle. No additional audio goes to Gemini for measurement.
The observer has no control over the audio that reaches the speakers, virtual
microphone, voice clone or original mix. Listening to a television or hearing
echo can trigger a speech detector even when the intended speaker is silent.

## Quality limits

An earlier offline comparison used one human Russian recording and synthetic
English speech. Two quiet Russian phrases under loud simulated fan noise were
missed. Removing pauses also increased the word errors on one quiet English
sample from zero to one out of 183 words. A detector that skips all audio in
these cases would look efficient while losing speech. Keep these examples in
the replay and report any missed speech separately from idle time.

## Model

The [Silero model](https://github.com/snakers4/silero-vad) is the
[v6 ONNX export used by faster-whisper 1.2.1](https://github.com/SYSTRAN/faster-whisper/tree/v1.2.1/faster_whisper/assets).
The preparation script verifies the artifact before use. Model weights stay
outside the repository. No microphone access is needed to prepare the model.

### Preparing the observer

Run `scripts/translator-vad-assets` once on Linux and `uv sync --locked` in
`sidecar`. The verified file is `silero_vad_v6.onnx` in
`${TRANSLATOR_VAD_DIR:-$HOME/.cache/translator/vad}`. Its SHA-256 is
`4cbf549b8326f60f80f2536d9eefeb450a9abe83365a098031c89719f1be17d2`.
The Linux Zoom player also needs that environment and the sidecar's local
`.venv`. The player starts a local analysis process on first accepted audio
for each voice. It passes PCM and activity markers over a private pipe.

The Android build runs the same preparation step, packages the verified
model and includes [ONNX Runtime](https://onnxruntime.ai/docs/get-started/with-java.html).
Licenses are bundled in `assets/vad-notices.txt`. Set the Gradle property
`-PvadObserver=false` to build without the model or observer activation.
Set `TRANSLATOR_VAD_SHADOW=0` before starting a Linux process to opt out.
Runtime model errors affect analysis only. Neither application downloads a
replacement model during a call.

### Reading the counters

* On Linux look for `$XDG_RUNTIME_DIR/translator/vad-*.json`, or beside
  the sidecar socket if no runtime directory is set. Reports replace the
  previous report for the same direction. The JSON files use mode 0600.
* On Android use `adb logcat -s TranslatorVad:I` and stop the session to see
  one summary per connection. A single direction can have multiple
  connections during a call. The log contains counters and a direction label.
* Check `failed`, drop counts, discontinuities and unanalysed samples first.
  Both platforms count transport-accepted samples even when the observer
  cannot process them. Android also reports dropped frames separately.
  Compare projected duration against captured duration only on complete
  runs. A final partial 512-sample window can lack a score even while its
  samples fall in an already open interval. Never treat an unscored tail
  as confirmed silence. There are no saved voice clips or transcript strings.

### Pause experiment on 2026-12-25

The following test used an isolated sender, with four simultaneous Live
sessions and eight synthetic phrases in each language. The two methods used
the same timed PCM. The candidate sent the projected intervals and ended input
between them, keeping the connection open. The production observer never
issues these end signals. Latencies in milliseconds run from marked speech
onset to receipt of the first returned PCM block over 100 RMS (PCM16).
Percentiles exclude missing replies.

| Direction | Method | Input seconds | Replies | p50 | p95 |
|---|---|---:|---:|---:|---:|
| RU → EN | Continuous | 56 | 8/8 | 2116 | 2277 |
| RU → EN | Projected | 36.544 | 8/8 | 2687 | 3310 |
| EN → RU | Continuous | 56 | 7/8 | 2088 | 2335 |
| EN → RU | Projected | 36 | 6/8 | 2281 | 2317 |

All sixteen marked speech spans fell within projected intervals. An additional
short reply was missing in English and one phrase changed meaning. A Russian
phrase improved. Reported input audio tokens summed to 2750 vs 1775. These
are usage messages from one small run, without billing reconciliation, local
playback time or full reconnect latency. This does not establish a causal
effect or a dependable savings rate. It fails the quality and latency criteria.

Linux and POCO produced identical model inputs and the same intervals for
both synthetic streams and the noise control. In offline replay all 22
estimated Russian starts survived across eight variants, and all 64 short
reply cases were detected. Both phrases under loud fan noise were still
missed. In this run the quiet English reference had zero word errors out
of 183 in both variants. That result does not invalidate the earlier miss.
Keep the existing source pauses. Do not gate speech or apply blanket noise
suppression, gain or EQ to the live PCM on this evidence.

### Continuous comparison on 2026-12-25

Two further paired runs used 448 seconds of synthetic audio across eight
connections. Both branches sent continuous 20 ms frames. The second set
used different phrases and more quiet examples. We refined the detector
offline and checked the resulting PCM against the exact bytes sent in both
runs. The latency definition above excludes speaker playback and local TTS.

| Direction | Replies, original → adjusted | p50, ms | p95, ms |
|---|---|---|---|
| RU → EN | 16 → 16 of 16 | 2112 → 2123 | 2381 → 2363 |
| EN → RU | 12 → 14 of 16 | 2088 → 2078 | 2208 → 2416 |
| Both | 28 → 30 of 32 | 2101 → 2101 | 2358 → 2368 |
| Same 28 answered in both branches | 28 → 28 | 2101 → 2101 | 2358 → 2357 |

Nine phrases had level changes. Two replies returned and two changed
meaning in the intended direction. Two omissions remained. Among the
seven adjusted phrases answered in both branches, all seven arrived
later, with median paired difference +10 ms and p95 latency rising from
2117 to 2360 ms. English input p95 increased by 119.5 ms even when
restricted to common replies. Identical input also showed substantial
timing variation. These small samples cannot establish an overall speedup
or rule out a tail latency regression. Both branches reported 5500 input
tokens. No savings are expected from continuous delivery.
