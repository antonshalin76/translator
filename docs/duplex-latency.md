# Duplex latency plan and validation

Comparison against v0.4.0 (`9c9a5b0`), 2026-12-17. Tests ran on Linux and a
POCO X3 Pro running Android 12. The project uses Gemini 4 Live Translate.

## Acceptance plan

1. Establish a baseline at each changed service. Rerun its checks after
   each change. Count preserved samples and channel assignments alongside
   elapsed time. Retain the existing anti-click thresholds.
2. Isolate desktop session startup, reconfiguration and recovery. In both
   directions, block or reject one session and observe ordered PCM through
   its peer. Also cover all sessions failing and stop during startup.
3. Match the microphone tone directly and lock incoming audio to Kore.
   Add negotiated streaming for a saved voice with cancellation, a bounded
   initial buffer, explicit completion, and legacy WAV support.
4. Overlap mixed Zoom startup with recognition. Test uncertain speech,
   speaker changes, backlog and turn boundaries. Independently test separate
   WebRTC tracks before mixing, delayed setup, removal and capacity.
5. Check broker compatibility on loopback, preserve login state, deploy
   with a timed rollback at idle, and verify HTTPS and device sign-in.
   Compare real-time pacing separately from time to first audio.

## Observations

| Change | Check and result |
| --- | --- |
| Rust duplex | Previously the fourth microphone failure stopped the listener. With the same fault, 28 of 28 incoming frames survived in order. The reverse test preserved 8 of 8. A cold start with one blocked session delivered 4 of 4 peer frames before the block cleared. |
| Desktop startup | A single busy speaker session now starts on the next attempt. A persistent transport rejection stops after four opens including the initial one. Disabling the last direction during a stalled reconnect completed within the 5 s test bound, ahead of the 15 s opening timeout. Only the caller that received a timely startup acknowledgment can report the translator as running. |
| Desktop playout | Twenty 250 ms bursts yielded 120,000 samples with maximum adjacent step 35 on the smooth test signal. The idle fade remained at 5,260 ms. Existing 160 ms playback request, 80 ms preroll with 100 ms cap, 260 ms idle delay, 560 ms cushion, seven 20 ms tail frames and 10 ms fade were preserved. |
| Original audio after stop | On PipeWire 1.0.5 two silent microphone reconnects produced 1,556 and 1,508 full-scale samples. Requesting the same 1,024-frame quantum at 48 kHz without the extra loopback delay kept 20 microphone and 20 speaker attachments quiet. A four-second 440 Hz test retained 1,750 measured interior cycles with no gaps. Relative tone onset on the virtual microphone moved from 64 ms to the same sample as the input in this fixture. |
| Local synthesis on POCO | Qwen3-TTS 1.7B took 21.02 s cold and 15.68 s warm for about 1.76 s and 1.84 s of sound. Warm real-time factor 8.52 exceeds the limit of 1. Removed this Android mode. No migration or deletion of saved samples. |
| Streamed synthesis | The Go decoder against Gemini Flash Lite TTS with Kore took 2,615 / 791 / 1,381 ms to get 11,400 / 1,360 / 5,720 ms of audio. The Android startup rule would have released at 1,047 / 551 / 528 ms, saving 1,568 / 240 / 853 ms over waiting for these same responses. No later packet missed its simulated deadline. A personal voice and the phone network were not part of these timings. |
| Framing | Go and Android partition tests preserved exact PCM including the final short block. The gate requires at least 320 ms and observed production at playback speed or faster, or a complete response. Early EOF fails the phrase without replay. |
| Fragmented TTS | A 2,186,617-byte JSON stream of 768 small packets previously failed after 1,554,432 decoded bytes. The corrected Go decoder delivered all 1,572,864 bytes. The 1.5 MiB limit on audio remains in force. The streamed JSON limit is 3 MiB. |
| Mixed Zoom | In a local ABBA comparison with 250 ms simulated setup, time to first classified input fell from 1,823 to 1,570.5 ms. Two of ten held-out windows could start 768 ms early. All ten labels and 245,760 samples were preserved. Mean first dispatch point fell from 1,536 to 1,382.4 ms before inference. |
| Stalled Zoom sends | With the early half already in flight, a delayed socket write used to evict its second half as three more windows arrived. The queue now retains that tail plus three windows and keeps the turn boundary after the tail. Tested on Node and Android. |
| Separate WebRTC tracks | On POCO two simultaneous tones at 420 and 1,050 Hz arrived on different tracks. Closing one left the other active. A local TLS fixture withheld one handshake for 110 frames (3.52 s of PCM). The old 96-frame queue failed, the new one passed all 110 frames in order. After a 503 during 170 queued frames the receiver kept the newest 160, retried once and drained them in order. A 429 had no retry. |
| Broker and phone | In the initial streaming rollout isolated and production health checks both returned HTTP 200. The production binary was backed up, the login count stayed unchanged and HTTPS was verified again after restart. On POCO the existing login minted a token in 1,326 / 1,260 / 1,421 ms. The constrained incoming connection reached listening state 1,837 / 1,972 / 2,031 ms later. |
| POCO classifier | Median full-window classification took 143 ms at baseline and 141.5 / 147 / 151.5 ms across three subsequent runs of six samples. Two of ten held-out windows matched early, as on Linux. These small samples do not establish a CPU speedup. |
| Returning speech | A two-second WebRTC statistics interval could hide a short reply from a stalled receiver. The JavaScript fixture with a hung statistics read now forwards the first returning PCM frame under a fresh ID. A late acknowledgment for the old ID cannot release the next frame. |

## Post-deployment checks

After the broker update the POCO reused its saved login. The token took
1,124 ms and Gemini setup took another 1,833 ms. These are connection times.

On Linux the release daemon ran against an isolated PipeWire graph. Synthetic
Russian and English speech played simultaneously with original gains at zero.
In one run the first active 10 ms block at RMS 180 reached the virtual microphone
after 2,590 ms and the headphone monitor after 2,150 ms, relative to each input.
Both outputs were silent when translation stopped. This single trial excludes
physical devices and meeting clients and cannot establish a latency improvement.

## Sustained rate

Send synthetic English FLite speech at 16 kHz in 20 ms frames over separate
WebSockets. Target Russian. Queue returned 24 kHz PCM on a simulated
real-time clock, starting each packet at the later of arrival or the previous
packet's playout end. Detect activity in 10 ms blocks at RMS 180 on PCM16.
These measurements exclude the physical speaker, capture device and call client.

* For 36 phrases over four simultaneous sessions, each returned 112 s of PCM
  including silence. First activity lag ranged from 1.61 to 2.08 s. Last
  activity lag ranged from 2.93 to 4.24 s. The longer interval between
  the first and last sounds can include target-language timing and pauses.
  The same 12 sentences were repeated three times. One session returned an
  extra final word from the beginning of the sequence in its transcript.
  Transcription alone cannot establish whether that word was audible.
* For 24 phrases over two sessions, sampled queue depths every 10 s from
  10 to 70 s were 366–380 ms for Live replication and 381–383 ms for Kore.
  Neither queue ran dry after starting. Playout offsets stayed at 1,902 and
  1,767 ms respectively even while speech boundaries moved within the PCM.
  Adding a message broker to this direct path would not correct that movement.

The capacity test for a synthesis stage is elapsed production time divided
by resulting audio duration. A sustained ratio above 1 grows the backlog
under continuous speech. At 8.52, a single serial worker would accumulate
about 7.52 seconds of work per second of new speech at equal phrase lengths.
Overlapping network waits can reduce startup time. A cache only helps when
work is reusable. Translator keeps the audio queues in memory per session
and does not cache conversations.

## Verification commands

Run the workspace and sidecar checks from the repository root. The mock
sidecar uses the project's Python environment. Its audio devices are fixtures.

```bash
RUST_TEST_THREADS=1 cargo test --workspace
(cd sidecar && uv run --frozen pytest -q)
(cd apps/translator-ui && bun test src/*.test.ts && bun run build)
(cd apps/translator-zoom && npm test)
(cd apps/translator-token-broker && go test -race -count=1 ./... && go vet ./...)
(cd apps/translator-android && node --test tests/*.test.mjs)
```

Use the [Android build and test instructions](../apps/translator-android/README.md#build-and-test)
for the JVM decoder tests, on-device TLS fixtures and optional signed-in
connection check. The live timing observations above are separate from
the automated fixture runs.

## Remaining acceptance work

Verify a consented two-ended meeting with a shared clock, matched solo and
duplex trials, a headset and speakerphone. Check first meaningful word, middle
and tail lag, repeated or missing words, echo and audible discontinuities.
Compare at least 100 matched trials before claiming a p95 change below 100 ms.
Check temperature and sustained processing on the phone. Controlled digital
tests cannot establish acoustic quality or prove a meeting exposes independent
people. Keep the mixed classifier experimental.
