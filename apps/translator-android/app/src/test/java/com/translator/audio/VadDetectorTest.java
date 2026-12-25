package com.translator.audio;

import org.junit.Test;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Base64;
import java.util.Collections;
import java.util.List;
import java.util.Random;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.regex.Pattern;

import static org.junit.Assert.*;

public class VadDetectorTest {
    private static final Pattern LOG_PATTERN = Pattern.compile(
            "^direction=(mic|incoming)"
                    + " accepted_samples=\\d+"
                    + " analysed_samples=\\d+"
                    + " projected_samples=\\d+"
                    + " unanalysed_samples=\\d+"
                    + " dropped_frames=\\d+"
                    + " openings=\\d+"
                    + " discontinuities=\\d+"
                    + " transcript_events=\\d+"
                    + " inactive_transcript_events=\\d+"
                    + " max_infer_us=\\d+"
                    + " failed=(true|false)$");

    private static byte[] pcmOf(short[] samples) {
        ByteBuffer buf = ByteBuffer.allocate(samples.length * 2).order(ByteOrder.LITTLE_ENDIAN);
        for (short s : samples) {
            buf.putShort(s);
        }
        return buf.array();
    }

    private static byte[] tonePcm(int samples, double freqHz, double amplitude) {
        short[] data = new short[samples];
        for (int i = 0; i < samples; i++) {
            double v = Math.sin(2.0 * Math.PI * freqHz * i / VadDetector.SAMPLE_RATE) * amplitude;
            data[i] = (short) Math.round(v * 32767.0);
        }
        return pcmOf(data);
    }

    private static byte[] constantPcm(int samples, short value) {
        short[] data = new short[samples];
        Arrays.fill(data, value);
        return pcmOf(data);
    }

    private static VadDetector.Engine energyEngine(float rmsThreshold) {
        return (input, h, c) -> {
            double sum = 0.0;
            for (int i = VadDetector.CONTEXT_SAMPLES; i < VadDetector.INPUT_SAMPLES; i++) {
                double v = input[i];
                sum += v * v;
            }
            double rms = Math.sqrt(sum / VadDetector.WINDOW_SAMPLES);
            // Mutate h and c so tests can verify state progression and reset isolation.
            h[0] = (float) (h[0] * 0.5 + rms);
            c[0] += 1.0f;
            return rms >= rmsThreshold ? 0.9f : 0.05f;
        };
    }

    private static byte[] decodeBase64Frame(String frame) {
        return Base64.getDecoder().decode(frame);
    }

    private static LiveConnection.Frame encodeBase64Frame(byte[] pcm) {
        return new LiveConnection.Frame(Base64.getEncoder().encodeToString(pcm), pcm.length / 2);
    }

    @Test
    public void hp80FilterAttenuatesDcPassesHighFreqAndPreservesContextAndDoubleState() throws Exception {
        List<float[]> seenInputs = new ArrayList<>();
        List<Float> seenH0 = new ArrayList<>();
        VadDetector detector = new VadDetector((input, h, c) -> {
            seenInputs.add(input.clone());
            seenH0.add(h[0]);
            h[0] = 7.0f;
            c[0] = 9.0f;
            return 0.0f;
        });

        // Feed 4096 samples of large DC offset: HP80 should decay toward 0.
        detector.acceptPcm(constantPcm(4096, (short) 16384));
        assertEquals(8, seenInputs.size());
        // First window has zero initial 64-sample context.
        for (int i = 0; i < VadDetector.CONTEXT_SAMPLES; i++) {
            assertEquals(0.0f, seenInputs.get(0)[i], 0.0f);
        }
        // Subsequent windows carry the previous 64 filtered samples as prefix.
        for (int w = 1; w < seenInputs.size(); w++) {
            for (int i = 0; i < VadDetector.CONTEXT_SAMPLES; i++) {
                assertEquals(seenInputs.get(w - 1)[VadDetector.WINDOW_SAMPLES + i], seenInputs.get(w)[i], 0.0f);
            }
        }
        // After 256 ms (~4096 samples), DC component at 80 Hz HP is heavily attenuated (< 1e-3).
        float[] lastDc = seenInputs.get(seenInputs.size() - 1);
        assertTrue(Math.abs(lastDc[VadDetector.INPUT_SAMPLES - 1]) < 1e-3f);

        // Verify exact match against reference double-precision Butterworth HP80.
        double b0 = 0.9780304792065597, b1 = -1.9560609584131194, b2 = 0.9780304792065597;
        double a1 = -1.9555782403150352, a2 = 0.9565436765112031;
        double x1 = 0, x2 = 0, y1 = 0, y2 = 0;
        for (int i = 0; i < 512; i++) {
            double x = 16384 / 32768.0;
            double y = b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
            x2 = x1;
            x1 = x;
            y2 = y1;
            y1 = y;
            assertEquals((float) y, seenInputs.get(0)[VadDetector.CONTEXT_SAMPLES + i], 0.0f);
        }

        // Boundary resets filter, context, h, and c.
        detector.boundary();
        seenInputs.clear();
        seenH0.clear();
        // Feed 4 kHz tone: passes HP80 near unity gain.
        detector.acceptPcm(tonePcm(1024, 4000.0, 0.5));
        assertEquals(2, seenInputs.size());
        assertEquals(0.0f, seenH0.get(0), 0.0f);
        for (int i = 0; i < VadDetector.CONTEXT_SAMPLES; i++) {
            assertEquals(0.0f, seenInputs.get(0)[i], 0.0f);
        }
        float peak = 0.0f;
        for (int i = VadDetector.CONTEXT_SAMPLES; i < VadDetector.INPUT_SAMPLES; i++) {
            peak = Math.max(peak, Math.abs(seenInputs.get(1)[i]));
        }
        assertTrue("Expected 4 kHz tone to pass HP80 near unity, got peak=" + peak, peak > 0.45f);
    }

    @Test
    public void deterministicPartitions320_512_AndSeededMatchIdentically() throws Exception {
        // Build a 140,000-sample stream: silence -> burst 1 -> silence -> burst 2 -> tail.
        int totalSamples = 140_000;
        byte[] full = new byte[totalSamples * 2];
        byte[] burst1 = tonePcm(4_000, 1000.0, 0.5);
        byte[] burst2 = tonePcm(3_000, 1200.0, 0.5);
        System.arraycopy(burst1, 0, full, 12_000 * 2, burst1.length);
        System.arraycopy(burst2, 0, full, 75_000 * 2, burst2.length);

        VadDetector.Snapshot baseline = runPartitioned(full, new int[]{512}, true);
        VadDetector.Snapshot by320 = runPartitioned(full, new int[]{320}, true);
        VadDetector.Snapshot noRanges = runPartitioned(full, new int[]{320}, false);

        assertEquals(totalSamples, baseline.acceptedSamples());
        assertEquals((totalSamples / 512) * 512L, baseline.analysedSamples());
        assertEquals(totalSamples % 512, baseline.unanalysedSamples());
        assertTrue(baseline.openings() >= 2);
        assertTrue(baseline.projectedSamples() > 0 && baseline.projectedSamples() <= totalSamples);
        assertEquals(sumRanges(baseline.ranges()), baseline.projectedSamples());

        assertSnapshotMatches(baseline, by320);
        assertEquals(baseline.projectedSamples(), noRanges.projectedSamples());
        assertEquals(baseline.openings(), noRanges.openings());
        assertTrue(noRanges.ranges().isEmpty());

        Random rng = new Random(20261225L);
        for (int seedTrial = 0; seedTrial < 10; seedTrial++) {
            int[] pattern = new int[16];
            for (int i = 0; i < pattern.length; i++) {
                pattern[i] = 1 + rng.nextInt(2048);
            }
            VadDetector.Snapshot partitioned = runPartitioned(full, pattern, true);
            assertSnapshotMatches(baseline, partitioned);
        }
    }

    private static VadDetector.Snapshot runPartitioned(byte[] pcm, int[] chunkSamples, boolean recordRanges)
            throws Exception {
        VadDetector detector = new VadDetector(energyEngine(0.1f), recordRanges);
        int offset = 0;
        int idx = 0;
        while (offset < pcm.length) {
            int bytes = Math.min(pcm.length - offset, chunkSamples[idx % chunkSamples.length] * 2);
            detector.acceptPcm(Arrays.copyOfRange(pcm, offset, offset + bytes));
            offset += bytes;
            idx++;
        }
        detector.finish();
        return detector.snapshot();
    }

    private static void assertSnapshotMatches(VadDetector.Snapshot expected, VadDetector.Snapshot actual) {
        assertEquals(expected.acceptedSamples(), actual.acceptedSamples());
        assertEquals(expected.analysedSamples(), actual.analysedSamples());
        assertEquals(expected.projectedSamples(), actual.projectedSamples());
        assertEquals(expected.unanalysedSamples(), actual.unanalysedSamples());
        assertEquals(expected.openings(), actual.openings());
        assertEquals(expected.discontinuities(), actual.discontinuities());
        assertEquals(expected.ranges(), actual.ranges());
    }

    private static long sumRanges(List<VadDetector.Range> ranges) {
        long sum = 0;
        for (VadDetector.Range r : ranges) {
            assertTrue(r.end() > r.start());
            sum += r.end() - r.start();
        }
        return sum;
    }

    @Test
    public void silenceProducesZeroProjectionAndZeroOpenings() throws Exception {
        VadDetector detector = new VadDetector(energyEngine(0.01f), true);
        detector.acceptPcm(new byte[320 * 2 * 50]); // 16,000 samples (31 windows + 128 leftover)
        detector.finish();
        VadDetector.Snapshot snap = detector.snapshot();
        assertEquals(16_000, snap.acceptedSamples());
        assertEquals(31 * 512L, snap.analysedSamples());
        assertEquals(128, snap.unanalysedSamples());
        assertEquals(0, snap.projectedSamples());
        assertEquals(0, snap.openings());
        assertTrue(snap.ranges().isEmpty());
    }

    @Test
    public void overlappingIntervalsReopenWithoutDoubleCountingCapTailAndTrackTranscripts() throws Exception {
        // Trigger at window 20 (end=10240) -> [2560, 58240).
        // Hangover ends at 58240 (before window 114 at 58368).
        // Reopen at window 118 (end=60416) -> raw [52736, 108416), overlaps [52736, 58240)!
        // Merged range must be [2560, 108416), projected = 105856 (no double counting).
        // Non-overlapping reopen at window 240 (end=122880) -> [115200, 170880), capped at observed 123000.
        AtomicInteger windowIndex = new AtomicInteger();
        VadDetector detector = new VadDetector((input, h, c) -> {
            int w = windowIndex.incrementAndGet();
            return (w == 20 || w == 118 || w == 240) ? 0.8f : 0.1f;
        }, true);

        byte[] windowBytes = new byte[VadDetector.WINDOW_SAMPLES * 2];
        // No classification before the first measured window.
        detector.recordTranscript();
        for (int w = 1; w <= 25; w++) {
            detector.acceptPcm(windowBytes);
        }
        // Active at sample 25*512=12800 (< 58240) -> active transcript.
        detector.recordTranscript();
        for (int w = 26; w <= 115; w++) {
            detector.acceptPcm(windowBytes);
        }
        // At 115*512=58880 (>= 58240) -> inactive transcript.
        detector.recordTranscript();
        for (int w = 116; w <= 240; w++) {
            detector.acceptPcm(windowBytes);
        }
        // Add 120 partial samples (active tail extends to observed 123000 = 240*512 + 120).
        detector.acceptPcm(new byte[120 * 2]);
        // Active at 123000 (< 170880) -> active transcript.
        detector.recordTranscript();

        // Snapshot before finish must already include active tail without mutating state.
        VadDetector.Snapshot mid = detector.snapshot();
        long expectedSeq0 = (108_416L - 2_560L) + (123_000L - 115_200L);
        assertEquals(expectedSeq0, mid.projectedSamples());
        assertEquals(3, mid.openings());
        assertEquals(Arrays.asList(
                new VadDetector.Range(0, 2_560L, 108_416L),
                new VadDetector.Range(0, 115_200L, 123_000L)), mid.ranges());

        // Clear boundary while active closes sequence 0 at 123000 and resets for sequence 1.
        detector.boundary();
        // Idempotent second boundary with 0 samples seen does not double-count discontinuity.
        detector.boundary();
        // Reset invalidates the prior classification.
        detector.recordTranscript();

        // Sequence 1: 400 partial samples (< 512) must not combine with sequence 0's 120 leftover samples!
        detector.acceptPcm(new byte[400 * 2]);
        detector.finish();

        VadDetector.Snapshot snap = detector.snapshot();
        assertEquals(123_400L, snap.acceptedSamples());
        assertEquals(240 * 512L, snap.analysedSamples());
        assertEquals(520L, snap.unanalysedSamples());
        assertEquals(expectedSeq0, snap.projectedSamples());
        assertEquals(3, snap.openings());
        assertEquals(1, snap.discontinuities());
        assertEquals(5, snap.transcriptEvents());
        assertEquals(1, snap.inactiveTranscriptEvents());
        assertEquals(sumRanges(snap.ranges()), snap.projectedSamples());
    }

    @Test
    public void fullDuplexTwoDetectorsRemainCompletelyIsolated() throws Exception {
        VadDetector mic = new VadDetector(energyEngine(0.1f), true);
        VadDetector incoming = new VadDetector(energyEngine(0.1f), true);
        byte[] speech = tonePcm(320, 1000.0, 0.5);
        byte[] silence = new byte[320 * 2];

        for (int i = 0; i < 40; i++) {
            mic.acceptPcm(speech);
            incoming.acceptPcm(silence);
        }
        mic.recordTranscript();
        incoming.recordTranscript();
        mic.finish();
        incoming.finish();

        VadDetector.Snapshot micSnap = mic.snapshot();
        VadDetector.Snapshot inSnap = incoming.snapshot();
        assertEquals(1, micSnap.openings());
        assertEquals(micSnap.acceptedSamples(), micSnap.projectedSamples());
        assertEquals(0, micSnap.inactiveTranscriptEvents());
        assertEquals(0, inSnap.openings());
        assertEquals(0, inSnap.projectedSamples());
        assertEquals(1, inSnap.inactiveTranscriptEvents());
    }

    @Test
    public void observerOverflowLateProcessingBoundaryOrderAndNonBlockingStop() throws Exception {
        CountDownLatch enteredFirst = new CountDownLatch(1);
        CountDownLatch releaseFirst = new CountDownLatch(1);
        AtomicBoolean engineClosed = new AtomicBoolean();
        AtomicInteger callCount = new AtomicInteger();
        List<String> logs = Collections.synchronizedList(new ArrayList<>());

        VadObserver observer = new VadObserver(
                VadObserver.DIRECTION_MIC,
                2,
                VadDetectorTest::decodeBase64Frame,
                () -> new VadDetector.Engine() {
                    @Override
                    public float infer(float[] input576, float[] h, float[] c) throws Exception {
                        if (callCount.incrementAndGet() == 1) {
                            enteredFirst.countDown();
                            assertTrue(releaseFirst.await(5, TimeUnit.SECONDS));
                        }
                        return callCount.get() <= 3 ? 0.0f : 0.9f;
                    }

                    @Override
                    public void close() {
                        engineClosed.set(true);
                    }
                },
                logs::add,
                true);

        LiveConnection.Frame windowFrame = encodeBase64Frame(tonePcm(512, 1000.0, 0.5));
        // Frame 1 starts running and blocks on releaseFirst.
        observer.onFrame(windowFrame);
        assertTrue(enteredFirst.await(5, TimeUnit.SECONDS));

        // Enqueue 2 frames (fills capacity=2) + 2 overflow frames (dropped, non-blocking!).
        observer.onFrame(windowFrame);
        observer.onFrame(windowFrame);
        observer.onFrame(encodeBase64Frame(new byte[640])); // dropped #1
        observer.onFrame(encodeBase64Frame(new byte[384])); // dropped #2
        observer.onInputTranscript(); // Unknown audio, despite preceding silence.

        // Release slow worker so queued frames 2 and 3 drain before we send post-overflow frame 4.
        releaseFirst.countDown();
        long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(5);
        while (callCount.get() < 3 && System.nanoTime() < deadline) {
            Thread.sleep(5);
        }
        assertEquals(3, callCount.get());

        // Frame after overflow must trigger an automatic gap boundary (never combined with pre-overflow frames!).
        observer.onFrame(windowFrame);
        // Explicit boundary after frame 4 must not overtake frame 4.
        observer.onBoundary();
        observer.onFrame(windowFrame);
        observer.onInputTranscript();
        observer.close();
        // Frame after close must be ignored.
        observer.onFrame(windowFrame);

        VadObserver.Snapshot snap = observer.awaitClose(5_000);
        assertNotNull(snap);
        assertTrue(engineClosed.get());
        assertFalse(snap.failed());
        assertEquals(VadObserver.DIRECTION_MIC, snap.direction());
        assertEquals(2, snap.droppedFrames());
        // Five decoded frames plus 320 and 192 samples dropped by the observer.
        assertEquals(6 * 512L, snap.acceptedSamples());
        assertEquals(512L, snap.unanalysedSamples());
        assertEquals(5 * 512L, snap.analysedSamples());
        assertEquals(2, snap.discontinuities());
        assertEquals(2, snap.openings());
        assertEquals(2, snap.transcriptEvents());
        assertEquals(0, snap.inactiveTranscriptEvents());
        assertEquals(Arrays.asList(
                new VadDetector.Range(1, 0L, 512L),
                new VadDetector.Range(2, 0L, 512L)), snap.ranges());
        assertEquals(1, logs.size());
        assertTrue("Unexpected log format: " + logs.get(0), LOG_PATTERN.matcher(logs.get(0)).matches());
    }

    @Test
    public void lossRequiresANewScoredWindowEvenAcrossEnd() throws Exception {
        CountDownLatch entered = new CountDownLatch(1);
        CountDownLatch release = new CountDownLatch(1);
        CountDownLatch drained = new CountDownLatch(3);
        VadObserver observer = new VadObserver(VadObserver.DIRECTION_INCOMING, 2,
                VadDetectorTest::decodeBase64Frame, () -> (input, h, c) -> {
                    entered.countDown();
                    if (!release.await(5, TimeUnit.SECONDS)) throw new IllegalStateException();
                    drained.countDown();
                    return 0f;
                }, ignored -> {}, false);
        LiveConnection.Frame frame = encodeBase64Frame(new byte[1024]);
        observer.onFrame(frame);
        assertTrue(entered.await(5, TimeUnit.SECONDS));
        observer.onFrame(frame);
        observer.onFrame(frame);
        observer.onFrame(frame); // Dropped while the worker is blocked.
        observer.onBoundary();
        observer.onInputTranscript();
        release.countDown();
        assertTrue(drained.await(5, TimeUnit.SECONDS));
        observer.onFrame(encodeBase64Frame(new byte[640]));
        observer.onInputTranscript();
        observer.onFrame(encodeBase64Frame(new byte[384]));
        observer.onInputTranscript();
        observer.close();
        VadObserver.Snapshot snap = observer.awaitClose(5_000);
        assertNotNull(snap);
        assertFalse(snap.failed());
        assertEquals(1, snap.droppedFrames());
        assertEquals(3, snap.transcriptEvents());
        assertEquals(1, snap.inactiveTranscriptEvents());
    }

    @Test
    public void observerFaultsSetBoundedFailureFlagAndNeverLeakDetails() throws Exception {
        // 1. Engine open failure (e.g. SHA mismatch / missing model).
        List<String> initLogs = Collections.synchronizedList(new ArrayList<>());
        VadObserver initFault = new VadObserver(
                VadObserver.DIRECTION_INCOMING,
                4,
                VadDetectorTest::decodeBase64Frame,
                () -> {
                    throw new IllegalStateException("SECRET_PATH=/data/user/0/secret.onnx");
                },
                initLogs::add,
                false);
        LiveConnection.Frame frame = encodeBase64Frame(tonePcm(512, 1000.0, 0.5));
        initFault.onFrame(frame);
        initFault.onFrame(frame);
        initFault.onInputTranscript();
        initFault.close();
        VadObserver.Snapshot initSnap = initFault.awaitClose(5_000);
        assertNotNull(initSnap);
        assertTrue(initSnap.failed());
        assertEquals(1024L, initSnap.acceptedSamples());
        assertEquals(1024L, initSnap.unanalysedSamples());
        assertEquals(2, initSnap.droppedFrames());
        assertEquals(1, initSnap.transcriptEvents());
        assertEquals(0, initSnap.inactiveTranscriptEvents());
        assertEquals(1, initLogs.size());
        assertFalse(initLogs.get(0).contains("SECRET_PATH"));
        assertTrue(LOG_PATTERN.matcher(initLogs.get(0)).matches());
        assertTrue(initLogs.get(0).endsWith("failed=true"));

        // 2. Runtime inference fault mid-stream (NaN / exception) closes engine and drops subsequent frames.
        AtomicInteger inferCalls = new AtomicInteger();
        AtomicBoolean closed = new AtomicBoolean();
        List<String> inferLogs = Collections.synchronizedList(new ArrayList<>());
        VadObserver inferFault = new VadObserver(
                VadObserver.DIRECTION_MIC,
                8,
                VadDetectorTest::decodeBase64Frame,
                () -> new VadDetector.Engine() {
                    @Override
                    public float infer(float[] input576, float[] h, float[] c) {
                        int n = inferCalls.incrementAndGet();
                        if (n == 1) return 0.9f;
                        return Float.NaN;
                    }

                    @Override
                    public void close() {
                        closed.set(true);
                    }
                },
                inferLogs::add,
                false);
        inferFault.onFrame(frame);
        inferFault.onFrame(frame);
        inferFault.onFrame(frame);
        inferFault.onInputTranscript();
        inferFault.close();
        VadObserver.Snapshot inferSnap = inferFault.awaitClose(5_000);
        assertNotNull(inferSnap);
        assertTrue(inferSnap.failed());
        assertTrue(closed.get());
        assertEquals(2, inferCalls.get());
        assertEquals(512L, inferSnap.analysedSamples());
        assertEquals(1536L, inferSnap.acceptedSamples());
        assertEquals(1024L, inferSnap.unanalysedSamples());
        assertEquals(2, inferSnap.droppedFrames());
        assertEquals(1, inferSnap.transcriptEvents());
        assertEquals(0, inferSnap.inactiveTranscriptEvents());
        assertEquals(1, inferLogs.size());
        assertTrue(LOG_PATTERN.matcher(inferLogs.get(0)).matches());

        // 3. SHA-256 verification helper rejects single-bit corruption.
        byte[] sample = "silero-vad-check".getBytes(StandardCharsets.UTF_8);
        assertFalse(VadDetector.verifySha256(sample, VadDetector.MODEL_SHA256));
        assertTrue(VadDetector.verifySha256(new byte[0],
                "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"));
    }
}
