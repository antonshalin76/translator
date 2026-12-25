package com.translator.audio;

import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;

/** Pure stream VAD filter, windowing, and projected active-interval simulator. */
final class VadDetector {
    interface Engine extends AutoCloseable {
        float infer(float[] input576, float[] h, float[] c) throws Exception;

        @Override
        default void close() throws Exception {}
    }

    record Range(int sequence, long start, long end) {}

    record Snapshot(
            long acceptedSamples,
            long analysedSamples,
            long projectedSamples,
            long unanalysedSamples,
            long openings,
            long discontinuities,
            long transcriptEvents,
            long inactiveTranscriptEvents,
            long maxInferNanos,
            List<Range> ranges) {}

    static final int SAMPLE_RATE = 16_000;
    static final int WINDOW_SAMPLES = 512;
    static final int CONTEXT_SAMPLES = 64;
    static final int INPUT_SAMPLES = CONTEXT_SAMPLES + WINDOW_SAMPLES;
    static final int STATE_SIZE = 128;
    static final int PRE_ROLL_SAMPLES = 7_680;
    static final int HANGOVER_SAMPLES = 48_000;
    static final float THRESHOLD = 0.5f;
    static final String MODEL_RESOURCE = "silero_vad_v6.onnx";
    static final String MODEL_SHA256 = "4cbf549b8326f60f80f2536d9eefeb450a9abe83365a098031c89719f1be17d2";

    // 2-pole Butterworth high-pass at 80 Hz for 16 kHz PCM.
    private static final double B0 = 0.9780304792065597;
    private static final double B1 = -1.9560609584131194;
    private static final double B2 = 0.9780304792065597;
    private static final double A1 = -1.9555782403150352;
    private static final double A2 = 0.9565436765112031;

    private final Engine engine;
    private final List<Range> ranges;
    private final float[] window = new float[INPUT_SAMPLES];
    private final float[] h = new float[STATE_SIZE];
    private final float[] c = new float[STATE_SIZE];

    private double x1;
    private double x2;
    private double y1;
    private double y2;
    private int buffered;

    private int sequenceIndex;
    private long seqSamples;
    private long seqAnalysed;
    private boolean active;
    private long activeStart;
    private long activeEnd;
    private long seqClosedEnd;
    private long seqClosedProjected;

    private long acceptedSamples;
    private long analysedSamples;
    private long closedProjectedSamples;
    private long openings;
    private long discontinuities;
    private long transcriptEvents;
    private long inactiveTranscriptEvents;
    private long maxInferNanos;

    VadDetector(Engine engine) {
        this(engine, false);
    }

    VadDetector(Engine engine, boolean recordRanges) {
        this.engine = engine;
        this.ranges = recordRanges ? new ArrayList<>() : null;
    }

    static boolean verifySha256(byte[] data, String expectedHex) {
        if (data == null || expectedHex == null || expectedHex.length() != 64) {
            return false;
        }
        try {
            MessageDigest digest = MessageDigest.getInstance("SHA-256");
            byte[] hash = digest.digest(data);
            StringBuilder hex = new StringBuilder(64);
            for (byte b : hash) {
                hex.append(Character.forDigit((b >>> 4) & 0xf, 16));
                hex.append(Character.forDigit(b & 0xf, 16));
            }
            return expectedHex.equals(hex.toString());
        } catch (NoSuchAlgorithmException e) {
            return false;
        }
    }

    void acceptPcm(byte[] pcm) throws Exception {
        if (pcm == null || pcm.length == 0) {
            return;
        }
        if ((pcm.length & 1) != 0) {
            throw new IllegalArgumentException("Incomplete PCM sample");
        }
        int count = pcm.length >>> 1;
        for (int i = 0; i < count; i++) {
            int offset = i << 1;
            short sample = (short) ((pcm[offset] & 0xff) | (pcm[offset + 1] << 8));
            double x = sample / 32768.0;
            double y = B0 * x + B1 * x1 + B2 * x2 - A1 * y1 - A2 * y2;
            x2 = x1;
            x1 = x;
            y2 = y1;
            y1 = y;
            window[CONTEXT_SAMPLES + buffered++] = (float) y;
            acceptedSamples++;
            seqSamples++;
            if (buffered == WINDOW_SAMPLES) {
                runWindow();
            }
        }
    }

    private void runWindow() throws Exception {
        long start = System.nanoTime();
        float prob = engine.infer(window, h, c);
        long elapsed = System.nanoTime() - start;
        if (elapsed > maxInferNanos) {
            maxInferNanos = elapsed;
        }
        if (!Float.isFinite(prob)) {
            throw new IllegalStateException("Non-finite VAD probability");
        }
        System.arraycopy(window, WINDOW_SAMPLES, window, 0, CONTEXT_SAMPLES);
        buffered = 0;
        seqAnalysed += WINDOW_SAMPLES;
        analysedSamples += WINDOW_SAMPLES;
        observeProbability(prob, seqAnalysed);
    }

    private void observeProbability(float prob, long windowEnd) {
        if (active && windowEnd >= activeEnd) {
            closeActive(activeEnd);
        }
        if (prob >= THRESHOLD) {
            if (!active) {
                openings++;
                long start = Math.max(seqClosedEnd, Math.max(0L, windowEnd - PRE_ROLL_SAMPLES));
                active = true;
                activeStart = start;
                activeEnd = windowEnd + HANGOVER_SAMPLES;
            } else {
                activeEnd = windowEnd + HANGOVER_SAMPLES;
            }
        }
    }

    private void closeActive(long end) {
        long clamped = Math.max(activeStart, end);
        seqClosedProjected += clamped - activeStart;
        seqClosedEnd = clamped;
        appendRange(ranges, sequenceIndex, activeStart, clamped);
        active = false;
    }

    private static void appendRange(List<Range> target, int sequence, long start, long end) {
        if (target == null || end <= start) {
            return;
        }
        if (!target.isEmpty()) {
            Range last = target.get(target.size() - 1);
            if (last.sequence() == sequence && last.end() == start) {
                target.set(target.size() - 1, new Range(sequence, last.start(), end));
                return;
            }
        }
        target.add(new Range(sequence, start, end));
    }

    boolean isProjectedActive() {
        return active && seqSamples < activeEnd;
    }

    void recordTranscript() {
        transcriptEvents++;
        if (seqAnalysed > 0 && !isProjectedActive()) {
            inactiveTranscriptEvents++;
        }
    }

    /** Close observation of the current sequence at samples seen and reset state for the next. */
    void boundary() {
        if (seqSamples == 0) {
            return;
        }
        if (active) {
            closeActive(Math.min(activeEnd, seqSamples));
        }
        closedProjectedSamples += seqClosedProjected;
        discontinuities++;
        resetSequence();
        sequenceIndex++;
    }

    /** Commit any active tail at stream end without recording a discontinuity. */
    void finish() {
        if (active) {
            closeActive(Math.min(activeEnd, seqSamples));
        }
        closedProjectedSamples += seqClosedProjected;
        seqClosedProjected = 0;
    }

    private void resetSequence() {
        x1 = 0.0;
        x2 = 0.0;
        y1 = 0.0;
        y2 = 0.0;
        buffered = 0;
        Arrays.fill(window, 0.0f);
        Arrays.fill(h, 0.0f);
        Arrays.fill(c, 0.0f);
        seqSamples = 0;
        seqAnalysed = 0;
        active = false;
        activeStart = 0;
        activeEnd = 0;
        seqClosedEnd = 0;
        seqClosedProjected = 0;
    }

    Snapshot snapshot() {
        long activeTail = active ? Math.max(0L, Math.min(activeEnd, seqSamples) - activeStart) : 0L;
        long totalProjected = closedProjectedSamples + seqClosedProjected + activeTail;
        List<Range> outRanges;
        if (ranges == null) {
            outRanges = Collections.emptyList();
        } else {
            List<Range> copy = new ArrayList<>(ranges);
            if (active) {
                appendRange(copy, sequenceIndex, activeStart, Math.min(activeEnd, seqSamples));
            }
            outRanges = Collections.unmodifiableList(copy);
        }
        return new Snapshot(
                acceptedSamples,
                analysedSamples,
                totalProjected,
                acceptedSamples - analysedSamples,
                openings,
                discontinuities,
                transcriptEvents,
                inactiveTranscriptEvents,
                maxInferNanos,
                outRanges);
    }
}
