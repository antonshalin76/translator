package com.translator.audio;

import android.util.Base64;
import android.util.Log;

import org.json.JSONException;
import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.FloatBuffer;
import java.util.ArrayDeque;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Optional;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.function.Consumer;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OnnxValue;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;

/** Shadow-only asynchronous VAD observer for a single LiveConnection stream. */
final class VadObserver {
    static final String LOG_TAG = "TranslatorVad";
    static final String DIRECTION_MIC = "mic";
    static final String DIRECTION_INCOMING = "incoming";
    static final int DEFAULT_CAPACITY = 128;

    interface Decoder {
        byte[] decode(String wireFrame) throws Exception;
    }

    interface EngineFactory {
        VadDetector.Engine open() throws Exception;
    }

    record Snapshot(
            String direction,
            long acceptedSamples,
            long analysedSamples,
            long projectedSamples,
            long unanalysedSamples,
            long droppedFrames,
            long openings,
            long discontinuities,
            long transcriptEvents,
            long inactiveTranscriptEvents,
            long maxInferNanos,
            boolean failed,
            List<VadDetector.Range> ranges) {
        String formatLog() {
            return String.format(Locale.US,
                    "direction=%s accepted_samples=%d analysed_samples=%d projected_samples=%d "
                            + "unanalysed_samples=%d dropped_frames=%d openings=%d discontinuities=%d "
                            + "transcript_events=%d inactive_transcript_events=%d max_infer_us=%d failed=%s",
                    direction, acceptedSamples, analysedSamples, projectedSamples,
                    unanalysedSamples, droppedFrames, openings, discontinuities,
                    transcriptEvents, inactiveTranscriptEvents, maxInferNanos / 1_000L, failed);
        }
    }

    private static final Object BOUNDARY = new Object();

    private static final class TranscriptRun {
        int count = 1;
    }

    private final Object lock = new Object();
    private final ArrayDeque<Object> queue = new ArrayDeque<>();
    private final CountDownLatch done = new CountDownLatch(1);
    private final String direction;
    private final int capacity;
    private final Decoder decoder;
    private final EngineFactory engineFactory;
    private final Consumer<String> logger;
    private final boolean recordRanges;

    private int queuedFrames;
    private long acceptedSamples;
    private long droppedFrames;
    private long transcriptEvents;
    private boolean gapPending;
    private long lastFrameNs;
    private boolean closed;
    private boolean failed;
    private volatile Snapshot finalSnapshot;

    static VadObserver start(String direction) {
        if (!BuildConfig.VAD_OBSERVER) return null;
        try {
            return new VadObserver(direction);
        } catch (RuntimeException | LinkageError unavailable) {
            return null;
        }
    }

    VadObserver(String direction) {
        this(direction, DEFAULT_CAPACITY, VadObserver::decodeWireAudio, VadObserver::openOrtEngine,
                line -> Log.i(LOG_TAG, line), false);
    }

    VadObserver(String direction, int capacity, Decoder decoder, EngineFactory engineFactory,
                Consumer<String> logger, boolean recordRanges) {
        if (!DIRECTION_MIC.equals(direction) && !DIRECTION_INCOMING.equals(direction)) {
            throw new IllegalArgumentException("Unsupported VAD direction");
        }
        if (capacity <= 0) {
            throw new IllegalArgumentException("Queue capacity must be positive");
        }
        this.direction = direction;
        this.capacity = capacity;
        this.decoder = decoder;
        this.engineFactory = engineFactory;
        this.logger = logger;
        this.recordRanges = recordRanges;
        Thread worker = new Thread(this::run, "translator-vad-" + direction);
        worker.setDaemon(true);
        worker.start();
    }

    void onFrame(LiveConnection.Frame frame) {
        synchronized (lock) {
            if (closed) {
                return;
            }
            acceptedSamples += frame.samples();
            if (failed) {
                droppedFrames++;
                return;
            }
            if (queuedFrames >= capacity) {
                droppedFrames++;
                gapPending = true;
                return;
            }
            long now = System.nanoTime();
            if (gapPending || lastFrameNs != 0 && now - lastFrameNs >= TimeUnit.SECONDS.toNanos(2)) {
                enqueueBoundaryLocked();
                gapPending = false;
            }
            lastFrameNs = now;
            queue.addLast(frame.wire());
            queuedFrames++;
            lock.notify();
        }
    }

    void onBoundary() {
        synchronized (lock) {
            if (closed) {
                return;
            }
            gapPending = false;
            // A transcript between two boundaries does not start a new stream.
            if (lastFrameNs != 0) enqueueBoundaryLocked();
            lastFrameNs = 0;
            lock.notify();
        }
    }

    void onInputTranscript() {
        synchronized (lock) {
            if (closed) {
                return;
            }
            // Missing audio has no speech classification. Only count the event.
            transcriptEvents++;
            if (gapPending || failed) return;
            Object tail = queue.peekLast();
            if (tail instanceof TranscriptRun run) {
                run.count++;
            } else {
                queue.addLast(new TranscriptRun());
            }
            lock.notify();
        }
    }

    void close() {
        synchronized (lock) {
            if (closed) {
                return;
            }
            closed = true;
            lock.notifyAll();
        }
    }

    Snapshot awaitClose(long timeoutMs) throws InterruptedException {
        if (!done.await(timeoutMs, TimeUnit.MILLISECONDS)) {
            return null;
        }
        return finalSnapshot;
    }

    private void enqueueBoundaryLocked() {
        if (queue.peekLast() != BOUNDARY) {
            queue.addLast(BOUNDARY);
        }
    }

    private void markFailed() {
        synchronized (lock) {
            failed = true;
        }
    }

    private void run() {
        VadDetector.Engine engine = null;
        VadDetector detector;
        try {
            engine = engineFactory.open();
        } catch (Throwable t) {
            markFailed();
        }
        detector = new VadDetector(engine, recordRanges);
        try {
            while (true) {
                Object item;
                synchronized (lock) {
                    while (queue.isEmpty() && !closed) {
                        try {
                            lock.wait();
                        } catch (InterruptedException ignored) {
                            // Wait for explicit close() so queued events finish in order.
                        }
                    }
                    if (queue.isEmpty()) {
                        break;
                    }
                    item = queue.removeFirst();
                    if (item instanceof String) {
                        queuedFrames--;
                    }
                }
                if (item == BOUNDARY) {
                    detector.boundary();
                } else if (item instanceof TranscriptRun run) {
                    // An earlier frame can fail after this event was queued.
                    if (failed) continue;
                    for (int i = 0; i < run.count; i++) {
                        detector.recordTranscript();
                    }
                } else if (item instanceof String wireFrame) {
                    boolean skip;
                    synchronized (lock) {
                        skip = failed;
                        if (skip) {
                            droppedFrames++;
                        }
                    }
                    if (skip) {
                        continue;
                    }
                    try {
                        byte[] pcm = decoder.decode(wireFrame);
                        if (pcm != null && pcm.length > 0) {
                            detector.acceptPcm(pcm);
                        }
                    } catch (Throwable t) {
                        synchronized (lock) {
                            failed = true;
                            droppedFrames++;
                        }
                        detector.boundary();
                    }
                }
            }
        } finally {
            detector.finish();
            if (engine != null) {
                try {
                    engine.close();
                } catch (Throwable ignored) {
                    markFailed();
                }
            }
            VadDetector.Snapshot state = detector.snapshot();
            long dropped;
            boolean hasFailed;
            synchronized (lock) {
                dropped = droppedFrames;
                hasFailed = failed;
            }
            Snapshot report = new Snapshot(
                    direction,
                    acceptedSamples,
                    state.analysedSamples(),
                    state.projectedSamples(),
                    acceptedSamples - state.analysedSamples(),
                    dropped,
                    state.openings(),
                    state.discontinuities(),
                    transcriptEvents,
                    state.inactiveTranscriptEvents(),
                    state.maxInferNanos(),
                    hasFailed,
                    state.ranges());
            finalSnapshot = report;
            try {
                logger.accept(report.formatLog());
            } catch (Throwable ignored) {
                // Logging failure must never escape the background observer.
            } finally {
                done.countDown();
            }
        }
    }

    static byte[] decodeWireAudio(String wireFrame) throws JSONException {
        JSONObject root = new JSONObject(wireFrame);
        JSONObject realtime = root.optJSONObject("realtimeInput");
        JSONObject audio = realtime == null ? null : realtime.optJSONObject("audio");
        if (audio == null) {
            return null;
        }
        Object raw = audio.opt("data");
        if (!(raw instanceof String data) || data.isEmpty()) {
            return null;
        }
        byte[] pcm = Base64.decode(data, Base64.DEFAULT);
        if ((pcm.length & 1) != 0) {
            throw new IllegalArgumentException("Incomplete PCM sample");
        }
        return pcm;
    }

    static byte[] loadModelBytes() throws IOException {
        ClassLoader loader = VadObserver.class.getClassLoader();
        InputStream in = loader == null
                ? VadObserver.class.getResourceAsStream(VadDetector.MODEL_RESOURCE)
                : loader.getResourceAsStream("com/translator/audio/" + VadDetector.MODEL_RESOURCE);
        if (in == null) {
            throw new IOException("Missing VAD model resource");
        }
        try (InputStream stream = in) {
            ByteArrayOutputStream out = new ByteArrayOutputStream(1_300_000);
            byte[] buf = new byte[16_384];
            int n;
            while ((n = stream.read(buf)) != -1) {
                out.write(buf, 0, n);
            }
            return out.toByteArray();
        }
    }

    static VadDetector.Engine openOrtEngine() throws Exception {
        return createOrtEngine(loadModelBytes());
    }

    static VadDetector.Engine createOrtEngine(byte[] modelBytes) throws Exception {
        if (!VadDetector.verifySha256(modelBytes, VadDetector.MODEL_SHA256)) {
            throw new IllegalStateException("VAD model SHA-256 mismatch");
        }
        return new OrtEngine(modelBytes);
    }

    private static final class OrtEngine implements VadDetector.Engine {
        private static final long[] INPUT_SHAPE = {1L, VadDetector.INPUT_SAMPLES};
        private static final long[] STATE_SHAPE = {1L, 1L, VadDetector.STATE_SIZE};

        private final OrtEnvironment env;
        private final OrtSession session;
        private final Map<String, OnnxTensor> inputs = new HashMap<>(4);

        OrtEngine(byte[] modelBytes) throws OrtException {
            env = OrtEnvironment.getEnvironment();
            try (OrtSession.SessionOptions options = new OrtSession.SessionOptions()) {
                options.setIntraOpNumThreads(1);
                options.setInterOpNumThreads(1);
                session = env.createSession(modelBytes, options);
            }
        }

        @Override
        public float infer(float[] input576, float[] h, float[] c) throws OrtException {
            try (OnnxTensor inputTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(input576), INPUT_SHAPE);
                 OnnxTensor hTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(h), STATE_SHAPE);
                 OnnxTensor cTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(c), STATE_SHAPE)) {
                inputs.put("input", inputTensor);
                inputs.put("h", hTensor);
                inputs.put("c", cTensor);
                try (OrtSession.Result result = session.run(inputs)) {
                    OnnxTensor probTensor = requireTensor(result, "speech_probs");
                    OnnxTensor hnTensor = requireTensor(result, "hn");
                    OnnxTensor cnTensor = requireTensor(result, "cn");
                    float prob = probTensor.getFloatBuffer().get(0);
                    hnTensor.getFloatBuffer().get(h);
                    cnTensor.getFloatBuffer().get(c);
                    return prob;
                } finally {
                    inputs.clear();
                }
            }
        }

        private static OnnxTensor requireTensor(OrtSession.Result result, String name) {
            Optional<OnnxValue> value = result.get(name);
            if (!value.isPresent() || !(value.get() instanceof OnnxTensor tensor)) {
                throw new IllegalStateException("Missing VAD output tensor: " + name);
            }
            return tensor;
        }

        @Override
        public void close() throws OrtException {
            session.close();
        }
    }
}
