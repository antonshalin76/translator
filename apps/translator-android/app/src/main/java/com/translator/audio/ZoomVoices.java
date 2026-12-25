package com.translator.audio;

import android.content.Context;
import android.os.Handler;
import android.os.Looper;
import android.os.SystemClock;
import android.util.Log;

import java.util.ArrayDeque;
import java.util.Arrays;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.function.IntConsumer;
import java.util.function.IntSupplier;

import okhttp3.HttpUrl;
import okhttp3.OkHttpClient;

/** Owns up to three incoming sessions, keyed by remote track or by local Zoom profile. */
final class ZoomVoices {
    private static final int WINDOW_MS = ZoomClassifier.WINDOW_BYTES * 1000 / (LiveTranslation.INPUT_RATE * 2);
    private static final int GAP_MS = 650;
    private static final int SEND_INTERVAL_MS = 250;
    private static final int MAX_PENDING_WINDOWS = 3;
    private static final int MAX_PENDING_FRAMES = 160; // 5.12 s at 32 ms per receiver frame

    private final Context context;
    private final BrokerClient broker;
    private final OkHttpClient client;
    private final HttpUrl endpoint;
    private final String session;
    private final String target;
    private final IntSupplier volume;
    private final Runnable changed;
    private final IntConsumer failed;
    private final Handler main = new Handler(Looper.getMainLooper());
    private final ExecutorService worker = Executors.newSingleThreadExecutor(job -> new Thread(job, "zoom-voices"));
    private final Voice[] voices = new Voice[3];
    private volatile int trackCount;
    private int lastTrack;
    // Only the worker constructs, calls and closes the native classifier.
    private ZoomClassifier classifier;
    private Window current;
    private int used;
    private boolean enrolled;
    private boolean prepared;
    private boolean classifying;
    private Window waiting;
    private volatile boolean closed;

    ZoomVoices(Context context, BrokerClient broker, OkHttpClient client, HttpUrl endpoint,
               String session, String target,
               IntSupplier volume, Runnable changed, IntConsumer failed) {
        this.context = context.getApplicationContext();
        this.broker = broker;
        this.client = client;
        this.endpoint = endpoint;
        this.session = session;
        this.target = target;
        this.volume = volume;
        this.changed = changed;
        this.failed = failed;
    }

    // Tracks never enter the classifier or end another track's turn.
    void receiver(int source, byte[] pcm) {
        if (closed || source <= 0 || (pcm.length != 0 && pcm.length != LiveTranslation.REMOTE_FRAME_BYTES)) return;
        int free = -1;
        for (int i = 0; i < voices.length; i++) {
            Voice voice = voices[i];
            if (voice == null) {
                if (free < 0) free = i;
            } else if (voice.source == source) {
                if (pcm.length == 0) {
                    voice.stop();
                    voices[i] = null;
                    changed.run();
                } else voice.frame(pcm);
                return;
            }
        }
        if (pcm.length == 0 || source <= lastTrack) return;
        if (free < 0) {
            failed.accept(R.string.web_call_tracks_limit);
            return;
        }
        lastTrack = source;
        Voice voice = new Voice(free + 1, source);
        voices[free] = voice;
        voice.frame(pcm);
    }

    void accept(byte[] frame) {
        if (closed || frame.length != LiveTranslation.REMOTE_FRAME_BYTES) return;
        if (used == 0) current = new Window(new byte[ZoomClassifier.WINDOW_BYTES], SystemClock.elapsedRealtime());
        if (!prepared && !enrolled && !current.audible && ZoomClassifier.audible(frame)) {
            current.audible = true;
            if (!classifying) prepare(current);
        }
        System.arraycopy(frame, 0, current.pcm, used, frame.length);
        used += frame.length;
        if (used == ZoomClassifier.HALF_BYTES && enrolled && !classifying) {
            classify(current, true);
        }
        if (used < current.pcm.length) return;

        used = 0;
        if (classifying) waiting = current;
        else classify(current, false);
        current = null;
    }

    // Route older windows first: their silence must not cancel the next speaker's handshake.
    private void prepare(Window window) {
        if (window == null || !window.audible || prepared || enrolled || voices[0] != null) return;
        prepared = true;
        voices[0] = new Voice(1);
        voices[0].authorize();
    }

    private void classify(Window window, boolean probe) {
        classifying = true;
        byte[] input = probe ? Arrays.copyOf(window.pcm, ZoomClassifier.HALF_BYTES) : window.pcm;
        worker.execute(() -> {
            if (closed) return;
            try {
                if (classifier == null) classifier = new ZoomClassifier(context);
                int id = probe ? classifier.classify(input) : classifier.finishWindow(input, window.early);
                main.post(() -> {
                    if (closed) return;
                    classifying = false;
                    if (probe) {
                        if (id != 0 && (window == current || window == waiting)) {
                            window.early = id;
                            Window head = new Window(input, window.capturedAt);
                            head.early = id;
                            route(id, head);
                        }
                    } else {
                        if (id != 0) enrolled = true;
                        route(id, window.early == 0 ? window :
                                new Window(Arrays.copyOfRange(input, ZoomClassifier.HALF_BYTES, input.length),
                                        window.capturedAt + WINDOW_MS / 2));
                    }
                    if (closed) return;
                    prepare(waiting != null ? waiting : current);
                    if (waiting != null) {
                        classify(waiting, false);
                        waiting = null;
                    }
                });
            } catch (RuntimeException | LinkageError error) {
                main.post(() -> { if (!closed) failed.accept(R.string.web_call_zoom_error); });
            }
        });
    }

    private void route(int id, Window window) {
        if (closed) return;
        if (!enrolled && id == 0 && voices[0] != null) {
            voices[0].stop();
            voices[0] = null;
            changed.run();
        }
        for (int i = 0; i < voices.length; i++) {
            if (i + 1 != id && voices[i] != null) voices[i].endSpeech();
        }
        if (id == 0) return;
        if (id < 0 || id > voices.length) {
            failed.accept(R.string.web_call_zoom_error);
            return;
        }
        if (voices[id - 1] == null) {
            voices[id - 1] = new Voice(id);
            voices[id - 1].authorize();
        }
        voices[id - 1].offer(window);
    }

    String formatStatus(Context ui, String status) {
        StringBuilder text = new StringBuilder(status);
        for (Voice voice : voices) {
            if (voice == null) continue;
            int label = voice.source == 0 ? R.string.web_call_zoom_voice : R.string.web_call_track;
            String line = ui.getString(label, voice.id, ui.getString(voice.status));
            line = LiveTranslation.formatStatus(ui, line, voice.live == null ? "" : voice.live.sourceLanguage());
            if (voice.latency != 0) line = ui.getString(R.string.web_call_zoom_latency, line, voice.latency);
            text.append('\n').append(line);
        }
        return text.toString();
    }

    void close() {
        if (closed) return;
        closed = true;
        waiting = null;
        for (Voice voice : voices) {
            if (voice != null) voice.stop();
        }
        worker.execute(() -> {
            try {
                if (classifier != null) classifier.close();
            } catch (RuntimeException | LinkageError error) {
                Log.w("ZoomVoices", "Could not close local voice recognition", error);
            }
        });
        worker.shutdown();
    }

    static final class Window {
        final byte[] pcm;
        final long capturedAt;
        int early;
        boolean audible;
        boolean end;
        boolean gapAfter;

        Window(byte[] pcm, long capturedAt) {
            this.pcm = pcm;
            this.capturedAt = capturedAt;
        }
    }

    final class Voice implements LiveTranslation.Listener {
        final int id;
        final int source;
        final ArrayDeque<Window> pending = new ArrayDeque<>();
        final Runnable drain = this::send;
        final Runnable gap = this::endSpeech;
        int status = R.string.status_authorizing;
        long startedSpeaking;
        long latency;
        long nextSend;
        boolean ready;
        boolean retried;
        boolean hasAudio;
        boolean stopped;
        BrokerClient.PendingMint request;
        LiveTranslation live;

        Voice(int id) {
            this(id, 0);
        }

        Voice(int id, int source) {
            this.id = id;
            this.source = source;
            if (source != 0) status = R.string.status_listening;
        }

        void frame(byte[] pcm) {
            if (stopped) return;
            if (request == null && live == null) {
                if (!ZoomClassifier.audible(pcm)) {
                    if (pending.size() == 3) pending.removeFirst();
                    pending.addLast(new Window(pcm, SystemClock.elapsedRealtime()));
                    return;
                }
                status = R.string.status_authorizing;
                authorize();
            }
            // Keep the most recent speech even if the handshake outlasts the buffer.
            if (pending.size() >= MAX_PENDING_FRAMES) dropOldest();
            pending.addLast(new Window(pcm, SystemClock.elapsedRealtime()));
            if (ready && pending.size() == 1) send();
        }

        void authorize() {
            changed.run();
            request = broker.mint(session, target, false, BrokerClient.SPEAKER, (call, code, token) -> {
                if (closed || stopped) return;
                request = null;
                int error = WebCallMicrophone.sessionError(context, code, token);
                if (error != 0) {
                    onClosed(error);
                    return;
                }
                status = R.string.status_connecting;
                live = LiveTranslation.forCallSpeaker(this, source == 0 ? volume :
                        () -> volume.getAsInt() / Math.max(1, trackCount));
                changed.run();
                try {
                    live.start(token, target, false, client, endpoint, null,
                            broker.renewal(session, BrokerClient.SPEAKER));
                } catch (RuntimeException e) {
                    onClosed(R.string.error_connection);
                }
            });
        }

        void offer(Window window) {
            if (stopped) return;
            // If setup is still pending the two halves consume only one slot.
            Window previous = pending.peekLast();
            if (previous != null && previous.early == id && !previous.end && window.early == 0
                    && window.pcm.length == ZoomClassifier.HALF_BYTES) {
                pending.removeLast();
                byte[] pair = Arrays.copyOf(previous.pcm, ZoomClassifier.WINDOW_BYTES);
                System.arraycopy(window.pcm, 0, pair, previous.pcm.length, window.pcm.length);
                window = new Window(pair, previous.capturedAt);
            }
            // A queued second half completes a window already sent to Gemini.
            Window tail = pending.peekFirst();
            if (hasAudio && tail != null && tail.early == 0 && tail.pcm.length == ZoomClassifier.HALF_BYTES) {
                if (pending.size() == MAX_PENDING_WINDOWS + 1) {
                    pending.removeFirst();
                    if (pending.removeFirst().end) tail.end = true;
                    tail.gapAfter = true;
                    pending.addFirst(tail);
                }
            } else if (pending.size() == MAX_PENDING_WINDOWS) dropOldest();
            if (stopped) return;
            pending.addLast(window);
            main.removeCallbacks(gap);
            main.postDelayed(gap, WINDOW_MS + GAP_MS);
            if (ready) send();
        }

        private void dropOldest() {
            if (pending.removeFirst().end) finishTurn();
            else if (live != null) live.remoteGap();
        }

        void endSpeech() {
            main.removeCallbacks(gap);
            Window window = pending.peekLast();
            if (window != null) window.end = true;
            else finishTurn();
        }

        void send() {
            main.removeCallbacks(drain);
            Window window = pending.peekFirst();
            if (window == null || stopped || !ready) return;
            if (source != 0) {
                if (live.trySubmitRemote(window.pcm)) pending.removeFirst();
                if (!stopped && !pending.isEmpty()) main.postDelayed(drain, 16);
                return;
            }
            long now = SystemClock.elapsedRealtime();
            if (now < nextSend) {
                main.postDelayed(drain, nextSend - now);
                return;
            }
            if (now - window.capturedAt > WINDOW_MS * (MAX_PENDING_WINDOWS + 1)) {
                dropOldest();
                if (!pending.isEmpty()) main.post(drain);
                return;
            }
            if (!live.trySubmitRemote(window.pcm)) {
                if (!stopped) main.postDelayed(drain, SEND_INTERVAL_MS);
                return;
            }
            pending.removeFirst();
            if (!hasAudio) startedSpeaking = window.capturedAt;
            hasAudio = true;
            if (window.end) finishTurn();
            else if (window.gapAfter) live.remoteGap();
            nextSend = now + SEND_INTERVAL_MS;
            if (!pending.isEmpty()) main.postDelayed(drain, SEND_INTERVAL_MS);
        }

        void finishTurn() {
            if (!hasAudio) return;
            hasAudio = false;
            live.endRemoteSpeech();
        }

        @Override public void onSourceLanguageChanged() {
            if (!stopped) changed.run();
        }

        @Override public void onStatus(int message) {
            if (stopped || message == R.string.status_stopping) return;
            status = message;
            if (message == R.string.status_listening && !ready) {
                ready = true;
                if (source != 0) trackCount++;
                send();
            }
            if (message == R.string.status_playing && startedSpeaking != 0) {
                latency = SystemClock.elapsedRealtime() - startedSpeaking;
                startedSpeaking = 0;
            }
            changed.run();
        }

        @Override public void onClosed(int message) {
            if (stopped) return;
            if (message == R.string.error_sign_in_again) new SavedBrokerSession(context).clearIfCurrent(session);
            boolean transientFailure = message == R.string.error_connection || message == R.string.error_timeout;
            if (source != 0 && !retried && transientFailure) {
                // Transfer only unsent PCM. Retire this listener before minting a new token.
                Voice replacement = new Voice(id, source);
                replacement.retried = true;
                replacement.pending.addAll(pending);
                stop();
                voices[id - 1] = replacement;
                if (replacement.pending.isEmpty()) changed.run();
                else {
                    replacement.status = R.string.status_authorizing;
                    replacement.authorize();
                }
                return;
            }
            stop();
            if (source == 0 && !enrolled && transientFailure) {
                // Discard a failed speculative socket. The first classified window owns normal startup.
                voices[id - 1] = null;
                changed.run();
                return;
            }
            status = message == 0 ? R.string.error_audio : message;
            for (Voice other : voices) {
                if (other != null && !other.stopped) {
                    changed.run();
                    return;
                }
            }
            failed.accept(status);
        }

        void stop() {
            if (stopped) return;
            stopped = true;
            if (source != 0 && ready) trackCount--;
            latency = 0;
            startedSpeaking = 0;
            main.removeCallbacks(drain);
            main.removeCallbacks(gap);
            pending.clear();
            hasAudio = false;
            if (request != null) request.cancel();
            if (live != null) live.stop(0);
            request = null;
            live = null;
        }
    }
}
