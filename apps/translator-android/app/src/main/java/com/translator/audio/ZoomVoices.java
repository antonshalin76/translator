package com.translator.audio;

import android.content.Context;
import android.os.Handler;
import android.os.Looper;
import android.os.SystemClock;
import android.util.Log;

import java.util.ArrayDeque;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.function.IntConsumer;
import java.util.function.IntSupplier;

import okhttp3.HttpUrl;
import okhttp3.OkHttpClient;

/** Owns the optional local diarization and the three independent incoming translation streams. */
final class ZoomVoices {
    private static final int WINDOW_MS = ZoomClassifier.WINDOW_BYTES * 1000 / (LiveTranslation.INPUT_RATE * 2);
    private static final int GAP_MS = 650;
    private static final int SEND_INTERVAL_MS = 250;
    private static final int MAX_PENDING_WINDOWS = 3;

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
    // Only the worker constructs, calls and closes the native classifier.
    private ZoomClassifier classifier;
    private byte[] pcm = new byte[ZoomClassifier.WINDOW_BYTES];
    private int used;
    private long capturedAt;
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

    void accept(byte[] frame) {
        if (closed || frame.length != LiveTranslation.REMOTE_FRAME_BYTES) return;
        if (used == 0) capturedAt = SystemClock.elapsedRealtime();
        System.arraycopy(frame, 0, pcm, used, frame.length);
        used += frame.length;
        if (used < pcm.length) return;

        used = 0;
        Window window = new Window(pcm, capturedAt);
        pcm = new byte[ZoomClassifier.WINDOW_BYTES];
        if (classifying) waiting = window;
        else classify(window);
    }

    private void classify(Window window) {
        classifying = true;
        worker.execute(() -> {
            if (closed) return;
            try {
                if (classifier == null) classifier = new ZoomClassifier(context);
                int id = classifier.classify(window.pcm);
                main.post(() -> route(id, window));
            } catch (RuntimeException | LinkageError error) {
                main.post(() -> { if (!closed) failed.accept(R.string.web_call_zoom_error); });
            }
        });
    }

    private void route(int id, Window window) {
        if (closed) return;
        classifying = false;
        if (waiting != null) {
            classify(waiting);
            waiting = null;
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
            String line = ui.getString(R.string.web_call_zoom_voice, voice.id, ui.getString(voice.status));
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
        boolean end;

        Window(byte[] pcm, long capturedAt) {
            this.pcm = pcm;
            this.capturedAt = capturedAt;
        }
    }

    final class Voice implements LiveTranslation.Listener {
        final int id;
        final ArrayDeque<Window> pending = new ArrayDeque<>();
        final Runnable drain = this::send;
        final Runnable gap = this::endSpeech;
        int status = R.string.status_authorizing;
        long startedSpeaking;
        long latency;
        long nextSend;
        boolean ready;
        boolean hasAudio;
        boolean stopped;
        BrokerClient.PendingMint request;
        LiveTranslation live;

        Voice(int id) {
            this.id = id;
        }

        void authorize() {
            changed.run();
            request = broker.mint(session, target, false, VoiceMode.NATIVE, (call, code, token) -> {
                if (closed || stopped) return;
                request = null;
                int error = WebCallMicrophone.sessionError(context, code, token);
                if (error != 0) {
                    onClosed(error);
                    return;
                }
                status = R.string.status_connecting;
                live = LiveTranslation.forCallSpeaker(this, volume);
                changed.run();
                try {
                    live.start(token, target, false, client, endpoint, null);
                } catch (RuntimeException e) {
                    onClosed(R.string.error_connection);
                }
            });
        }

        void offer(Window window) {
            if (stopped) return;
            if (pending.size() == MAX_PENDING_WINDOWS) dropOldest();
            if (stopped) return;
            pending.addLast(window);
            main.removeCallbacks(gap);
            main.postDelayed(gap, WINDOW_MS + GAP_MS);
            if (ready) send();
        }

        private void dropOldest() {
            if (pending.removeFirst().end) finishTurn();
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
            if (window == null) return;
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
            if (!live.submitRemoteWindow(window.pcm)) {
                if (!stopped) main.postDelayed(drain, SEND_INTERVAL_MS);
                return;
            }
            pending.removeFirst();
            if (!hasAudio) startedSpeaking = window.capturedAt;
            hasAudio = true;
            if (window.end) finishTurn();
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
            stop();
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
            stopped = true;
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
