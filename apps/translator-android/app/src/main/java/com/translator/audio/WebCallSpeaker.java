package com.translator.audio;

import android.content.Context;
import android.os.Handler;
import android.os.Looper;
import android.os.SystemClock;

import java.util.function.IntConsumer;

/** A remote receiver has its own consent, token and playout. It never opens the microphone. */
final class WebCallSpeaker {
    private final Context context;
    private final WebCallMicrophone bridge;
    private final IntConsumer status;
    private final Runnable languageChanged;
    private final Handler main = new Handler(Looper.getMainLooper());
    private final Runnable watchdog = this::checkFrames;
    private boolean available;
    private boolean enabled;
    private boolean listening;
    private String language;
    private int original;
    private volatile int translation;
    private BrokerClient.PendingMint request;
    private LiveTranslation live;
    private long lastFrame;

    WebCallSpeaker(Context context, WebCallMicrophone bridge, IntConsumer status, Runnable languageChanged) {
        this.context = context;
        this.bridge = bridge;
        this.status = status;
        this.languageChanged = languageChanged;
    }

    boolean enabled() {
        return enabled;
    }

    String sourceLanguage() {
        return live == null ? "" : live.sourceLanguage();
    }

    void setLevels(int original, int translation) {
        if (this.original == original && this.translation == translation) return;
        this.original = original;
        this.translation = translation;
        if (listening) bridge.listen(original);
    }

    void remoteTrack(boolean present) {
        available = present;
        if (!present) disable(0);
        else if (enabled && live == null) start();
    }

    void enable(String target) {
        if (enabled && target.equals(language)) return;
        cancelMint();
        language = target;
        enabled = true;
        if (available) start();
        else status.accept(R.string.web_call_waiting);
    }

    void disable(int message) {
        if (!enabled) return;
        enabled = false;
        stop();
        status.accept(message);
    }

    private void start() {
        if (request != null) return;
        BrokerClient broker = BrokerClient.configured();
        String session = new SavedBrokerSession(context).load();
        if (broker == null || session == null) {
            disable(R.string.error_sign_in_again);
            return;
        }
        status.accept(R.string.status_authorizing);
        request = broker.mint(session, language, false, VoiceMode.NATIVE, (call, code, token) -> {
            request = null;
            int error = WebCallMicrophone.sessionError(context, code, token);
            if (error != 0) {
                disable(error);
                return;
            }
            status.accept(R.string.status_connecting);
            var listener = new LiveTranslation.Listener() {
                final LiveTranslation stream = LiveTranslation.forCallSpeaker(this, () -> translation);

                @Override public void onSourceLanguageChanged() {
                    if (live == stream) languageChanged.run();
                }

                @Override public void onStatus(int message) {
                    if (live != stream || message == R.string.status_stopping) return;
                    if (message == R.string.status_listening && !listening) {
                        listening = true;
                        lastFrame = SystemClock.elapsedRealtime();
                        main.postDelayed(watchdog, 3000);
                        bridge.listen(original);
                    }
                    status.accept(message);
                }

                @Override public void onClosed(int message) {
                    if (live == stream) disable(message == 0 ? R.string.error_audio : message);
                }
            };
            LiveTranslation previous = live;
            live = listener.stream;
            if (previous != null) previous.stop(0);
            languageChanged.run();
            try {
                live.start(token, language, false, LiveTranslation.HTTP, LiveTranslation.ENDPOINT, null);
            } catch (RuntimeException e) {
                disable(R.string.error_connection);
            }
        });
    }

    void accept(byte[] pcm) {
        if (!listening || live == null) return;
        lastFrame = SystemClock.elapsedRealtime();
        live.submitRemoteAudio(pcm);
    }

    private void checkFrames() {
        if (SystemClock.elapsedRealtime() - lastFrame >= 3000) disable(R.string.web_call_remote_error);
        else main.postDelayed(watchdog, 3000);
    }

    private void cancelMint() {
        if (request != null) {
            request.cancel();
            request = null;
        }
    }

    private void stop() {
        main.removeCallbacks(watchdog);
        if (listening) bridge.listen(-1);
        listening = false;
        cancelMint();
        if (live != null) {
            LiveTranslation previous = live;
            live = null;
            previous.stop(0);
        }
    }
}
