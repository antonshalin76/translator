package com.translator.audio;

import android.content.Context;
import android.os.Handler;
import android.os.Looper;
import android.os.SystemClock;

import java.util.function.IntConsumer;

/** A remote receiver has its own consent, token and playout. It never opens the microphone. */
final class WebCallSpeaker {
    enum Mode { MIX, ZOOM_VOICES, RECEIVERS }
    private final Context context;
    private final WebCallMicrophone bridge;
    private final IntConsumer status;
    private final Runnable languageChanged;
    private final Handler main = new Handler(Looper.getMainLooper());
    private final Runnable watchdog = this::checkFrames;
    private boolean available;
    private boolean enabled;
    private boolean listening;
    private Mode mode = Mode.MIX;
    private String language;
    private int original;
    private volatile int translation;
    private BrokerClient.PendingMint request;
    private LiveTranslation live;
    private ZoomVoices zoom;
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

    String formatStatus(Context ui, int message) {
        String incoming = ui.getString(R.string.web_call_in_status, ui.getString(message));
        if (zoom != null) return zoom.formatStatus(ui, incoming);
        return LiveTranslation.formatStatus(ui, incoming, live == null ? "" : live.sourceLanguage());
    }

    void setLevels(int original, int translation) {
        boolean originalChanged = this.original != original;
        this.original = original;
        this.translation = translation;
        if (listening && originalChanged) bridge.listen(original, mode == Mode.RECEIVERS);
    }

    void remoteTrack(boolean present) {
        available = present;
        if (!present) disable(0);
        else if (enabled && live == null && zoom == null) start();
    }

    void setTarget(String target) {
        if (enabled) enable(target, mode);
    }

    void enable(String target, Mode selected) {
        if (selected == Mode.ZOOM_VOICES && bridge.site != CallSite.ZOOM) return;
        if (enabled && selected == mode && target.equals(language)) return;
        if (enabled && (selected != mode || mode == Mode.RECEIVERS)) stop();
        cancelMint();
        closeZoom();
        language = target;
        mode = selected;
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
        if (request != null || zoom != null) return;
        BrokerClient broker = BrokerClient.configured();
        String session = new SavedBrokerSession(context).load();
        if (broker == null || session == null) {
            disable(R.string.error_sign_in_again);
            return;
        }
        if (mode != Mode.MIX) {
            zoom = new ZoomVoices(context, broker, LiveTranslation.HTTP, LiveTranslation.ENDPOINT,
                    session, language, () -> translation, languageChanged,
                    this::disable);
            openCapture();
            status.accept(mode == Mode.RECEIVERS ? R.string.web_call_tracks_listening : R.string.web_call_zoom_listening);
            return;
        }
        status.accept(R.string.status_authorizing);
        request = broker.mint(session, language, false, BrokerClient.SPEAKER, (call, code, token) -> {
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
                    if (message == R.string.status_listening) openCapture();
                    status.accept(message);
                }

                @Override public void onClosed(int message) {
                    if (live != stream) return;
                    if (message == R.string.error_sign_in_again) new SavedBrokerSession(context).clearIfCurrent(session);
                    disable(message == 0 ? R.string.error_audio : message);
                }
            };
            LiveTranslation previous = live;
            live = listener.stream;
            if (previous != null) previous.stop(0);
            languageChanged.run();
            try {
                live.start(token, language, false, LiveTranslation.HTTP, LiveTranslation.ENDPOINT, null,
                        broker.renewal(session, BrokerClient.SPEAKER));
            } catch (RuntimeException e) {
                disable(R.string.error_connection);
            }
        });
    }

    private void openCapture() {
        if (listening) return;
        listening = true;
        lastFrame = SystemClock.elapsedRealtime();
        main.postDelayed(watchdog, 3000);
        bridge.listen(original, mode == Mode.RECEIVERS);
    }

    void receiver(int id, byte[] pcm) {
        if (!listening || mode != Mode.RECEIVERS || zoom == null) return;
        lastFrame = SystemClock.elapsedRealtime();
        zoom.receiver(id, pcm);
    }

    void receiverIdle() {
        if (listening && mode == Mode.RECEIVERS) lastFrame = SystemClock.elapsedRealtime();
    }

    void accept(byte[] pcm) {
        if (!listening || mode == Mode.RECEIVERS) return;
        lastFrame = SystemClock.elapsedRealtime();
        if (zoom != null) zoom.accept(pcm);
        else if (live != null) live.submitRemoteAudio(pcm);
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

    private void closeZoom() {
        if (zoom != null) {
            zoom.close();
            zoom = null;
        }
    }

    private void stop() {
        main.removeCallbacks(watchdog);
        if (listening) bridge.listen(-1);
        listening = false;
        cancelMint();
        closeZoom();
        if (live != null) {
            LiveTranslation previous = live;
            live = null;
            previous.stop(0);
        }
    }
}
