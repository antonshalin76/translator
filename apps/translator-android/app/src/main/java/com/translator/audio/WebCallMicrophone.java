package com.translator.audio;

import android.annotation.SuppressLint;
import android.content.Context;
import android.net.Uri;
import android.os.Handler;
import android.os.Looper;
import android.os.SystemClock;
import android.webkit.WebView;

import androidx.webkit.JavaScriptReplyProxy;
import androidx.webkit.WebMessageCompat;
import androidx.webkit.WebViewCompat;
import androidx.webkit.WebViewFeature;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.Collections;
import java.util.stream.Collectors;

// install() checks all three WebView features before registering any callbacks.
@SuppressLint("RequiresFeature")
final class WebCallMicrophone implements LiveTranslation.Listener {
    final CallSite site;
    final String url;
    private enum Access { IDLE, REQUESTED, ACTIVE, PAUSED }

    interface Controls {
        void requestMicrophone();
        void onState(int message, boolean connected);
        default void onSourceLanguageChanged() {}
        void onRemoteTrack(boolean present);
        void onRemoteAudio(byte[] pcm);
        void onReceiverAudio(int id, byte[] pcm);
        void onReceiverIdle();
        void onReceiverLimit();
        void onRemoteError();
    }

    private final Context context;
    private final Controls controls;
    private final BrokerClient broker;
    private String language;
    private int originalLevel;
    private int translationLevel = 100;
    private boolean echo;
    private VoiceMode mode;
    private final Handler main = new Handler(Looper.getMainLooper());
    private final Runnable checkRenderer = this::checkRenderer;
    private JavaScriptReplyProxy port;
    private int receiverEpoch;
    private boolean byReceiver;
    private Access access = Access.IDLE;
    private boolean muted;
    private boolean translate = true;
    private boolean stopping;
    private boolean receiving;
    private long lastPull;
    private BrokerClient.PendingMint request;
    private LiveTranslation live;
    private Runnable replacement;

    WebCallMicrophone(Context context, Controls controls, String language, boolean echo, VoiceMode mode,
                      CallSite site, String url) {
        this.context = context;
        this.site = site;
        this.url = url;
        this.controls = controls;
        this.language = language;
        this.echo = echo;
        this.mode = mode;
        broker = BrokerClient.configured();
    }

    boolean trusted(Uri uri) {
        return site.allows(uri, url);
    }

    void install(WebView view) throws IOException {
        if (!WebViewFeature.isFeatureSupported(WebViewFeature.DOCUMENT_START_SCRIPT)
                || !WebViewFeature.isFeatureSupported(WebViewFeature.WEB_MESSAGE_LISTENER)
                || !WebViewFeature.isFeatureSupported(WebViewFeature.WEB_MESSAGE_ARRAY_BUFFER)) {
            throw new UnsupportedOperationException("The installed WebView lacks audio messaging support");
        }
        var origins = Collections.singleton(site.origin);
        String script;
        try (var stream = context.getAssets().open("call-microphone.js");
             var reader = new BufferedReader(new InputStreamReader(stream, StandardCharsets.UTF_8))) {
            script = reader.lines().collect(Collectors.joining("\n"));
        }
        WebViewCompat.addWebMessageListener(view, "translatorMicrophone", origins, this::onMessage);
        WebViewCompat.addDocumentStartJavaScript(view, script, origins);
    }

    private void onMessage(WebView view, WebMessageCompat message, Uri origin, boolean mainFrame,
                           JavaScriptReplyProxy reply) {
        if (!mainFrame || !view.isAttachedToWindow()
                || !site.origin.equals(origin.toString()) || view.getUrl() == null || !trusted(Uri.parse(view.getUrl()))) {
            return;
        }
        if (message.getType() == WebMessageCompat.TYPE_ARRAY_BUFFER && reply == port && receiving) {
            byte[] pcm = message.getArrayBuffer();
            if (byReceiver && (pcm.length == 8 || pcm.length == LiveTranslation.REMOTE_FRAME_BYTES + 8)) {
                java.nio.ByteBuffer header = java.nio.ByteBuffer.wrap(pcm);
                int epoch = header.getInt();
                int id = header.getInt();
                if (epoch != receiverEpoch || id <= 0) return;
                controls.onReceiverAudio(id, java.util.Arrays.copyOfRange(pcm, 8, pcm.length));
                if (pcm.length > 8) reply.postMessage("listen-next:" + epoch + ":" + id);
            } else if (!byReceiver && pcm.length == LiveTranslation.REMOTE_FRAME_BYTES) {
                controls.onRemoteAudio(pcm);
                reply.postMessage("listen-next");
            }
            return;
        }
        if (message.getType() != WebMessageCompat.TYPE_STRING) return;
        String command = message.getData();
        if ("ready".equals(command)) {
            disconnect();
            port = reply;
            controls.onState(site.instructions, false);
            return;
        }
        if ("unsupported".equals(command)) {
            controls.onState(R.string.web_call_unsupported, false);
            return;
        }
        if (port != reply || command == null) {
            return;
        }
        if (receiving && byReceiver && command.equals("receiver-idle:" + receiverEpoch)) {
            controls.onReceiverIdle();
            return;
        }
        if (receiving && byReceiver && command.equals("receiver-limit:" + receiverEpoch)) {
            receiving = false;
            controls.onReceiverLimit();
            return;
        }
        switch (command) {
            case "remote-start" -> controls.onRemoteTrack(true);
            case "remote-end" -> {
                receiving = false;
                controls.onRemoteTrack(false);
            }
            case "remote-error" -> {
                receiving = false;
                controls.onRemoteError();
            }
            case "open" -> {
                if (access == Access.IDLE) {
                    access = Access.REQUESTED;
                    controls.requestMicrophone();
                }
            }
            case "close" -> {
                reset();
                controls.onState(site.instructions, false);
            }
            case "mute", "unmute" -> {
                muted = command.equals("mute");
                restart();
            }
            case "pull" -> {
                if (live != null && !stopping && access == Access.ACTIVE && !muted) {
                    lastPull = SystemClock.elapsedRealtime();
                    byte[] pcm = live.pollCallAudio();
                    if (pcm == null) port.postMessage("empty");
                    else port.postMessage(pcm);
                }
            }
        }
    }

    void listen(int originalPercent) {
        listen(originalPercent, false);
    }

    void listen(int originalPercent, boolean tracks) {
        if (port == null) return;
        if (tracks && (!receiving || !byReceiver)) receiverEpoch++;
        byReceiver = tracks;
        receiving = originalPercent >= 0;
        if (!receiving) port.postMessage("listen-off");
        else if (tracks) port.postMessage("receivers:" + receiverEpoch + ":" + originalPercent);
        else port.postMessage("listen:" + originalPercent);
    }

    void setTarget(String value, VoiceMode selected, boolean repeat) {
        if (language.equals(value) && mode == selected && echo == repeat) return;
        boolean sameVoice = mode == selected;
        language = value;
        mode = selected;
        echo = repeat;
        if (!translate || access != Access.ACTIVE || muted) return;
        if (sameVoice && live != null && !stopping) {
            cancelMint();
            authorize();
        } else restart();
    }

    void setLevels(int original, int translation) {
        if (original == originalLevel && translation == translationLevel) return;
        boolean silenced = (originalLevel > 0 && original == 0)
                || (translationLevel > 0 && translation == 0);
        originalLevel = original;
        translationLevel = translation;
        if (translate && live != null && !stopping) {
            live.setCallLevels(original, translation);
            if (silenced && lastPull != 0) resetPlayout();
            if (lastPull != 0) showRoute();
        }
    }

    void approve(boolean accepted) {
        approve(accepted, true);
    }

    void approve(boolean accepted, boolean visible) {
        if (access != Access.REQUESTED && access != Access.PAUSED) return;
        if (access == Access.REQUESTED) {
            port.postMessage(accepted ? "accept" : "deny");
            if (!accepted) reset();
        }
        if (!accepted) return;
        access = Access.ACTIVE;
        if (!visible) pause(R.string.web_call_paused);
        else if (muted) controls.onState(R.string.web_call_muted, true);
        else start();
    }

    void setTranslate(boolean value) {
        translate = value;
        restart();
    }

    boolean canResume() {
        return access == Access.PAUSED;
    }

    boolean ready() {
        return port != null;
    }

    void disconnect() {
        if (port != null) controls.onRemoteTrack(false);
        receiving = false;
        port = null;
        reset();
    }

    private void reset() {
        access = Access.IDLE;
        muted = false;
        stop(null);
    }

    void pause(int message) {
        if (access == Access.REQUESTED) approve(false);
        if (access != Access.ACTIVE) return;
        access = Access.PAUSED;
        stop(null);
        controls.onState(message, true);
    }

    private void cancelMint() {
        if (request != null) {
            request.cancel();
            request = null;
        }
    }

    private void stop(Runnable next) {
        replacement = next;
        main.removeCallbacks(checkRenderer);
        lastPull = 0;
        if (port != null) port.postMessage("clear");
        cancelMint();
        if (live != null) {
            stopping = true;
            live.stop(0);
        }
    }

    private void restart() {
        if (access != Access.ACTIVE) return;
        stop(null);
        if (muted) controls.onState(R.string.web_call_muted, true);
        else start();
    }

    private void start() {
        if (access != Access.ACTIVE || muted || stopping || live != null || request != null) return;
        if (!translate) {
            live = LiveTranslation.forCall(this, this::resetPlayout);
            live.startOriginalCall();
            return;
        }
        authorize();
    }

    private void authorize() {
        String session = new SavedBrokerSession(context).load();
        if (broker == null || session == null) {
            pause(R.string.error_sign_in_again);
            return;
        }
        controls.onState(R.string.status_authorizing, true);
        request = broker.mint(session, language, echo, mode, (call, code, token) -> {
            request = null;
            int failure = sessionError(context, code, token);
            if (failure != 0) {
                pause(failure);
                return;
            }
            if (live != null) stop(() -> stream(session, token));
            else stream(session, token);
        });
    }

    private void stream(String session, String token) {
        try {
            VoiceClone voice = mode.createVoice(context, broker, session);
            controls.onState(R.string.status_connecting, true);
            live = LiveTranslation.forCall(this, this::resetPlayout);
            live.setCallLevels(originalLevel, translationLevel);
            live.start(token, language, echo, LiveTranslation.HTTP, LiveTranslation.ENDPOINT, voice,
                    broker.renewal(session, mode.wire));
        } catch (RuntimeException e) {
            pause(R.string.error_connection);
        }
    }

    static int sessionError(Context context, int code, String token) {
        if (code == 200 && token != null && token.startsWith("auth_tokens/")) return 0;
        if (code == 401) new SavedBrokerSession(context).clear();
        return BrokerClient.translationError(code, R.string.error_broker);
    }

    private void resetPlayout() {
        if (access == Access.ACTIVE && !muted && !stopping) {
            port.postMessage(translate ? "translated" : "original");
        }
    }

    String sourceLanguage() {
        return live == null ? "" : live.sourceLanguage();
    }

    @Override public void onSourceLanguageChanged() {
        controls.onSourceLanguageChanged();
    }

    @Override
    public void onStatus(int message) {
        if (message == R.string.status_listening && !stopping) {
            lastPull = SystemClock.elapsedRealtime();
            main.postDelayed(checkRenderer, 3000);
            resetPlayout();
            showRoute();
        }
    }

    private void showRoute() {
        controls.onState(!translate ? R.string.web_call_original
                : translationLevel == 0 ? originalLevel == 0 ? R.string.web_call_silent : R.string.web_call_original
                : originalLevel > 0 ? R.string.web_call_mix_active : R.string.web_call_translating, true);
    }

    // Release the microphone even if a stalled web page cannot report that its track ended.
    private void checkRenderer() {
        if (SystemClock.elapsedRealtime() - lastPull >= 3000) {
            pause(R.string.web_call_stalled);
        } else {
            main.postDelayed(checkRenderer, 3000);
        }
    }

    @Override
    public void onClosed(int message) {
        live = null;
        main.removeCallbacks(checkRenderer);
        if (message == R.string.error_sign_in_again) new SavedBrokerSession(context).clear();
        if (stopping) {
            stopping = false;
            Runnable next = replacement;
            replacement = null;
            if (next == null) start();
            else if (access == Access.ACTIVE && !muted) next.run();
        } else {
            pause(message == 0 ? R.string.error_audio : message);
        }
    }
}
