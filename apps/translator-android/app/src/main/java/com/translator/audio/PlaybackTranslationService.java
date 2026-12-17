package com.translator.audio;

import android.Manifest;
import android.app.Activity;
import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Context;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.content.pm.ServiceInfo;
import android.media.AudioAttributes;
import android.media.AudioPlaybackCaptureConfiguration;
import android.media.AudioRecord;
import android.media.projection.MediaProjection;
import android.media.projection.MediaProjectionManager;
import android.os.Binder;
import android.os.Build;
import android.os.Handler;
import android.os.IBinder;
import android.os.Looper;
import android.os.Process;
import android.os.UserHandle;

import androidx.annotation.RequiresApi;

import java.io.IOException;
import java.util.function.Consumer;

public final class PlaybackTranslationService extends Service {
    private static final int NOTIFICATION_ID = 31;
    private static final String CHANNEL = "incoming_translation";
    private static final String SYSTEM_MICROPHONE_CHANNEL = "system_microphone_translation";
    private static final String START = "com.translator.audio.PLAYBACK_START";
    private static final String START_SYSTEM = "com.translator.audio.SYSTEM_MICROPHONE_START";
    private static final String STOP = "com.translator.audio.PLAYBACK_STOP";
    private static final String CONSENT = "consent";
    private static final String SESSION = "session";
    private static final String LANGUAGE = "language";
    private static final String SOURCE_UID = "source_uid";
    private static final String TARGET_UID = "target_uid";
    private static final String ECHO = "echo";
    private static final String VOICE_MODE = "voice_mode";
    private static final String VOLUME = "volume";

    record State(int status, int error, boolean active, boolean stopping) {}

    final class LocalBinder extends Binder {
        PlaybackTranslationService service() {
            return PlaybackTranslationService.this;
        }
    }

    private final LocalBinder binder = new LocalBinder();
    private final Handler main = new Handler(Looper.getMainLooper());
    private State state = new State(R.string.status_ready, 0, false, false);
    private Runnable listener;
    private MediaProjection projection;
    private MediaProjection.Callback projectionCallback;
    private BrokerClient.PendingMint mintRequest;
    private LiveTranslation live;
    private Runnable replacement;
    private int playbackUid;
    private volatile int volume;
    private boolean foreground;
    private boolean systemMicrophone;

    static Intent startIntent(Context context, Intent consent, String brokerSession, String language,
                              int sourceUid, int volume) {
        return bindingIntent(context).setAction(START)
                .putExtra(CONSENT, consent)
                .putExtra(SESSION, brokerSession)
                .putExtra(LANGUAGE, language)
                .putExtra(SOURCE_UID, sourceUid)
                .putExtra(VOLUME, volume);
    }

    static Intent startSystemMicrophoneIntent(Context context, String brokerSession, String language,
                                             boolean echo, VoiceMode mode, int targetUid) {
        return bindingIntent(context).setAction(START_SYSTEM)
                .putExtra(SESSION, brokerSession)
                .putExtra(LANGUAGE, language)
                .putExtra(ECHO, echo)
                .putExtra(VOICE_MODE, mode.name())
                .putExtra(TARGET_UID, targetUid);
    }

    static Intent bindingIntent(Context context) {
        return new Intent(context, PlaybackTranslationService.class);
    }

    @Override
    public IBinder onBind(Intent intent) {
        return binder;
    }

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        String action = intent == null ? null : intent.getAction();
        if (STOP.equals(action)) {
            stop();
        } else if (!state.active()) {
            if (START.equals(action) && Build.VERSION.SDK_INT >= 29) {
                systemMicrophone = false;
                startCapture(intent);
            } else if (START_SYSTEM.equals(action)) {
                systemMicrophone = true;
                if (BuildConfig.SYSTEM_MICROPHONE && Build.VERSION.SDK_INT >= 36) {
                    startSystemMicrophone(intent);
                } else {
                    finish(R.string.error_system_microphone);
                }
            } else {
                finish(R.string.error_capture);
            }
        }
        return START_NOT_STICKY;
    }

    State state() {
        return state;
    }

    boolean isSystemMicrophone() {
        return systemMicrophone;
    }

    void clearError() {
        state = new State(state.status(), 0, state.active(), state.stopping());
    }

    void setListener(Runnable listener) {
        this.listener = listener;
    }

    String sourceLanguage() {
        return live == null ? "" : live.sourceLanguage();
    }

    void setVolume(int volume) {
        this.volume = Math.max(0, Math.min(100, volume));
    }

    void stop() {
        end(0);
    }

    @RequiresApi(29)
    void changePlayback(String session, String language, int uid) {
        if (systemMicrophone || projection == null || !state.active() || state.stopping()
                || !validSessionRequest(session, language, uid)) return;
        cancelMint();
        // A source change revokes the previous app immediately. For a language
        // change keep its AudioRecord running until the new token arrives.
        if (uid != playbackUid || replacement != null) {
            replaceSession(() -> connectPlayback(session, language, uid));
        } else {
            connectPlayback(session, language, uid);
        }
    }

    @RequiresApi(36)
    void changeMicrophone(String session, String language, boolean echo, VoiceMode mode, int uid) {
        if (!systemMicrophone || !BuildConfig.SYSTEM_MICROPHONE || !validSessionRequest(session, language, uid)
                || !Process.isApplicationUid(uid)
                || !Process.myUserHandle().equals(UserHandle.getUserHandleForUid(uid))) return;
        replaceSession(() -> connectMicrophone(session, language, echo, mode, uid));
    }

    // Release the previous AudioRecord before opening another one. A newer choice
    // replaces any pending change, while Stop and projection revocation cancel it.
    private void replaceSession(Runnable next) {
        if (!state.active() || state.stopping()) return;
        if (live != null) {
            replacement = next;
            live.stop(0);
        } else {
            cancelMint();
            next.run();
        }
    }

    @RequiresApi(29)
    private void startCapture(Intent intent) {
        Intent consent = Build.VERSION.SDK_INT >= 33
                ? intent.getParcelableExtra(CONSENT, Intent.class) : intent.getParcelableExtra(CONSENT);
        String session = intent.getStringExtra(SESSION);
        String language = intent.getStringExtra(LANGUAGE);
        int uid = intent.getIntExtra(SOURCE_UID, -1);
        if (consent == null || !validSessionRequest(session, language, uid)) {
            finish(R.string.error_capture);
            return;
        }
        setVolume(intent.getIntExtra(VOLUME, 100));
        try {
            startForegroundSession(ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION);
            var manager = getSystemService(MediaProjectionManager.class);
            projection = manager.getMediaProjection(Activity.RESULT_OK, consent);
            if (projection == null) {
                finish(R.string.error_capture);
                return;
            }
            projectionCallback = new MediaProjection.Callback() {
                @Override
                public void onStop() {
                    if (projectionCallback == this) {
                        end(R.string.error_capture_ended);
                    }
                }
            };
            projection.registerCallback(projectionCallback, main);
            connectPlayback(session, language, uid);
        } catch (RuntimeException e) {
            finish(R.string.error_capture);
        }
    }

    @RequiresApi(29)
    private void connectPlayback(String session, String language, int uid) {
        playbackUid = uid;
        BrokerClient broker = BrokerClient.configured();
        if (broker == null) {
            finish(R.string.error_setup);
            return;
        }
        try {
            var playback = new AudioPlaybackCaptureConfiguration.Builder(projection)
                    .addMatchingUid(uid)
                    .addMatchingUsage(AudioAttributes.USAGE_MEDIA)
                    .addMatchingUsage(AudioAttributes.USAGE_GAME)
                    .addMatchingUsage(AudioAttributes.USAGE_UNKNOWN)
                    .build();
            mintTranslation(broker, session, language, false, VoiceMode.NATIVE,
                    token -> startPlaybackTranslation(token, language, playback));
        } catch (RuntimeException e) {
            finish(R.string.error_capture);
        }
    }

    @RequiresApi(36)
    private void startSystemMicrophone(Intent intent) {
        String session = intent.getStringExtra(SESSION);
        String language = intent.getStringExtra(LANGUAGE);
        int uid = intent.getIntExtra(TARGET_UID, -1);
        boolean echo = intent.getBooleanExtra(ECHO, false);
        String requestedMode = intent.getStringExtra(VOICE_MODE);
        if (!validSessionRequest(session, language, uid) || requestedMode == null
                || !Process.isApplicationUid(uid)
                || !Process.myUserHandle().equals(UserHandle.getUserHandleForUid(uid))) {
            finish(R.string.error_system_microphone);
            return;
        }
        try {
            VoiceMode mode = VoiceMode.valueOf(requestedMode);
            startForegroundSession(ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE);
            connectMicrophone(session, language, echo, mode, uid);
        } catch (RuntimeException e) {
            finish(R.string.error_system_microphone);
        }
    }

    @RequiresApi(36)
    private void connectMicrophone(String session, String language, boolean echo, VoiceMode mode, int uid) {
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            finish(R.string.error_permission);
            return;
        }
        BrokerClient broker = BrokerClient.configured();
        if (broker == null) {
            finish(R.string.error_setup);
            return;
        }
        try {
            mintTranslation(broker, session, language, echo, mode,
                    token -> startMicrophoneTranslation(broker, session, token, language, echo, mode, uid));
        } catch (RuntimeException e) {
            finish(R.string.error_system_microphone);
        }
    }

    private static boolean validSessionRequest(String session, String language, int uid) {
        return session != null && !session.isEmpty() && language != null && !language.isEmpty()
                && uid >= Process.FIRST_APPLICATION_UID && uid != Process.myUid();
    }

    @RequiresApi(29)
    private void startForegroundSession(int type) {
        var notifications = getSystemService(NotificationManager.class);
        int channelLabel = systemMicrophone ? R.string.system_microphone : R.string.incoming_notification_channel;
        notifications.createNotificationChannel(new NotificationChannel(channel(),
                getString(channelLabel), NotificationManager.IMPORTANCE_LOW));
        startForeground(NOTIFICATION_ID, notification(R.string.status_authorizing), type);
        foreground = true;
    }

    private void mintTranslation(BrokerClient broker, String session, String language, boolean echo,
                                 VoiceMode mode, Consumer<String> start) {
        update(new State(R.string.status_authorizing, 0, true, false));
        mintRequest = broker.mint(session, language, echo, mode, (call, code, token) -> {
            mintRequest = null;
            if (code != 200 || token == null || !token.startsWith("auth_tokens/")) {
                finish(BrokerClient.translationError(code, R.string.error_broker));
                return;
            }
            replaceSession(() -> {
                try {
                    start.accept(token);
                } catch (RuntimeException | LinkageError e) {
                    finish(R.string.error_connection);
                }
            });
        });
    }

    @RequiresApi(29)
    private void startPlaybackTranslation(String token, String language, AudioPlaybackCaptureConfiguration playback) {
        live = new LiveTranslation(translationListener(), (format, bufferBytes) -> {
            if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
                throw new SecurityException("Audio recording permission revoked");
            }
            return new AudioRecord.Builder()
                    .setAudioFormat(format)
                    .setBufferSizeInBytes(bufferBytes)
                    .setAudioPlaybackCaptureConfig(playback)
                    .build();
        }, () -> volume);
        update(new State(R.string.status_connecting, 0, true, false));
        live.start(token, language, false, LiveTranslation.HTTP, LiveTranslation.ENDPOINT, null);
    }

    @RequiresApi(36)
    private void startMicrophoneTranslation(BrokerClient broker, String session, String token, String language,
                                            boolean echo, VoiceMode mode, int uid) {
        VoiceClone voice;
        try {
            voice = mode.createVoice(this, broker, session, language);
        } catch (IOException | LinkageError e) {
            finish(R.string.error_device_voice);
            return;
        }
        try {
            live = new LiveTranslation(translationListener(), this, uid);
            update(new State(R.string.status_connecting, 0, true, false));
            live.start(token, language, echo, LiveTranslation.HTTP, LiveTranslation.ENDPOINT, voice);
        } catch (RuntimeException | LinkageError error) {
            if (voice != null) {
                voice.close();
            }
            throw error;
        }
    }

    private LiveTranslation.Listener translationListener() {
        return new LiveTranslation.Listener() {
            @Override
            public void onSourceLanguageChanged() {
                if (listener != null) listener.run();
            }

            @Override
            public void onStatus(int status) {
                if (live != null) {
                    update(replacement != null ? new State(R.string.status_connecting, 0, true, false)
                            : new State(status, 0, true, status == R.string.status_stopping));
                }
            }

            @Override
            public void onClosed(int error) {
                if (live != null) {
                    live = null;
                    Runnable next = replacement;
                    replacement = null;
                    if (next != null && error == 0) next.run();
                    else finish(error);
                }
            }
        };
    }

    private void end(int error) {
        cancelMint();
        if (replacement != null) {
            // stop(0) is already draining audio for a settings change.
            update(new State(R.string.status_stopping, 0, true, true));
        }
        replacement = null;
        if (live == null) {
            finish(error);
        } else {
            live.interrupt(error);
        }
    }

    private void finish(int error) {
        releaseCapture();
        // The activity may have unbound while the broker request was in flight.
        if (error == R.string.error_sign_in_again) {
            new SavedBrokerSession(this).clear();
        }
        update(new State(R.string.status_ready, error, false, false));
        stopSelf();
    }

    private void cancelMint() {
        if (mintRequest != null) {
            mintRequest.cancel();
            mintRequest = null;
        }
    }

    private void releaseCapture() {
        replacement = null;
        cancelMint();
        LiveTranslation current = live;
        live = null;
        if (current != null) {
            current.stop(0);
        }
        if (projection != null) {
            projection.unregisterCallback(projectionCallback);
            projectionCallback = null;
            projection.stop();
            projection = null;
        }
        if (foreground) {
            stopForeground(STOP_FOREGROUND_REMOVE);
            foreground = false;
        }
    }

    private void update(State next) {
        state = next;
        if (foreground && (Build.VERSION.SDK_INT < 33
                || checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) == PackageManager.PERMISSION_GRANTED)) {
            getSystemService(NotificationManager.class).notify(NOTIFICATION_ID, notification(next.status()));
        }
        if (listener != null) {
            listener.run();
        }
    }

    private Notification notification(int status) {
        int flags = PendingIntent.FLAG_IMMUTABLE | PendingIntent.FLAG_UPDATE_CURRENT;
        PendingIntent open = PendingIntent.getActivity(this, 0,
                new Intent(this, MainActivity.class).addFlags(Intent.FLAG_ACTIVITY_CLEAR_TOP
                        | Intent.FLAG_ACTIVITY_SINGLE_TOP), flags);
        PendingIntent stop = PendingIntent.getService(this, 1, bindingIntent(this).setAction(STOP), flags);
        return new Notification.Builder(this, channel())
                .setSmallIcon(android.R.drawable.ic_media_play)
                .setContentTitle(getString(systemMicrophone ? R.string.system_microphone : R.string.incoming_title))
                .setContentText(getString(status))
                .setContentIntent(open)
                .setOngoing(true)
                .setOnlyAlertOnce(true)
                .setVisibility(Notification.VISIBILITY_PRIVATE)
                .addAction(new Notification.Action.Builder(null, getString(R.string.stop), stop).build())
                .build();
    }

    private String channel() {
        return systemMicrophone ? SYSTEM_MICROPHONE_CHANNEL : CHANNEL;
    }

    @Override
    public void onDestroy() {
        listener = null;
        releaseCapture();
        super.onDestroy();
    }
}
