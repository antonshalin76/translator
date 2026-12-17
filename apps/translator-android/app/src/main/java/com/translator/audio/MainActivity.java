package com.translator.audio;

import android.Manifest;
import android.app.Activity;
import android.app.AlertDialog;
import android.content.ComponentName;
import android.content.Context;
import android.content.Intent;
import android.content.ServiceConnection;
import android.content.SharedPreferences;
import android.content.pm.PackageManager;
import android.content.res.ColorStateList;
import android.content.res.Configuration;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.graphics.drawable.RippleDrawable;
import android.media.AudioFocusRequest;
import android.media.AudioManager;
import android.media.projection.MediaProjectionConfig;
import android.media.projection.MediaProjectionManager;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.IBinder;
import android.text.InputType;
import android.view.ContextThemeWrapper;
import android.view.Gravity;
import android.view.View;
import android.view.WindowInsets;
import android.widget.Button;
import android.widget.EditText;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.SeekBar;
import android.widget.Switch;
import android.widget.TextView;
import android.widget.Toast;

import java.io.IOException;
import java.text.Collator;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.function.Consumer;
import java.util.function.IntConsumer;
import java.util.stream.IntStream;

public final class MainActivity extends Activity implements LiveTranslation.Listener {
    private static final int PERMISSION_REQUEST = 1;
    private static final int REFERENCE_REQUEST = 2;
    private static final int PLAYBACK_PERMISSION_REQUEST = 3;
    private static final int PLAYBACK_CAPTURE_REQUEST = 4;
    private static final int VOICE_REFERENCE_PERMISSION_REQUEST = 5;
    private static final String INTERFACE_LANGUAGE = "interface_language";
    private static final int PAPER = 0xfff6f4ee;
    private static final int INK = 0xff172d25;
    private static final int MUTED = 0xff4e635a;
    private static final int GREEN = 0xff124b3d;
    private static final int LIME = 0xffcbf47d;
    private static final int LINE = 0xffc7d0c7;
    private static final int RED = 0xffa32825;

    static final String[] LANGUAGE_CODES = {
            "en", "ru", "de", "es", "fr", "it", "pt-BR", "pl", "uk", "tr",
            "zh-Hans", "ja", "ko", "ar", "hi", "nl", "sv", "cs", "he", "vi"
    };
    static final String[] LANGUAGES = {
            "English", "Русский", "Deutsch", "Español", "Français", "Italiano", "Português (Brasil)",
            "Polski", "Українська", "Türkçe", "中文 (简体)", "日本語", "한국어", "العربية",
            "हिन्दी", "Nederlands", "Svenska", "Čeština", "עברית", "Tiếng Việt"
    };

    private Button target;
    private Button action;
    private Button account;
    private Button voiceChoice;
    private Button downloadModel;
    private Button importVoice;
    private Button recordVoice;
    private Button microphoneTab;
    private final List<Button> callButtons = new ArrayList<>();
    private Button incomingTab;
    private Button incomingAction;
    private Button incomingTarget;
    private Button incomingSource;
    private Button systemTargetButton;
    private Switch echo;
    private TextView status;
    private TextView error;
    private TextView accountStatus;
    private TextView voiceNotice;
    private TextView deviceStatus;
    private TextView cloudNotice;
    private LinearLayout microphoneSettings;
    private LinearLayout incomingSettings;
    private LinearLayout deviceControls;
    private ContextThemeWrapper ui;
    private SharedPreferences preferences;
    private AudioManager audio;
    private AudioFocusRequest audioFocus;
    private Runnable removeModeListener;
    private LiveTranslation session;
    private BrokerClient broker;
    private SavedBrokerSession savedSession;
    private GoogleLogin login;
    private String brokerSession;
    private boolean clearingCredentialState;
    private int accountError;
    private BrokerClient.PendingMint mintRequest;
    private DeviceVoiceFiles deviceFiles;
    private Thread voiceSetup;
    private boolean recordingVoice;
    private VoiceMode voiceMode = VoiceMode.NATIVE;
    private int downloadProgress = -1;
    private int language;
    private int incomingLanguage;
    private int incomingVolume;
    private MediaSource source;
    private MediaSource systemTarget;
    private boolean incomingSelected;
    private boolean awaitingCapture;
    private boolean startingCapture;
    private int incomingError;
    private boolean boundToCapture;
    private PlaybackTranslationService capture;
    private int statusMessage = R.string.status_ready;
    private int errorMessage;
    private boolean visible;
    private boolean requestingPermission;
    private boolean stoppingAudio;
    private Runnable nextMicrophone;

    private record MediaSource(String packageName, String label, int uid) {}

    private final ServiceConnection captureConnection = new ServiceConnection() {
        @Override
        public void onServiceConnected(ComponentName name, IBinder binder) {
            capture = ((PlaybackTranslationService.LocalBinder) binder).service();
            capture.setListener(MainActivity.this::onIncomingChanged);
            observeIncoming();
        }

        @Override
        public void onServiceDisconnected(ComponentName name) {
            capture = null;
            startingCapture = false;
            refreshControls();
        }
    };

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        preferences = getSharedPreferences("audio_preferences", MODE_PRIVATE);
        language = preferences.getInt("language", 0);
        incomingLanguage = preferences.getInt("incoming_language", 1);
        incomingVolume = preferences.getInt("incoming_volume", 90);
        if (Build.VERSION.SDK_INT >= 29) {
            incomingSelected = preferences.getBoolean("incoming_selected", false);
            source = mediaSource(preferences.getString("incoming_source", "com.google.android.youtube"));
        }
        if (canRouteMicrophone()) {
            systemTarget = mediaSource(preferences.getString("system_microphone_target", ""));
        }
        broker = BrokerClient.configured();
        savedSession = new SavedBrokerSession(this);
        brokerSession = broker == null ? null : savedSession.load();
        deviceFiles = new DeviceVoiceFiles(this);
        audio = getSystemService(AudioManager.class);
        audioFocus = new AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT)
                .setAudioAttributes(LiveTranslation.SPEECH)
                .setOnAudioFocusChangeListener(change -> {
                if (change < 0 && session != null) {
                    stopMicrophone(LiveTranslation.isCallAudioMode(audio.getMode())
                                ? R.string.error_call_mic_busy : R.string.error_focus);
                    }
                }).build();
        setVolumeControlStream(AudioManager.STREAM_MUSIC);
        buildScreen();
    }

    @Override
    protected void onStart() {
        super.onStart();
        visible = true;
        if (broker != null) savedSession.revokePrevious(broker::signOut);
        language = preferences.getInt("language", 0);
        incomingLanguage = preferences.getInt("incoming_language", 1);
        target.setText(LANGUAGES[language]);
        echo.setChecked(preferences.getBoolean("echo", false));
        refreshControls();
        if (Build.VERSION.SDK_INT >= 31) {
            AudioManager.OnModeChangedListener listener = this::onAudioModeChanged;
            audio.addOnModeChangedListener(this::runOnUiThread, listener);
            removeModeListener = () -> audio.removeOnModeChangedListener(listener);
        }
        onAudioModeChanged(audio.getMode());
        if (capture != null) {
            observeIncoming();
        } else if (Build.VERSION.SDK_INT >= 29 && !boundToCapture) {
            boundToCapture = bindService(PlaybackTranslationService.bindingIntent(this),
                    captureConnection, Context.BIND_AUTO_CREATE);
        }
        if (brokerSession != null && savedSession.load() == null) {
            brokerSession = null;
            accountError = R.string.error_sign_in_again;
            refreshControls();
        }
    }

    @Override
    protected void onStop() {
        visible = false;
        if (removeModeListener != null) {
            removeModeListener.run();
            removeModeListener = null;
        }
        if (recordingVoice && voiceSetup != null) {
            voiceSetup.interrupt();
        }
        cancelMint();
        if (session != null) stopMicrophone(0);
        super.onStop();
    }

    @Override
    protected void onDestroy() {
        if (voiceSetup != null) {
            voiceSetup.interrupt();
            deviceFiles.cancelDownload();
        }
        if (login != null) {
            login.cancel();
        }
        if (capture != null) {
            capture.setListener(null);
        }
        if (boundToCapture) {
            unbindService(captureConnection);
            boundToCapture = false;
        }
        capture = null;
        super.onDestroy();
    }

    @Override
    protected void onActivityResult(int request, int result, Intent data) {
        super.onActivityResult(request, result, data);
        if (request == PLAYBACK_CAPTURE_REQUEST) {
            onCapturePermissionResult(result, data);
        } else if (request == REFERENCE_REQUEST && result == RESULT_OK && data != null && data.getData() != null) {
            Uri sample = data.getData();
            runVoiceSetup(() -> deviceFiles.importReference(this, sample), R.string.error_voice_sample);
        }
    }

    @Override
    public void onRequestPermissionsResult(int request, String[] permissions, int[] results) {
        super.onRequestPermissionsResult(request, permissions, results);
        if (request != PERMISSION_REQUEST && request != PLAYBACK_PERMISSION_REQUEST
                && request != VOICE_REFERENCE_PERMISSION_REQUEST) {
            return;
        }
        requestingPermission = false;
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) {
            if (visible) {
                if (request == PLAYBACK_PERMISSION_REQUEST) {
                    startIncoming();
                } else if (request == VOICE_REFERENCE_PERMISSION_REQUEST) {
                    recordVoiceSample();
                } else {
                    start();
                }
            }
            refreshControls();
        } else {
            if (request == PLAYBACK_PERMISSION_REQUEST) {
                incomingError = R.string.error_capture_permission;
                refreshControls();
            } else {
                showError(R.string.error_permission);
            }
        }
    }

    private void startIncoming() {
        if (Build.VERSION.SDK_INT < 29 || !visible || brokerSession == null || source == null || capture == null
                || capture.state().active() || awaitingCapture || startingCapture || mintRequest != null || session != null
                || recordingVoice) {
            return;
        }
        accountError = 0;
        incomingError = 0;
        if (requestAudioPermissions(PLAYBACK_PERMISSION_REQUEST, true)) {
            return;
        }
        var manager = getSystemService(MediaProjectionManager.class);
        Intent consent = Build.VERSION.SDK_INT >= 34
                ? manager.createScreenCaptureIntent(MediaProjectionConfig.createConfigForDefaultDisplay())
                : manager.createScreenCaptureIntent();
        awaitingCapture = true;
        refreshControls();
        startActivityForResult(consent, PLAYBACK_CAPTURE_REQUEST);
    }

    private void onCapturePermissionResult(int result, Intent data) {
        awaitingCapture = false;
        if (result != RESULT_OK || data == null) {
            incomingError = R.string.error_capture_denied;
        } else if (brokerSession == null) {
            incomingError = R.string.error_sign_in_again;
        } else {
            source = source == null ? null : mediaSource(source.packageName());
            if (source != null) {
                try {
                    startingCapture = true;
                    startForegroundService(PlaybackTranslationService.startIntent(this, data, brokerSession,
                            LANGUAGE_CODES[incomingLanguage], source.uid(), incomingVolume));
                } catch (IllegalStateException | SecurityException e) {
                    startingCapture = false;
                    incomingError = R.string.error_capture;
                }
            } else {
                incomingError = R.string.error_capture_source;
            }
        }
        refreshControls();
    }

    private void observeIncoming() {
        if (capture.state().active() || capture.state().error() != 0) {
            onIncomingChanged();
        } else if (visible) {
            refreshControls();
        }
    }

    private void onIncomingChanged() {
        startingCapture = false;
        var state = capture.state();
        if (state.error() != 0) {
            incomingSelected = !capture.isSystemMicrophone();
            if (capture.isSystemMicrophone()) {
                errorMessage = state.error();
            } else {
                incomingError = state.error();
            }
            capture.clearError();
            if (state.error() == R.string.error_sign_in_again) {
                brokerSession = null;
            }
        }
        if (visible) {
            refreshControls();
        }
    }

    private void onAction() {
        if (capture != null && capture.isSystemMicrophone() && capture.state().active()) {
            capture.stop();
        } else if (session != null) {
            stopMicrophone(0);
        } else if (mintRequest != null) {
            cancelMint();
        } else if (!requestingPermission) {
            start();
        }
    }

    private void stopMicrophone(int reason) {
        nextMicrophone = null;
        cancelMint();
        if (stoppingAudio) showStatus(R.string.status_stopping);
        session.interrupt(reason);
        refreshControls();
    }

    private void applyMicrophoneSettings(boolean voiceChanged) {
        if (session != null || mintRequest != null) {
            if (stoppingAudio && nextMicrophone == null) return;
            cancelMint();
            if (session != null && (voiceChanged || stoppingAudio)) {
                // A deselected clone must not speak while the next token is pending.
                nextMicrophone = this::start;
                session.stop(0);
            } else {
                start();
            }
        } else if (Build.VERSION.SDK_INT >= 36 && systemTarget != null && capture != null
                && capture.isSystemMicrophone() && capture.state().active()) {
            capture.changeMicrophone(brokerSession, LANGUAGE_CODES[language], echo.isChecked(),
                    voiceMode, systemTarget.uid());
        }
    }

    private void applyIncomingSettings() {
        if (Build.VERSION.SDK_INT < 29 || capture == null || !capture.state().active()
                || capture.isSystemMicrophone()) return;
        MediaSource current = source == null ? null : mediaSource(source.packageName());
        if (current == null || current.uid() != source.uid()) {
            capture.stop();
            incomingSelected = true;
            incomingError = R.string.error_capture_source;
            return;
        }
        capture.changePlayback(brokerSession, LANGUAGE_CODES[incomingLanguage], current.uid());
    }

    private void start() {
        if (!visible || brokerSession == null || recordingVoice) {
            return;
        }
        if (microphoneInUseByCall()) {
            return;
        }
        if (requestAudioPermissions(PERMISSION_REQUEST, systemTarget != null)) {
            return;
        }

        accountError = 0;
        showError(0);
        String targetLanguage = LANGUAGE_CODES[language];
        boolean echoTarget = echo.isChecked();
        VoiceMode mode = voiceMode;
        if (systemTarget != null) {
            if (!canRouteMicrophone()) {
                showError(R.string.error_system_microphone);
                return;
            }
            systemTarget = mediaSource(systemTarget.packageName());
            if (systemTarget == null) {
                showError(R.string.error_capture_source);
            } else {
                try {
                    startingCapture = true;
                    startForegroundService(PlaybackTranslationService.startSystemMicrophoneIntent(this,
                            brokerSession, targetLanguage, echoTarget, mode, systemTarget.uid()));
                } catch (IllegalStateException | SecurityException e) {
                    startingCapture = false;
                    showError(R.string.error_system_microphone);
                }
            }
            refreshControls();
            return;
        }
        showStatus(R.string.status_authorizing);
        mintRequest = broker.mint(brokerSession, targetLanguage, echoTarget, mode, (call, code, token) -> {
            mintRequest = null;
            if (code == 200 && token != null && token.startsWith("auth_tokens/")) {
                if (session == null) {
                    stream(token, targetLanguage, echoTarget, mode);
                } else {
                    nextMicrophone = () -> stream(token, targetLanguage, echoTarget, mode);
                    session.stop(0);
                }
            } else {
                int failure = BrokerClient.translationError(code, R.string.error_broker);
                if (session != null) stopMicrophone(failure);
                else {
                    if (code == 401) forgetExpiredSession();
                    showStatus(R.string.status_ready);
                    showMicrophoneFailure(failure);
                }
            }
            refreshControls();
        });
        refreshControls();
    }

    private void cancelMint() {
        if (mintRequest != null) {
            mintRequest.cancel();
            mintRequest = null;
            showStatus(R.string.status_ready);
            refreshControls();
        }
    }

    private void stream(String token, String language, boolean echoTarget, VoiceMode mode) {
        if (microphoneInUseByCall()) {
            showStatus(R.string.status_ready);
            return;
        }
        VoiceClone voice;
        try {
            voice = mode.createVoice(this, broker, brokerSession, language);
        } catch (IOException | LinkageError error) {
            showStatus(R.string.status_ready);
            showMicrophoneFailure(R.string.error_device_voice);
            return;
        }
        if (audio.requestAudioFocus(audioFocus) != AudioManager.AUDIOFOCUS_REQUEST_GRANTED) {
            if (voice != null) {
                voice.close();
            }
            showStatus(R.string.status_ready);
            showMicrophoneFailure(R.string.error_focus);
            return;
        }

        showStatus(R.string.status_connecting);
        session = new LiveTranslation(this, audio);
        session.start(token, language, echoTarget, LiveTranslation.HTTP, LiveTranslation.ENDPOINT, voice);
    }

    @Override
    public void onSourceLanguageChanged() {
        showStatus(statusMessage);
    }

    @Override
    public void onStatus(int message) {
        showStatus(nextMicrophone != null ? R.string.status_connecting : message);
        if (message == R.string.status_stopping) {
            stoppingAudio = true;
            cancelMint();
            refreshControls();
        }
    }

    @Override
    public void onClosed(int message) {
        audio.abandonAudioFocusRequest(audioFocus);
        session = null;
        stoppingAudio = false;
        cancelMint();
        Runnable next = nextMicrophone;
        nextMicrophone = null;
        showStatus(R.string.status_ready);
        if (message == R.string.error_sign_in_again) forgetExpiredSession();
        if (message != 0) incomingSelected = false;
        errorMessage = message;
        if (next != null && visible && message == 0) next.run();
        refreshControls();
    }

    private boolean requestAudioPermissions(int request, boolean serviceNotification) {
        List<String> permissions = new ArrayList<>(2);
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            permissions.add(Manifest.permission.RECORD_AUDIO);
        }
        if (serviceNotification && Build.VERSION.SDK_INT >= 33
                && checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED
                && !preferences.getBoolean("incoming_notification_prompt", false)) {
            permissions.add(Manifest.permission.POST_NOTIFICATIONS);
            preferences.edit().putBoolean("incoming_notification_prompt", true).apply();
        }
        if (permissions.isEmpty()) {
            return false;
        }
        requestingPermission = true;
        refreshControls();
        requestPermissions(permissions.toArray(new String[0]), request);
        return true;
    }

    private boolean microphoneInUseByCall() {
        if (!LiveTranslation.isCallAudioMode(audio.getMode())) {
            return false;
        }
        accountError = 0;
        showMicrophoneFailure(R.string.error_call_mic_busy);
        return true;
    }

    private void onAudioModeChanged(int mode) {
        if (!visible) {
            return;
        }
        if (!LiveTranslation.isCallAudioMode(mode)) {
            if (errorMessage == R.string.error_call_mic_busy) {
                showError(0);
            }
            return;
        }
        if (mintRequest != null) {
            cancelMint();
            showMicrophoneFailure(R.string.error_call_mic_busy);
        }
        if (session != null) {
            stopMicrophone(R.string.error_call_mic_busy);
        }
        if (recordingVoice && voiceSetup != null) {
            voiceSetup.interrupt();
            showError(R.string.error_call_mic_busy);
        }
    }

    private void onAccount() {
        if (brokerSession == null) {
            signIn(false);
            return;
        }
        TextView title = new TextView(ui);
        title.setText(ui.getString(R.string.login_fingerprint, SavedBrokerSession.fingerprint(brokerSession)));
        title.setTextSize(16);
        title.setPadding(dp(24), dp(20), dp(24), dp(8));
        title.setTextIsSelectable(true);
        new AlertDialog.Builder(ui).setCustomTitle(title)
                .setItems(new String[]{ui.getString(R.string.switch_account), ui.getString(R.string.sign_out)},
                        (dialog, choice) -> {
                            if (choice == 0) {
                                signIn(true);
                            } else {
                                signOut();
                            }
                        }).setNegativeButton(android.R.string.cancel, null).show();
    }

    private void signIn(boolean switchingAccount) {
        accountError = 0;
        incomingError = 0;
        errorMessage = 0;
        login = new GoogleLogin(this, broker, () -> visible, (token, message) -> {
            login = null;
            accountError = message;
            if (token != null) {
                if (savedSession.replace(brokerSession, token)) {
                    brokerSession = token;
                    savedSession.revokePrevious(broker::signOut);
                } else {
                    broker.signOut(token);
                    accountError = R.string.error_save_account;
                }
            }
            refreshControls();
        });
        login.start(switchingAccount);
        refreshControls();
    }

    private void signOut() {
        accountError = 0;
        if (savedSession.replace(brokerSession, null)) {
            brokerSession = null;
            savedSession.revokePrevious(broker::signOut);
            clearingCredentialState = true;
            GoogleLogin.clearCredentialState(this, null, () -> {
                clearingCredentialState = false;
                if (!isDestroyed()) {
                    refreshControls();
                }
            });
        } else {
            accountError = R.string.error_clear_account;
        }
        refreshControls();
    }

    private void forgetExpiredSession() {
        savedSession.clear();
        brokerSession = null;
    }

    private void refreshControls() {
        boolean active = mintRequest != null || session != null;
        var playback = capture == null ? null : capture.state();
        boolean serviceActive = playback != null && playback.active();
        boolean systemActive = serviceActive && capture.isSystemMicrophone();
        boolean translatingPlayback = serviceActive && !systemActive;
        boolean incomingBusy = awaitingCapture || startingCapture || serviceActive;
        boolean accountBusy = login != null || clearingCredentialState
                || (Build.VERSION.SDK_INT >= 29 && capture == null);
        boolean busy = active || incomingBusy || requestingPermission || accountBusy || recordingVoice;
        boolean editable = !awaitingCapture && !startingCapture && !requestingPermission && !accountBusy
                && !recordingVoice && (!stoppingAudio || nextMicrophone != null)
                && (playback == null || !playback.stopping());
        boolean outgoingActive = active || systemActive;
        boolean showIncoming = translatingPlayback || (!outgoingActive && incomingSelected);
        if (Build.VERSION.SDK_INT >= 29) {
            microphoneSettings.setVisibility(incomingSelected ? View.GONE : View.VISIBLE);
            incomingSettings.setVisibility(incomingSelected ? View.VISIBLE : View.GONE);
            microphoneTab.setEnabled(editable);
            microphoneTab.setSelected(!incomingSelected);
            microphoneTab.setBackground(buttonBackground(incomingSelected ? Color.WHITE : LIME));
            incomingTab.setEnabled(editable);
            incomingTab.setSelected(incomingSelected);
            incomingTab.setBackground(buttonBackground(incomingSelected ? LIME : Color.WHITE));
            incomingTarget.setEnabled(editable);
            incomingTarget.setText(LANGUAGES[incomingLanguage]);
            incomingSource.setEnabled(editable);
            if (source == null) {
                incomingSource.setText(R.string.choose_capture_source);
            } else {
                incomingSource.setText(source.label());
            }
            incomingAction.setVisibility(showIncoming ? View.VISIBLE : View.GONE);
            incomingAction.setText(translatingPlayback ? R.string.stop_incoming : R.string.start_incoming);
            incomingAction.setBackground(buttonBackground(translatingPlayback ? LIME : GREEN));
            incomingAction.setTextColor(translatingPlayback ? INK : Color.WHITE);
            incomingAction.setEnabled(translatingPlayback ? !playback.stopping()
                    : !busy && capture != null && brokerSession != null && source != null);
            incomingAction.setAlpha(incomingAction.isEnabled() ? 1f : 0.48f);
        }
        int message = showIncoming ? (startingCapture ? R.string.status_authorizing
                : playback == null ? R.string.status_ready : playback.status())
                : systemActive ? playback.status() : startingCapture ? R.string.status_authorizing : statusMessage;
        String spoken = serviceActive ? capture.sourceLanguage() : session == null ? "" : session.sourceLanguage();
        status.setText(LiveTranslation.formatStatus(ui, ui.getString(message), spoken));
        cloudNotice.setText(showIncoming ? R.string.capture_cloud_notice : R.string.cloud_notice);
        action.setVisibility(showIncoming ? View.GONE : View.VISIBLE);
        updateError(showIncoming);
        boolean local = voiceMode == VoiceMode.DEVICE;
        boolean supported = DeviceVoiceFiles.supports(LANGUAGE_CODES[language]);
        boolean hasModels = deviceFiles.hasModels();
        boolean hasReference = deviceFiles.hasReference();
        boolean localReady = local && supported && hasModels && hasReference && voiceSetup == null;
        action.setText(outgoingActive ? R.string.stop_microphone : R.string.start);
        action.setBackground(buttonBackground(outgoingActive ? LIME : GREEN));
        action.setTextColor(outgoingActive ? INK : Color.WHITE);
        action.setEnabled(systemActive ? !playback.stopping()
                : !incomingBusy && !requestingPermission && (!stoppingAudio || nextMicrophone != null) && !accountBusy && !recordingVoice
                && (active || (brokerSession != null && (!local || localReady))));
        action.setAlpha(action.isEnabled() ? 1f : 0.48f);
        for (Button button : callButtons) {
            button.setEnabled(!busy && brokerSession != null && (!local || localReady));
            button.setAlpha(button.isEnabled() ? 1f : 0.48f);
        }
        target.setEnabled(editable);
        echo.setEnabled(target.isEnabled());
        voiceChoice.setEnabled(target.isEnabled());
        voiceChoice.setText(voiceMode.label);
        if (systemTargetButton != null) {
            systemTargetButton.setEnabled(!busy);
            if (systemTarget == null) {
                systemTargetButton.setText(R.string.system_output_local);
            } else {
                systemTargetButton.setText(systemTarget.label());
            }
        }
        voiceNotice.setVisibility(voiceMode == VoiceMode.GEMINI ? View.VISIBLE : View.GONE);
        deviceControls.setVisibility(local ? View.VISIBLE : View.GONE);
        downloadModel.setVisibility(hasModels ? View.GONE : View.VISIBLE);
        downloadModel.setEnabled(!busy && voiceSetup == null);
        importVoice.setEnabled(!busy && voiceSetup == null);
        importVoice.setText(hasReference ? R.string.replace_sample : R.string.choose_sample);
        recordVoice.setEnabled(!busy && voiceSetup == null);
        recordVoice.setText(recordingVoice ? R.string.status_recording_sample
                : hasReference ? R.string.record_sample_again : R.string.record_sample);
        if (recordingVoice) {
            deviceStatus.setText(R.string.recording_sample_hint);
        } else if (downloadProgress >= 0) {
            deviceStatus.setText(ui.getString(R.string.model_download_progress, downloadProgress));
        } else {
            deviceStatus.setText(!supported ? R.string.error_local_language
                    : hasModels && hasReference ? R.string.local_voice_ready
                    : hasReference ? R.string.sample_ready_models_required
                    : hasModels ? R.string.models_ready_choose_sample : R.string.local_voice_setup);
        }
        account.setEnabled(broker != null && !busy);
        account.setText(brokerSession == null ? R.string.sign_in_google : R.string.manage_google_account);
        accountStatus.setText(broker == null ? R.string.error_setup
                : login != null ? R.string.status_signing_in
                : brokerSession != null ? R.string.account_connected : R.string.account_required);
    }

    private void showStatus(int message) {
        statusMessage = message;
        if (!incomingSelected || mintRequest != null || session != null) {
            status.setText(LiveTranslation.formatStatus(ui, ui.getString(message),
                    session == null ? "" : session.sourceLanguage()));
        }
    }

    private void showMicrophoneFailure(int message) {
        incomingSelected = false;
        showError(message);
    }

    private void showError(int message) {
        errorMessage = message;
        refreshControls();
    }

    private void updateError(boolean showIncoming) {
        int message = accountError != 0 ? accountError : showIncoming ? incomingError : errorMessage;
        if (message != 0) {
            error.setText(message);
        }
        error.setVisibility(message == 0 ? View.GONE : View.VISIBLE);
    }

    private void chooseLanguage(boolean incoming) {
        chooseLanguage(ui, incoming ? incomingLanguage : language, incoming ? VoiceMode.NATIVE : voiceMode, selected -> {
            if (selected == (incoming ? incomingLanguage : language)) return;
            if (incoming) {
                incomingLanguage = selected;
                preferences.edit().putInt("incoming_language", selected).apply();
                applyIncomingSettings();
            } else {
                language = selected;
                target.setText(LANGUAGES[language]);
                preferences.edit().putInt("language", selected).apply();
                applyMicrophoneSettings(false);
            }
            refreshControls();
        });
    }

    static void chooseLanguage(Context ui, int current, VoiceMode voiceMode, IntConsumer apply) {
        int[] options = IntStream.range(0, LANGUAGE_CODES.length)
                .filter(index -> voiceMode != VoiceMode.DEVICE || DeviceVoiceFiles.supports(LANGUAGE_CODES[index])).toArray();
        String[] labels = Arrays.stream(options).mapToObj(index -> LANGUAGES[index]).toArray(String[]::new);
        int selection = Arrays.binarySearch(options, current);
        new AlertDialog.Builder(ui).setTitle(R.string.target_language)
                .setSingleChoiceItems(labels, Math.max(-1, selection), (dialog, choice) -> {
                    apply.accept(options[choice]);
                    dialog.dismiss();
                }).setNegativeButton(android.R.string.cancel, null).show();
    }

    private MediaSource mediaSource(String packageName) {
        if (packageName.equals(getPackageName())) {
            return null;
        }
        try {
            var info = getPackageManager().getPackageInfo(packageName, 0);
            var app = info.applicationInfo;
            return app != null && app.enabled && info.sharedUserId == null
                    ? new MediaSource(packageName, app.loadLabel(getPackageManager()).toString(), app.uid)
                    : null;
        } catch (PackageManager.NameNotFoundException e) {
            return null;
        }
    }

    private boolean canRouteMicrophone() {
        return BuildConfig.SYSTEM_MICROPHONE
                && checkSelfPermission("android.permission.MODIFY_AUDIO_ROUTING") == PackageManager.PERMISSION_GRANTED
                && checkSelfPermission("android.permission.CAPTURE_AUDIO_OUTPUT") == PackageManager.PERMISSION_GRANTED;
    }

    private void chooseSource(boolean outgoing) {
        var manager = getPackageManager();
        var sources = new LinkedHashMap<String, MediaSource>();
        for (var activity : manager.queryIntentActivities(new Intent(Intent.ACTION_MAIN)
                .addCategory(Intent.CATEGORY_LAUNCHER), 0)) {
            String packageName = activity.activityInfo.packageName;
            if (!sources.containsKey(packageName)) {
                MediaSource candidate = mediaSource(packageName);
                if (candidate != null) {
                    sources.put(packageName, candidate);
                }
            }
        }
        List<MediaSource> options = new ArrayList<>(sources.values());
        var collator = Collator.getInstance(ui.getResources().getConfiguration().getLocales().get(0));
        options.sort((left, right) -> collator.compare(left.label(), right.label()));
        if (outgoing) {
            options.add(0, new MediaSource("", ui.getString(R.string.system_output_local), -1));
        }
        MediaSource selected = outgoing ? systemTarget : source;
        int selection = selected == null ? (outgoing ? 0 : -1) : options.indexOf(selected);
        String[] names = options.stream().map(MediaSource::label).toArray(String[]::new);
        new AlertDialog.Builder(ui).setTitle(outgoing ? R.string.system_microphone : R.string.capture_source)
                .setSingleChoiceItems(names, selection, (dialog, choice) -> {
                    MediaSource app = options.get(choice);
                    if (outgoing) {
                        systemTarget = app.uid() == -1 ? null : app;
                        preferences.edit().putString("system_microphone_target", app.packageName()).apply();
                        errorMessage = 0;
                    } else if (!app.equals(source)) {
                        source = app;
                        preferences.edit().putString("incoming_source", app.packageName()).apply();
                        incomingError = 0;
                        applyIncomingSettings();
                    }
                    refreshControls();
                    dialog.dismiss();
                }).setNegativeButton(android.R.string.cancel, null).show();
    }

    private void chooseVoice() {
        boolean live = session != null || mintRequest != null || (capture != null && capture.state().active());
        chooseVoice(ui, voiceMode, live ? LANGUAGE_CODES[language] : null, selected -> {
            voiceMode = selected;
            showError(0);
            applyMicrophoneSettings(true);
            refreshControls();
        });
    }

    static void chooseVoice(Context ui, VoiceMode voiceMode, String liveLanguage, Consumer<VoiceMode> apply) {
        VoiceMode[] modes = VoiceMode.values();
        String[] labels = Arrays.stream(modes).map(mode -> ui.getString(mode.label)).toArray(String[]::new);
        new AlertDialog.Builder(ui).setTitle(R.string.voice_mode)
                .setSingleChoiceItems(labels, voiceMode.ordinal(), (dialog, choice) -> {
                    dialog.dismiss();
                    VoiceMode selected = modes[choice];
                    if (selected == voiceMode) return;
                    if (liveLanguage != null && selected == VoiceMode.DEVICE && !DeviceVoiceFiles.supports(liveLanguage)) {
                        Toast.makeText(ui, R.string.error_local_language, Toast.LENGTH_LONG).show();
                    } else if (liveLanguage != null && selected == VoiceMode.DEVICE && !new DeviceVoiceFiles(ui).ready()) {
                        Toast.makeText(ui, R.string.local_voice_setup, Toast.LENGTH_LONG).show();
                    } else if (liveLanguage != null && selected == VoiceMode.GEMINI) {
                        new AlertDialog.Builder(ui).setTitle(selected.label).setMessage(R.string.voice_notice)
                                .setNegativeButton(android.R.string.cancel, null)
                                .setPositiveButton(android.R.string.ok, (d, which) -> apply.accept(selected)).show();
                    } else apply.accept(selected);
                }).setNegativeButton(android.R.string.cancel, null).show();
    }

    private void downloadDeviceVoice() {
        downloadProgress = 0;
        runVoiceSetup(() -> deviceFiles.downloadModels(percent -> runOnUiThread(() -> {
            if (!isDestroyed()) {
                downloadProgress = percent;
                refreshControls();
            }
        })), R.string.error_model_download);
    }

    private void chooseSample() {
        Intent chooser = new Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE)
                .setType("audio/*");
        startActivityForResult(chooser, REFERENCE_REQUEST);
    }

    private void recordVoiceSample() {
        if (!visible || incomingSelected || voiceMode != VoiceMode.DEVICE || voiceSetup != null
                || requestingPermission || session != null || mintRequest != null || awaitingCapture
                || startingCapture || (capture != null && capture.state().active())) {
            return;
        }
        if (microphoneInUseByCall()) {
            return;
        }
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            requestingPermission = true;
            refreshControls();
            requestPermissions(new String[]{Manifest.permission.RECORD_AUDIO}, VOICE_REFERENCE_PERMISSION_REQUEST);
            return;
        }
        accountError = 0;
        recordingVoice = true;
        runVoiceSetup(() -> deviceFiles.recordReference(this), R.string.error_record_sample);
    }

    private interface VoiceSetup {
        void run() throws IOException;
    }

    private void runVoiceSetup(VoiceSetup work, int failure) {
        if (voiceSetup != null) {
            return;
        }
        showError(0);
        voiceSetup = new Thread(() -> {
            int message = 0;
            try {
                work.run();
            } catch (IOException | SecurityException exception) {
                if (!Thread.currentThread().isInterrupted()) {
                    message = failure;
                }
            }
            int result = message;
            boolean cancelled = Thread.currentThread().isInterrupted();
            runOnUiThread(() -> {
                if (!isDestroyed()) {
                    boolean recorded = recordingVoice && result == 0 && !cancelled;
                    voiceSetup = null;
                    recordingVoice = false;
                    downloadProgress = -1;
                    if (!cancelled) {
                        showError(result);
                    }
                    refreshControls();
                    if (recorded && visible) {
                        Toast.makeText(ui, R.string.sample_recorded, Toast.LENGTH_SHORT).show();
                    }
                }
            });
        }, "translator-voice-setup");
        voiceSetup.start();
        refreshControls();
    }

    private void chooseInterfaceLanguage(String current) {
        String[] codes = {"en", "ru"};
        new AlertDialog.Builder(ui).setTitle(R.string.interface_language)
                .setSingleChoiceItems(new String[]{"English", "Русский"}, Arrays.asList(codes).indexOf(current),
                        (dialog, choice) -> {
                            dialog.dismiss();
                            if (!current.equals(codes[choice])) {
                                preferences.edit().putString(INTERFACE_LANGUAGE, codes[choice]).apply();
                                buildScreen();
                            }
                        }).setNegativeButton(android.R.string.cancel, null).show();
    }

    private void buildScreen() {
        String systemLanguage = getResources().getConfiguration().getLocales().get(0).getLanguage();
        String interfaceLanguage = preferences.getString(INTERFACE_LANGUAGE, "ru".equals(systemLanguage) ? "ru" : "en");
        Configuration configuration = new Configuration();
        configuration.setLocale(Locale.forLanguageTag(interfaceLanguage));
        ui = new ContextThemeWrapper(this, R.style.TranslatorTheme);
        ui.applyOverrideConfiguration(configuration);

        ScrollView scroll = new ScrollView(ui);
        scroll.setBackgroundColor(PAPER);
        scroll.setFillViewport(true);
        scroll.setClipToPadding(false);
        if (Build.VERSION.SDK_INT >= 30) {
            getWindow().setDecorFitsSystemWindows(false);
            scroll.setOnApplyWindowInsetsListener((view, insets) -> {
                var safe = insets.getInsets(WindowInsets.Type.systemBars() | WindowInsets.Type.displayCutout()
                        | WindowInsets.Type.ime());
                view.setPadding(safe.left, safe.top, safe.right, safe.bottom);
                return insets;
            });
        }
        LinearLayout content = column();
        content.setPadding(dp(22), dp(18), dp(22), dp(22));
        content.setFocusableInTouchMode(true);
        scroll.addView(content);

        LinearLayout header = new LinearLayout(ui);
        header.setGravity(Gravity.CENTER_VERTICAL);
        ImageView mark = new ImageView(ui);
        mark.setImageResource(R.drawable.ic_translator);
        mark.setImportantForAccessibility(View.IMPORTANT_FOR_ACCESSIBILITY_NO);
        header.addView(mark, new LinearLayout.LayoutParams(dp(30), dp(30)));
        TextView name = label(R.string.app_name, 21, GREEN, true);
        if (Build.VERSION.SDK_INT >= 28) {
            name.setAccessibilityHeading(true);
        }
        LinearLayout.LayoutParams nameLayout = new LinearLayout.LayoutParams(0, -2, 1);
        nameLayout.setMarginStart(dp(8));
        header.addView(name, nameLayout);
        Button locale = button();
        locale.setText(interfaceLanguage.toUpperCase(Locale.ROOT));
        locale.setContentDescription(ui.getString(R.string.interface_language_current, locale.getText()));
        locale.setBackground(buttonBackground(0xffe9efe5));
        locale.setOnClickListener(view -> chooseInterfaceLanguage(interfaceLanguage));
        header.addView(locale, new LinearLayout.LayoutParams(-2, dp(48)));
        content.addView(header);

        status = label(statusMessage, 14, GREEN, true);
        status.setAccessibilityLiveRegion(View.ACCESSIBILITY_LIVE_REGION_POLITE);
        add(content, status, 5);

        if (Build.VERSION.SDK_INT >= 29) {
            LinearLayout tabs = new LinearLayout(ui);
            microphoneTab = button();
            microphoneTab.setText(R.string.microphone_title);
            microphoneTab.setOnClickListener(view -> selectDirection(false));
            tabs.addView(microphoneTab, new LinearLayout.LayoutParams(0, -2, 1));
            incomingTab = button();
            incomingTab.setText(R.string.incoming_title);
            incomingTab.setOnClickListener(view -> selectDirection(true));
            var tabLayout = new LinearLayout.LayoutParams(0, -2, 1);
            tabLayout.setMarginStart(dp(6));
            tabs.addView(incomingTab, tabLayout);
            add(content, tabs, 9);
            incomingSettings = buildIncomingSettings();
            add(content, incomingSettings, 9);
        }

        microphoneSettings = settingsPanel();
        LinearLayout settings = microphoneSettings;
        add(content, settings, 9);

        target = button();
        target.setId(View.generateViewId());
        target.setText(LANGUAGES[language]);
        target.setGravity(Gravity.START | Gravity.CENTER_VERTICAL);
        target.setPadding(dp(13), 0, dp(13), 0);
        target.setCompoundDrawablesRelativeWithIntrinsicBounds(0, 0, android.R.drawable.arrow_down_float, 0);
        target.setBackground(buttonBackground(0xffe9efe5));
        target.setOnClickListener(view -> chooseLanguage(false));
        TextView targetLabel = label(R.string.target_language, 14, INK, true);
        targetLabel.setLabelFor(target.getId());
        settings.addView(targetLabel);
        add(settings, target, 5);
        add(settings, label(R.string.automatic_source, 13, MUTED, false), 6);

        echo = new Switch(ui);
        echo.setText(R.string.echo_target);
        echo.setTextColor(INK);
        echo.setMinHeight(dp(48));
        echo.setChecked(preferences.getBoolean("echo", false));
        echo.setOnCheckedChangeListener((button, checked) -> {
            preferences.edit().putBoolean("echo", checked).apply();
            applyMicrophoneSettings(false);
        });
        add(settings, echo, 4);

        voiceChoice = button();
        voiceChoice.setId(View.generateViewId());
        voiceChoice.setBackground(buttonBackground(0xffe9efe5));
        voiceChoice.setOnClickListener(view -> chooseVoice());
        TextView voiceTitle = label(R.string.voice_mode, 14, INK, true);
        voiceTitle.setLabelFor(voiceChoice.getId());
        add(settings, voiceTitle, 7);
        add(settings, voiceChoice, 5);
        add(settings, label(R.string.web_call_open, 14, INK, true), 10);
        callButtons.clear();
        addCallRow(settings, interfaceLanguage, CallSite.TELEGRAM, CallSite.WHATSAPP);
        addCallRow(settings, interfaceLanguage, CallSite.MEET, CallSite.ZOOM);
        add(settings, label(R.string.web_call_hint, 13, MUTED, false), 4);
        voiceNotice = label(R.string.voice_notice, 13, MUTED, false);
        add(settings, voiceNotice, 3);
        if (canRouteMicrophone()) {
            systemTargetButton = settingButton(settings, R.string.system_microphone, () -> chooseSource(true), 8);
            add(settings, label(R.string.system_microphone_hint, 13, MUTED, false), 4);
        }

        deviceControls = column();
        deviceStatus = label(R.string.local_voice_setup, 13, MUTED, false);
        deviceStatus.setAccessibilityLiveRegion(View.ACCESSIBILITY_LIVE_REGION_POLITE);
        add(deviceControls, deviceStatus, 4);
        downloadModel = button();
        downloadModel.setText(R.string.download_models);
        downloadModel.setBackground(buttonBackground(0xffe9efe5));
        downloadModel.setOnClickListener(view -> downloadDeviceVoice());
        add(deviceControls, downloadModel, 6);
        recordVoice = button();
        recordVoice.setBackground(buttonBackground(0xffe9efe5));
        recordVoice.setOnClickListener(view -> recordVoiceSample());
        add(deviceControls, recordVoice, 6);
        importVoice = button();
        importVoice.setBackground(buttonBackground(0xffe9efe5));
        importVoice.setOnClickListener(view -> chooseSample());
        add(deviceControls, importVoice, 6);
        add(settings, deviceControls, 3);

        accountStatus = label(R.string.account_required, 14, INK, true);
        accountStatus.setAccessibilityLiveRegion(View.ACCESSIBILITY_LIVE_REGION_POLITE);
        add(content, accountStatus, 14);
        account = button();
        account.setBackground(buttonBackground(Color.WHITE));
        account.setOnClickListener(view -> onAccount());
        add(content, account, 5);
        cloudNotice = label(R.string.cloud_notice, 13, MUTED, false);
        add(content, cloudNotice, 7);

        error = label(R.string.error_connection, 14, RED, true);
        error.setAccessibilityLiveRegion(View.ACCESSIBILITY_LIVE_REGION_ASSERTIVE);
        error.setVisibility(View.GONE);
        add(content, error, 8);
        action = button();
        action.setOnClickListener(view -> onAction());
        add(content, action, 14);
        if (Build.VERSION.SDK_INT >= 29) {
            incomingAction = button();
            incomingAction.setOnClickListener(view -> {
                if (capture != null && capture.state().active()) {
                    capture.stop();
                } else {
                    startIncoming();
                }
            });
            add(content, incomingAction, 14);
        }
        add(content, label(R.string.headphones, 13, MUTED, false), 9);

        refreshControls();
        setContentView(scroll);
    }

    private void addCallRow(LinearLayout panel, String locale, CallSite left, CallSite right) {
        LinearLayout row = new LinearLayout(ui);
        for (CallSite site : new CallSite[]{left, right}) {
            Button button = button();
            button.setText(site.title);
            button.setBackground(buttonBackground(LIME));
            button.setOnClickListener(view -> {
                String url = site.joinUrl("");
                if (url == null) askForMeeting(site, locale);
                else openCall(site, url, locale);
            });
            LinearLayout.LayoutParams layout = new LinearLayout.LayoutParams(0, -2, 1);
            if (site == right) layout.setMarginStart(dp(6));
            row.addView(button, layout);
            callButtons.add(button);
        }
        add(panel, row, 6);
    }

    private void askForMeeting(CallSite site, String locale) {
        EditText invite = new EditText(ui);
        invite.setSingleLine(true);
        invite.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_URI
                | InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS);
        invite.setImportantForAutofill(View.IMPORTANT_FOR_AUTOFILL_NO);
        invite.setSaveEnabled(false);
        invite.setHint(site == CallSite.MEET ? R.string.web_call_meet_code : R.string.web_call_zoom_code);
        LinearLayout content = column();
        content.setPadding(dp(22), dp(8), dp(22), 0);
        add(content, invite, 0);
        add(content, label(R.string.web_call_guest, 14, MUTED, false), 8);
        AlertDialog dialog = new AlertDialog.Builder(ui).setTitle(site.title).setView(content)
                .setNegativeButton(android.R.string.cancel, null)
                .setPositiveButton(R.string.web_call_join, null).show();
        dialog.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener(view -> {
            String url = site.joinUrl(invite.getText().toString());
            if (url == null) {
                invite.setError(ui.getString(R.string.web_call_invalid, site.title));
                return;
            }
            dialog.dismiss();
            openCall(site, url, locale);
        });
    }

    private void openCall(CallSite site, String url, String locale) {
        startActivity(WebCallActivity.intent(this, site, url, voiceMode, echo.isChecked(), locale));
    }

    private void selectDirection(boolean incoming) {
        incomingSelected = incoming;
        preferences.edit().putBoolean("incoming_selected", incoming).apply();
        refreshControls();
    }

    private LinearLayout settingsPanel() {
        LinearLayout settings = column();
        settings.setPadding(dp(15), dp(13), dp(15), dp(10));
        settings.setBackground(surface(Color.WHITE, 20, LINE));
        return settings;
    }

    private LinearLayout buildIncomingSettings() {
        LinearLayout settings = settingsPanel();
        incomingSource = settingButton(settings, R.string.capture_source, () -> chooseSource(false), 0);
        incomingTarget = settingButton(settings, R.string.target_language, () -> chooseLanguage(true), 8);

        TextView volumeLabel = label(R.string.translation_volume, 14, INK, true);
        SeekBar volume = new SeekBar(ui);
        volume.setId(View.generateViewId());
        volume.setMax(100);
        volume.setProgress(incomingVolume);
        volumeLabel.setLabelFor(volume.getId());
        volumeLabel.setText(ui.getString(R.string.translation_volume, incomingVolume));
        add(settings, volumeLabel, 9);
        add(settings, volume, 3);
        volume.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            @Override
            public void onProgressChanged(SeekBar view, int progress, boolean fromUser) {
                incomingVolume = progress;
                preferences.edit().putInt("incoming_volume", progress).apply();
                volumeLabel.setText(ui.getString(R.string.translation_volume, progress));
                if (capture != null) {
                    capture.setVolume(progress);
                }
            }

            @Override
            public void onStartTrackingTouch(SeekBar view) {}

            @Override
            public void onStopTrackingTouch(SeekBar view) {}
        });
        add(settings, label(R.string.capture_original_volume, 13, MUTED, false), 4);
        return settings;
    }

    private Button settingButton(LinearLayout parent, int title, Runnable onClick, int topMargin) {
        Button choice = button();
        choice.setId(View.generateViewId());
        choice.setGravity(Gravity.START | Gravity.CENTER_VERTICAL);
        choice.setPadding(dp(13), 0, dp(13), 0);
        choice.setBackground(buttonBackground(0xffe9efe5));
        TextView name = label(title, 14, INK, true);
        name.setLabelFor(choice.getId());
        add(parent, name, topMargin);
        add(parent, choice, 5);
        choice.setOnClickListener(view -> onClick.run());
        return choice;
    }

    private LinearLayout column() {
        LinearLayout column = new LinearLayout(ui);
        column.setOrientation(LinearLayout.VERTICAL);
        return column;
    }

    private TextView label(int text, int size, int color, boolean bold) {
        TextView label = new TextView(ui);
        label.setText(text);
        label.setTextSize(size);
        label.setTextColor(color);
        if (bold) {
            label.setTypeface(Typeface.DEFAULT, Typeface.BOLD);
        }
        return label;
    }

    private Button button() {
        Button view = new Button(ui);
        view.setAllCaps(false);
        view.setTextColor(INK);
        view.setTextSize(16);
        view.setMinHeight(dp(50));
        view.setMinimumHeight(dp(50));
        return view;
    }

    private GradientDrawable surface(int color, int radius, int border) {
        GradientDrawable shape = new GradientDrawable();
        shape.setColor(color);
        shape.setCornerRadius(dp(radius));
        if (border != 0) {
            shape.setStroke(dp(1), border);
        }
        return shape;
    }

    private RippleDrawable buttonBackground(int color) {
        return new RippleDrawable(ColorStateList.valueOf(0x25000000), surface(color, 12, 0), null);
    }

    private void add(LinearLayout parent, View child, int topMargin) {
        LinearLayout.LayoutParams layout = new LinearLayout.LayoutParams(-1, -2);
        layout.topMargin = dp(topMargin);
        parent.addView(child, layout);
    }

    private int dp(float size) {
        return Math.round(size * getResources().getDisplayMetrics().density);
    }
}
