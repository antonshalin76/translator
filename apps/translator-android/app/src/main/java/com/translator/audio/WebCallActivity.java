package com.translator.audio;

import android.Manifest;
import android.annotation.SuppressLint;
import android.app.Activity;
import android.app.AlertDialog;
import android.content.Context;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.content.res.Configuration;
import android.graphics.Color;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.view.ContextThemeWrapper;
import android.view.Gravity;
import android.view.View;
import android.view.WindowInsets;
import android.webkit.RenderProcessGoneDetail;
import android.webkit.WebResourceError;
import android.webkit.WebResourceRequest;
import android.webkit.WebResourceResponse;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.Button;
import android.widget.RadioButton;
import android.widget.RadioGroup;
import android.widget.LinearLayout;
import android.widget.Switch;
import android.widget.TextView;
import android.widget.Toast;

import java.io.IOException;
import java.util.Locale;

public final class WebCallActivity extends Activity implements WebCallMicrophone.Controls {
    private int consentId;
    private boolean requestingPermission;
    private boolean signInRequired;
    private ContextThemeWrapper ui;
    private LinearLayout root;
    private WebView web;
    private TextView status;
    private Button action;
    private Switch translate;
    private Switch incoming;
    private TextView speakerStatus;
    private int micMessage;
    private int speakerMessage;
    private AlertDialog prompt;
    private AlertDialog speakerPrompt;
    private WebCallMicrophone microphone;
    private WebCallSpeaker speaker;
    private CallSettings settings;
    private boolean micActive;
    private boolean visible;

    static Intent intent(Context context, CallSite site, String url, VoiceMode voice, boolean echo, String locale) {
        return new Intent(context, WebCallActivity.class)
                .putExtra("site", site.name()).putExtra("url", url)
                .putExtra("voice", voice.name()).putExtra("echo", echo).putExtra("locale", locale);
    }

    @Override
    protected void onCreate(Bundle savedState) {
        super.onCreate(savedState);
        Intent intent = getIntent();
        Configuration config = new Configuration();
        config.setLocale(Locale.forLanguageTag(intent.getStringExtra("locale")));
        ui = new ContextThemeWrapper(this, R.style.TranslatorTheme);
        ui.applyOverrideConfiguration(config);
        VoiceMode voice;
        try {
            voice = VoiceMode.valueOf(savedState == null ? intent.getStringExtra("voice")
                    : savedState.getString("voice", intent.getStringExtra("voice")));
        } catch (IllegalArgumentException | NullPointerException removedMode) {
            Toast.makeText(ui, R.string.voice_unavailable, Toast.LENGTH_LONG).show();
            finish();
            return;
        }
        settings = new CallSettings(ui, voice, savedState == null ? intent.getBooleanExtra("echo", false)
                : savedState.getBoolean("echo"));
        microphone = new WebCallMicrophone(this, this, settings.mic.code(),
                settings.echo, voice,
                CallSite.valueOf(intent.getStringExtra("site")), intent.getStringExtra("url"));
        speaker = new WebCallSpeaker(this, microphone, this::showSpeakerState, this::onSourceLanguageChanged);
        buildScreen();
        applySettings();
        loadCall();
    }

    @Override
    protected void onSaveInstanceState(Bundle outState) {
        super.onSaveInstanceState(outState);
        if (settings == null) return;
        outState.putString("voice", settings.voice.name());
        outState.putBoolean("echo", settings.echo);
    }

    private void buildScreen() {
        root = new LinearLayout(ui);
        root.setOrientation(LinearLayout.VERTICAL);
        if (Build.VERSION.SDK_INT >= 30) {
            getWindow().setDecorFitsSystemWindows(false);
            root.setOnApplyWindowInsetsListener((view, insets) -> {
                var safe = insets.getInsets(WindowInsets.Type.systemBars() | WindowInsets.Type.displayCutout()
                        | WindowInsets.Type.ime());
                view.setPadding(safe.left, safe.top, safe.right, safe.bottom);
                return insets;
            });
        }
        LinearLayout bar = new LinearLayout(ui);
        bar.setGravity(Gravity.CENTER_VERTICAL);
        int pad = Math.round(12 * getResources().getDisplayMetrics().density);
        Button close = new Button(ui, null, android.R.attr.borderlessButtonStyle);
        close.setText("×");
        close.setTextSize(24);
        close.setContentDescription(ui.getString(R.string.web_call_close));
        close.setTextColor(0xff124b3d);
        close.setOnClickListener(view -> finish());
        bar.addView(close, new LinearLayout.LayoutParams(pad * 4, -2));
        translate = directionSwitch(bar, pad);
        translate.setChecked(true);
        translate.setOnCheckedChangeListener((button, selected) -> {
            microphone.setTranslate(selected);
            if (signInRequired) action.setVisibility(selected ? View.GONE : View.VISIBLE);
        });
        incoming = directionSwitch(bar, pad);
        incoming.setOnCheckedChangeListener((button, selected) -> {
            if (selected == speaker.enabled()) return;
            if (selected) {
                incoming.setChecked(false);
                confirmSpeaker();
            } else speaker.disable(0);
        });
        Button sound = new Button(ui, null, android.R.attr.borderlessButtonStyle);
        sound.setText(R.string.web_call_sound);
        sound.setTextColor(0xff124b3d);
        sound.setOnClickListener(view -> settings.show(this::applySettings));
        bar.addView(sound);
        root.addView(bar);
        LinearLayout info = new LinearLayout(ui);
        info.setBackgroundColor(0xff124b3d);
        info.setGravity(Gravity.CENTER_VERTICAL);
        status = new TextView(ui);
        status.setTextColor(Color.WHITE);
        status.setPadding(pad, pad / 2, pad, pad / 2);
        status.setAccessibilityLiveRegion(View.ACCESSIBILITY_LIVE_REGION_POLITE);
        info.addView(status, new LinearLayout.LayoutParams(0, -2, 1));
        action = new Button(ui, null, android.R.attr.borderlessButtonStyle);
        action.setTextColor(0xffcbf47d);
        action.setVisibility(View.GONE);
        info.addView(action);
        root.addView(info);
        speakerStatus = new TextView(ui);
        speakerStatus.setBackgroundColor(0xffe9efe5);
        speakerStatus.setTextColor(0xff124b3d);
        speakerStatus.setPadding(pad, pad / 3, pad, pad / 3);
        speakerStatus.setAccessibilityLiveRegion(View.ACCESSIBILITY_LIVE_REGION_POLITE);
        speakerStatus.setVisibility(View.GONE);
        root.addView(speakerStatus);
        setContentView(root);
    }

    private Switch directionSwitch(LinearLayout bar, int pad) {
        Switch toggle = new Switch(ui);
        toggle.setTextSize(13);
        toggle.setGravity(Gravity.CENTER);
        toggle.setMinHeight(pad * 4);
        toggle.setPadding(0, 0, pad / 2, 0);
        bar.addView(toggle, new LinearLayout.LayoutParams(0, -2, 1));
        return toggle;
    }

    private void applySettings() {
        setResult(RESULT_OK, new Intent().putExtra("voice", settings.voice.name()));
        translate.setText(ui.getString(R.string.web_call_out, settings.mic.code().toUpperCase(Locale.ROOT)));
        incoming.setText(ui.getString(R.string.web_call_in, settings.speaker.code().toUpperCase(Locale.ROOT)));
        translate.setContentDescription(ui.getString(R.string.web_call_out_desc, settings.mic.language()));
        incoming.setContentDescription(ui.getString(R.string.web_call_in_desc, settings.speaker.language()));
        microphone.setTarget(settings.mic.code(), settings.voice, settings.echo);
        microphone.setLevels(settings.mic.original, settings.mic.translation);
        speaker.setLevels(settings.speaker.original, settings.speaker.translation);
        speaker.setTarget(settings.speaker.code());
    }

    private void confirmSpeaker() {
        if (!visible || !microphone.ready() || speakerPrompt != null) return;
        RadioGroup options = new RadioGroup(ui);
        int pad = Math.round(20 * getResources().getDisplayMetrics().density);
        options.setPadding(pad, 0, pad, 0);
        for (WebCallSpeaker.Mode mode : WebCallSpeaker.Mode.values()) {
            if (mode == WebCallSpeaker.Mode.ZOOM_VOICES && microphone.site != CallSite.ZOOM) continue;
            RadioButton choice = new RadioButton(ui);
            choice.setTag(mode);
            choice.setText(switch (mode) {
                case MIX -> R.string.web_call_mix_incoming;
                case RECEIVERS -> R.string.web_call_tracks_opt_in;
                case ZOOM_VOICES -> R.string.web_call_zoom_opt_in;
            });
            options.addView(choice);
            if (mode == WebCallSpeaker.Mode.MIX) choice.setChecked(true);
        }
        AlertDialog.Builder dialog = new AlertDialog.Builder(ui)
                .setTitle(ui.getString(R.string.web_call_in_desc, settings.speaker.language()))
                .setMessage(R.string.web_call_in_confirm)
                .setView(options)
                .setNegativeButton(android.R.string.cancel, null)
                .setPositiveButton(R.string.web_call_in_start, (confirmed, which) -> {
                    if (visible && microphone.ready() && confirmed == speakerPrompt) {
                        RadioButton choice = options.findViewById(options.getCheckedRadioButtonId());
                        if (choice != null) speaker.enable(settings.speaker.code(), (WebCallSpeaker.Mode) choice.getTag());
                    }
                })
                .setOnDismissListener(dismissed -> {
                    if (dismissed == speakerPrompt) speakerPrompt = null;
                });
        speakerPrompt = dialog.show();
    }

    @Override public void onRemoteTrack(boolean present) {
        if (!present && speakerPrompt != null) speakerPrompt.dismiss();
        speaker.remoteTrack(present);
    }

    @Override public void onRemoteAudio(byte[] pcm) {
        if (visible) speaker.accept(pcm);
    }

    @Override public void onReceiverAudio(int id, byte[] pcm) {
        if (visible) speaker.receiver(id, pcm);
    }

    @Override public void onReceiverIdle() {
        if (visible) speaker.receiverIdle();
    }

    @Override public void onReceiverLimit() {
        speaker.disable(R.string.web_call_tracks_limit);
    }

    @Override public void onRemoteError() {
        speaker.disable(R.string.web_call_remote_error);
    }

    private void showSpeakerState(int message) {
        incoming.setChecked(speaker.enabled());
        speakerStatus.setVisibility(message == 0 ? View.GONE : View.VISIBLE);
        speakerMessage = message;
        onSourceLanguageChanged();
        if (web != null) web.setKeepScreenOn(micActive || speaker.enabled());
    }

    @Override public void onSourceLanguageChanged() {
        if (micMessage != 0)
            status.setText(LiveTranslation.formatStatus(ui, ui.getString(micMessage, microphone.site.title),
                    microphone.sourceLanguage()));
        if (speakerMessage != 0)
            speakerStatus.setText(speaker.formatStatus(ui, speakerMessage));
    }

    private void loadCall() {
        web = new WebView(this);
        root.addView(web, new LinearLayout.LayoutParams(-1, 0, 1));
        onState(R.string.web_call_loading, false);
        try {
            openCall();
        } catch (IOException | UnsupportedOperationException e) {
            onState(R.string.web_call_unsupported, false);
        }
    }

    @SuppressLint("SetJavaScriptEnabled")
    private void openCall() throws IOException {
        var settings = web.getSettings();
        settings.setAllowFileAccess(false);
        settings.setAllowContentAccess(false);
        settings.setJavaScriptEnabled(true);
        settings.setDomStorageEnabled(true);
        settings.setMediaPlaybackRequiresUserGesture(false);
        if (microphone.site == CallSite.WHATSAPP || microphone.site == CallSite.MEET) {
            // These services send the mobile web page to an app download instead of the call client.
            settings.setUserAgentString(settings.getUserAgentString()
                    .replaceFirst("\\([^)]+\\)", "(X11; Linux x86_64)")
                    .replace(" Version/4.0", "").replace(" Mobile ", " "));
            settings.setUseWideViewPort(true);
            settings.setLoadWithOverviewMode(true);
            settings.setBuiltInZoomControls(true);
            settings.setDisplayZoomControls(false);
        }
        web.setWebViewClient(new WebViewClient() {
            @Override
            public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest request) {
                if (!request.isForMainFrame() || microphone.trusted(request.getUrl())) return false;
                String scheme = request.getUrl().getScheme();
                if (view == web && ("http".equals(scheme) || "https".equals(scheme))) {
                    if (!microphone.ready()) failed(view, request.getUrl());
                    else Toast.makeText(ui, ui.getString(R.string.web_call_blocked, microphone.site.title),
                            Toast.LENGTH_SHORT).show();
                }
                return true;
            }

            @Override
            public WebResourceResponse shouldInterceptRequest(WebView view, WebResourceRequest request) {
                // Top-level form POSTs skip shouldOverrideUrlLoading.
                if (!request.isForMainFrame() || microphone.trusted(request.getUrl())) return null;
                return new WebResourceResponse("text/plain", "UTF-8", 403, "Forbidden", null, null);
            }

            @Override
            public void doUpdateVisitedHistory(WebView view, String url, boolean isReload) {
                Uri uri = Uri.parse(url);
                if (!microphone.trusted(uri)) failed(view, uri);
            }

            @Override
            public boolean onRenderProcessGone(WebView view, RenderProcessGoneDetail detail) {
                if (view == web) {
                    releaseWebView();
                    finish();
                }
                return true;
            }

            @Override
            public void onReceivedError(WebView view, WebResourceRequest request, WebResourceError error) {
                if (request.isForMainFrame()) failed(view, request.getUrl());
            }

            @Override
            public void onReceivedHttpError(WebView view, WebResourceRequest request, WebResourceResponse response) {
                if (request.isForMainFrame()) failed(view, request.getUrl());
            }
        });
        microphone.install(web);
        web.loadUrl(microphone.url);
    }

    private void failed(WebView view, Uri url) {
        if (view != web) return;
        onState(microphone.trusted(url) ? R.string.web_call_load_error : R.string.web_call_blocked, false);
        releaseWebView();
    }

    @Override
    public void requestMicrophone() {
        if (!visible) {
            microphone.approve(false);
            return;
        }
        if (prompt != null && prompt.isShowing()) return;
        int id = ++consentId;
        prompt = new AlertDialog.Builder(ui)
                .setTitle(ui.getString(R.string.web_call_microphone, microphone.site.title))
                .setMessage(ui.getString(!translate.isChecked() ? R.string.web_call_confirm_original
                        : settings.mic.original > 0 ? R.string.web_call_confirm_mix
                        : R.string.web_call_confirm_translation, microphone.site.title))
                .setPositiveButton(R.string.web_call_allow, (dialog, which) -> {
                    if (!visible || id != consentId) return;
                    if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) {
                        microphone.approve(true);
                    } else {
                        requestingPermission = true;
                        requestPermissions(new String[]{Manifest.permission.RECORD_AUDIO}, id);
                    }
                })
                .setNegativeButton(android.R.string.cancel, (dialog, which) -> {
                    if (id == consentId) microphone.approve(false);
                })
                .setOnCancelListener(dialog -> {
                    if (id == consentId) microphone.approve(false);
                })
                .setOnDismissListener(dialog -> {
                    if (dialog == prompt) prompt = null;
                })
                .show();
    }

    @Override
    public void onRequestPermissionsResult(int request, String[] permissions, int[] results) {
        super.onRequestPermissionsResult(request, permissions, results);
        if (request == consentId && requestingPermission) {
            requestingPermission = false;
            microphone.approve(results.length > 0 && results[0] == PackageManager.PERMISSION_GRANTED, visible);
        }
    }

    @Override
    public void onState(int message, boolean connected) {
        if (web == null) return;
        if (!connected) {
            consentId++;
            requestingPermission = false;
            if (prompt != null) prompt.dismiss();
            prompt = null;
        }
        micMessage = message;
        onSourceLanguageChanged();
        boolean active = connected && !microphone.canResume();
        micActive = active;
        incoming.setEnabled(microphone.ready());
        web.setKeepScreenOn(active || speaker.enabled());
        signInRequired = message == R.string.error_sign_in_again;
        boolean retry = connected && microphone.canResume() && (!signInRequired || !translate.isChecked());
        boolean reload = message == R.string.web_call_load_error || message == R.string.web_call_blocked;
        action.setVisibility(active || retry || reload ? View.VISIBLE : View.GONE);
        action.setText(reload ? R.string.web_call_reload : active ? R.string.web_call_pause : R.string.web_call_allow);
        action.setOnClickListener(view -> {
            if (reload) loadCall();
            else if (active) microphone.pause(R.string.web_call_paused);
            else requestMicrophone();
        });
    }

    @Override
    protected void onStart() {
        super.onStart();
        visible = true;
        if (web != null) web.onResume();
    }

    @Override
    protected void onStop() {
        visible = false;
        if (microphone == null) {
            super.onStop();
            return;
        }
        if (speakerPrompt != null) speakerPrompt.dismiss();
        speaker.disable(0);
        if (prompt != null) prompt.dismiss();
        // A full-screen Android permission prompt can itself stop this activity before capture starts.
        if (!requestingPermission) {
            consentId++;
            microphone.pause(R.string.web_call_paused);
        }
        if (web != null) web.onPause();
        super.onStop();
    }

    private void releaseWebView() {
        if (web == null) return;
        consentId++;
        microphone.disconnect();
        incoming.setEnabled(false);
        if (prompt != null) prompt.dismiss();
        root.removeView(web);
        web.destroy();
        web = null;
    }

    @Override
    protected void onDestroy() {
        releaseWebView();
        super.onDestroy();
    }
}
