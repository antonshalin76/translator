package com.translator.audio;

import android.app.AlertDialog;
import android.content.Context;
import android.content.SharedPreferences;
import android.graphics.Typeface;
import android.view.View;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.SeekBar;
import android.widget.TextView;
import android.widget.Switch;

import java.util.function.IntConsumer;

final class CallSettings {
    private final Context ui;
    private final SharedPreferences preferences;
    VoiceMode voice;
    boolean echo;
    final Direction mic;
    final Direction speaker;

    final class Direction {
        final boolean incoming;
        final String targetKey;
        final String prefix;
        int target;
        int original;
        int translation;

        Direction(boolean incoming) {
            this.incoming = incoming;
            targetKey = incoming ? "incoming_language" : "language";
            prefix = incoming ? "call_speaker_" : "call_mic_";
            target = preferences.getInt(targetKey, incoming ? 1 : 0);
            original = preferences.getInt(prefix + "original", incoming ? 70 : 0);
            translation = preferences.getInt(prefix + "translation", incoming ? 90 : 100);
        }

        String code() { return MainActivity.LANGUAGE_CODES[target]; }
        String language() { return MainActivity.LANGUAGES[target]; }
    }

    CallSettings(Context ui, VoiceMode voice, boolean echo) {
        this.ui = ui;
        this.voice = voice;
        this.echo = echo;
        preferences = ui.getSharedPreferences("audio_preferences", Context.MODE_PRIVATE);
        mic = new Direction(false);
        speaker = new Direction(true);
    }

    void show(Runnable changed) {
        ScrollView scroll = new ScrollView(ui);
        LinearLayout panel = new LinearLayout(ui);
        panel.setOrientation(LinearLayout.VERTICAL);
        int padding = Math.round(20 * ui.getResources().getDisplayMetrics().density);
        panel.setPadding(padding, padding / 2, padding, 0);
        scroll.addView(panel);
        for (Direction side : new Direction[]{mic, speaker}) {
            TextView title = new TextView(ui);
            title.setText(side.incoming ? R.string.web_call_speaker : R.string.microphone_title);
            title.setTypeface(null, Typeface.BOLD);
            title.setTextSize(16);
            title.setTextColor(0xff124b3d);
            panel.addView(title);
            Button language = new Button(ui);
            language.setAllCaps(false);
            language.setText(side.language());
            language.setOnClickListener(v -> MainActivity.chooseLanguage(ui, side.target, selected -> {
                if (!side.incoming && !voice.supported(ui, MainActivity.LANGUAGE_CODES[selected])) return;
                side.target = selected;
                preferences.edit().putInt(side.targetKey, selected).apply();
                language.setText(side.language());
                changed.run();
            }));
            panel.addView(language);
            if (!side.incoming) {
                Switch repeat = new Switch(ui);
                repeat.setText(R.string.echo_target);
                repeat.setMinHeight(Math.round(48 * ui.getResources().getDisplayMetrics().density));
                repeat.setChecked(echo);
                repeat.setOnCheckedChangeListener((button, checked) -> {
                    echo = checked;
                    preferences.edit().putBoolean("echo", checked).apply();
                    changed.run();
                });
                panel.addView(repeat);
                Button selectVoice = new Button(ui);
                selectVoice.setAllCaps(false);
                selectVoice.setText(voice.label);
                selectVoice.setOnClickListener(v -> MainActivity.chooseVoice(ui, voice, mic.code(), true, selected -> {
                    voice = selected;
                    selectVoice.setText(selected.label);
                    changed.run();
                }));
                panel.addView(selectVoice);
            }
            volume(panel, side.prefix + "original", side.original, R.string.web_call_original_level, value -> {
                side.original = value;
                changed.run();
            });
            volume(panel, side.prefix + "translation", side.translation, R.string.translation_volume, value -> {
                side.translation = value;
                changed.run();
            });
            if (!side.incoming) {
                TextView note = new TextView(ui);
                note.setText(R.string.web_call_mix_note);
                note.setPadding(0, 0, 0, padding);
                panel.addView(note);
            }
        }
        new AlertDialog.Builder(ui).setTitle(R.string.web_call_levels).setView(scroll)
                .setPositiveButton(android.R.string.ok, null).show();
    }

    private void volume(LinearLayout panel, String key, int initial, int label, IntConsumer changed) {
        TextView text = new TextView(ui);
        SeekBar slider = new SeekBar(ui);
        slider.setId(View.generateViewId());
        slider.setMax(100);
        slider.setProgress(initial);
        text.setLabelFor(slider.getId());
        text.setText(ui.getString(label, initial));
        panel.addView(text);
        panel.addView(slider, new LinearLayout.LayoutParams(-1, Math.round(48 * ui.getResources().getDisplayMetrics().density)));
        slider.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            @Override public void onProgressChanged(SeekBar view, int value, boolean fromUser) {
                if (!fromUser) return;
                text.setText(ui.getString(label, value));
                preferences.edit().putInt(key, value).apply();
                changed.accept(value);
            }
            @Override public void onStartTrackingTouch(SeekBar view) {}
            @Override public void onStopTrackingTouch(SeekBar view) {}
        });
    }
}
