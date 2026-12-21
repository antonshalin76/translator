package com.translator.audio;

import android.content.Context;
import android.widget.Toast;

enum VoiceMode {
    NATIVE("native", R.string.voice_native),
    GEMINI("gemini", R.string.voice_gemini),
    POCKET("device", R.string.voice_pocket);

    final String wire;
    final int label;

    VoiceMode(String wire, int label) {
        this.wire = wire;
        this.label = label;
    }

    boolean supported(Context ui, String target) {
        if (this != POCKET) return true;
        int error = PocketVoice.error(ui, target);
        if (error == 0) return true;
        Toast.makeText(ui, error, Toast.LENGTH_LONG).show();
        return false;
    }

    VoiceClone createVoice(Context context, BrokerClient broker, String session) {
        return switch (this) {
            case NATIVE -> null;
            case GEMINI -> new VoiceClone(broker, session);
            case POCKET -> new VoiceClone(new PocketVoice(context));
        };
    }
}
