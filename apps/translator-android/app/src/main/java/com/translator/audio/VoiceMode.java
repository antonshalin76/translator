package com.translator.audio;

import android.content.Context;

import java.io.IOException;

enum VoiceMode {
    NATIVE("native", R.string.voice_native),
    GEMINI("gemini", R.string.voice_gemini),
    DEVICE("device", R.string.voice_device);

    final String wire;
    final int label;

    VoiceMode(String wire, int label) {
        this.wire = wire;
        this.label = label;
    }

    VoiceClone createVoice(Context context, BrokerClient broker, String session, String language) throws IOException {
        return switch (this) {
            case NATIVE -> null;
            case GEMINI -> new VoiceClone(broker, session);
            case DEVICE -> {
                DeviceVoiceFiles files = new DeviceVoiceFiles(context);
                yield new VoiceClone(new DeviceVoice(files.folder, files.reference, language));
            }
        };
    }
}
