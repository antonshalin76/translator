package com.translator.audio;

enum VoiceMode {
    NATIVE("native", R.string.voice_native),
    GEMINI("gemini", R.string.voice_gemini);

    final String wire;
    final int label;

    VoiceMode(String wire, int label) {
        this.wire = wire;
        this.label = label;
    }

    VoiceClone createVoice(BrokerClient broker, String session) {
        return switch (this) {
            case NATIVE -> null;
            case GEMINI -> new VoiceClone(broker, session);
        };
    }
}
