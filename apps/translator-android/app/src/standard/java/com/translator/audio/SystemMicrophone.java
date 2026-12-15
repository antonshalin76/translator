package com.translator.audio;

import android.content.Context;
import android.media.AudioFormat;
import android.media.AudioTrack;

import java.io.IOException;

final class SystemMicrophone implements AutoCloseable {
    static SystemMicrophone open(Context context, int targetUid, AudioFormat format) throws IOException {
        throw new IOException("This build has no system microphone routing");
    }

    AudioTrack track() {
        throw new IllegalStateException("This build has no system microphone routing");
    }

    @Override
    public void close() {}
}
