package com.translator.audio;

import android.content.Context;
import android.os.Handler;
import android.os.Looper;

import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;

import okio.BufferedSink;
import okio.BufferedSource;
import okio.Okio;

/** One offline worker per outgoing translation. Only the voice queue reads or writes its pipes. */
final class PocketVoice implements VoiceClone.LocalVoice {
    private final Context context;
    private final Handler main = new Handler(Looper.getMainLooper());
    private Process process;
    private BufferedSource audio;
    private BufferedSink input;
    private volatile int generation;
    private Runnable activeTimeout;

    PocketVoice(Context context) {
        this.context = context.getApplicationContext();
    }

    private static File binary(Context context) {
        return new File(context.getApplicationInfo().nativeLibraryDir, "libtranslator_pocket.so");
    }

    private static File directory(Context context) {
        return new File(context.getNoBackupFilesDir(), "pocket");
    }

    static boolean installed(Context context) {
        return binary(context).canExecute();
    }

    static int error(Context context, String target) {
        if (!"en".equals(target)) return R.string.error_pocket_language;
        if (!installed(context)) return R.string.error_pocket;
        for (String name : new String[]{"config.json", "model.safetensors", "tokenizer.json", "reference.wav"}) {
            if (new File(directory(context), name).length() == 0) return R.string.error_pocket;
        }
        return 0;
    }

    @Override public int error(String target) {
        return error(context, target);
    }

    @Override public synchronized void cancel(int next, boolean closing) {
        generation = next;
        if (closing || activeTimeout != null) discard();
    }

    private synchronized void discard() {
        if (process != null) process.destroyForcibly();
        process = null;
        // The voice thread owns the buffers until it leaves the interrupted read.
        if (activeTimeout == null) {
            try { if (audio != null) audio.close(); } catch (IOException ignored) {}
            try { if (input != null) input.close(); } catch (IOException ignored) {}
            audio = null;
            input = null;
        }
    }

    // A null phrase preloads the profile while the translation connection opens.
    @Override public void run(int turn, String text, VoicePcm.Sink sink) throws IOException, InterruptedException {
        boolean starting;
        Runnable timeout = new Runnable() {
            @Override public void run() {
                synchronized (PocketVoice.this) {
                    if (activeTimeout == this) discard();
                }
            }
        };
        synchronized (this) {
            if (generation != turn) return;
            if (process != null && !process.isAlive()) discard();
            starting = process == null;
            if (starting) {
                File dir = directory(context);
                ProcessBuilder builder = new ProcessBuilder(binary(context).getPath(), dir.getPath(),
                        new File(dir, "reference.wav").getPath());
                builder.environment().clear();
                builder.redirectError(new File("/dev/null"));
                process = builder.start();
                audio = Okio.buffer(Okio.source(process.getInputStream()));
                input = Okio.buffer(Okio.sink(process.getOutputStream()));
            }
            activeTimeout = timeout;
        }
        main.postDelayed(timeout, text == null ? 15000 : 50000);
        boolean complete = false;
        try {
            if (starting && !"PCM1".equals(audio.readUtf8(4))) throw new IOException("Bad Pocket handshake");
            if (text != null) {
                byte[] phrase = text.getBytes(StandardCharsets.UTF_8);
                input.writeInt(phrase.length).write(phrase).flush();
                VoicePcm output = new VoicePcm(pcm -> turn == generation && sink.play(pcm));
                if (!output.readPhrase(audio, false)) return;
            }
            complete = true;
        } finally {
            main.removeCallbacks(timeout);
            synchronized (this) {
                activeTimeout = null;
                if (!complete || process == null) discard();
            }
        }
    }
}
