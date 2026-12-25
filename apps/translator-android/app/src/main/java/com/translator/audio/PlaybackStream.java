package com.translator.audio;

import org.json.JSONException;

import java.util.function.IntConsumer;
import java.util.function.Supplier;

/** The UID-bound recorder outlives each cloud connection. Stop is terminal. */
final class PlaybackStream {
    interface Reader {
        int read(byte[] frame, int offset, int length);
    }

    static final long PAUSE_MS = 12_000;
    private final byte[] pcm = new byte[LiveTranslation.INPUT_FRAME];
    private int captured;
    private boolean frameSound;
    private final Supplier<LiveConnection> connect;
    private final IntConsumer status;
    private volatile LiveConnection current;
    private QuietReply reply;
    private long lastSound;
    private boolean closed;

    PlaybackStream(Supplier<LiveConnection> connect, IntConsumer status) {
        this.connect = connect;
        this.status = status;
    }

    // PCM16 capture may dither digital silence. Preserve quiet media, including non-speech.
    static boolean hasSound(byte[] pcm, int start, int end) {
        for (int i = start; i + 1 < end; i += 2) {
            int sample = (pcm[i] & 255) | (pcm[i + 1] << 8);
            if (sample < -2 || sample > 2) return true;
        }
        return false;
    }

    boolean waiting() {
        return current == null;
    }

    // A nonblocking read with no complete frame still advances the inactivity deadline.
    synchronized int capture(Reader reader, long now) throws JSONException {
        if (closed) return 0;
        // One deadline governs both the partial first frame and the open stream.
        if ((current != null || frameSound) && now - lastSound >= PAUSE_MS) {
            if (current != null) {
                int error = current.pausePlayback();
                if (error != 0) return error;
                current = null;
                reply = null;
                status.accept(R.string.status_waiting_audio);
            }
            captured = 0;
        }
        if (captured == 0) frameSound = false;
        int read = reader.read(pcm, captured, pcm.length - captured);
        if (read < 0) return R.string.error_audio;
        // Even a short read can contain the first sound just before the deadline.
        if (hasSound(pcm, captured & ~1, captured + read)) {
            frameSound = true;
            lastSound = now;
        }
        captured += read;
        if (captured < pcm.length) return 0;
        captured = 0;
        if (current == null) {
            if (!frameSound) return 0;
            current = connect.get();
            reply = new QuietReply();
            status.accept(R.string.status_connecting);
        }
        return current.sendPlayback(LiveTranslation.audioFrame(reply.apply(pcm, now)), ZoomClassifier.audible(pcm))
                ? 0 : current.sendError();
    }

    synchronized void close() {
        closed = true;
        if (current != null) current.close();
        current = null;
    }
}
