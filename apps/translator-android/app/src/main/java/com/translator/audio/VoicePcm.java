package com.translator.audio;

import java.io.IOException;
import java.util.concurrent.TimeUnit;

import okio.Buffer;
import okio.BufferedSource;

/** One phrase, PCM16 LE at 24 kHz. Keep packet boundaries out of the playout clock. */
final class VoicePcm {
    static final String TYPE = "application/vnd.translator.pcm";
    static final int MAX_BYTES = 1536 << 10;
    private static final int FRAME = LiveTranslation.OUTPUT_CHUNK; // 80 ms
    private static final int BYTES_PER_MS = LiveTranslation.OUTPUT_RATE * 2 / 1000;

    interface Sink {
        boolean play(byte[] samples) throws InterruptedException;
    }

    private final Sink sink;
    private final Buffer pending = new Buffer();
    private int total;
    private int initialBytes;
    private long first;
    private boolean playing;

    VoicePcm(Sink sink) {
        this.sink = sink;
    }

    void read(BufferedSource source) throws IOException, InterruptedException {
        readPhrase(source, true);
    }

    boolean readPhrase(BufferedSource source, boolean requireEof) throws IOException, InterruptedException {
        while (true) {
            int length = source.readInt();
            if (length == 0) {
                if (requireEof && !source.exhausted()) throw new IOException("Trailing voice data");
                finish();
                return true;
            }
            if (length < 0 || length > 65536 || (length & 1) != 0 || length > MAX_BYTES - total) {
                throw new IOException("Invalid voice frame");
            }
            if (!accept(source.readByteArray(length))) return false;
        }
    }

    boolean accept(byte[] pcm) throws IOException, InterruptedException {
        return accept(pcm, System.nanoTime());
    }

    boolean accept(byte[] pcm, long now) throws IOException, InterruptedException {
        if (pcm.length == 0 || (pcm.length & 1) != 0 || pcm.length > MAX_BYTES - total) {
            throw new IOException("Invalid voice samples");
        }
        if (total == 0) {
            first = now;
            initialBytes = pcm.length;
        }
        // A second block establishes the producer's pace. A slow stream must
        // not start a phrase it cannot sustain. Keep at least 320 ms against jitter.
        if (!playing && total != 0 && total + pcm.length >= 4 * FRAME
                && TimeUnit.NANOSECONDS.toMillis(now - first) * BYTES_PER_MS <= total + pcm.length - initialBytes) {
            playing = true;
        }
        pending.write(pcm);
        total += pcm.length;
        return !playing || drain(false);
    }

    void finish() throws IOException, InterruptedException {
        if (total == 0) throw new IOException("Empty voice response");
        drain(true);
    }

    private boolean drain(boolean last) throws IOException, InterruptedException {
        while (pending.size() >= FRAME || (last && !pending.exhausted())) {
            if (!sink.play(pending.readByteArray(Math.min(FRAME, pending.size())))) return false;
        }
        return true;
    }
}
