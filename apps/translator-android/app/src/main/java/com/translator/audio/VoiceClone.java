package com.translator.audio;

import android.media.AudioFormat;
import android.media.MediaDataSource;
import android.media.MediaExtractor;
import android.media.MediaFormat;
import android.os.Handler;
import android.os.Looper;

import org.json.JSONObject;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.util.ArrayDeque;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.function.IntConsumer;

import okhttp3.Call;
import okhttp3.Response;
import okhttp3.ResponseBody;

final class VoiceClone {
    private static final int MAX_PENDING_PHRASES = 10;
    private static final String CLOSING_PUNCTUATION = ".!?。！？\"')]}»”’";

    interface Playback {
        boolean enqueue(int generation, byte[] pcm) throws InterruptedException;
    }

    private record PendingPhrase(String text, int generation, Playback playback, IntConsumer fail) {}

    private final BrokerClient broker;
    private final String brokerSession;
    private final PocketVoice pocket;
    private final VoicePhrases phrases = new VoicePhrases();
    private final Handler main = new Handler(Looper.getMainLooper());
    private final ArrayDeque<PendingPhrase> pending = new ArrayDeque<>(MAX_PENDING_PHRASES);
    private final ExecutorService worker = Executors.newSingleThreadExecutor(task -> new Thread(task, "translator-voice"));
    private int generation;
    private boolean closed;
    private boolean draining;
    private boolean separateNextPhrase;
    private Call activeCall;
    private Runnable idleFlush;

    VoiceClone(BrokerClient broker, String brokerSession) {
        this.broker = broker;
        this.brokerSession = brokerSession;
        pocket = null;
    }

    VoiceClone(PocketVoice pocket) {
        broker = null;
        brokerSession = null;
        this.pocket = pocket;
    }

    int prepare(String language, IntConsumer fail) {
        if (pocket == null) return 0;
        int error = pocket.error(language);
        if (error != 0) return error;
        worker.execute(() -> local(null, 0, null, fail));
        return 0;
    }

    synchronized void accept(JSONObject content, Playback playback, IntConsumer fail) {
        if (closed) {
            return;
        }
        JSONObject transcript = content.optJSONObject("outputTranscription");
        String delta = transcript != null && transcript.opt("text") instanceof String partial ? partial : "";
        boolean finished = (transcript != null && transcript.optBoolean("finished"))
                || content.optBoolean("generationComplete") || content.optBoolean("turnComplete");
        if (finished || !delta.isEmpty()) {
            cancelIdleFlush();
        }
        enqueuePhrases(delta, finished, playback, fail);
        if (finished) {
            separateNextPhrase = true;
        }
        int delay = phrases.idleMillis();
        if (delay > 0 && !delta.isEmpty()) {
            idleFlush = new Runnable() {
                @Override
                public void run() {
                    synchronized (VoiceClone.this) {
                        if (idleFlush != this) {
                            return;
                        }
                        idleFlush = null;
                        enqueuePhrases("", true, playback, fail);
                    }
                }
            };
            main.postDelayed(idleFlush, delay);
        }
    }

    private void enqueuePhrases(String delta, boolean finished, Playback playback, IntConsumer fail) {
        phrases.accept(delta, finished, phrase -> {
            if (phrase.codePoints().anyMatch(code -> !isSpace(code))) {
                queuePhrase(phrase, playback, fail);
            } else {
                separateNextPhrase = true;
            }
        });
        if (!draining && !pending.isEmpty()) {
            draining = true;
            worker.execute(this::drainPending);
        }
    }

    private void queuePhrase(String text, Playback playback, IntConsumer fail) {
        PendingPhrase last = pending.peekLast();
        if (last != null) {
            String previous = last.text();
            String separator = separateNextPhrase && !isSpace(previous.codePointBefore(previous.length()))
                    && !isSpace(text.codePointAt(0)) && CLOSING_PUNCTUATION.indexOf(text.codePointAt(0)) < 0 ? " " : "";
            String combined = previous + separator + text;
            if (combined.getBytes(StandardCharsets.UTF_8).length <= VoicePhrases.MAX_BYTES) {
                pending.removeLast();
                text = combined;
            }
        }
        separateNextPhrase = false;
        if (pending.size() == MAX_PENDING_PHRASES) {
            pending.removeFirst();
        }
        pending.addLast(new PendingPhrase(text, generation, playback, fail));
    }

    private void drainPending() {
        while (true) {
            PendingPhrase next;
            synchronized (this) {
                next = pending.pollFirst();
                if (next == null) {
                    draining = false;
                    return;
                }
            }
            synthesize(next.text(), next.generation(), next.playback(), next.fail());
        }
    }

    private static boolean isSpace(int code) {
        return Character.isWhitespace(code) || Character.isSpaceChar(code);
    }

    synchronized void finishTransport() {
        if (idleFlush != null) {
            main.removeCallbacks(idleFlush);
            idleFlush.run();
        }
        separateNextPhrase = true;
    }

    private void cancelIdleFlush() {
        if (idleFlush != null) {
            main.removeCallbacks(idleFlush);
            idleFlush = null;
        }
    }

    synchronized void interrupt(int newGeneration) {
        generation = newGeneration;
        cancelIdleFlush();
        phrases.clear();
        pending.clear();
        separateNextPhrase = false;
        if (pocket != null) pocket.cancel(newGeneration, closed);
        if (activeCall != null) {
            activeCall.cancel();
        }
    }

    synchronized void close() {
        if (closed) {
            return;
        }
        closed = true;
        interrupt(generation + 1);
        worker.shutdownNow();
    }

    private void local(String text, int turn, Playback playback, IntConsumer fail) {
        try {
            pocket.run(turn, text, pcm -> playback.enqueue(turn, pcm));
        } catch (IOException | RuntimeException e) {
            synchronized (this) {
                if (!closed && generation == turn) fail.accept(R.string.error_pocket);
            }
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }
    }

    private void synthesize(String text, int turn, Playback playback, IntConsumer fail) {
        if (pocket != null) {
            local(text, turn, playback, fail);
            return;
        }
        Call request;
        synchronized (this) {
            if (closed || generation != turn) {
                return;
            }
            request = broker.voiceCall(brokerSession, text);
            activeCall = request;
        }
        int error = 0;
        try (Response response = request.execute()) {
            if (!response.isSuccessful()) {
                error = BrokerClient.translationError(response.code(), R.string.error_voice);
            } else if (VoicePcm.TYPE.equals(response.header("Content-Type"))) {
                new VoicePcm(pcm -> playback.enqueue(turn, pcm)).read(response.body().source());
            } else {
                playWav(readWav(response.body()), turn, playback);
            }
        } catch (IOException | RuntimeException e) {
            error = R.string.error_voice;
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        } finally {
            synchronized (this) {
                activeCall = null;
                if (error != 0 && !closed && generation == turn) {
                    fail.accept(error);
                }
            }
        }
    }

    private static byte[] readWav(ResponseBody body) throws IOException {
        if (body == null || body.contentType() == null || !body.contentType().type().equals("audio")
                || !body.contentType().subtype().equals("wav")) {
            throw new IOException("Expected WAV voice response");
        }
        var source = body.source();
        if (source.request(VoicePcm.MAX_BYTES + 1)) {
            throw new IOException("Voice response exceeds buffer");
        }
        return source.readByteArray();
    }

    private static void playWav(byte[] wav, int turn, Playback playback) throws IOException, InterruptedException {
        MediaExtractor extractor = new MediaExtractor();
        try {
            extractor.setDataSource(new MediaDataSource() {
                @Override
                public int readAt(long position, byte[] target, int offset, int size) {
                    if (size == 0) {
                        return 0;
                    }
                    if (position >= wav.length) {
                        return -1;
                    }
                    int count = Math.min(size, wav.length - (int) position);
                    System.arraycopy(wav, (int) position, target, offset, count);
                    return count;
                }

                @Override
                public long getSize() {
                    return wav.length;
                }

                @Override
                public void close() {}
            });
            if (extractor.getTrackCount() != 1) {
                throw new IOException("Expected one voice track");
            }
            MediaFormat format = extractor.getTrackFormat(0);
            if (!"audio/raw".equals(format.getString(MediaFormat.KEY_MIME))
                    || format.getInteger(MediaFormat.KEY_SAMPLE_RATE) != LiveTranslation.OUTPUT_RATE
                    || format.getInteger(MediaFormat.KEY_CHANNEL_COUNT) != 1
                    || (format.containsKey(MediaFormat.KEY_PCM_ENCODING)
                        && format.getInteger(MediaFormat.KEY_PCM_ENCODING) != AudioFormat.ENCODING_PCM_16BIT)) {
                throw new IOException("Unexpected voice format");
            }
            extractor.selectTrack(0);
            ByteBuffer buffer = ByteBuffer.allocateDirect(32_768);
            int size = extractor.readSampleData(buffer, 0);
            if (size < 0) {
                throw new IOException("Empty voice track");
            }
            while (size >= 0) {
                if (size == 0 || size > buffer.capacity() || size % 2 != 0) {
                    throw new IOException("Invalid PCM sample");
                }
                buffer.position(0);
                for (int offset = 0; offset < size; offset += LiveTranslation.OUTPUT_CHUNK) {
                    byte[] pcm = new byte[Math.min(size - offset, LiveTranslation.OUTPUT_CHUNK)];
                    buffer.get(pcm);
                    if (!playback.enqueue(turn, pcm)) {
                        return;
                    }
                }
                if (!extractor.advance()) {
                    break;
                }
                buffer.clear();
                size = extractor.readSampleData(buffer, 0);
            }
        } finally {
            extractor.release();
        }
    }
}
