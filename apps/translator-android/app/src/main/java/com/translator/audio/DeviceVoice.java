package com.translator.audio;

import android.media.AudioFormat;
import android.media.MediaExtractor;
import android.media.MediaFormat;

import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;

final class DeviceVoice implements AutoCloseable {
    static final String TALKER_MODEL = "qwen-talker-1.7b-base-Q4_K_M.gguf";
    static final String TOKENIZER_MODEL = "qwen-tokenizer-12hz-Q4_K_M.gguf";
    private static final int MIN_REFERENCE_SECONDS = 2;
    private static final int MAX_REFERENCE_SECONDS = 20;
    static final int MAX_REFERENCE_BYTES = 4 * 1024 * 1024;
    private static final int MAX_TEXT_BYTES = 1_600;

    private final File modelDir;
    private final File reference;
    private final int language;
    private long handle;
    private int generation;
    private boolean active;
    private boolean prepared;
    private boolean closed;

    DeviceVoice(File modelDir, File reference, String targetLanguage) throws IOException {
        this.modelDir = modelDir;
        this.reference = reference;
        language = languageId(targetLanguage);
        if (language == 0) {
            throw new IOException("Language unsupported by the local voice model");
        }
        if (!new File(modelDir, TALKER_MODEL).isFile() || !new File(modelDir, TOKENIZER_MODEL).isFile()
                || !reference.isFile() || reference.length() == 0 || reference.length() > MAX_REFERENCE_BYTES) {
            throw new IOException("Local voice assets are missing or invalid");
        }
    }

    static boolean supportsLanguage(String language) {
        return languageId(language) != 0;
    }

    private static int languageId(String language) {
        return switch (language) {
            case "en" -> 2050;
            case "de" -> 2053;
            case "es" -> 2054;
            case "zh", "zh-Hans" -> 2055;
            case "ja" -> 2058;
            case "fr" -> 2061;
            case "ko" -> 2064;
            case "ru" -> 2069;
            case "it" -> 2070;
            case "pt", "pt-BR" -> 2071;
            default -> 0;
        };
    }

    byte[] synthesize(String text) throws IOException {
        int turn;
        synchronized (this) {
            turn = generation;
        }
        return synthesize(text, turn);
    }

    byte[] synthesize(String text, int turn) throws IOException {
        byte[] phrase = text.getBytes(StandardCharsets.UTF_8);
        if (text.trim().isEmpty() || phrase.length > MAX_TEXT_BYTES) {
            throw new IOException("Invalid text for local voice synthesis");
        }
        long current = begin(turn);
        try {
            if (!prepared) {
                Reference audio = readReference(reference);
                int threads = Math.max(1, Math.min(4, Runtime.getRuntime().availableProcessors() - 1));
                if (!nativeLoad(current, modelDir.getAbsolutePath().getBytes(StandardCharsets.UTF_8),
                        TALKER_MODEL.getBytes(StandardCharsets.UTF_8), audio.samples(), audio.rate(), threads)) {
                    throw new IOException("Could not load the local voice");
                }
                prepared = true;
            }
            short[] pcm = nativeSynthesize(current, phrase, language);
            if (pcm == null) {
                throw new IOException("Local voice synthesis did not complete");
            }
            return wav(pcm);
        } finally {
            finish();
        }
    }

    private synchronized long begin(int turn) throws IOException {
        if (closed || active || generation != turn) {
            throw new IOException("Local voice is busy or closed");
        }
        if (handle == 0) {
            try {
                System.loadLibrary("translator_device_voice");
            } catch (UnsatisfiedLinkError e) {
                throw new IOException("Local voice runtime unavailable", e);
            }
            handle = nativeCreate();
            if (handle == 0) {
                throw new IOException("Could not initialize the local voice runtime");
            }
        }
        nativeCancel(handle, false);
        active = true;
        return handle;
    }

    synchronized void cancel() {
        if (active) {
            nativeCancel(handle, true);
        }
    }

    synchronized void cancel(int newGeneration) {
        generation = newGeneration;
        cancel();
    }

    @Override
    public synchronized void close() {
        closed = true;
        if (active) {
            nativeCancel(handle, true);
        } else if (handle != 0) {
            long old = handle;
            handle = 0;
            new Thread(() -> nativeFree(old), "translator-voice-release").start();
        }
    }

    private void finish() {
        long old = 0;
        synchronized (this) {
            active = false;
            if (closed) {
                old = handle;
                handle = 0;
            }
        }
        if (old != 0) {
            nativeFree(old);
        }
    }

    private record Reference(short[] samples, int rate) {}

    static void validateReference(File reference) throws IOException {
        readReference(reference);
    }

    private static Reference readReference(File reference) throws IOException {
        MediaExtractor extractor = new MediaExtractor();
        try (FileInputStream input = new FileInputStream(reference)) {
            extractor.setDataSource(input.getFD());
            if (extractor.getTrackCount() != 1) {
                throw new IOException("Expected a single reference audio track");
            }
            MediaFormat format = extractor.getTrackFormat(0);
            if (!"audio/raw".equals(format.getString(MediaFormat.KEY_MIME))
                    || format.getInteger(MediaFormat.KEY_CHANNEL_COUNT) != 1
                    || (format.containsKey(MediaFormat.KEY_PCM_ENCODING)
                        && format.getInteger(MediaFormat.KEY_PCM_ENCODING) != AudioFormat.ENCODING_PCM_16BIT)) {
                throw new IOException("Expected mono PCM16 reference audio");
            }
            int rate = format.getInteger(MediaFormat.KEY_SAMPLE_RATE);
            if (rate < 8_000 || rate > 48_000) {
                throw new IOException("Unsupported reference audio sample rate");
            }
            short[] samples = new short[rate * MAX_REFERENCE_SECONDS];
            ByteBuffer buffer = ByteBuffer.allocateDirect(32_768).order(ByteOrder.LITTLE_ENDIAN);
            int read = 0;
            extractor.selectTrack(0);
            for (int size; (size = extractor.readSampleData(buffer, 0)) >= 0; buffer.clear()) {
                if (size == 0 || size > buffer.capacity() || size % 2 != 0 || size / 2 > samples.length - read) {
                    throw new IOException("Invalid or oversized reference audio");
                }
                buffer.position(0);
                buffer.asShortBuffer().get(samples, read, size / 2);
                read += size / 2;
                if (!extractor.advance()) {
                    break;
                }
            }
            if (read < rate * MIN_REFERENCE_SECONDS) {
                throw new IOException("Reference audio is too short");
            }
            return new Reference(Arrays.copyOf(samples, read), rate);
        } catch (RuntimeException e) {
            throw new IOException("Could not read the voice reference", e);
        } finally {
            extractor.release();
        }
    }

    static byte[] wav(short[] pcm) {
        int size = pcm.length * 2;
        ByteBuffer wav = ByteBuffer.allocate(44 + size).order(ByteOrder.LITTLE_ENDIAN);
        wav.put("RIFF".getBytes(StandardCharsets.US_ASCII)).putInt(36 + size);
        wav.put("WAVEfmt ".getBytes(StandardCharsets.US_ASCII)).putInt(16).putShort((short) 1).putShort((short) 1);
        wav.putInt(LiveTranslation.OUTPUT_RATE).putInt(LiveTranslation.OUTPUT_RATE * 2).putShort((short) 2).putShort((short) 16);
        wav.put("data".getBytes(StandardCharsets.US_ASCII)).putInt(size);
        wav.asShortBuffer().put(pcm);
        return wav.array();
    }

    private static native long nativeCreate();
    private static native boolean nativeLoad(long handle, byte[] modelDir, byte[] modelName,
                                             short[] reference, int rate, int threads);
    private static native short[] nativeSynthesize(long handle, byte[] text, int language);
    private static native void nativeCancel(long handle, boolean cancelled);
    private static native void nativeFree(long handle);
}
