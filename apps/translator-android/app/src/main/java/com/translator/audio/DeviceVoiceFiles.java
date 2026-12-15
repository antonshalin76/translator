package com.translator.audio;

import android.Manifest;
import android.content.Context;
import android.content.pm.PackageManager;
import android.media.AudioFormat;
import android.media.AudioManager;
import android.media.AudioRecord;
import android.media.MediaRecorder;
import android.net.Uri;
import android.os.SystemClock;

import java.io.DataInputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.InterruptedIOException;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.concurrent.TimeUnit;
import java.util.function.IntConsumer;

import okhttp3.Call;
import okhttp3.OkHttpClient;
import okhttp3.Request;

final class DeviceVoiceFiles {
    private static final int REFERENCE_SAMPLES = LiveTranslation.OUTPUT_RATE * 6;
    private static final int RECORD_TIMEOUT_MS = 10_000;
    private static final int RECORD_MIN_RMS = 100;
    private static final String MODELS_URL = "https://huggingface.co/Serveurperso/Qwen3-TTS-GGUF/resolve/"
            + "b7ee2e8c7459c3bea99da23e3d178125a7d1713c/";
    private static final Model[] MODELS = {
            new Model(DeviceVoice.TALKER_MODEL, 1_219_245_248,
                    "ea393ebaf2167ea23ce9fc18b093822851358a950d7075cd47ab4f6ce23e887d"),
            new Model(DeviceVoice.TOKENIZER_MODEL, 254_974_752,
                    "cf3788b4d50aaa665fb6e57c170396aae03a3555fea52d2b5d0cda902d658039")
    };
    private static final OkHttpClient DOWNLOADS = new OkHttpClient.Builder()
            .connectTimeout(15, TimeUnit.SECONDS).readTimeout(40, TimeUnit.SECONDS)
            .followSslRedirects(false).retryOnConnectionFailure(false).build();

    private record Model(String name, long bytes, String sha256) {}

    final File folder;
    final File reference;
    private volatile Call activeDownload;

    DeviceVoiceFiles(Context context) {
        this(context.getDir("local-voice", Context.MODE_PRIVATE));
    }

    DeviceVoiceFiles(File folder) {
        this.folder = folder;
        reference = new File(folder, "reference.wav");
    }

    boolean hasModels() {
        for (Model model : MODELS) {
            if (new File(folder, model.name()).length() != model.bytes()) {
                return false;
            }
        }
        return true;
    }

    boolean hasReference() {
        return reference.length() > 44;
    }

    boolean ready() {
        return hasModels() && hasReference();
    }

    static boolean supports(String code) {
        return DeviceVoice.supportsLanguage(code);
    }

    void cancelDownload() {
        Call download = activeDownload;
        if (download != null) {
            download.cancel();
        }
    }

    void downloadModels(IntConsumer progress) throws IOException {
        long total = MODELS[0].bytes() + MODELS[1].bytes();
        long completed = 0;
        for (Model model : MODELS) {
            File destination = new File(folder, model.name());
            if (destination.length() != model.bytes()) {
                downloadModel(model, destination, completed, total, progress);
            }
            completed += model.bytes();
        }
        progress.accept(100);
    }

    private void downloadModel(Model model, File destination, long completed, long total,
                               IntConsumer progress) throws IOException {
        File staged = File.createTempFile("model-", ".part", folder);
        Call call = DOWNLOADS.newCall(new Request.Builder().url(MODELS_URL + model.name()).build());
        activeDownload = call;
        try {
            if (Thread.currentThread().isInterrupted()) {
                throw new IOException("Model download cancelled");
            }
            try (var response = call.execute()) {
                var body = response.body();
                if (!response.isSuccessful() || body == null
                        || (body.contentLength() >= 0 && body.contentLength() != model.bytes())) {
                    throw new IOException("Unexpected model response");
                }
                MessageDigest digest = sha256();
                long received = 0;
                int lastPercent = -1;
                try (InputStream input = body.byteStream(); FileOutputStream output = new FileOutputStream(staged)) {
                    byte[] buffer = new byte[65_536];
                    int count;
                    while ((count = input.read(buffer)) >= 0) {
                        received += count;
                        if (received > model.bytes() || Thread.currentThread().isInterrupted()) {
                            throw new IOException("Invalid or cancelled download");
                        }
                        digest.update(buffer, 0, count);
                        output.write(buffer, 0, count);
                        int percent = (int) ((completed + received) * 100 / total);
                        if (percent != lastPercent) {
                            progress.accept(percent);
                            lastPercent = percent;
                        }
                    }
                }
                if (received != model.bytes() || !matchesDigest(digest.digest(), model.sha256())) {
                    throw new IOException("Model checksum mismatch");
                }
            }
            replace(staged, destination);
        } finally {
            activeDownload = null;
            Files.deleteIfExists(staged.toPath());
        }
    }

    void importReference(Context context, Uri uri) throws IOException {
        File staged = File.createTempFile("reference-", ".part", folder);
        try {
            try (InputStream input = context.getContentResolver().openInputStream(uri);
                 FileOutputStream output = new FileOutputStream(staged)) {
                if (input == null) {
                    throw new IOException("Empty voice file");
                }
                byte[] header = new byte[12];
                new DataInputStream(input).readFully(header);
                if (header[0] != 'R' || header[1] != 'I' || header[2] != 'F'
                        || header[3] != 'F' || header[8] != 'W' || header[9] != 'A' || header[10] != 'V'
                        || header[11] != 'E') {
                    throw new IOException("Expected a WAV voice sample");
                }
                output.write(header);
                byte[] buffer = new byte[16_384];
                int count, received = header.length;
                while ((count = input.read(buffer)) >= 0) {
                    received += count;
                    if (received > DeviceVoice.MAX_REFERENCE_BYTES || Thread.currentThread().isInterrupted()) {
                        throw new IOException("Invalid or cancelled voice import");
                    }
                    output.write(buffer, 0, count);
                }
                if (received <= 44) {
                    throw new IOException("Empty voice sample");
                }
            }
            DeviceVoice.validateReference(staged);
            replace(staged, reference);
        } finally {
            Files.deleteIfExists(staged.toPath());
        }
    }

    void recordReference(Context context) throws IOException {
        saveRecordedReference(captureReference(context));
    }

    private static short[] captureReference(Context context) throws IOException {
        int rate = LiveTranslation.OUTPUT_RATE;
        int channel = AudioFormat.CHANNEL_IN_MONO;
        int encoding = AudioFormat.ENCODING_PCM_16BIT;
        int buffer = AudioRecord.getMinBufferSize(rate, channel, encoding);
        if (buffer <= 0) {
            throw new IOException("Unsupported voice recording format");
        }

        checkRecordingNotCancelled();
        if (context.checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            throw new SecurityException("Microphone permission required");
        }
        try {
            AudioRecord recorder = new AudioRecord(MediaRecorder.AudioSource.MIC, rate, channel, encoding,
                    Math.max(buffer, rate * Short.BYTES / 5));
            try {
                if (recorder.getState() != AudioRecord.STATE_INITIALIZED) {
                    throw new IOException("Could not open microphone");
                }
                checkRecordingNotCancelled();
                if (LiveTranslation.isCallAudioMode(context.getSystemService(AudioManager.class).getMode())) {
                    throw new IOException("The microphone is in use by a call");
                }
                recorder.startRecording();
                if (recorder.getRecordingState() != AudioRecord.RECORDSTATE_RECORDING) {
                    throw new IOException("Could not start voice recording");
                }

                short[] pcm = new short[REFERENCE_SAMPLES];
                long deadline = SystemClock.elapsedRealtime() + RECORD_TIMEOUT_MS;
                int offset = 0;
                while (offset < pcm.length) {
                    checkRecordingNotCancelled();
                    if (SystemClock.elapsedRealtime() >= deadline) {
                        throw new IOException("Voice recording timed out");
                    }
                    int read = recorder.read(pcm, offset, pcm.length - offset, AudioRecord.READ_NON_BLOCKING);
                    if (read < 0) {
                        throw new IOException("Could not read microphone audio");
                    }
                    if (read == 0) {
                        Thread.sleep(10);
                    }
                    offset += read;
                }
                return pcm;
            } finally {
                recorder.release();
            }
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new InterruptedIOException("Voice recording cancelled");
        } catch (IllegalArgumentException | IllegalStateException e) {
            throw new IOException("Could not record the voice sample", e);
        }
    }

    void saveRecordedReference(short[] pcm) throws IOException {
        checkRecordingNotCancelled();
        if (pcm.length != REFERENCE_SAMPLES) {
            throw new IOException("Voice recording is incomplete");
        }
        long sum = 0;
        for (short sample : pcm) {
            sum += sample;
        }
        double mean = (double) sum / pcm.length;
        double energy = 0;
        for (short sample : pcm) {
            double centered = sample - mean;
            energy += centered * centered;
        }
        if (energy / pcm.length < RECORD_MIN_RMS * RECORD_MIN_RMS) {
            throw new IOException("Voice recording is too quiet");
        }

        File staged = File.createTempFile("reference-", ".part", folder);
        try {
            Files.write(staged.toPath(), DeviceVoice.wav(pcm));
            DeviceVoice.validateReference(staged);
            checkRecordingNotCancelled();
            replace(staged, reference);
        } finally {
            Files.deleteIfExists(staged.toPath());
        }
    }

    private static void checkRecordingNotCancelled() throws InterruptedIOException {
        if (Thread.currentThread().isInterrupted()) {
            throw new InterruptedIOException("Voice recording cancelled");
        }
    }

    private static void replace(File staged, File destination) throws IOException {
        Files.move(staged.toPath(), destination.toPath(), StandardCopyOption.ATOMIC_MOVE,
                StandardCopyOption.REPLACE_EXISTING);
    }

    private static MessageDigest sha256() {
        try {
            return MessageDigest.getInstance("SHA-256");
        } catch (NoSuchAlgorithmException error) {
            throw new IllegalStateException(error);
        }
    }

    private static boolean matchesDigest(byte[] digest, String expected) {
        for (int i = 0; i < digest.length; i++) {
            int high = Character.digit(expected.charAt(2 * i), 16);
            int low = Character.digit(expected.charAt(2 * i + 1), 16);
            if ((digest[i] & 0xff) != (high * 16 + low)) {
                return false;
            }
        }
        return true;
    }
}
