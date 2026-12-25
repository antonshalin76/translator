package com.translator.audio;

import android.content.Context;
import android.media.AudioAttributes;
import android.media.AudioFormat;
import android.media.AudioManager;
import android.media.AudioRecord;
import android.media.AudioRecordingConfiguration;
import android.media.AudioTrack;
import android.media.MediaRecorder;
import android.os.Build;
import android.os.Handler;
import android.os.Looper;
import android.os.Process;
import android.os.SystemClock;
import android.util.Base64;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.io.IOException;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.TimeUnit;
import java.util.function.IntSupplier;
import java.util.function.Supplier;

import okhttp3.HttpUrl;
import okhttp3.OkHttpClient;

final class LiveTranslation {
    static final HttpUrl ENDPOINT = HttpUrl.get(
            "https://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta"
                    + ".GenerativeService.BidiGenerateContentConstrained");
    static final AudioAttributes SPEECH = new AudioAttributes.Builder()
            .setUsage(AudioAttributes.USAGE_MEDIA)
            .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
            .build();
    static final OkHttpClient HTTP = new OkHttpClient.Builder()
            .followRedirects(false)
            .retryOnConnectionFailure(false)
            .connectTimeout(10, TimeUnit.SECONDS)
            .pingInterval(20, TimeUnit.SECONDS)
            .build();

    static final int INPUT_RATE = 16_000;
    static final int OUTPUT_RATE = 24_000;
    static final int INPUT_FRAME = INPUT_RATE * 2 / 50;
    static final int OUTPUT_CHUNK = OUTPUT_RATE * 2 * 80 / 1_000;
    private static final int MAX_RESPONSE_CHUNKS = 24;
    // A 3 s renderer stall plus one full Gemini response, at 80 ms per chunk.
    private static final int CALL_BUFFER_CHUNKS = 64;
    private static final int PCM = AudioFormat.ENCODING_PCM_16BIT;

    interface Listener {
        void onStatus(int message);
        default void onSourceLanguageChanged() {}
        void onClosed(int message);
    }

    interface AudioInput {
        AudioRecord open(AudioFormat format, int bufferBytes);
    }

    private final Handler main = new Handler(Looper.getMainLooper());
    private final Listener listener;
    private final AudioInput playbackInput;
    private final IntSupplier playbackVolume;
    private final AudioManager microphoneAudio;
    private final Context systemMicrophoneContext;
    private final int systemTargetUid;
    private final Runnable flushCallAudio;
    private final boolean remoteInput;
    private final QuietReply microphone;
    private boolean remoteReady;
    static final int REMOTE_FRAME_BYTES = 512 * 2;
    private final ArrayBlockingQueue<byte[]> originals;
    private volatile int originalLevel;
    private int translationLevel = 100;
    private PcmChunk partial;
    private int partialOffset;
    private record PcmChunk(int generation, byte[] bytes) {}

    private final ArrayBlockingQueue<PcmChunk> output;
    private LiveConnection connection;
    private PlaybackStream playback;
    private VoiceClone voice;
    private Thread audioThread;
    private volatile boolean stopping;
    private String sourceLanguage = "";
    private volatile int outputGeneration;
    private volatile int callGeneration;
    private int closeMessage;

    LiveTranslation(Listener listener) {
        this(listener, null, null, null, null, -1, null);
    }

    LiveTranslation(Listener listener, AudioInput input, IntSupplier playbackVolume) {
        this(listener, input, playbackVolume, null, null, -1, null);
    }

    LiveTranslation(Listener listener, AudioManager microphoneAudio) {
        this(listener, null, null, microphoneAudio, null, -1, null);
    }

    LiveTranslation(Listener listener, Context systemMicrophoneContext, int systemTargetUid) {
        this(listener, null, null, null, systemMicrophoneContext, systemTargetUid, null);
    }

    static LiveTranslation forCall(Listener listener, Runnable flushCallAudio) {
        return new LiveTranslation(listener, null, null, null, null, -1, flushCallAudio);
    }

    static LiveTranslation forCallSpeaker(Listener listener, IntSupplier volume) {
        return new LiveTranslation(listener, null, java.util.Objects.requireNonNull(volume), null, null, -1, null);
    }

    private LiveTranslation(Listener listener, AudioInput input, IntSupplier playbackVolume,
                            AudioManager microphoneAudio, Context systemMicrophoneContext, int systemTargetUid,
                            Runnable flushCallAudio) {
        this.listener = listener;
        this.playbackInput = input;
        this.playbackVolume = playbackVolume;
        // The speaker receives PCM from WebRTC. Only external media capture needs an AudioRecord.
        remoteInput = playbackVolume != null && input == null;
        microphone = remoteInput || input != null ? null : new QuietReply();
        this.microphoneAudio = microphoneAudio;
        this.systemMicrophoneContext = systemMicrophoneContext;
        this.systemTargetUid = systemTargetUid;
        this.flushCallAudio = flushCallAudio;
        output = new ArrayBlockingQueue<>(flushCallAudio == null ? MAX_RESPONSE_CHUNKS : CALL_BUFFER_CHUNKS);
        originals = flushCallAudio == null ? null : new ArrayBlockingQueue<>(6);
    }

    static boolean isCallAudioMode(int mode) {
        return mode == AudioManager.MODE_IN_COMMUNICATION || mode == AudioManager.MODE_IN_CALL;
    }

    // Start and stop are owned by the main thread. A stopped session is never reused.
    void start(String token, String language, boolean echo, OkHttpClient client, HttpUrl endpoint,
               VoiceClone voice) {
        start(token, language, echo, client, endpoint, voice, null);
    }

    void start(String token, String language, boolean echo, OkHttpClient client, HttpUrl endpoint,
               VoiceClone voice, BrokerClient.Renewal renewal) {
        this.voice = voice;
        try {
            JSONObject translation = new JSONObject()
                    .put("targetLanguageCode", language).put("echoTargetLanguage", echo);
            JSONObject generation = new JSONObject()
                    .put("responseModalities", new JSONArray().put("AUDIO"))
                    .put("translationConfig", translation);
            if (playbackVolume != null) {
                JSONObject preset = new JSONObject().put("voiceName", "Kore");
                JSONObject config = new JSONObject().put("prebuiltVoiceConfig", preset);
                generation.put("speechConfig", new JSONObject().put("voiceConfig", config));
            }
            JSONObject setup = new JSONObject().put("model", "models/gemini-4-live-translate")
                    .put("inputAudioTranscription", new JSONObject())
                    .put("generationConfig", generation);
            if (voice != null) {
                setup.put("outputAudioTranscription", new JSONObject());
            }
            String handshake = new JSONObject().put("setup", setup).toString();
            String direction = playbackVolume != null ? VadObserver.DIRECTION_INCOMING : VadObserver.DIRECTION_MIC;
            Supplier<LiveConnection> connect = () -> new LiveConnection(client, endpoint, handshake, language, echo, renewal,
                    new LiveConnection.Listener() {
                        @Override public void ready() {
                            if (playbackInput != null) postStatus(R.string.status_listening);
                            else main.post(LiveTranslation.this::startAudio);
                        }

                        @Override public void content(JSONObject content) throws JSONException {
                            if (stopping) return;
                            receiveLanguage(content.optJSONObject("inputTranscription"));
                            receiveAudio(content);
                        }

                        @Override public void failed(int error) {
                            fail(error);
                        }

                        @Override public void boundary() {
                            if (!stopping && voice != null) voice.finishTransport();
                        }
                    }, VadObserver.start(direction));
            if (playbackInput != null) {
                playback = new PlaybackStream(connect, this::postStatus);
                startAudio();
                return;
            }
            connection = connect.get();
            if (voice != null) {
                int error = voice.prepare(language, this::fail);
                if (error != 0) {
                    stop(error);
                    return;
                }
            }
            connection.open(token);
        } catch (JSONException e) {
            throw new IllegalArgumentException(e);
        }
    }

    void startOriginalCall() {
        if (flushCallAudio == null || connection != null || audioThread != null || stopping) {
            throw new IllegalStateException("Expected an unused call session");
        }
        startAudio();
    }

    void submitRemoteAudio(byte[] samples) {
        if (remoteInput && remoteReady && !stopping && samples.length == REMOTE_FRAME_BYTES) {
            sendRemoteSamples(samples, false);
        }
    }

    boolean trySubmitRemote(byte[] samples) {
        if (samples.length != REMOTE_FRAME_BYTES && samples.length != ZoomClassifier.WINDOW_BYTES
                && samples.length != ZoomClassifier.HALF_BYTES) return false;
        if (!remoteInput || !remoteReady || stopping) return false;
        return sendRemoteSamples(samples, true);
    }

    void remoteGap() {
        if (remoteInput && remoteReady && !stopping) connection.sourceGap();
    }

    void endRemoteSpeech() {
        if (remoteInput && remoteReady && !stopping && !connection.send(LiveConnection.END, false)) {
            stop(connection.sendError());
        }
    }

    private boolean sendRemoteSamples(byte[] samples, boolean retryable) {
        try {
            if (sendFrame(samples, retryable)) return true;
            if (!retryable) stop(connection.sendError());
        } catch (JSONException e) {
            stop(R.string.error_protocol);
        }
        return false;
    }

    void setCallLevels(int original, int translation) {
        originalLevel = Math.max(0, Math.min(100, original));
        translationLevel = Math.max(0, Math.min(100, translation));
        if (originalLevel == 0) originals.clear();
    }

    // Mix before crossing the WebView boundary. A zero original level never exports mic PCM.
    byte[] pollCallAudio() {
        if (stopping || flushCallAudio == null) return null;
        if (connection == null) return pollTranslation();
        if (partial != null && partial.generation() != outputGeneration) partial = null;
        if (originalLevel == 0 && partial == null) {
            byte[] pcm = pollTranslation();
            if (pcm != null && translationLevel != 100) mixCallFrame(pcm, null, 0, translationLevel);
            return pcm;
        }
        // One 20 ms microphone frame clocks the mix. Provider chunks can span multiple frames.
        byte[] original = originalLevel == 0 ? null : originals.poll();
        if (originalLevel != 0 && original == null) return null;
        byte[] frame = new byte[OUTPUT_RATE * 2 / 50];
        int pos = 0;
        while (pos < frame.length) {
            if (partial == null) {
                byte[] next = pollTranslation();
                if (next == null) break;
                partial = new PcmChunk(callGeneration, next);
                partialOffset = 0;
            }
            int n = Math.min(frame.length - pos, partial.bytes().length - partialOffset);
            System.arraycopy(partial.bytes(), partialOffset, frame, pos, n);
            partialOffset += n;
            pos += n;
            if (partialOffset == partial.bytes().length) partial = null;
        }
        mixCallFrame(frame, original, originalLevel, translationLevel);
        return frame;
    }

    private byte[] pollTranslation() {
        PcmChunk chunk = output.peek();
        // A pull queued before the interruption must not consume the next turn before WebView flushes.
        if (chunk == null || chunk.generation() > callGeneration) return null;
        return output.remove(chunk) && chunk.generation() == outputGeneration ? chunk.bytes() : null;
    }

    // PCM16 LE. Interpolate 16 kHz microphone samples onto the 24 kHz translation timeline.
    static void mixCallFrame(byte[] pcm, byte[] original, int mic, int translated) {
        for (int i = 0; i < pcm.length; i += 2) {
            int sum = sample(pcm, i) * translated;
            if (original != null && mic != 0) {
                int offset = i / 3 * 2;
                int fraction = i % 3;
                int a = sample(original, offset);
                int b = sample(original, Math.min(original.length - 2, offset + 2));
                sum += (a * (3 - fraction) + b * fraction) * mic / 3;
            }
            int value = Math.max(Short.MIN_VALUE, Math.min(Short.MAX_VALUE, sum / 100));
            pcm[i] = (byte) value;
            pcm[i + 1] = (byte) (value >> 8);
        }
    }

    private static int sample(byte[] pcm, int i) {
        return (pcm[i] & 255) | (pcm[i + 1] << 8);
    }

    // Only an explicit owner interruption can supersede a clean handoff.
    // Socket and synthesis errors caused by cancellation must stay ignored.
    void interrupt(int reason) {
        if (stopping && closeMessage == 0) closeMessage = reason;
        else stop(reason);
    }

    void stop(int message) {
        if (stopping || (connection == null && playback == null && flushCallAudio == null)) {
            return;
        }
        stopping = true;
        closeMessage = message;
        if (playback != null) playback.close();
        if (connection != null) {
            connection.close();
        }
        if (voice != null) {
            voice.close();
        }
        if (audioThread == null) {
            closed();
        } else {
            audioThread.interrupt();
            listener.onStatus(R.string.status_stopping);
        }
    }

    private void fail(int message) {
        main.post(() -> stop(message));
    }

    private void closed() {
        connection = null;
        output.clear();
        if (originals != null) originals.clear();
        partial = null;
        listener.onClosed(closeMessage);
    }

    String sourceLanguage() {
        return stopping ? "" : sourceLanguage;
    }

    private void receiveLanguage(JSONObject input) {
        if (input == null || !(input.opt("languageCode") instanceof String tag) || tag.length() > 63) return;
        Locale language;
        try {
            language = new Locale.Builder().setLanguageTag(tag).build();
        } catch (java.util.IllformedLocaleException ignored) {
            return;
        }
        String code = language.getLanguage();
        if (code.length() < 2 || code.length() > 3 || code.equals("und")
                || code.equals("mul") || code.equals("zxx")
                || language.getDisplayLanguage(Locale.ENGLISH).equals(code)) return;
        main.post(() -> {
            if (stopping || code.equals(sourceLanguage)) return;
            sourceLanguage = code;
            listener.onSourceLanguageChanged();
        });
    }

    static String formatStatus(Context ui, String status, String code) {
        if (code.isEmpty()) return status;
        Locale display = ui.getResources().getConfiguration().getLocales().get(0);
        return ui.getString(R.string.speech_status, status, Locale.forLanguageTag(code).getDisplayLanguage(display));
    }

    private static byte[] decodePcm(JSONObject data) throws JSONException {
        String type = data.getString("mimeType").replace(" ", "");
        if (!type.equals("audio/pcm") && !type.equals("audio/pcm;rate=24000")) {
            throw new IllegalArgumentException("Unexpected PCM format");
        }
        String encoded = data.getString("data");
        if (encoded.length() > OUTPUT_CHUNK * MAX_RESPONSE_CHUNKS * 4 / 3) {
            throw new IllegalArgumentException("Audio response exceeds buffer");
        }
        byte[] pcm = Base64.decode(encoded, Base64.DEFAULT);
        if (pcm.length % 2 != 0) throw new IllegalArgumentException("Incomplete PCM sample");
        return pcm;
    }

    // Only inspect overlap between transports. A new Live stream starts with paced quiet PCM.
    static boolean padding(JSONObject turn) throws JSONException {
        JSONArray parts = turn.optJSONArray("parts");
        if (parts == null || parts.length() == 0) return false;
        for (int i = 0; i < parts.length(); i++) {
            JSONObject data = parts.getJSONObject(i).optJSONObject("inlineData");
            if (data == null || ZoomClassifier.audible(decodePcm(data))) return false;
        }
        return true;
    }

    private void receiveAudio(JSONObject content) throws JSONException {
        if (content.optBoolean("interrupted")) {
            outputGeneration++;
            output.clear();
            if (flushCallAudio != null) {
                int generation = outputGeneration;
                main.post(() -> {
                    if (!stopping && generation == outputGeneration) {
                        flushCallAudio.run();
                        callGeneration = generation;
                    }
                });
            }
            if (voice != null) {
                voice.interrupt(outputGeneration);
                return;
            }
        }
        if (voice != null) {
            int generation = outputGeneration;
            voice.accept(content, this::enqueuePcm, message -> main.post(() -> {
                if (outputGeneration == generation) {
                    stop(message);
                }
            }));
            return;
        }
        JSONObject turn = content.optJSONObject("modelTurn");
        JSONArray parts = turn == null ? null : turn.optJSONArray("parts");
        if (parts == null) {
            return;
        }
        for (int i = 0; i < parts.length(); i++) {
            JSONObject data = parts.getJSONObject(i).optJSONObject("inlineData");
            if (data == null) {
                continue;
            }
            byte[] pcm = decodePcm(data);
            for (int offset = 0; offset < pcm.length; offset += OUTPUT_CHUNK) {
                byte[] chunk = Arrays.copyOfRange(pcm, offset, Math.min(offset + OUTPUT_CHUNK, pcm.length));
                PcmChunk frame = new PcmChunk(outputGeneration, chunk);
                if (!output.offer(frame)) {
                    if (flushCallAudio == null) {
                        fail(R.string.error_connection);
                        return;
                    }
                    // Keep current speech and never block the WebSocket reader behind an interruption.
                    output.poll();
                    output.offer(frame);
                }
            }
        }
    }

    private boolean enqueuePcm(int generation, byte[] pcm) throws InterruptedException {
        PcmChunk chunk = new PcmChunk(generation, pcm);
        while (!stopping && outputGeneration == generation) {
            if (output.offer(chunk, 100, TimeUnit.MILLISECONDS)) {
                return true;
            }
        }
        return false;
    }

    private void startAudio() {
        if (stopping) {
            return;
        }
        audioThread = new Thread(this::runAudio, "translator-audio");
        audioThread.start();
    }

    private void postStatus(int message) {
        main.post(() -> {
            if (!stopping) {
                if (playback != null) {
                    if (message == R.string.status_waiting_audio) sourceLanguage = "";
                    else if (playback.waiting()) return;
                }
                if (remoteInput && message == R.string.status_listening) remoteReady = true;
                listener.onStatus(message);
            }
        });
    }

    private void runAudio() {
        AudioRecord record = null;
        AudioTrack track = null;
        SystemMicrophone virtualMicrophone = null;
        boolean useVirtualMicrophone = BuildConfig.SYSTEM_MICROPHONE && systemMicrophoneContext != null;
        AudioManager.AudioRecordingCallback recordingCallback = null;
        int error = 0;
        try {
            Process.setThreadPriority(Process.THREAD_PRIORITY_AUDIO);
            int inputBuffer = remoteInput ? 0 : AudioRecord.getMinBufferSize(INPUT_RATE, AudioFormat.CHANNEL_IN_MONO, PCM);
            int outputBuffer = AudioTrack.getMinBufferSize(OUTPUT_RATE, AudioFormat.CHANNEL_OUT_MONO, PCM);
            if ((!remoteInput && inputBuffer <= 0) || outputBuffer <= 0) {
                throw new IllegalStateException("PCM unavailable");
            }
            int inputBufferBytes = Math.max(inputBuffer, INPUT_FRAME * 4);
            boolean capturePlayback = playbackInput != null;
            AudioAttributes attributes = SPEECH;
            if (capturePlayback || remoteInput) {
                if (capturePlayback) {
                    AudioFormat format = new AudioFormat.Builder().setEncoding(PCM)
                            .setSampleRate(INPUT_RATE).setChannelMask(AudioFormat.CHANNEL_IN_MONO).build();
                    record = playbackInput.open(format, inputBufferBytes);
                }
                if (Build.VERSION.SDK_INT >= 29) {
                    attributes = new AudioAttributes.Builder(SPEECH)
                            .setAllowedCapturePolicy(AudioAttributes.ALLOW_CAPTURE_BY_NONE).build();
                }
            } else {
                int inputSource = useVirtualMicrophone ? MediaRecorder.AudioSource.VOICE_RECOGNITION
                        : MediaRecorder.AudioSource.VOICE_COMMUNICATION;
                record = new AudioRecord(inputSource, INPUT_RATE,
                        AudioFormat.CHANNEL_IN_MONO, PCM, inputBufferBytes);
            }
            AudioFormat outputFormat = new AudioFormat.Builder().setEncoding(PCM)
                    .setSampleRate(OUTPUT_RATE).setChannelMask(AudioFormat.CHANNEL_OUT_MONO).build();
            if (!useVirtualMicrophone && flushCallAudio == null) {
                track = new AudioTrack.Builder().setAudioAttributes(attributes).setAudioFormat(outputFormat)
                        .setBufferSizeInBytes(Math.max(outputBuffer, OUTPUT_CHUNK * 2))
                        .setTransferMode(AudioTrack.MODE_STREAM).build();
                if (Build.VERSION.SDK_INT >= 31) {
                    track.setStartThresholdInFrames(OUTPUT_RATE / 50);
                }
            }
            if (!capturePlayback && !remoteInput && Build.VERSION.SDK_INT >= 29) {
                recordingCallback = new AudioManager.AudioRecordingCallback() {
                    @Override
                    public void onRecordingConfigChanged(List<AudioRecordingConfiguration> configurations) {
                        if (configurations.stream().anyMatch(AudioRecordingConfiguration::isClientSilenced)) {
                            stop(R.string.error_mic_unavailable);
                        }
                    }
                };
                record.registerAudioRecordingCallback(main::post, recordingCallback);
            }
            if (!stopping) {
                if (microphoneAudio != null && isCallAudioMode(microphoneAudio.getMode())) {
                    error = R.string.error_call_mic_busy;
                    return;
                }
                if (!remoteInput) {
                    record.startRecording();
                    if (record.getRecordingState() != AudioRecord.RECORDSTATE_RECORDING) {
                        throw new IllegalStateException("Audio recording could not start");
                    }
                }
                if (useVirtualMicrophone) {
                    if (stopping) {
                        return;
                    }
                    virtualMicrophone = SystemMicrophone.open(systemMicrophoneContext, systemTargetUid, outputFormat);
                    track = virtualMicrophone.track();
                    if (Build.VERSION.SDK_INT >= 31) {
                        track.setStartThresholdInFrames(OUTPUT_RATE / 50);
                    }
                    track.play();
                    if (track.write(new byte[OUTPUT_CHUNK], 0, OUTPUT_CHUNK, AudioTrack.WRITE_NON_BLOCKING) <= 0) {
                        throw new IOException("Could not start the virtual microphone");
                    }
                }
                if (!capturePlayback) postStatus(R.string.status_listening);
                error = transfer(record, track, useVirtualMicrophone);
            }
        } catch (IOException e) {
            error = R.string.error_system_microphone;
        } catch (SecurityException e) {
            error = R.string.error_permission;
        } catch (JSONException | RuntimeException e) {
            error = R.string.error_audio;
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        } finally {
            try {
                if (record != null) {
                    try {
                        if (Build.VERSION.SDK_INT >= 29 && recordingCallback != null) {
                            record.unregisterAudioRecordingCallback(recordingCallback);
                        }
                    } finally {
                        record.release();
                    }
                }
            } finally {
                if (virtualMicrophone != null) {
                    try {
                        virtualMicrophone.close();
                    } catch (RuntimeException | LinkageError e) {
                        error = R.string.error_system_microphone;
                    }
                } else if (track != null) {
                    try {
                        if (track.getState() == AudioTrack.STATE_INITIALIZED) {
                            track.pause();
                            track.flush();
                        }
                    } finally {
                        track.release();
                    }
                }
            }
            int result = error;
            main.post(() -> {
                audioThread = null;
                if (stopping) {
                    closed();
                } else {
                    stop(result == 0 ? R.string.error_audio : result);
                }
            });
        }
    }

    static LiveConnection.Frame audioFrame(byte[] input) throws JSONException {
        JSONObject audio = new JSONObject().put("mimeType", "audio/pcm;rate=16000")
                .put("data", Base64.encodeToString(input, Base64.NO_WRAP));
        String wire = new JSONObject().put("realtimeInput", new JSONObject().put("audio", audio)).toString();
        return new LiveConnection.Frame(wire, input.length / 2);
    }

    private boolean sendFrame(byte[] input, boolean callerBuffers) throws JSONException {
        byte[] wire = remoteInput ? input : microphone.apply(input, SystemClock.elapsedRealtime());
        return connection.send(audioFrame(wire), ZoomClassifier.audible(input), callerBuffers);
    }

    private int transfer(AudioRecord record, AudioTrack track, boolean keepMicrophoneOpen)
            throws JSONException, InterruptedException {
        PlaybackStream.Reader source = playback == null ? null :
                (frame, offset, length) -> record.read(frame, offset, length, AudioRecord.READ_NON_BLOCKING);
        byte[] input = new byte[INPUT_FRAME];
        byte[] silence = keepMicrophoneOpen ? new byte[OUTPUT_CHUNK] : null;
        int captured = 0;
        PcmChunk response = null;
        int written = 0;
        int playbackGeneration = 0;
        long latestPlayback = 0;
        boolean playing = false;
        int appliedVolume = -1;
        while (!stopping) {
            if (playbackVolume != null) {
                int volume = playbackVolume.getAsInt();
                if (volume != appliedVolume) {
                    if (track.setVolume(volume / 100f) != AudioTrack.SUCCESS) {
                        return R.string.error_audio;
                    }
                    appliedVolume = volume;
                }
            }
            if (playback != null) {
                int error = playback.capture(source, SystemClock.elapsedRealtime());
                if (error != 0) return error;
            } else if (!remoteInput) {
                int read = record.read(input, captured, input.length - captured, AudioRecord.READ_NON_BLOCKING);
                if (read < 0) return R.string.error_audio;
                captured += read;
            }
            if (captured == input.length) {
                if (stopping) {
                    return 0;
                }
                if (connection == null && flushCallAudio != null) {
                    // Bound latency of the unprocessed microphone to six frames.
                    if (output.size() >= 6) output.poll();
                    output.offer(new PcmChunk(0, input.clone()));
                } else if (!sendFrame(input, false)) {
                    return connection.sendError();
                } else if (originalLevel > 0) {
                    if (originals.remainingCapacity() == 0) originals.poll();
                    originals.offer(input.clone());
                }
                captured = 0;
            }
            if (flushCallAudio != null) {
                Thread.sleep(8);
                continue;
            }

            if (response == null) {
                response = output.poll();
                written = 0;
            }
            int generation = outputGeneration;
            if (playbackGeneration != generation) {
                track.pause();
                track.flush();
                if (keepMicrophoneOpen) {
                    track.play();
                }
                playbackGeneration = generation;
                latestPlayback = 0;
                playing = false;
                postStatus(R.string.status_listening);
            }
            if (response != null && response.generation() != generation) {
                response = null;
            }
            if (response != null) {
                byte[] bytes = response.bytes();
                int count = track.write(bytes, written, bytes.length - written, AudioTrack.WRITE_NON_BLOCKING);
                if (count < 0) {
                    return R.string.error_audio;
                }
                if (count > 0) {
                    if (track.getPlayState() != AudioTrack.PLAYSTATE_PLAYING) {
                        track.play();
                    }
                    latestPlayback = SystemClock.elapsedRealtime();
                }
                written += count;
                if (written == bytes.length) {
                    response = null;
                }
            } else if (silence != null && track.write(silence, 0, silence.length, AudioTrack.WRITE_NON_BLOCKING) < 0) {
                return R.string.error_system_microphone;
            }
            if (latestPlayback != 0 && !playing && track.getPlaybackHeadPosition() != 0) {
                playing = true;
                postStatus(R.string.status_playing);
            }
            if (response == null && latestPlayback != 0 && SystemClock.elapsedRealtime() - latestPlayback > 320) {
                latestPlayback = 0;
                if (playing) {
                    playing = false;
                    postStatus(R.string.status_listening);
                }
            }
            Thread.sleep(8);
        }
        return 0;
    }
}
