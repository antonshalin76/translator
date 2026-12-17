package com.translator.audio;

import android.content.Context;

import com.k2fsa.sherpa.onnx.OnlineStream;
import com.k2fsa.sherpa.onnx.SpeakerEmbeddingExtractor;
import com.k2fsa.sherpa.onnx.SpeakerEmbeddingExtractorConfig;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;

/** One dominant voice per 1.536 s window. Profiles exist only during this call. */
final class ZoomClassifier implements AutoCloseable {
    static final int WINDOW_BYTES = 48 * 512 * 2;
    private final SpeakerEmbeddingExtractor extractor;
    private final float[][] profiles = new float[3][];
    private int count;

    ZoomClassifier(Context context) {
        extractor = new SpeakerEmbeddingExtractor(context.getAssets(),
                new SpeakerEmbeddingExtractorConfig("wespeaker_en_voxceleb_resnet34_LM.onnx", 2, false, "cpu"));
    }

    int classify(byte[] pcm) {
        if (pcm.length != WINDOW_BYTES) throw new IllegalArgumentException("Expected one audio window");
        ByteBuffer bytes = ByteBuffer.wrap(pcm).order(ByteOrder.LITTLE_ENDIAN);
        float[] samples = new float[WINDOW_BYTES / 2];
        for (int i = 0; i < samples.length; i++) samples[i] = bytes.getShort() / 32768f;
        if (dot(samples, samples) < samples.length * 0.003 * 0.003) return 0;
        OnlineStream stream = extractor.createStream();
        float[] voice;
        try {
            stream.acceptWaveform(samples, 16000);
            stream.inputFinished();
            if (!extractor.isReady(stream)) throw new IllegalStateException("Incomplete audio window");
            voice = normalize(extractor.compute(stream));
        } finally {
            stream.release();
        }
        double best = -2;
        int match = 0;
        for (int i = 0; i < count; i++) {
            double score = dot(profiles[i], voice);
            if (score > best) {
                best = score;
                match = i;
            }
        }
        if (best < 0.28 && count < profiles.length) {
            profiles[count++] = voice;
            return count;
        }
        if (best > 0.32) {
            float[] profile = profiles[match];
            for (int i = 0; i < voice.length; i++) profile[i] = 0.8f * profile[i] + 0.2f * voice[i];
            normalize(profile);
        }
        return match + 1;
    }

    private static double dot(float[] a, float[] b) {
        double sum = 0;
        for (int i = 0; i < a.length; i++) sum += a[i] * b[i];
        return sum;
    }

    private static float[] normalize(float[] v) {
        double norm = Math.sqrt(dot(v, v));
        if (!(norm > 0) || !Double.isFinite(norm)) throw new IllegalStateException("Invalid speaker embedding");
        for (int i = 0; i < v.length; i++) v[i] /= norm;
        return v;
    }

    @Override public void close() {
        Arrays.fill(profiles, null);
        extractor.release();
    }
}
