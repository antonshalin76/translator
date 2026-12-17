package com.translator.audio;

import android.content.Context;

import com.k2fsa.sherpa.onnx.OnlineStream;
import com.k2fsa.sherpa.onnx.SpeakerEmbeddingExtractor;
import com.k2fsa.sherpa.onnx.SpeakerEmbeddingExtractorConfig;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;

/** Only complete 1.536 s windows can create or update a profile. */
final class ZoomClassifier implements AutoCloseable {
    static final int WINDOW_BYTES = 48 * 512 * 2;
    static final int HALF_BYTES = WINDOW_BYTES / 2;
    private final SpeakerEmbeddingExtractor extractor;
    private final float[][] profiles = new float[3][];
    private int count;

    ZoomClassifier(Context context) {
        extractor = new SpeakerEmbeddingExtractor(context.getAssets(),
                new SpeakerEmbeddingExtractorConfig("wespeaker_en_voxceleb_resnet34_LM.onnx", 2, false, "cpu"));
    }

    static boolean audible(byte[] pcm) {
        long energy = 0;
        for (int i = 0; i < pcm.length; i += 2) {
            int s = (short) ((pcm[i] & 255) | (pcm[i + 1] << 8));
            energy += s * s;
        }
        return energy >= pcm.length / 2 * Math.pow(32768 * 0.003, 2);
    }

    int classify(byte[] pcm) {
        return classify(pcm, 0);
    }

    int finishWindow(byte[] pcm, int early) {
        if (early == 0) return classify(pcm);
        int tail = classify(Arrays.copyOfRange(pcm, HALF_BYTES, WINDOW_BYTES), early);
        if (tail != early) return tail;
        return classify(pcm, early);
    }

    private int classify(byte[] pcm, int expected) {
        boolean probe = pcm.length == HALF_BYTES;
        if (!probe && pcm.length != WINDOW_BYTES) throw new IllegalArgumentException("Expected one audio window");
        if ((probe && count == 0) || !audible(pcm)) return 0;
        ByteBuffer bytes = ByteBuffer.wrap(pcm).order(ByteOrder.LITTLE_ENDIAN);
        float[] samples = new float[pcm.length / 2];
        for (int i = 0; i < samples.length; i++) samples[i] = bytes.getShort() / 32768f;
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
        double best = -2, next = -2;
        int match = 0;
        for (int i = 0; i < count; i++) {
            double score = dot(profiles[i], voice);
            if (score > best) {
                next = best;
                best = score;
                match = i;
            } else if (score > next) next = score;
        }
        if (best < 0.28) {
            if (probe || expected != 0 || count == profiles.length) return 0;
            profiles[count++] = voice;
            return count;
        }
        if (best - next < 0.12) return 0;
        if (probe) return (expected == match + 1 ? best > 0.32 : best >= 0.50) ? match + 1 : 0;
        if (expected != 0 && match + 1 != expected) return 0;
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
