package com.translator.audio;

import android.app.Instrumentation;
import android.os.Bundle;
import android.os.SystemClock;

import androidx.test.platform.app.InstrumentationRegistry;

import com.k2fsa.sherpa.onnx.WaveData;
import com.k2fsa.sherpa.onnx.WaveReader;

import org.junit.Test;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

public class ZoomClassifierTest {
    static byte[] sample(Instrumentation test, String name) {
        WaveData wave = WaveReader.Companion.readWave(test.getContext().getAssets(), name);
        assertEquals(16000, wave.getSampleRate());
        ByteBuffer pcm = ByteBuffer.allocate(ZoomClassifier.WINDOW_BYTES).order(ByteOrder.LITTLE_ENDIAN);
        float[] samples = wave.getSamples();
        assertTrue(samples.length >= pcm.capacity() / 2);
        for (int j = 0; pcm.hasRemaining(); j++) pcm.putShort((short) (samples[j] * 32768));
        return pcm.array();
    }

    @Test public void recognizesThreeVoices() {
        Instrumentation test = InstrumentationRegistry.getInstrumentation();
        String[] names = {"fangjun", "leijun", "liudehua"};
        try (ZoomClassifier classifier = new ZoomClassifier(test.getTargetContext())) {
            assertEquals(0, classifier.classify(new byte[ZoomClassifier.WINDOW_BYTES]));
            for (String suffix : new String[]{"-sr-1.wav", "-test-sr-1.wav"}) {
                for (int i = 0; i < names.length; i++) {
                    byte[] pcm = sample(test, names[i] + suffix);
                    long start = SystemClock.elapsedRealtime();
                    assertEquals(i + 1, classifier.classify(pcm));
                    Bundle result = new Bundle();
                    result.putLong("classificationMs", SystemClock.elapsedRealtime() - start);
                    test.sendStatus(2, result);
                }
            }
        }
    }

    @Test public void earlyRecognitionDoesNotChangeEnrollmentOrHeldOutIdentities() {
        Instrumentation test = InstrumentationRegistry.getInstrumentation();
        String[] names = {"fangjun", "leijun", "liudehua"};
        int full = ZoomClassifier.WINDOW_BYTES, half = ZoomClassifier.HALF_BYTES;
        try (ZoomClassifier classifier = new ZoomClassifier(test.getTargetContext())) {
            for (int i = 0; i < names.length; i++) {
                byte[] voice = sample(test, names[i] + "-sr-1.wav");
                assertEquals(0, classifier.classify(Arrays.copyOf(voice, half)));
                assertEquals(i + 1, classifier.classify(voice));
            }
            int count = 0, earlyCount = 0;
            for (int i = 0; i < names.length; i++) {
                float[] samples = WaveReader.Companion.readWave(test.getContext().getAssets(),
                        names[i] + "-test-sr-1.wav").getSamples();
                for (int start = 0; start + full / 2 <= samples.length; start += full / 2) {
                    ByteBuffer group = ByteBuffer.allocate(full).order(ByteOrder.LITTLE_ENDIAN);
                    for (int j = start; group.hasRemaining(); j++) group.putShort((short) (samples[j] * 32768));
                    int early = classifier.classify(Arrays.copyOf(group.array(), half));
                    if (early != 0) {
                        assertEquals(i + 1, early);
                        earlyCount++;
                    }
                    assertEquals(i + 1, classifier.finishWindow(group.array(), early));
                    count++;
                }
            }
            assertEquals(10, count);
            assertTrue(earlyCount > 0);
            byte[] switched = sample(test, names[0] + "-sr-1.wav");
            byte[] other = sample(test, names[1] + "-sr-1.wav");
            System.arraycopy(other, half, switched, half, half);
            assertEquals(2, classifier.finishWindow(switched, 1));
            ByteBuffer bytes = ByteBuffer.wrap(switched).order(ByteOrder.LITTLE_ENDIAN);
            for (int i = half; i < full; i += 2) bytes.putShort(i, (short) (bytes.getShort(i) * 0.02));
            assertEquals(0, classifier.finishWindow(switched, 1));
            Bundle result = new Bundle();
            result.putInt("earlyOfTen", earlyCount);
            test.sendStatus(2, result);
        }
    }
}
