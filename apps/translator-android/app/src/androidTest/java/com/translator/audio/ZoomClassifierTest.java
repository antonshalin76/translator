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
}
