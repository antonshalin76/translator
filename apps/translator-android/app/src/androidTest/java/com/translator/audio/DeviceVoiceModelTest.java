package com.translator.audio;

import android.os.SystemClock;

import androidx.test.platform.app.InstrumentationRegistry;

import org.junit.Assume;
import org.junit.Test;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

public final class DeviceVoiceModelTest {
    @Test
    public void synthesizesRussianLocallyWithTheInstalledModelAndVoiceSample() throws Exception {
        var files = new DeviceVoiceFiles(InstrumentationRegistry.getInstrumentation().getTargetContext());
        Assume.assumeTrue("The emulator must have the 1.7B model and a synthetic WAV reference", files.ready());
        try (DeviceVoice voice = new DeviceVoice(files.folder, files.reference, "ru")) {
            checkVoice(voice, "Это проверка голоса.", "cold");
            checkVoice(voice, "Голос работает.", "warm");
        }
    }

    private static void checkVoice(DeviceVoice voice, String phrase, String phase) throws Exception {
        long started = SystemClock.elapsedRealtime();
        byte[] wav = voice.synthesize(phrase);
        assertTrue(wav.length > 48_000);
        ByteBuffer samples = ByteBuffer.wrap(wav).order(ByteOrder.LITTLE_ENDIAN);
        assertEquals(1, samples.getShort(22));
        assertEquals(24_000, samples.getInt(24));
        assertEquals(16, samples.getShort(34));
        int peak = 0;
        for (int offset = 44; offset < wav.length - 1; offset += 2) {
            peak = Math.max(peak, Math.abs((int) samples.getShort(offset)));
        }
        assertTrue("Synthesized voice is audible", peak > 500);
        System.out.println("Local TTS " + phase + " " + (SystemClock.elapsedRealtime() - started)
                + " ms, output bytes " + wav.length + ", peak " + peak);
    }
}
