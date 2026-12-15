package com.translator.audio;

import androidx.test.platform.app.InstrumentationRegistry;

import org.junit.Test;

import java.io.IOException;
import java.io.InterruptedIOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.util.Arrays;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertThrows;

public final class VoiceReferenceRecordingTest {
    @Test
    public void savesSixSecondsOfUsableAudioWithoutReplacingItOnFailure() throws Exception {
        var cache = InstrumentationRegistry.getInstrumentation().getTargetContext().getCacheDir();
        var folder = Files.createTempDirectory(cache.toPath(), "recording-test");
        var files = new DeviceVoiceFiles(folder.toFile());
        var reference = files.reference.toPath();
        try {
            short[] speech = new short[24_000 * 6];
            for (int i = 0; i < speech.length; i++) {
                speech[i] = (short) (i % 2 == 0 ? 1100 : 900);
            }
            files.saveRecordedReference(speech);
            byte[] saved = Files.readAllBytes(reference);
            var wav = ByteBuffer.wrap(saved).order(ByteOrder.LITTLE_ENDIAN);
            assertEquals(44 + 2 * speech.length, saved.length);
            assertEquals(1, wav.getShort(22));
            assertEquals(24_000, wav.getInt(24));
            assertEquals(16, wav.getShort(34));
            assertEquals(2 * speech.length, wav.getInt(40));

            assertThrows(IOException.class, () -> files.saveRecordedReference(new short[24_000]));
            assertArrayEquals(saved, Files.readAllBytes(reference));
            short[] quiet = new short[speech.length];
            for (short offset : new short[]{Short.MIN_VALUE, -1000, 0, 1000, Short.MAX_VALUE}) {
                Arrays.fill(quiet, offset);
                assertThrows(IOException.class, () -> files.saveRecordedReference(quiet));
                assertArrayEquals(saved, Files.readAllBytes(reference));
            }
            for (int i = 0; i < quiet.length; i++) {
                quiet[i] = (short) (i % 2 == 0 ? 1099 : 901);
            }
            assertThrows(IOException.class, () -> files.saveRecordedReference(quiet));
            assertArrayEquals(saved, Files.readAllBytes(reference));

            Thread.currentThread().interrupt();
            try {
                assertThrows(InterruptedIOException.class, () -> files.saveRecordedReference(speech));
            } finally {
                Thread.interrupted();
            }
            assertArrayEquals(saved, Files.readAllBytes(reference));
        } finally {
            Files.deleteIfExists(reference);
            Files.delete(folder);
        }
    }
}
