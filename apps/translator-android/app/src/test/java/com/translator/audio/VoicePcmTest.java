package com.translator.audio;

import org.junit.Test;

import java.io.IOException;
import java.util.Random;

import okio.Buffer;

import static org.junit.Assert.*;

public class VoicePcmTest {
    @Test public void localWorkerReusesPipeWithoutConsumingNextPhrase() throws Exception {
        Buffer wire = new Buffer().writeInt(2).writeShort(42).writeInt(0)
                .writeInt(2).writeShort(17).writeInt(0);
        Buffer out = new Buffer();
        for (int sample : new int[]{42, 17}) {
            assertTrue(new VoicePcm(frame -> { out.write(frame); return true; }).readPhrase(wire, false));
            assertEquals(sample, out.readShort());
        }
        assertTrue(wire.exhausted());
    }

    @Test public void preservesEverySampleAtArbitraryNetworkBoundaries() throws Exception {
        Random random = new Random(260560L);
        for (int trial = 0; trial < 100; trial++) {
            byte[] input = new byte[2 * (1 + random.nextInt(65536))];
            random.nextBytes(input);
            Buffer wire = new Buffer(), received = new Buffer();
            for (int i = 0; i < input.length;) {
                int n = Math.min(input.length - i, 2 * (1 + random.nextInt(32768)));
                wire.writeInt(n).write(input, i, n);
                i += n;
            }
            wire.writeInt(0);
            new VoicePcm(frame -> {
                assertTrue(frame.length <= 3840 && (frame.length & 1) == 0);
                received.write(frame);
                return true;
            }).read(wire);
            assertArrayEquals(input, received.readByteArray());
        }
    }

    @Test public void releasesFastAudioBeforeEndButGuardsSlowSynthesis() throws Exception {
        for (int interval : new int[]{40, 120}) {
            Buffer out = new Buffer();
            VoicePcm stream = new VoicePcm(frame -> { out.write(frame); return true; });
            for (int i = 0; i < 6; i++) {
                assertTrue(stream.accept(new byte[3840], i * interval * 1000000L));
                assertEquals(interval == 40 && i >= 3 ? (i + 1) * 3840L : 0L, out.size());
            }
            stream.finish();
            assertEquals(23040L, out.size());
        }
    }

    @Test public void noPrematureEndOrReplayOnInterrupt() throws Exception {
        for (Buffer wire : new Buffer[]{new Buffer().writeInt(0), new Buffer().writeInt(-1),
                new Buffer().writeInt(3), new Buffer().writeInt(65538),
                new Buffer().writeInt(2).writeShort(1), new Buffer().writeInt(8).writeShort(1),
                new Buffer().writeInt(2).writeShort(1).writeInt(0).writeByte(1)}) {
            assertThrows(IOException.class, () -> new VoicePcm(p -> { fail(); return false; }).read(wire));
        }
        Buffer extra = new Buffer();
        for (int i = 0; i < 25; i++) extra.writeInt(65536).write(new byte[65536]);
        assertThrows(IOException.class, () -> new VoicePcm(p -> true).read(extra));
        Buffer stopped = new Buffer().writeInt(7680).write(new byte[7680]).writeInt(7680)
                .write(new byte[7680]).writeInt(2).writeShort(2).writeInt(0);
        int[] calls = {0};
        new VoicePcm(frame -> { calls[0]++; return false; }).read(stopped);
        assertEquals(1, calls[0]);
        assertEquals(10L, stopped.size());
    }
}
