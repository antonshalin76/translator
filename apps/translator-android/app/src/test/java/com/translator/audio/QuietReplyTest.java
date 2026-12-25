package com.translator.audio;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.function.IntUnaryOperator;
import org.junit.Test;
import static org.junit.Assert.*;

public class QuietReplyTest {
    private final QuietReply lift = new QuietReply();
    private static final byte[] SILENCE = new byte[640];

    private static byte[] frame(IntUnaryOperator sample) {
        ByteBuffer pcm = ByteBuffer.allocate(640).order(ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < 320; i++) pcm.putShort((short) sample.applyAsInt(i));
        return pcm.array();
    }

    private static int pulseSample(int i, int level) {
        return i % 50 >= 10 ? 0 : (i % 100 < 50 ? level : -level);
    }

    private static byte[] pulse(int level) {
        return frame(i -> pulseSample(i, level));
    }

    private void silence() {
        for (int i = 0; i < 75; i++) assertSame(SILENCE, lift.apply(SILENCE, i * 20L));
    }

    private void onset() {
        int index = 75;
        for (int level : new int[]{48, 100, 210, 240}) {
            byte[] pcm = pulse(level);
            byte[] wire = lift.apply(pcm, index * 20L);
            assertArrayEquals(pulse(level), pcm);
            if (index++ < 78) assertSame(pcm, wire);
            else assertArrayEquals(frame(i -> pulseSample(i, 240) * (320 + 7 * (i + 1)) / 320), wire);
        }
    }

    @Test public void quietReplyAfterSilence() {
        silence();
        onset();
        assertArrayEquals(pulse(1600), lift.apply(pulse(200), 1580));
        for (int i = 0; i < 12; i++) lift.apply(SILENCE, 1600 + i * 20L);
        assertArrayEquals(pulse(200), lift.apply(pulse(200), 1840));
    }

    @Test public void interruptedAttemptsExpire() {
        silence();
        long now = 1500;
        for (int i = 0; i < 120; i++) {
            byte[] pcm = i % 3 == 2 ? SILENCE : pulse(100);
            assertSame(pcm, lift.apply(pcm, now));
            now += 20;
        }
        for (int level : new int[]{48, 100, 210, 240, 200}) {
            byte[] pcm = pulse(level);
            assertSame(pcm, lift.apply(pcm, now));
            now += 20;
        }
    }

    @Test public void stationaryTonesAndImpulseStayRaw() {
        for (int kind : new int[]{0, 1, 2}) {
            silence();
            for (int t = 0; t < 12; t++) {
                int offset = t * 320 - 319;
                byte[] pcm = frame(i -> {
                    int n = offset + i;
                    if (n < 0) return 0;
                    double u = 3 * Math.PI * (n - 480.5) / 400;
                    return switch (kind) {
                        case 0 -> (int) Math.round(128 * Math.cos(3 * Math.PI * n / 200));
                        case 1 -> (int) Math.round(-400 * Math.cos(2 * u) + 78 * Math.cos(u));
                        default -> i == 0 ? 480 : 0;
                    };
                });
                assertSame(pcm, lift.apply(pcm, 1500 + 20L * t));
            }
        }
    }

    @Test public void directionsAndClockDiscontinuitiesAreIndependent() {
        QuietReply other = new QuietReply();
        for (long time : new long[]{1559, 2560}) {
            silence();
            onset();
            byte[] pcm = pulse(200);
            assertSame(pcm, other.apply(pcm, 1580));
            assertSame(pcm, lift.apply(pcm, time));
        }
    }

    @Test public void gainNeverWrapsOnSuddenLoudFrames() {
        for (int peak : new int[]{1, 32, 512, 1024, 1025, 4095, 4096, 8192, 16384, 32767, 32768}) {
            silence();
            onset();
            byte[] pcm = frame(i -> i % 2 == 0 ? -peak : Math.min(32767, peak));
            byte[] wire = lift.apply(pcm, 1580);
            ByteBuffer samples = ByteBuffer.wrap(wire).order(ByteOrder.LITTLE_ENDIAN);
            for (int i = 0; i < 320; i++) {
                int x = samples.getShort();
                assertTrue(i % 2 == 0 ? x <= -peak : x >= Math.min(32767, peak));
            }
        }
    }
}
