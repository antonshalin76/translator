package com.translator.audio;

import org.junit.Test;

import static org.junit.Assert.assertEquals;

public class PlaybackStreamTest {
    @Test public void detectsBothPolaritiesAcrossTheEntirePcm16Range() {
        byte[] pcm = new byte[640];
        for (int sample = Short.MIN_VALUE; sample <= Short.MAX_VALUE; sample++) {
            pcm[638] = (byte) sample;
            pcm[639] = (byte) (sample >> 8);
            assertEquals(Math.abs(sample) > 2, PlaybackStream.hasSound(pcm, 0, pcm.length));
        }
    }
}
