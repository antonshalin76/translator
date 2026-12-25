package com.translator.audio;

/** Per capture stream, 20 ms of mono PCM16 at 16 kHz. */
final class QuietReply {
    private static final int SAMPLES = 320;
    private static final int GAIN = 8;
    private long lastMs;
    private int quiet, weak, left, opportunity;
    private int first, low, high;

    private static int sample(byte[] pcm, int i) {
        return (pcm[2 * i] & 255) | (pcm[2 * i + 1] << 8);
    }

    byte[] apply(byte[] pcm, long nowMs) {
        if (pcm.length != 2 * SAMPLES) throw new IllegalArgumentException("Expected 20 ms PCM");
        if (nowMs < lastMs || nowMs - lastMs >= 1000) quiet = weak = left = opportunity = 0;
        lastMs = nowMs;
        int peak = 0;
        for (int i = 0; i < SAMPLES; i++) peak = Math.max(peak, Math.abs(sample(pcm, i)));

        int start = left > 0 ? GAIN : 1;
        if (left > 0) left--;
        if (peak > (left > 0 ? 1024 : 512)) {
            quiet = weak = left = opportunity = 0;
        } else if (peak <= 32) {
            quiet = Math.min(quiet + 1, 75);
            weak = 0;
            if (quiet >= 12) left = 0;
        } else {
            // Spend the eight-frame onset window even when silence breaks a candidate.
            if (quiet == 75) opportunity = 8;
            quiet = 0;
            if (opportunity > 0) observe(pcm, peak);
        }
        if (opportunity > 0) opportunity--;
        if (opportunity == 0) weak = 0;
        int target = left > 0 ? GAIN : 1;
        if (start == 1 && target == 1) return pcm;
        start = Math.min(start, Math.max(1, Short.MAX_VALUE / Math.max(1, peak)));
        byte[] wire = new byte[pcm.length];
        for (int i = 0; i < SAMPLES; i++) {
            int gain = start * SAMPLES + (target - start) * (i + 1);
            int value = sample(pcm, i) * gain / SAMPLES;
            wire[2 * i] = (byte) value;
            wire[2 * i + 1] = (byte) (value >> 8);
        }
        return wire;
    }

    private void observe(byte[] pcm, int peak) {
        int power = 0;
        for (int i = 0; i < SAMPLES; i++) {
            int x = sample(pcm, i);
            power += x * x;
        }
        // The first frame may be partial. Require variation among subsequent frames too.
        if (weak == 0) first = power;
        if (weak <= 1) low = high = power;
        low = Math.min(low, power);
        high = Math.max(high, power);
        weak++;
        if (weak == 3 && (peak * peak * SAMPLES <= 4 * power || !periodic(pcm, power))) {
            opportunity = 0;
        }
        if (weak >= 4 && 5 * high >= 6 * low && Math.max(high, first) >= 9L * Math.min(low, first)) {
            left = 150;
            opportunity = 0;
        }
    }

    private static boolean periodic(byte[] pcm, int power) {
        boolean crossed = false;
        for (int lag = 1; lag <= 200; lag++) {
            int sum = 0;
            for (int i = lag; i < SAMPLES; i++) sum += sample(pcm, i) * sample(pcm, i - lag);
            if (sum < 0) crossed = true;
            if (crossed && lag >= 40 && 2 * sum > power) return true;
        }
        return false;
    }
}
