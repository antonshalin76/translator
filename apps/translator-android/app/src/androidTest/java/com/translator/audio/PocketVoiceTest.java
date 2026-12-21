package com.translator.audio;

import android.content.Context;
import android.os.Bundle;
import android.os.SystemClock;

import androidx.test.platform.app.InstrumentationRegistry;

import org.json.JSONObject;
import org.junit.Test;

import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.TimeUnit;

import static org.junit.Assert.*;
import static org.junit.Assume.assumeTrue;

public class PocketVoiceTest {
    @Test public void fullOfflineProfileStreamsAndInterrupts() throws Exception {
        assumeTrue("true".equals(InstrumentationRegistry.getArguments().getString("pocket")));
        var instrumentation = InstrumentationRegistry.getInstrumentation();
        Context app = instrumentation.getTargetContext();
        assertEquals(R.string.error_pocket_language, PocketVoice.error(app, "ru"));
        assertEquals(0, PocketVoice.error(app, "en"));
        assertEquals("device", VoiceMode.POCKET.wire);
        PocketVoice voice = new PocketVoice(app);
        try {
            long start = SystemClock.elapsedRealtime();
            voice.run(0, null, null);
            report("ready " + (SystemClock.elapsedRealtime() - start));
            String[] prompts = {"I ordered 50 tickets.", "We received 47 applications.",
                    "We sold 40 books.", "We need 88 tables.", "I have 60 questions.",
                    "The train leaves tomorrow morning.", "Please send 13 letters.", "Thank you."};
            for (int i = 0; i < 16; i++) {
                long begin = SystemClock.elapsedRealtime();
                long[] stats = new long[5];
                voice.run(0, prompts[i % prompts.length], frame -> {
                    long elapsed = SystemClock.elapsedRealtime() - begin;
                    if (stats[1] == 0) stats[0] = elapsed;
                    stats[2] = Math.max(stats[2], elapsed - stats[0] - stats[1] / 48);
                    assertTrue(frame.length > 0 && frame.length <= LiveTranslation.OUTPUT_CHUNK);
                    for (int j = 0; j < frame.length; j += 2) {
                        int sample = (frame[j] & 255) | (frame[j + 1] << 8);
                        stats[3] = Math.max(stats[3], Math.abs(sample));
                        if (sample == -32768 || sample == 32767) stats[4]++;
                    }
                    stats[1] += frame.length;
                    return true;
                });
                long elapsed = SystemClock.elapsedRealtime() - begin;
                report("phrase " + i + " " + stats[0] + " " + elapsed + " " + stats[1] / 48
                        + " " + stats[2] + " " + stats[3] + " " + stats[4]);
                assertTrue(stats[3] > 100 && stats[1] > 0);
            }
        } finally {
            voice.cancel(1, true);
        }
        VoiceClone clone = VoiceMode.POCKET.createVoice(app, null, null);
        var played = new LinkedBlockingQueue<Integer>();
        try {
            assertEquals(R.string.error_pocket_language, clone.prepare("ru", error -> played.add(-1)));
            assertEquals(0, clone.prepare("en", error -> played.add(-1)));
            JSONObject turn = new JSONObject().put("outputTranscription",
                    new JSONObject().put("text", "This is an English test phrase.").put("finished", true));
            clone.accept(turn, (g, pcm) -> {
                clone.interrupt(1);
                played.add(g);
                return true;
            }, error -> played.add(-1));
            assertEquals(Integer.valueOf(0), played.poll(20, TimeUnit.SECONDS));
            clone.accept(turn, (g, pcm) -> played.add(g), error -> played.add(-1));
            assertEquals(Integer.valueOf(1), played.poll(20, TimeUnit.SECONDS));
        } finally {
            clone.close();
        }
    }

    private void report(String value) {
        Bundle metrics = new Bundle();
        metrics.putString("pocket", value);
        InstrumentationRegistry.getInstrumentation().sendStatus(2, metrics);
    }
}
