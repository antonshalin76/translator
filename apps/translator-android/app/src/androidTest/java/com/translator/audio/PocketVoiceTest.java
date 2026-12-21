package com.translator.audio;

import android.app.Activity;
import android.app.Instrumentation;
import android.content.Context;
import android.content.Intent;
import android.os.Bundle;
import android.os.SystemClock;
import android.view.View;

import androidx.test.platform.app.InstrumentationRegistry;

import org.json.JSONObject;
import org.junit.Test;

import java.io.IOException;
import java.util.ArrayList;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.TimeUnit;

import static org.junit.Assert.*;
import static org.junit.Assume.assumeTrue;

public class PocketVoiceTest {
    private static final String[] PROMPTS = {"I ordered 50 tickets.", "We received 47 applications.",
            "We sold 40 books.", "We need 88 tables.", "I have 60 questions.",
            "The train leaves tomorrow morning.", "Please send 13 letters.", "Thank you."};

    @Test public void webCallReturnsVoiceTogetherWithLanguage() {
        assumeTrue("true".equals(InstrumentationRegistry.getArguments().getString("pocket")));
        var instrumentation = InstrumentationRegistry.getInstrumentation();
        Context app = instrumentation.getTargetContext();
        var preferences = app.getSharedPreferences("audio_preferences", Context.MODE_PRIVATE);
        int original = preferences.getInt("language", 0);
        boolean saved = preferences.contains("language");
        Activity main = instrumentation.startActivitySync(new Intent(app, MainActivity.class)
                .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK));
        try {
            for (VoiceMode mode : new VoiceMode[]{VoiceMode.POCKET, VoiceMode.NATIVE}) {
                var result = new Instrumentation.ActivityResult(Activity.RESULT_OK,
                        new Intent().putExtra("voice", mode.name()));
                var monitor = instrumentation.addMonitor(WebCallActivity.class.getName(), result, true);
                try {
                    instrumentation.runOnMainSync(() -> {
                        var buttons = new ArrayList<View>();
                        main.getWindow().getDecorView().findViewsWithText(
                                buttons, CallSite.TELEGRAM.title, View.FIND_VIEWS_WITH_TEXT);
                        assertEquals(1, buttons.size());
                        assertTrue(buttons.get(0).performClick());
                        preferences.edit().putInt("language", mode == VoiceMode.POCKET ? 0 : 1).apply();
                    });
                    instrumentation.waitForIdleSync();
                    assertEquals(1, monitor.getHits());
                    instrumentation.runOnMainSync(() -> {
                        var matches = new ArrayList<View>();
                        main.getWindow().getDecorView().findViewsWithText(
                                matches, "Pocket TTS", View.FIND_VIEWS_WITH_TEXT);
                        assertEquals(mode == VoiceMode.POCKET ? 1 : 0, matches.size());
                    });
                } finally {
                    instrumentation.removeMonitor(monitor);
                }
            }
        } finally {
            if (saved) preferences.edit().putInt("language", original).apply();
            else preferences.edit().remove("language").apply();
            instrumentation.runOnMainSync(main::finish);
        }
    }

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
            for (int i = 0; i < 16; i++) {
                long begin = SystemClock.elapsedRealtime();
                long[] stats = new long[5];
                voice.run(0, PROMPTS[i % PROMPTS.length], frame -> {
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

    @Test public void speculativeDraftConfirmsInvalidatesAndDiscardsOnTransportBoundary() throws Exception {
        assumeTrue("true".equals(InstrumentationRegistry.getArguments().getString("pocket")));
        Context app = InstrumentationRegistry.getInstrumentation().getTargetContext();
        VoiceClone clone = VoiceMode.POCKET.createVoice(app, null, null);
        var played = new LinkedBlockingQueue<Integer>();
        var errors = new LinkedBlockingQueue<Integer>();
        try {
            assertEquals(0, clone.prepare("en", errors::add));
            // Warm up the offline worker so subsequent assertions observe a ready Pocket process.
            clone.accept(transcript("Ready.", true), (g, pcm) -> played.add(g), errors::add);
            assertEquals(Integer.valueOf(0), played.poll(20, TimeUnit.SECONDS));
            drainQuiet(played);

            // Speculative draft starts during the 250 ms window, holds audio until empty finish confirms.
            clone.accept(transcript("Thank you.", false), (g, pcm) -> played.add(g), errors::add);
            assertNull(played.poll(120, TimeUnit.MILLISECONDS));
            long confirmAt = SystemClock.elapsedRealtime();
            clone.accept(transcript("", true), (g, pcm) -> played.add(g), errors::add);
            assertEquals(Integer.valueOf(0), played.poll(20, TimeUnit.SECONDS));
            report("draft-confirm " + (SystemClock.elapsedRealtime() - confirmAt));
            drainQuiet(played);

            // New text before confirmation invalidates the draft, drains silently, and speaks the full phrase.
            clone.accept(transcript("Thank you.", false), (g, pcm) -> played.add(g), errors::add);
            assertNull(played.poll(80, TimeUnit.MILLISECONDS));
            clone.accept(transcript(" Very much.", true), (g, pcm) -> played.add(g), errors::add);
            assertEquals(Integer.valueOf(0), played.poll(20, TimeUnit.SECONDS));
            drainQuiet(played);

            // finishTransport before confirmation discards the draft without emitting, and repeat still works.
            clone.accept(transcript("Thank you.", false), (g, pcm) -> played.add(g), errors::add);
            assertNull(played.poll(80, TimeUnit.MILLISECONDS));
            clone.finishTransport();
            assertNull(played.poll(400, TimeUnit.MILLISECONDS));
            clone.accept(transcript("Thank you.", true), (g, pcm) -> played.add(g), errors::add);
            assertEquals(Integer.valueOf(0), played.poll(20, TimeUnit.SECONDS));
            assertNull(errors.poll());
        } finally {
            clone.close();
        }
    }

    @Test public void compareBufferedStartWithAndWithoutEarlySynthesis() throws Exception {
        assumeTrue("true".equals(InstrumentationRegistry.getArguments().getString("latency")));
        Context app = InstrumentationRegistry.getInstrumentation().getTargetContext();
        PocketVoice pocket = new PocketVoice(app);
        record Run(String text, long started) {}
        var completed = new LinkedBlockingQueue<Run>();
        var errors = new LinkedBlockingQueue<Integer>();
        VoiceClone clone = new VoiceClone(new VoiceClone.LocalVoice() {
            @Override public int error(String language) {
                return pocket.error(language);
            }

            @Override public void run(int turn, String text, VoicePcm.Sink sink) throws IOException, InterruptedException {
                long started = SystemClock.elapsedRealtime();
                try {
                    pocket.run(turn, text, sink);
                } finally {
                    if (text != null) {
                        completed.add(new Run(text, started));
                    }
                }
            }

            @Override public void cancel(int next, boolean closing) {
                pocket.cancel(next, closing);
            }
        });
        try {
            assertEquals(0, clone.prepare("en", errors::add));
            var warmup = new LinkedBlockingQueue<Integer>(1);
            clone.accept(transcript("Hello.", true), (g, pcm) -> {
                warmup.offer(g);
                return true;
            }, error -> {
                errors.add(error);
                warmup.offer(-1);
            });
            assertEquals(Integer.valueOf(0), warmup.poll(20, TimeUnit.SECONDS));
            Run warm = completed.poll(20, TimeUnit.SECONDS);
            assertNotNull(warm);
            assertEquals("Hello.", warm.text());
            assertNull(errors.poll());
            for (int i = 0; i < 2 * PROMPTS.length; i++) {
                for (int pass = 0; pass < 2; pass++) {
                    // Allow VoiceClone.drainPending() to clear draining after LocalVoice.run() returns.
                    Thread.sleep(20);
                    boolean early = ((i + pass + i / PROMPTS.length) & 1) == 0;
                    String prompt = PROMPTS[i % PROMPTS.length];
                    JSONObject text = transcript(prompt, !early);
                    var firstFrameAt = new LinkedBlockingQueue<Long>(1);
                    long start = SystemClock.elapsedRealtime();
                    // Control supplies the identical confirmed phrase after the original delay.
                    if (!early) Thread.sleep(VoicePhrases.TERMINAL_IDLE_MS);
                    clone.accept(text, (g, pcm) -> {
                        firstFrameAt.offer(g == 0 ? SystemClock.elapsedRealtime() : -2L);
                        return true;
                    }, error -> {
                        errors.add(error);
                        firstFrameAt.offer(-1L);
                    });
                    Long firstAt = firstFrameAt.poll(20, TimeUnit.SECONDS);
                    assertNotNull(firstAt);
                    if (firstAt < 0) {
                        fail("Unexpected Pocket result: " + firstAt + ", error=" + errors.poll());
                    }
                    long elapsed = firstAt - start;
                    assertTrue(elapsed >= VoicePhrases.TERMINAL_IDLE_MS);
                    Run run = completed.poll(20, TimeUnit.SECONDS);
                    assertNotNull(run);
                    assertEquals(prompt, run.text());
                    assertNull(errors.poll());
                    long dispatch = run.started() - start;
                    assertTrue(dispatch >= 0 && dispatch <= elapsed);
                    assertEquals("Synthesis started after " + dispatch + " ms", early,
                            dispatch < VoicePhrases.TERMINAL_IDLE_MS);
                    String passId = i + " " + (early ? "early " : "control ");
                    report("dispatch " + passId + dispatch);
                    report("latency " + passId + elapsed);
                }
            }
        } finally {
            clone.close();
        }
    }

    private static JSONObject transcript(String text, boolean finished) throws Exception {
        return new JSONObject().put("outputTranscription",
                new JSONObject().put("text", text).put("finished", finished));
    }

    private static void drainQuiet(LinkedBlockingQueue<Integer> played) throws InterruptedException {
        while (played.poll(350, TimeUnit.MILLISECONDS) != null) {
            // Wait until the active phrase finishes streaming before starting the next scenario.
        }
    }

    private void report(String value) {
        Bundle metrics = new Bundle();
        metrics.putString("pocket", value);
        InstrumentationRegistry.getInstrumentation().sendStatus(2, metrics);
    }
}
