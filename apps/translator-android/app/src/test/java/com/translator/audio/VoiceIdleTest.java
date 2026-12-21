package com.translator.audio;

import org.junit.Test;

import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.Assert.*;

public class VoiceIdleTest {
    private static final class ManualScheduler implements VoiceClone.DelayScheduler {
        Runnable scheduled;
        long lastDelay;
        int cancels;

        @Override
        public synchronized void postDelayed(Runnable task, long delayMillis) {
            scheduled = task;
            lastDelay = delayMillis;
        }

        @Override
        public synchronized void removeCallbacks(Runnable task) {
            if (scheduled == task) {
                scheduled = null;
                cancels++;
            }
        }

        void fire() {
            Runnable task;
            synchronized (this) {
                task = scheduled;
                scheduled = null;
            }
            assertNotNull("Expected scheduled idle callback", task);
            task.run();
        }

        synchronized boolean hasScheduled() {
            return scheduled != null;
        }
    }

    private record Played(int generation, byte[] pcm) {}

    @Test public void splitBeforeWorkerLimitCountsUtf8Bytes() {
        VoicePhrases phrases = new VoicePhrases();
        List<String> spoken = new ArrayList<>();
        String text = "a".repeat(238) + "’" + " 日本語 🎤 ".repeat(36);
        phrases.accept(text, true, spoken::add);
        assertEquals(text, String.join("", spoken));
        for (String segment : spoken) {
            assertTrue(segment.getBytes(java.nio.charset.StandardCharsets.UTF_8).length <= 240);
        }
    }

    @Test public void completeSentencesFlushFasterThanPartialWordsAndDecimals() {
        VoicePhrases phrases = new VoicePhrases();
        List<String> spoken = new ArrayList<>();
        for (String delta : List.of("I", " ordered", " 3.")) {
            phrases.accept(delta, false, spoken::add);
            assertTrue(phrases.idleMillis() > 1250);
        }
        phrases.accept("5 kilos. ” ", false, spoken::add);
        assertEquals("I ordered 3.5 kilos. ” ", phrases.pendingText());
        assertEquals(VoicePhrases.TERMINAL_IDLE_MS, phrases.idleMillis());
        phrases.accept("", true, spoken::add);
        assertEquals(List.of("I ordered 3.5 kilos. ” "), spoken);
        assertEquals("", phrases.pendingText());
        assertEquals(0, phrases.idleMillis());
    }

    @Test public void speculativeDraftStartsDuringTerminalWindowAndPlaysOnlyAfterIdleConfirm() throws Exception {
        ManualScheduler scheduler = new ManualScheduler();
        List<String> runs = new CopyOnWriteArrayList<>();
        CountDownLatch reachedSink = new CountDownLatch(1);
        BlockingQueue<Played> played = new LinkedBlockingQueue<>();
        BlockingQueue<Integer> errors = new LinkedBlockingQueue<>();
        VoiceClone voice = new VoiceClone(new VoiceClone.LocalVoice() {
            @Override public int error(String language) { return 0; }
            @Override public void run(int turn, String text, VoicePcm.Sink sink) throws InterruptedException {
                runs.add(text);
                reachedSink.countDown();
                assertTrue(sink.play(new byte[]{1, 2}));
                assertTrue(sink.play(new byte[]{3, 4}));
            }
            @Override public void cancel(int next, boolean closing) {}
        }, scheduler);
        try {
            voice.acceptTranscript("Hello.", false, (gen, pcm) -> {
                played.add(new Played(gen, pcm));
                return true;
            }, errors::add);
            assertEquals(VoicePhrases.TERMINAL_IDLE_MS, scheduler.lastDelay);
            assertTrue(reachedSink.await(2, TimeUnit.SECONDS));
            assertNull(played.poll(100, TimeUnit.MILLISECONDS));
            assertEquals(List.of("Hello."), runs);

            scheduler.fire();
            Played first = played.poll(2, TimeUnit.SECONDS);
            Played second = played.poll(2, TimeUnit.SECONDS);
            assertNotNull(first);
            assertNotNull(second);
            assertEquals(0, first.generation());
            assertArrayEquals(new byte[]{1, 2}, first.pcm());
            assertArrayEquals(new byte[]{3, 4}, second.pcm());
            assertNull(played.poll(100, TimeUnit.MILLISECONDS));
            assertEquals(List.of("Hello."), runs);
            assertNull(errors.poll());
        } finally {
            voice.close();
        }
    }

    @Test public void speculativeDraftSkipsUnfinishedDecimalsPunctuationAndBusyQueue() throws Exception {
        ManualScheduler scheduler = new ManualScheduler();
        List<String> runs = new CopyOnWriteArrayList<>();
        CountDownLatch releaseFirst = new CountDownLatch(1);
        CountDownLatch firstStarted = new CountDownLatch(1);
        CountDownLatch secondDone = new CountDownLatch(1);
        BlockingQueue<Integer> errors = new LinkedBlockingQueue<>();
        VoiceClone voice = new VoiceClone(new VoiceClone.LocalVoice() {
            @Override public int error(String language) { return 0; }
            @Override public void run(int turn, String text, VoicePcm.Sink sink) throws InterruptedException {
                runs.add(text);
                if ("First.".equals(text)) {
                    firstStarted.countDown();
                    assertTrue(releaseFirst.await(2, TimeUnit.SECONDS));
                }
                sink.play(new byte[]{1, 0});
                if ("Second.".equals(text)) {
                    secondDone.countDown();
                }
            }
            @Override public void cancel(int next, boolean closing) {}
        }, scheduler);
        try {
            voice.acceptTranscript("I ordered 3.", false, (g, pcm) -> true, errors::add);
            assertEquals(1600, scheduler.lastDelay);
            Thread.sleep(50);
            assertTrue(runs.isEmpty());

            voice.interrupt(1);
            voice.acceptTranscript("...", false, (g, pcm) -> true, errors::add);
            assertEquals(VoicePhrases.TERMINAL_IDLE_MS, scheduler.lastDelay);
            Thread.sleep(50);
            assertTrue(runs.isEmpty());

            voice.interrupt(2);
            voice.acceptTranscript("First.", true, (g, pcm) -> true, errors::add);
            assertTrue(firstStarted.await(2, TimeUnit.SECONDS));
            voice.acceptTranscript("Second.", false, (g, pcm) -> true, errors::add);
            assertEquals(VoicePhrases.TERMINAL_IDLE_MS, scheduler.lastDelay);
            Thread.sleep(50);
            assertEquals(List.of("First."), runs);

            scheduler.fire();
            releaseFirst.countDown();
            assertTrue(secondDone.await(2, TimeUnit.SECONDS));
            assertEquals(List.of("First.", "Second."), runs);
            assertNull(errors.poll());
        } finally {
            releaseFirst.countDown();
            voice.close();
        }
    }

    @Test public void emptyFinishConfirmsActiveDraftWithoutDoubleSynthesisAndIgnoresEmptyNonFinalDelta() throws Exception {
        ManualScheduler scheduler = new ManualScheduler();
        List<String> runs = new CopyOnWriteArrayList<>();
        CountDownLatch reachedSink = new CountDownLatch(1);
        BlockingQueue<String> deliveries = new LinkedBlockingQueue<>();
        BlockingQueue<Integer> errors = new LinkedBlockingQueue<>();
        VoiceClone voice = new VoiceClone(new VoiceClone.LocalVoice() {
            @Override public int error(String language) { return 0; }
            @Override public void run(int turn, String text, VoicePcm.Sink sink) throws InterruptedException {
                runs.add(text);
                reachedSink.countDown();
                assertTrue(sink.play(new byte[]{7, 8}));
            }
            @Override public void cancel(int next, boolean closing) {}
        }, scheduler);
        try {
            voice.acceptTranscript("Hello.", false, (g, pcm) -> {
                deliveries.add("initial");
                return true;
            }, errors::add);
            assertTrue(reachedSink.await(2, TimeUnit.SECONDS));

            // An empty non-final event (such as a modelTurn packet) must keep the draft and idle timer intact.
            voice.acceptTranscript("", false, (g, pcm) -> {
                deliveries.add("noop");
                return true;
            }, errors::add);
            assertTrue(scheduler.hasScheduled());
            assertNull(deliveries.poll(80, TimeUnit.MILLISECONDS));

            // An empty finish delta confirms the exact buffered draft without synthesizing twice.
            voice.acceptTranscript("", true, (g, pcm) -> {
                deliveries.add("confirmed:" + g);
                return true;
            }, errors::add);
            assertFalse(scheduler.hasScheduled());
            assertEquals("confirmed:0", deliveries.poll(2, TimeUnit.SECONDS));
            assertNull(deliveries.poll(100, TimeUnit.MILLISECONDS));
            assertEquals(List.of("Hello."), runs);
            assertNull(errors.poll());
        } finally {
            voice.close();
        }
    }

    @Test public void newTextInvalidatesDraftDrainsSilentlyWithoutKillingWorkerAndSpeaksUpdatedPhrase() throws Exception {
        ManualScheduler scheduler = new ManualScheduler();
        List<String> runs = new CopyOnWriteArrayList<>();
        CountDownLatch draftAtSink = new CountDownLatch(1);
        CountDownLatch draftDrained = new CountDownLatch(1);
        AtomicInteger cancels = new AtomicInteger();
        AtomicBoolean staleSinkReturnedTrue = new AtomicBoolean(true);
        BlockingQueue<String> played = new LinkedBlockingQueue<>();
        BlockingQueue<Integer> errors = new LinkedBlockingQueue<>();
        VoiceClone voice = new VoiceClone(new VoiceClone.LocalVoice() {
            @Override public int error(String language) { return 0; }
            @Override public void run(int turn, String text, VoicePcm.Sink sink) throws InterruptedException {
                runs.add(text);
                if ("Hello.".equals(text)) {
                    draftAtSink.countDown();
                    boolean first = sink.play(new byte[]{1, 0});
                    boolean second = sink.play(new byte[]{2, 0});
                    staleSinkReturnedTrue.set(first && second);
                    draftDrained.countDown();
                } else {
                    assertTrue(sink.play(new byte[]{9, 0}));
                }
            }
            @Override public void cancel(int next, boolean closing) {
                cancels.incrementAndGet();
            }
        }, scheduler);
        try {
            voice.acceptTranscript("Hello.", false, (g, pcm) -> {
                played.add(g + ":" + pcm[0]);
                return true;
            }, errors::add);
            assertTrue(draftAtSink.await(2, TimeUnit.SECONDS));

            voice.acceptTranscript(" World.", false, (g, pcm) -> {
                played.add(g + ":" + pcm[0]);
                return true;
            }, errors::add);
            assertTrue(draftDrained.await(2, TimeUnit.SECONDS));
            assertTrue("Stale draft sink must return true to drain worker cleanly", staleSinkReturnedTrue.get());
            assertEquals(0, cancels.get());
            assertNull(played.poll(100, TimeUnit.MILLISECONDS));

            scheduler.fire();
            assertEquals("0:9", played.poll(2, TimeUnit.SECONDS));
            assertEquals(List.of("Hello.", "Hello. World."), runs);
            assertEquals(0, cancels.get());
            assertNull(errors.poll());
        } finally {
            voice.close();
        }
    }

    @Test public void segmenterSplitConfirmsExactDraftAndQueuesNextPhrase() throws Exception {
        ManualScheduler scheduler = new ManualScheduler();
        List<String> runs = new CopyOnWriteArrayList<>();
        CountDownLatch draftAtSink = new CountDownLatch(1);
        BlockingQueue<String> played = new LinkedBlockingQueue<>();
        BlockingQueue<Integer> errors = new LinkedBlockingQueue<>();
        String first = "The quick brown fox jumps over the lazy dog and then runs all the way back home. ";
        String second = "Another long sentence arrives immediately and pushes the buffer past the soft limit.";
        VoiceClone voice = new VoiceClone(new VoiceClone.LocalVoice() {
            @Override public int error(String language) { return 0; }
            @Override public void run(int turn, String text, VoicePcm.Sink sink) throws InterruptedException {
                runs.add(text);
                if (first.equals(text)) {
                    draftAtSink.countDown();
                    assertTrue(sink.play(new byte[]{1, 0}));
                } else {
                    assertTrue(sink.play(new byte[]{2, 0}));
                }
            }
            @Override public void cancel(int next, boolean closing) {}
        }, scheduler);
        try {
            voice.acceptTranscript(first, false, (g, pcm) -> {
                played.add(String.valueOf(pcm[0]));
                return true;
            }, errors::add);
            assertTrue(draftAtSink.await(2, TimeUnit.SECONDS));

            voice.acceptTranscript(second, false, (g, pcm) -> {
                played.add(String.valueOf(pcm[0]));
                return true;
            }, errors::add);
            assertEquals("1", played.poll(2, TimeUnit.SECONDS));
            assertNull(played.poll(80, TimeUnit.MILLISECONDS));

            scheduler.fire();
            assertEquals("2", played.poll(2, TimeUnit.SECONDS));
            assertEquals(List.of(first, second), runs);
            assertNull(errors.poll());
        } finally {
            voice.close();
        }
    }

    @Test public void finishTransportBeforeConfirmationDiscardsDraftWithoutEmitAndAllowsRepeat() throws Exception {
        ManualScheduler scheduler = new ManualScheduler();
        List<String> runs = new CopyOnWriteArrayList<>();
        CountDownLatch firstDraftAtSink = new CountDownLatch(1);
        CountDownLatch firstDraftDrained = new CountDownLatch(1);
        AtomicBoolean firstDrainedCleanly = new AtomicBoolean();
        AtomicInteger cancels = new AtomicInteger();
        BlockingQueue<Played> played = new LinkedBlockingQueue<>();
        BlockingQueue<Integer> errors = new LinkedBlockingQueue<>();
        VoiceClone voice = new VoiceClone(new VoiceClone.LocalVoice() {
            @Override public int error(String language) { return 0; }
            @Override public void run(int turn, String text, VoicePcm.Sink sink) throws InterruptedException {
                runs.add(text);
                if (runs.size() == 1) {
                    firstDraftAtSink.countDown();
                    boolean ok = sink.play(new byte[]{1, 0}) && sink.play(new byte[]{2, 0});
                    firstDrainedCleanly.set(ok);
                    firstDraftDrained.countDown();
                } else {
                    assertTrue(sink.play(new byte[]{5, 6}));
                }
            }
            @Override public void cancel(int next, boolean closing) {
                cancels.incrementAndGet();
            }
        }, scheduler);
        try {
            voice.acceptTranscript("Hello.", false, (g, pcm) -> {
                played.add(new Played(g, pcm));
                return true;
            }, errors::add);
            assertTrue(firstDraftAtSink.await(2, TimeUnit.SECONDS));

            voice.finishTransport();
            assertFalse(scheduler.hasScheduled());
            assertTrue(firstDraftDrained.await(2, TimeUnit.SECONDS));
            assertTrue(firstDrainedCleanly.get());
            assertEquals(0, cancels.get());
            assertNull(played.poll(100, TimeUnit.MILLISECONDS));

            // Repeating the exact same text after reconnect must synthesize and emit normally.
            voice.acceptTranscript("Hello.", true, (g, pcm) -> {
                played.add(new Played(g, pcm));
                return true;
            }, errors::add);
            Played emitted = played.poll(2, TimeUnit.SECONDS);
            assertNotNull(emitted);
            assertEquals(0, emitted.generation());
            assertArrayEquals(new byte[]{5, 6}, emitted.pcm());
            assertEquals(List.of("Hello.", "Hello."), runs);
            assertNull(errors.poll());
        } finally {
            voice.close();
        }
    }

    @Test public void finishTransportPreservesAlreadyConfirmedQueue() throws Exception {
        ManualScheduler scheduler = new ManualScheduler();
        List<String> runs = new CopyOnWriteArrayList<>();
        CountDownLatch firstRunning = new CountDownLatch(1);
        CountDownLatch releaseFirst = new CountDownLatch(1);
        BlockingQueue<Integer> played = new LinkedBlockingQueue<>();
        BlockingQueue<Integer> errors = new LinkedBlockingQueue<>();
        VoiceClone voice = new VoiceClone(new VoiceClone.LocalVoice() {
            @Override public int error(String language) { return 0; }
            @Override public void run(int turn, String text, VoicePcm.Sink sink) throws InterruptedException {
                runs.add(text);
                if ("First.".equals(text)) {
                    firstRunning.countDown();
                    assertTrue(releaseFirst.await(2, TimeUnit.SECONDS));
                    sink.play(new byte[]{1, 0});
                } else if ("Second.".equals(text)) {
                    sink.play(new byte[]{2, 0});
                } else {
                    sink.play(new byte[]{3, 0});
                }
            }
            @Override public void cancel(int next, boolean closing) {}
        }, scheduler);
        try {
            voice.acceptTranscript("First.", true, (g, pcm) -> {
                played.add((int) pcm[0]);
                return true;
            }, errors::add);
            assertTrue(firstRunning.await(2, TimeUnit.SECONDS));
            voice.acceptTranscript("Second.", true, (g, pcm) -> {
                played.add((int) pcm[0]);
                return true;
            }, errors::add);
            // Terminal fragment arriving while the worker is busy has no draft and must still be discarded on transport end.
            voice.acceptTranscript("Dropped.", false, (g, pcm) -> {
                played.add((int) pcm[0]);
                return true;
            }, errors::add);
            assertEquals(VoicePhrases.TERMINAL_IDLE_MS, scheduler.lastDelay);
            voice.finishTransport();
            assertFalse(scheduler.hasScheduled());
            releaseFirst.countDown();

            assertEquals(Integer.valueOf(1), played.poll(2, TimeUnit.SECONDS));
            assertEquals(Integer.valueOf(2), played.poll(2, TimeUnit.SECONDS));

            // A non-terminal partial also has no draft and must be discarded on transport end before reconnect.
            voice.acceptTranscript("Partial", false, (g, pcm) -> {
                played.add((int) pcm[0]);
                return true;
            }, errors::add);
            assertTrue(scheduler.lastDelay > VoicePhrases.TERMINAL_IDLE_MS);
            voice.finishTransport();
            assertFalse(scheduler.hasScheduled());

            voice.acceptTranscript("After.", true, (g, pcm) -> {
                played.add((int) pcm[0]);
                return true;
            }, errors::add);
            assertEquals(Integer.valueOf(3), played.poll(2, TimeUnit.SECONDS));
            assertNull(played.poll(80, TimeUnit.MILLISECONDS));
            assertEquals(List.of("First.", "Second.", "After."), runs);
            assertNull(errors.poll());
        } finally {
            releaseFirst.countDown();
            voice.close();
        }
    }

    @Test public void interruptDiscardsAndUnblocksActiveDraftAndAllowsNextGeneration() throws Exception {
        ManualScheduler scheduler = new ManualScheduler();
        CountDownLatch firstAtSink = new CountDownLatch(1);
        CountDownLatch firstExited = new CountDownLatch(1);
        AtomicBoolean firstSinkReturnedFalse = new AtomicBoolean();
        List<String> cancels = new CopyOnWriteArrayList<>();
        BlockingQueue<Played> played = new LinkedBlockingQueue<>();
        BlockingQueue<Integer> errors = new LinkedBlockingQueue<>();
        VoiceClone voice = new VoiceClone(new VoiceClone.LocalVoice() {
            @Override public int error(String language) { return 0; }
            @Override public void run(int turn, String text, VoicePcm.Sink sink) throws InterruptedException {
                if (turn == 0) {
                    firstAtSink.countDown();
                    firstSinkReturnedFalse.set(!sink.play(new byte[]{1, 0}));
                    firstExited.countDown();
                } else {
                    assertTrue(sink.play(new byte[]{2, 0}));
                }
            }
            @Override public void cancel(int next, boolean closing) {
                cancels.add(next + ":" + closing);
            }
        }, scheduler);
        try {
            voice.acceptTranscript("Hello.", false, (g, pcm) -> {
                played.add(new Played(g, pcm));
                return true;
            }, errors::add);
            assertTrue(firstAtSink.await(2, TimeUnit.SECONDS));

            voice.interrupt(1);
            assertTrue(firstExited.await(2, TimeUnit.SECONDS));
            assertTrue(firstSinkReturnedFalse.get());
            assertEquals(List.of("1:false"), cancels);
            assertNull(played.poll(80, TimeUnit.MILLISECONDS));

            voice.acceptTranscript("Next.", true, (g, pcm) -> {
                played.add(new Played(g, pcm));
                return true;
            }, errors::add);
            Played next = played.poll(2, TimeUnit.SECONDS);
            assertNotNull(next);
            assertEquals(1, next.generation());
            assertArrayEquals(new byte[]{2, 0}, next.pcm());
            assertNull(errors.poll());
        } finally {
            voice.close();
        }
    }

    @Test public void closeDiscardsAndUnblocksActiveDraft() throws Exception {
        ManualScheduler scheduler = new ManualScheduler();
        CountDownLatch atSink = new CountDownLatch(1);
        CountDownLatch exited = new CountDownLatch(1);
        List<String> cancels = new CopyOnWriteArrayList<>();
        BlockingQueue<Played> played = new LinkedBlockingQueue<>();
        BlockingQueue<Integer> errors = new LinkedBlockingQueue<>();
        VoiceClone voice = new VoiceClone(new VoiceClone.LocalVoice() {
            @Override public int error(String language) { return 0; }
            @Override public void run(int turn, String text, VoicePcm.Sink sink) throws InterruptedException {
                atSink.countDown();
                try {
                    sink.play(new byte[]{3, 0});
                } finally {
                    exited.countDown();
                }
            }
            @Override public void cancel(int next, boolean closing) {
                cancels.add(next + ":" + closing);
            }
        }, scheduler);
        try {
            voice.acceptTranscript("Closing.", false, (g, pcm) -> {
                played.add(new Played(g, pcm));
                return true;
            }, errors::add);
            assertTrue(atSink.await(2, TimeUnit.SECONDS));

            voice.close();
            assertTrue(exited.await(2, TimeUnit.SECONDS));
            assertEquals(List.of("1:true"), cancels);
            assertNull(played.poll(80, TimeUnit.MILLISECONDS));
            assertNull(errors.poll());
        } finally {
            voice.close();
        }
    }

    @Test public void earlyAndDelayedFailuresFromInvalidDraftsDoNotFailSession() throws Exception {
        // Case 1: failure thrown before invalidation is suppressed once new text invalidates the draft.
        ManualScheduler earlyScheduler = new ManualScheduler();
        CountDownLatch earlyFailureHit = new CountDownLatch(1);
        BlockingQueue<Integer> earlyPlayed = new LinkedBlockingQueue<>();
        BlockingQueue<Integer> earlyErrors = new LinkedBlockingQueue<>();
        VoiceClone earlyVoice = new VoiceClone(new VoiceClone.LocalVoice() {
            @Override public int error(String language) { return 0; }
            @Override public void run(int turn, String text, VoicePcm.Sink sink) throws IOException, InterruptedException {
                if ("Early.".equals(text)) {
                    earlyFailureHit.countDown();
                    throw new IOException("early draft failure");
                }
                assertTrue(sink.play(new byte[]{4, 0}));
            }
            @Override public void cancel(int next, boolean closing) {}
        }, earlyScheduler);
        try {
            earlyVoice.acceptTranscript("Early.", false, (g, pcm) -> {
                earlyPlayed.add((int) pcm[0]);
                return true;
            }, earlyErrors::add);
            assertTrue(earlyFailureHit.await(2, TimeUnit.SECONDS));
            assertNull(earlyErrors.poll(80, TimeUnit.MILLISECONDS));
            earlyVoice.acceptTranscript(" Fixed.", false, (g, pcm) -> {
                earlyPlayed.add((int) pcm[0]);
                return true;
            }, earlyErrors::add);
            earlyScheduler.fire();
            assertEquals(Integer.valueOf(4), earlyPlayed.poll(2, TimeUnit.SECONDS));
            assertNull(earlyErrors.poll());
        } finally {
            earlyVoice.close();
        }

        // Case 2: delayed failure thrown while draining an already invalidated draft is suppressed.
        ManualScheduler delayedScheduler = new ManualScheduler();
        CountDownLatch delayedAtSink = new CountDownLatch(1);
        BlockingQueue<Integer> delayedPlayed = new LinkedBlockingQueue<>();
        BlockingQueue<Integer> delayedErrors = new LinkedBlockingQueue<>();
        VoiceClone delayedVoice = new VoiceClone(new VoiceClone.LocalVoice() {
            @Override public int error(String language) { return 0; }
            @Override public void run(int turn, String text, VoicePcm.Sink sink) throws IOException, InterruptedException {
                if ("Delayed.".equals(text)) {
                    delayedAtSink.countDown();
                    assertTrue(sink.play(new byte[]{1, 0}));
                    throw new IOException("delayed stale drain failure");
                }
                assertTrue(sink.play(new byte[]{5, 0}));
            }
            @Override public void cancel(int next, boolean closing) {}
        }, delayedScheduler);
        try {
            delayedVoice.acceptTranscript("Delayed.", false, (g, pcm) -> {
                delayedPlayed.add((int) pcm[0]);
                return true;
            }, delayedErrors::add);
            assertTrue(delayedAtSink.await(2, TimeUnit.SECONDS));
            delayedVoice.acceptTranscript(" Recovered.", false, (g, pcm) -> {
                delayedPlayed.add((int) pcm[0]);
                return true;
            }, delayedErrors::add);
            delayedScheduler.fire();
            assertEquals(Integer.valueOf(5), delayedPlayed.poll(2, TimeUnit.SECONDS));
            assertNull(delayedErrors.poll());
        } finally {
            delayedVoice.close();
        }
    }

    @Test public void confirmedDraftFailureReportsErrorOnlyAfterConfirmation() throws Exception {
        ManualScheduler scheduler = new ManualScheduler();
        CountDownLatch failureHit = new CountDownLatch(1);
        BlockingQueue<Integer> errors = new LinkedBlockingQueue<>();
        VoiceClone voice = new VoiceClone(new VoiceClone.LocalVoice() {
            @Override public int error(String language) { return 0; }
            @Override public void run(int turn, String text, VoicePcm.Sink sink) throws IOException {
                failureHit.countDown();
                throw new IOException("confirmed draft failure");
            }
            @Override public void cancel(int next, boolean closing) {}
        }, scheduler);
        try {
            voice.acceptTranscript("Confirmed.", false, (g, pcm) -> true, errors::add);
            assertTrue(failureHit.await(2, TimeUnit.SECONDS));
            assertNull(errors.poll(80, TimeUnit.MILLISECONDS));
            voice.acceptTranscript("", true, (g, pcm) -> true, errors::add);
            assertEquals(Integer.valueOf(R.string.error_pocket), errors.poll(2, TimeUnit.SECONDS));
        } finally {
            voice.close();
        }
    }
}
