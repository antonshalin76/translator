package com.translator.audio;

import android.os.Handler;
import android.os.Looper;

import org.json.JSONObject;
import org.junit.Test;

import java.net.InetAddress;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;

import okhttp3.OkHttpClient;
import okhttp3.HttpUrl;
import okhttp3.mockwebserver.Dispatcher;
import okhttp3.mockwebserver.MockResponse;
import okhttp3.mockwebserver.MockWebServer;
import okhttp3.mockwebserver.RecordedRequest;
import okhttp3.tls.HandshakeCertificates;
import okhttp3.tls.HeldCertificate;
import okio.Buffer;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertTrue;

public final class VoiceCloneQueueTest {
    private interface Burst {
        void send(VoiceClone voice, BlockingQueue<Integer> errors) throws Exception;
    }

    @Test
    public void keepsAllSmallPhrasesWhenSynthesisFallsBehind() throws Exception {
        List<String> burst = new ArrayList<>();
        for (int i = 0; i < 16; i++) {
            burst.add("фраза " + i);
        }
        assertDrained(burst, Collections.singletonList(String.join(" ", burst)));
    }

    @Test
    public void keepsNewestPhrasesWhenCompactedQueueIsFull() throws Exception {
        String tail = String.join("", Collections.nCopies(150, "a"));
        List<String> burst = new ArrayList<>();
        for (int i = 0; i < 12; i++) {
            burst.add("Phrase " + i + " " + tail);
        }
        assertDrained(burst, burst.subList(2, burst.size()));
    }

    @Test
    public void separatesPartialWordsFromDifferentTransports() throws Exception {
        assertDrained((voice, errors) -> {
            send(voice, "red", false, errors);
            voice.finishTransport();
            send(voice, "fox", true, errors);
        }, Collections.singletonList("red fox"));
    }

    @Test
    public void preservesWhitespaceThatFlushesOnItsOwn() throws Exception {
        assertDrained((voice, errors) -> {
            send(voice, "red", false, errors);
            awaitIdleFlush();
            send(voice, " ", false, errors);
            awaitIdleFlush();
            send(voice, "fox", true, errors);
        }, Collections.singletonList("red fox"));
    }

    @Test
    public void pocketSpeculativeDraftOverlapsIdleWindowAndConfirms() throws Exception {
        List<String> runs = new CopyOnWriteArrayList<>();
        CountDownLatch reachedSink = new CountDownLatch(1);
        BlockingQueue<byte[]> played = new LinkedBlockingQueue<>();
        BlockingQueue<Integer> errors = new LinkedBlockingQueue<>();
        VoiceClone voice = new VoiceClone(new VoiceClone.LocalVoice() {
            @Override public int error(String language) { return 0; }
            @Override public void run(int turn, String text, VoicePcm.Sink sink) throws InterruptedException {
                runs.add(text);
                reachedSink.countDown();
                assertTrue(sink.play(new byte[]{1, 2}));
            }
            @Override public void cancel(int next, boolean closing) {}
        });
        try {
            voice.accept(transcript("Hello.", false), (generation, pcm) -> {
                assertEquals(0, generation);
                played.add(pcm);
                return true;
            }, errors::add);
            // Synthesis must start before the 250 ms confirmation window expires, without playing early.
            assertTrue(reachedSink.await(150, TimeUnit.MILLISECONDS));
            assertNull(played.poll(50, TimeUnit.MILLISECONDS));
            byte[] emitted = played.poll(2, TimeUnit.SECONDS);
            assertNotNull(emitted);
            assertArrayEquals(new byte[]{1, 2}, emitted);
            assertNull(played.poll(150, TimeUnit.MILLISECONDS));
            assertEquals(Collections.singletonList("Hello."), runs);
            assertNull(errors.poll());
        } finally {
            voice.close();
        }
    }

    @Test
    public void pocketEmptyTurnCompleteConfirmsDraftWithoutDoubleSynthesis() throws Exception {
        List<String> runs = new CopyOnWriteArrayList<>();
        CountDownLatch reachedSink = new CountDownLatch(1);
        BlockingQueue<byte[]> played = new LinkedBlockingQueue<>();
        BlockingQueue<Integer> errors = new LinkedBlockingQueue<>();
        VoiceClone voice = new VoiceClone(new VoiceClone.LocalVoice() {
            @Override public int error(String language) { return 0; }
            @Override public void run(int turn, String text, VoicePcm.Sink sink) throws InterruptedException {
                runs.add(text);
                reachedSink.countDown();
                assertTrue(sink.play(new byte[]{3, 4}));
            }
            @Override public void cancel(int next, boolean closing) {}
        });
        try {
            voice.accept(transcript("Hello.", false), (generation, pcm) -> {
                played.add(pcm);
                return true;
            }, errors::add);
            assertTrue(reachedSink.await(150, TimeUnit.MILLISECONDS));
            voice.accept(new JSONObject().put("turnComplete", true), (generation, pcm) -> {
                played.add(pcm);
                return true;
            }, errors::add);
            byte[] emitted = played.poll(2, TimeUnit.SECONDS);
            assertNotNull(emitted);
            assertArrayEquals(new byte[]{3, 4}, emitted);
            assertNull(played.poll(350, TimeUnit.MILLISECONDS));
            assertEquals(Collections.singletonList("Hello."), runs);
            assertNull(errors.poll());
        } finally {
            voice.close();
        }
    }

    @Test
    public void pocketNewTextInvalidatesDraftDrainsSilentlyAndPlaysUpdatedPhrase() throws Exception {
        List<String> runs = new CopyOnWriteArrayList<>();
        CountDownLatch reachedSink = new CountDownLatch(1);
        CountDownLatch staleDrained = new CountDownLatch(1);
        AtomicBoolean staleSinkTrue = new AtomicBoolean();
        AtomicInteger cancels = new AtomicInteger();
        BlockingQueue<byte[]> played = new LinkedBlockingQueue<>();
        BlockingQueue<Integer> errors = new LinkedBlockingQueue<>();
        VoiceClone voice = new VoiceClone(new VoiceClone.LocalVoice() {
            @Override public int error(String language) { return 0; }
            @Override public void run(int turn, String text, VoicePcm.Sink sink) throws InterruptedException {
                runs.add(text);
                if ("Hello.".equals(text)) {
                    reachedSink.countDown();
                    staleSinkTrue.set(sink.play(new byte[]{1, 0}) && sink.play(new byte[]{2, 0}));
                    staleDrained.countDown();
                } else {
                    assertTrue(sink.play(new byte[]{9, 8}));
                }
            }
            @Override public void cancel(int next, boolean closing) {
                cancels.incrementAndGet();
            }
        });
        try {
            voice.accept(transcript("Hello.", false), (generation, pcm) -> {
                played.add(pcm);
                return true;
            }, errors::add);
            assertTrue(reachedSink.await(150, TimeUnit.MILLISECONDS));
            voice.accept(transcript(" World.", false), (generation, pcm) -> {
                played.add(pcm);
                return true;
            }, errors::add);
            assertTrue(staleDrained.await(2, TimeUnit.SECONDS));
            assertTrue(staleSinkTrue.get());
            assertEquals(0, cancels.get());
            byte[] emitted = played.poll(2, TimeUnit.SECONDS);
            assertNotNull(emitted);
            assertArrayEquals(new byte[]{9, 8}, emitted);
            assertEquals(List.of("Hello.", "Hello. World."), runs);
            assertEquals(0, cancels.get());
            assertNull(errors.poll());
        } finally {
            voice.close();
        }
    }

    @Test
    public void pocketFinishTransportDiscardsUnconfirmedDraftAndAllowsRepeat() throws Exception {
        List<String> runs = new CopyOnWriteArrayList<>();
        CountDownLatch reachedSink = new CountDownLatch(1);
        CountDownLatch staleDrained = new CountDownLatch(1);
        AtomicBoolean staleSinkTrue = new AtomicBoolean();
        BlockingQueue<byte[]> played = new LinkedBlockingQueue<>();
        BlockingQueue<Integer> errors = new LinkedBlockingQueue<>();
        VoiceClone voice = new VoiceClone(new VoiceClone.LocalVoice() {
            @Override public int error(String language) { return 0; }
            @Override public void run(int turn, String text, VoicePcm.Sink sink) throws InterruptedException {
                runs.add(text);
                if (runs.size() == 1) {
                    reachedSink.countDown();
                    staleSinkTrue.set(sink.play(new byte[]{1, 0}));
                    staleDrained.countDown();
                } else {
                    assertTrue(sink.play(new byte[]{5, 6}));
                }
            }
            @Override public void cancel(int next, boolean closing) {}
        });
        try {
            voice.accept(transcript("Hello.", false), (generation, pcm) -> {
                played.add(pcm);
                return true;
            }, errors::add);
            assertTrue(reachedSink.await(150, TimeUnit.MILLISECONDS));
            voice.finishTransport();
            assertTrue(staleDrained.await(2, TimeUnit.SECONDS));
            assertTrue(staleSinkTrue.get());
            assertNull(played.poll(350, TimeUnit.MILLISECONDS));

            voice.accept(transcript("Hello.", true), (generation, pcm) -> {
                played.add(pcm);
                return true;
            }, errors::add);
            byte[] emitted = played.poll(2, TimeUnit.SECONDS);
            assertNotNull(emitted);
            assertArrayEquals(new byte[]{5, 6}, emitted);
            assertEquals(List.of("Hello.", "Hello."), runs);
            assertNull(errors.poll());
        } finally {
            voice.close();
        }
    }

    private static JSONObject transcript(String text, boolean finished) throws Exception {
        return new JSONObject().put("outputTranscription",
                new JSONObject().put("text", text).put("finished", finished));
    }

    private static void awaitIdleFlush() throws InterruptedException {
        CountDownLatch flushed = new CountDownLatch(1);
        new Handler(Looper.getMainLooper()).postDelayed(flushed::countDown, 1700);
        assertTrue(flushed.await(3, TimeUnit.SECONDS));
    }

    private static void assertDrained(List<String> burst, List<String> expected) throws Exception {
        assertDrained((voice, errors) -> {
            for (String text : burst) {
                send(voice, text, true, errors);
            }
        }, expected);
    }

    private static void assertDrained(Burst burst, List<String> expected) throws Exception {
        CountDownLatch resume = new CountDownLatch(1);
        AtomicBoolean first = new AtomicBoolean(true);
        HeldCertificate certificate = new HeldCertificate.Builder().addSubjectAlternativeName("127.0.0.1").build();
        HandshakeCertificates serverTls = new HandshakeCertificates.Builder().heldCertificate(certificate).build();
        HandshakeCertificates clientTls = new HandshakeCertificates.Builder()
                .addTrustedCertificate(certificate.certificate()).build();
        OkHttpClient client = new OkHttpClient.Builder()
                .sslSocketFactory(clientTls.sslSocketFactory(), clientTls.trustManager()).build();
        BlockingQueue<Integer> errors = new LinkedBlockingQueue<>();
        byte[] wav = LiveTranslationTest.wavTone();
        try (MockWebServer server = new MockWebServer()) {
            server.useHttps(serverTls.sslSocketFactory(), false);
            server.setDispatcher(new Dispatcher() {
                @Override
                public MockResponse dispatch(RecordedRequest request) throws InterruptedException {
                    if (first.getAndSet(false) && !resume.await(8, TimeUnit.SECONDS)) {
                        return new MockResponse().setResponseCode(504);
                    }
                    return new MockResponse().setHeader("Content-Type", "audio/wav").setBody(new Buffer().write(wav));
                }
            });
            server.start(InetAddress.getByName("127.0.0.1"), 0);
            HttpUrl endpoint = HttpUrl.get("https://127.0.0.1:" + server.getPort() + "/");
            VoiceClone voice = VoiceMode.GEMINI.createVoice(null, new BrokerClient(endpoint, client), "test-session");
            try {
                send(voice, "First response", true, errors);
                assertRequest(server, "First response");
                burst.send(voice, errors);
                resume.countDown();
                for (String text : expected) {
                    assertRequest(server, text);
                }
                assertNull(server.takeRequest(250, TimeUnit.MILLISECONDS));
                assertNull(errors.poll());
            } finally {
                resume.countDown();
                voice.close();
            }
        }
    }

    private static void send(VoiceClone voice, String text, boolean finished,
                             BlockingQueue<Integer> errors) throws Exception {
        JSONObject transcript = new JSONObject().put("text", text).put("finished", finished);
        voice.accept(new JSONObject().put("outputTranscription", transcript), (generation, pcm) -> true, errors::add);
    }

    private static void assertRequest(MockWebServer server, String text) throws Exception {
        RecordedRequest request = server.takeRequest(5, TimeUnit.SECONDS);
        assertNotNull(request);
        assertEquals("/v1/voice", request.getPath());
        assertEquals(VoicePcm.TYPE, request.getHeader("Accept"));
        assertEquals(text, new JSONObject(request.getBody().readUtf8()).getString("text"));
    }
}
