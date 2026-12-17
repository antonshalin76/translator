package com.translator.audio;

import android.Manifest;
import android.app.Activity;
import android.app.Instrumentation;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.media.AudioFormat;
import android.os.ParcelFileDescriptor;
import android.os.SystemClock;
import android.util.Base64;
import android.view.View;
import android.widget.Switch;

import androidx.test.platform.app.InstrumentationRegistry;

import org.json.JSONArray;
import org.json.JSONObject;
import org.junit.After;
import org.junit.Before;
import org.junit.Test;

import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.net.InetAddress;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.TimeUnit;
import java.util.function.IntSupplier;
import java.util.function.Supplier;

import okhttp3.OkHttpClient;
import okhttp3.HttpUrl;
import okhttp3.Response;
import okhttp3.WebSocket;
import okhttp3.WebSocketListener;
import okhttp3.mockwebserver.MockResponse;
import okhttp3.mockwebserver.MockWebServer;
import okhttp3.mockwebserver.SocketPolicy;
import okhttp3.tls.HandshakeCertificates;
import okhttp3.tls.HeldCertificate;
import okio.Buffer;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertTrue;
import static org.junit.Assume.assumeTrue;

public final class LiveTranslationTest {
    private final Instrumentation instrumentation = InstrumentationRegistry.getInstrumentation();
    private final BlockingQueue<Integer> statuses = new LinkedBlockingQueue<>();
    private final BlockingQueue<String> languages = new LinkedBlockingQueue<>();
    private final BlockingQueue<Integer> results = new LinkedBlockingQueue<>();
    private final BlockingQueue<WebSocket> connections = new LinkedBlockingQueue<>();
    private final BlockingQueue<String> requests = new LinkedBlockingQueue<>();
    private MockWebServer server;
    private HttpUrl endpoint;
    private OkHttpClient client;
    private LiveTranslation session;
    private LiveTranslation mic;
    private Activity activity;

    @Before
    public void setUp() throws Exception {
        activity = instrumentation.startActivitySync(new Intent(instrumentation.getTargetContext(), MainActivity.class)
                .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK));
        HeldCertificate certificate = new HeldCertificate.Builder().addSubjectAlternativeName("127.0.0.1").build();
        HandshakeCertificates serverTls = new HandshakeCertificates.Builder().heldCertificate(certificate).build();
        HandshakeCertificates clientTls = new HandshakeCertificates.Builder()
                .addTrustedCertificate(certificate.certificate()).build();
        server = new MockWebServer();
        server.useHttps(serverTls.sslSocketFactory(), false);
        server.start(InetAddress.getByName("127.0.0.1"), 0);
        endpoint = HttpUrl.get("https://127.0.0.1:" + server.getPort() + "/live");
        client = LiveTranslation.HTTP.newBuilder()
                .sslSocketFactory(clientTls.sslSocketFactory(), clientTls.trustManager()).build();
    }

    @After
    public void tearDown() throws Exception {
        if (session != null) {
            instrumentation.runOnMainSync(() -> session.stop(0));
        }
        try {
            if (server != null) {
                server.shutdown();
            }
        } finally {
            if (activity != null) {
                instrumentation.runOnMainSync(activity::finish);
            }
        }
    }

    @Test
    public void streamsMicrophoneOnlyAfterSetupAndPlaysReceivedPcm() throws Exception {
        acceptWebSocket();
        start("es", true);
        var upgrade = server.takeRequest(5, TimeUnit.SECONDS);
        assertNotNull(upgrade);
        assertEquals("Token auth_tokens/test-live-token", upgrade.getHeader("Authorization"));
        assertNull(upgrade.getHeader("x-goog-api-key"));
        WebSocket connection = connections.poll(5, TimeUnit.SECONDS);
        assertNotNull(connection);

        JSONObject setup = request().getJSONObject("setup");
        assertEquals("models/gemini-4-live-translate", setup.getString("model"));
        assertEquals(0, setup.getJSONObject("inputAudioTranscription").length());
        assertFalse(setup.has("outputAudioTranscription"));
        JSONObject generation = setup.getJSONObject("generationConfig");
        assertFalse(generation.has("speechConfig"));
        assertEquals("AUDIO", generation.getJSONArray("responseModalities").getString(0));
        JSONObject translation = generation.getJSONObject("translationConfig");
        assertEquals("es", translation.getString("targetLanguageCode"));
        assertTrue(translation.getBoolean("echoTargetLanguage"));
        assertNull(requests.poll(250, TimeUnit.MILLISECONDS));

        assertTrue(connection.send("{\"setupComplete\":{}}"));
        assertStatus(R.string.status_listening);
        JSONObject audio = request().getJSONObject("realtimeInput").getJSONObject("audio");
        assertEquals("audio/pcm;rate=16000", audio.getString("mimeType"));
        assertEquals(640, Base64.decode(audio.getString("data"), Base64.DEFAULT).length);

        JSONObject event = new JSONObject().put("serverContent", new JSONObject().put("modelTurn", nativeAudio()));
        assertTrue(connection.send(okio.ByteString.encodeUtf8(event.toString())));
        assertStatus(R.string.status_playing);

        assertTrue(connection.send("{\"serverContent\":{\"interrupted\":true}}"));
        assertTrue(connection.send(event.toString()));
        assertStatus(R.string.status_listening);
        assertStatus(R.string.status_playing);

        instrumentation.runOnMainSync(() -> session.stop(0));
        assertEquals(Integer.valueOf(0), results.poll(5, TimeUnit.SECONDS));
        assertNull(results.poll(200, TimeUnit.MILLISECONDS));
    }

    @Test
    public void liveBrokerAcceptsSavedLoginAndIncomingVoice() throws Exception {
        assumeTrue("Explicit network smoke test", "true".equals(
                InstrumentationRegistry.getArguments().getString("liveSpeaker")));
        BrokerClient configured = BrokerClient.configured();
        assertNotNull(configured);
        String login = new SavedBrokerSession(activity).load();
        assertNotNull(login);
        BlockingQueue<Integer> response = new LinkedBlockingQueue<>();
        long start = SystemClock.elapsedRealtime();
        // No recorder, site, personal voice, or sound source is attached.
        var mint = configured.mint(login, "ru", false, BrokerClient.SPEAKER, (call, code, token) -> {
            if (code == 200 && token != null) {
                session = LiveTranslation.forCallSpeaker(listener(), () -> 0);
                session.start(token, "ru", false, LiveTranslation.HTTP, LiveTranslation.ENDPOINT, null);
            }
            response.add(code);
        });
        try {
            assertEquals(Integer.valueOf(200), response.poll(35, TimeUnit.SECONDS));
            long minted = SystemClock.elapsedRealtime();
            assertStatus(R.string.status_listening);
            android.os.Bundle metrics = new android.os.Bundle();
            metrics.putLong("brokerMs", minted - start);
            metrics.putLong("setupMs", SystemClock.elapsedRealtime() - minted);
            instrumentation.sendStatus(2, metrics);
        } finally {
            instrumentation.runOnMainSync(mint::cancel);
        }
    }

    @Test
    public void callSpeakerUsesOnlySuppliedPcmAndPlaysLocally() throws Exception {
        acceptWebSocket();
        byte[] frame = new byte[LiveTranslation.REMOTE_FRAME_BYTES];
        new java.util.Random(42).nextBytes(frame);
        instrumentation.runOnMainSync(() -> {
            session = LiveTranslation.forCallSpeaker(listener(), () -> 0);
            session.start("auth_tokens/test-speaker", "ru", false, client, endpoint, null);
            session.submitRemoteAudio(frame);
        });
        WebSocket peer = connections.poll(5, TimeUnit.SECONDS);
        assertNotNull(peer);
        JSONObject setup = request().getJSONObject("setup");
        assertFalse(setup.has("outputAudioTranscription"));
        JSONObject direction = setup.getJSONObject("generationConfig").getJSONObject("translationConfig");
        assertEquals("Kore", setup.getJSONObject("generationConfig").getJSONObject("speechConfig")
                .getJSONObject("voiceConfig").getJSONObject("prebuiltVoiceConfig").getString("voiceName"));
        assertEquals("ru", direction.getString("targetLanguageCode"));
        assertFalse(direction.getBoolean("echoTargetLanguage"));
        assertEquals(0, setup.getJSONObject("inputAudioTranscription").length());
        assertTrue(peer.send("{\"setupComplete\":{}}"));
        assertStatus(R.string.status_listening);
        assertTrue(peer.send("{\"serverContent\":{\"outputTranscription\":{\"languageCode\":\"ru\"}}}"));
        for (String tag : new String[]{"en-US", "en-GB", "und", "mul", "zxx", "invalid", "zz", "luo", "fr"}) {
            JSONObject input = new JSONObject().put("languageCode", tag).put("text", "private");
            JSONObject content = new JSONObject().put("inputTranscription", input);
            assertTrue(peer.send(new JSONObject().put("serverContent", content).toString()));
        }
        assertEquals("en", languages.poll(5, TimeUnit.SECONDS));
        assertEquals("luo", languages.poll(5, TimeUnit.SECONDS));
        assertEquals("fr", languages.poll(5, TimeUnit.SECONDS));
        assertEquals("fr", session.sourceLanguage());
        assertEquals(0, languages.size());
        instrumentation.runOnMainSync(() -> session.submitRemoteAudio(new byte[frame.length + 2]));
        assertNull(requests.poll(250, TimeUnit.MILLISECONDS));
        instrumentation.runOnMainSync(() -> session.submitRemoteAudio(frame));
        JSONObject input = request().getJSONObject("realtimeInput").getJSONObject("audio");
        assertEquals("audio/pcm;rate=16000", input.getString("mimeType"));
        assertArrayEquals(frame, Base64.decode(input.getString("data"), Base64.DEFAULT));
        JSONObject event = new JSONObject().put("serverContent", new JSONObject().put("modelTurn", nativeAudio()));
        assertTrue(peer.send(event.toString()));
        assertStatus(R.string.status_playing);
        assertNull(session.pollCallAudio());
        assertNull(requests.poll(100, TimeUnit.MILLISECONDS));
        assertTrue(peer.send("{\"serverContent\":{\"interrupted\":true}}"));
        assertStatus(R.string.status_listening);
        instrumentation.runOnMainSync(() -> {
            session.stop(0);
            assertEquals("", session.sourceLanguage());
            session.submitRemoteAudio(frame);
        });
        assertEquals(Integer.valueOf(0), results.poll(5, TimeUnit.SECONDS));
        assertNull(requests.poll(100, TimeUnit.MILLISECONDS));
    }

    @Test
    public void delayedZoomSetupKeepsThreeCompleteWindows() {
        ZoomVoices zoom = new ZoomVoices(activity, new BrokerClient(endpoint.resolve("/"), client),
                client, endpoint, "fixture", "ru", () -> 0, () -> {}, results::add);
        ZoomVoices.Voice voice = zoom.new Voice(1);
        instrumentation.runOnMainSync(() -> {
            try {
                byte[] pcm = new byte[ZoomClassifier.WINDOW_BYTES];
                new java.util.Random(9).nextBytes(pcm);
                voice.offer(new ZoomVoices.Window(pcm, 1));
                for (int i = 2; i <= 3; i++) {
                    int half = pcm.length / 2;
                    var head = new ZoomVoices.Window(java.util.Arrays.copyOf(pcm, half), i);
                    head.early = 1;
                    voice.offer(head);
                    voice.offer(new ZoomVoices.Window(java.util.Arrays.copyOfRange(pcm, half, pcm.length), i));
                }
                assertEquals(3, voice.pending.size());
                int timestamp = 1;
                for (var window : voice.pending) {
                    assertEquals(timestamp++, window.capturedAt);
                    assertArrayEquals(pcm, window.pcm);
                }
                voice.pending.clear();
                voice.hasAudio = true;
                var tail = new ZoomVoices.Window(java.util.Arrays.copyOf(pcm, pcm.length / 2), 4);
                voice.offer(tail);
                voice.offer(new ZoomVoices.Window(pcm, 5));
                voice.endSpeech();
                for (int i = 6; i <= 8; i++) voice.offer(new ZoomVoices.Window(pcm, i));
                assertEquals(4, voice.pending.size());
                assertEquals(tail, voice.pending.removeFirst());
                assertTrue(tail.end);
                assertEquals(6, voice.pending.peekFirst().capturedAt);
            } finally {
                voice.stop();
                zoom.close();
            }
        });
    }

    @Test
    public void zoomQueuesTurnEndBehindBlockedAudioAndRetainsItOnDrop() throws Exception {
        acceptWebSocket();
        ZoomVoices zoom = new ZoomVoices(activity, new BrokerClient(endpoint.resolve("/"), client),
                client, endpoint, "fixture", "ru", () -> 0, () -> {}, results::add);
        ZoomVoices.Voice voice = zoom.new Voice(1);
        byte[] pcm = new byte[ZoomClassifier.WINDOW_BYTES];
        try {
            instrumentation.runOnMainSync(() -> {
                session = LiveTranslation.forCallSpeaker(voice, () -> 0);
                voice.live = session;
                session.start("auth_tokens/voice", "ru", false, client, endpoint, null);
            });
            WebSocket peer = connections.poll(5, TimeUnit.SECONDS);
            assertNotNull(peer);
            assertTrue(request().has("setup"));
            assertTrue(peer.send("{\"setupComplete\":{}}"));
            for (String mode : new String[]{"drain", "expire", "evict"}) {
                instrumentation.runOnMainSync(() -> voice.offer(new ZoomVoices.Window(pcm, SystemClock.elapsedRealtime())));
                assertTrue(request().getJSONObject("realtimeInput").has("audio"));
                instrumentation.runOnMainSync(() -> {
                    long now = SystemClock.elapsedRealtime();
                    // Hold the drain until after the incoming speech timeout.
                    voice.nextSend = now + 30000;
                    voice.offer(new ZoomVoices.Window(pcm, mode.equals("expire") ? now - 10000 : now));
                    voice.gap.run();
                });
                assertNull(requests.poll(150, TimeUnit.MILLISECONDS));
                instrumentation.runOnMainSync(() -> {
                    if (mode.equals("evict")) {
                        for (int i = 0; i < 3; i++) {
                            voice.offer(new ZoomVoices.Window(pcm, SystemClock.elapsedRealtime()));
                        }
                    } else {
                        voice.nextSend = 0;
                        voice.send();
                    }
                });
                if (mode.equals("drain")) assertTrue(request().getJSONObject("realtimeInput").has("audio"));
                assertTrue(request().getJSONObject("realtimeInput").getBoolean("audioStreamEnd"));
            }
            assertTrue(results.isEmpty());
        } finally {
            instrumentation.runOnMainSync(() -> {
                voice.stop();
                zoom.close();
            });
        }
    }

    @Test
    public void delayedReceiverCannotBlockAnotherOrReplayAfterRemoval() throws Exception {
        BrokerClient broker = new BrokerClient(endpoint.resolve("/"), client);
        ZoomVoices tracks = new ZoomVoices(activity, broker, client, endpoint, "fixture", "ru",
                () -> 0, () -> {}, results::add);
        byte[] first = new byte[LiveTranslation.REMOTE_FRAME_BYTES];
        byte[] second = first.clone();
        new java.util.Random(1).nextBytes(first);
        new java.util.Random(2).nextBytes(second);
        try {
            WebSocket stalled = null, peer = null;
            for (int id : new int[]{1, 2}) {
                server.enqueue(new MockResponse().setBody("{\"token\":\"auth_tokens/test\"}"));
                acceptWebSocket();
                instrumentation.runOnMainSync(() -> tracks.receiver(id, id == 1 ? first : second));
                peer = connections.poll(5, TimeUnit.SECONDS);
                assertNotNull(peer);
                if (id == 1) stalled = peer;
                var mint = server.takeRequest(2, TimeUnit.SECONDS);
                assertEquals("speaker", new JSONObject(mint.getBody().readUtf8()).getString("voiceMode"));
                assertNotNull(server.takeRequest(2, TimeUnit.SECONDS));
                assertEquals("Kore", request().getJSONObject("setup").getJSONObject("generationConfig")
                        .getJSONObject("speechConfig").getJSONObject("voiceConfig")
                        .getJSONObject("prebuiltVoiceConfig").getString("voiceName"));
            }
            // Leave track 1 waiting for setupComplete.
            instrumentation.runOnMainSync(() -> {
                for (int i = 1; i < 110; i++) {
                    byte[] pcm = first.clone();
                    pcm[0] = (byte) i;
                    tracks.receiver(1, pcm);
                }
            });
            assertTrue(peer.send("{\"setupComplete\":{}}"));
            assertArrayEquals(second, Base64.decode(request().getJSONObject("realtimeInput")
                    .getJSONObject("audio").getString("data"), Base64.DEFAULT));
            assertTrue(stalled.send("{\"setupComplete\":{}}"));
            for (int i = 0; i < 110; i++) {
                if (i > 0) first[0] = (byte) i;
                assertArrayEquals(first, Base64.decode(request().getJSONObject("realtimeInput")
                        .getJSONObject("audio").getString("data"), Base64.DEFAULT));
            }
            instrumentation.runOnMainSync(() -> {
                tracks.receiver(1, new byte[0]);
                tracks.receiver(1, first);
                tracks.receiver(2, second);
            });
            assertArrayEquals(second, Base64.decode(request().getJSONObject("realtimeInput")
                    .getJSONObject("audio").getString("data"), Base64.DEFAULT));
            assertNull(server.takeRequest(200, TimeUnit.MILLISECONDS));
            assertTrue(results.isEmpty());
        } finally {
            instrumentation.runOnMainSync(tracks::close);
        }
    }

    @Test
    public void stalledReceiverKeepsNewestFramesAcrossRetry() throws Exception {
        ZoomVoices tracks = new ZoomVoices(activity, new BrokerClient(endpoint.resolve("/"), client),
                client, endpoint, "fixture", "ru", () -> 0, () -> {}, results::add);
        try {
            server.enqueue(new MockResponse().setBody("{\"token\":\"auth_tokens/test\"}"));
            server.enqueue(new MockResponse().setResponseCode(503));
            server.enqueue(new MockResponse().setBody("{\"token\":\"auth_tokens/retry\"}"));
            acceptWebSocket();
            instrumentation.runOnMainSync(() -> {
                byte[] speech = new byte[LiveTranslation.REMOTE_FRAME_BYTES];
                new java.util.Random(42).nextBytes(speech);
                for (int i = 0; i < 170; i++) {
                    byte[] pcm = speech.clone();
                    pcm[0] = (byte) i;
                    tracks.receiver(1, pcm);
                }
            });
            WebSocket replacement = connections.poll(5, TimeUnit.SECONDS);
            assertNotNull(replacement);
            assertTrue(request().has("setup"));
            assertTrue(replacement.send("{\"setupComplete\":{}}"));
            for (int i = 10; i < 170; i++) {
                byte[] pcm = Base64.decode(request().getJSONObject("realtimeInput")
                        .getJSONObject("audio").getString("data"), Base64.DEFAULT);
                assertEquals((byte) i, pcm[0]);
            }
            assertTrue(results.isEmpty());
            assertEquals(4, server.getRequestCount());
        } finally {
            instrumentation.runOnMainSync(tracks::close);
        }
    }

    @Test
    public void receiverRetriesOnceForTransportButNeverForQuota() throws Exception {
        for (int code : new int[]{503, 429}) {
            int initial = server.getRequestCount();
            ZoomVoices tracks = new ZoomVoices(activity, new BrokerClient(endpoint.resolve("/"), client),
                    client, endpoint, "fixture", "ru", () -> 0, () -> {}, results::add);
            try {
                int attempts = code == 503 ? 2 : 1;
                for (int i = 0; i < attempts; i++) {
                    server.enqueue(new MockResponse().setBody("{\"token\":\"auth_tokens/test\"}"));
                    server.enqueue(new MockResponse().setResponseCode(code));
                }
                byte[] pcm = new byte[LiveTranslation.REMOTE_FRAME_BYTES];
                new java.util.Random(42).nextBytes(pcm);
                instrumentation.runOnMainSync(() -> tracks.receiver(1, pcm));
                int error = code == 503 ? R.string.error_connection : R.string.error_quota;
                assertEquals(Integer.valueOf(error), results.poll(5, TimeUnit.SECONDS));
                assertEquals(initial + 2 * attempts, server.getRequestCount());
            } finally {
                instrumentation.runOnMainSync(tracks::close);
            }
        }
    }

    @Test
    public void zoomWaitsForPreviousSilenceBeforePreparingTheFirstVoice() throws Exception {
        var changes = new java.util.concurrent.atomic.AtomicInteger();
        ZoomVoices zoom = new ZoomVoices(activity, new BrokerClient(endpoint.resolve("/"), client),
                client, endpoint, "fixture", "ru", () -> 0, changes::incrementAndGet, results::add);
        server.enqueue(new MockResponse().setBody("{\"token\":\"auth_tokens/first\"}"));
        acceptWebSocket();
        try {
            instrumentation.runOnMainSync(() -> {
                byte[] frame = new byte[LiveTranslation.REMOTE_FRAME_BYTES];
                for (int i = 0; i < ZoomClassifier.WINDOW_BYTES; i += frame.length) zoom.accept(frame);
                java.util.Arrays.fill(frame, (byte) 16);
                zoom.accept(frame);
                assertEquals(0, changes.get()); // The previous result is still queued on main.
            });
            assertNotNull(connections.poll(8, TimeUnit.SECONDS));
            assertEquals(2, server.getRequestCount()); // One token and one websocket.
            assertTrue(request().has("setup"));
            assertTrue(results.isEmpty());
        } finally {
            instrumentation.runOnMainSync(zoom::close);
        }
    }

    @Test
    public void speculativeTimeoutLeavesClassifiedStartupAvailable() {
        ZoomVoices zoom = new ZoomVoices(activity, new BrokerClient(endpoint.resolve("/"), client),
                client, endpoint, "fixture", "ru", () -> 0, () -> {}, results::add);
        try {
            instrumentation.runOnMainSync(() -> zoom.new Voice(1).onClosed(R.string.error_timeout));
            assertTrue(results.isEmpty());
        } finally {
            instrumentation.runOnMainSync(zoom::close);
        }
    }

    @Test
    public void zoomRoutesSeparateWindowsAndEndsEachTurn() throws Exception {
        BrokerClient broker = new BrokerClient(endpoint.resolve("/"), client);
        ZoomVoices zoom = new ZoomVoices(activity, broker, client, endpoint, "fixture", "ru",
                () -> 0, () -> {}, results::add);
        var peers = new java.util.ArrayList<WebSocket>();
        try {
            for (String voice : new String[]{"fangjun", "leijun", "liudehua"}) {
                server.enqueue(new MockResponse().setBody("{\"token\":\"auth_tokens/" + voice + "\"}"));
                acceptWebSocket();
                byte[] pcm = ZoomClassifierTest.sample(instrumentation, voice + "-sr-1.wav");
                instrumentation.runOnMainSync(() -> {
                    int size = LiveTranslation.REMOTE_FRAME_BYTES;
                    for (int i = 0; i < pcm.length; i += size) {
                        zoom.accept(java.util.Arrays.copyOfRange(pcm, i, i + size));
                    }
                });
                WebSocket peer = connections.poll(5, TimeUnit.SECONDS);
                assertNotNull(peer);
                peers.add(peer);
                assertEquals("/v1/live-token", server.takeRequest().getPath());
                assertEquals("Token auth_tokens/" + voice, server.takeRequest().getHeader("Authorization"));
                assertEquals("ru", request().getJSONObject("setup").getJSONObject("generationConfig")
                        .getJSONObject("translationConfig").getString("targetLanguageCode"));
                assertTrue(peer.send("{\"setupComplete\":{}}"));
                JSONObject audio = request().getJSONObject("realtimeInput").getJSONObject("audio");
                assertArrayEquals(pcm, Base64.decode(audio.getString("data"), Base64.DEFAULT));
                assertTrue(request().getJSONObject("realtimeInput").getBoolean("audioStreamEnd"));
            }
            assertTrue(results.isEmpty());
            assertTrue(peers.get(0).close(1011, "fixture stop"));
            assertNull(results.poll(300, TimeUnit.MILLISECONDS));
            assertTrue(peers.get(1).close(1011, "fixture stop"));
            assertTrue(peers.get(2).close(1011, "fixture stop"));
            assertNotNull(results.poll(5, TimeUnit.SECONDS));
            assertTrue(results.isEmpty());
        } finally {
            instrumentation.runOnMainSync(zoom::close);
        }
    }

    @Test
    public void duplexSessionsKeepLanguagesAndAudioSeparateWhenMicStops() throws Exception {
        acceptWebSocket();
        acceptWebSocket();
        instrumentation.runOnMainSync(() -> {
            session = LiveTranslation.forCallSpeaker(listener(), () -> 0);
            session.start("auth_tokens/speaker", "ru", false, client, endpoint, null);
        });
        WebSocket speaker = connections.poll(5, TimeUnit.SECONDS);
        assertNotNull(speaker);
        assertEquals("ru", request().getJSONObject("setup").getJSONObject("generationConfig")
                .getJSONObject("translationConfig").getString("targetLanguageCode"));
        assertTrue(speaker.send("{\"setupComplete\":{}}"));
        assertStatus(R.string.status_listening);
        mic = LiveTranslation.forCall(listener(() -> mic), () -> {});
        try {
            instrumentation.runOnMainSync(() -> mic.start("auth_tokens/mic", "en", false, client, endpoint, null));
            WebSocket outgoing = connections.poll(5, TimeUnit.SECONDS);
            assertNotNull(outgoing);
            assertEquals("en", request().getJSONObject("setup").getJSONObject("generationConfig")
                    .getJSONObject("translationConfig").getString("targetLanguageCode"));
            assertTrue(outgoing.send("{\"setupComplete\":{}}"));
            assertStatus(R.string.status_listening);
            assertTrue(speaker.send("{\"serverContent\":{\"inputTranscription\":{\"languageCode\":\"de\"}}}"));
            assertEquals("de", languages.poll(5, TimeUnit.SECONDS));
            assertTrue(outgoing.send("{\"serverContent\":{\"inputTranscription\":{\"languageCode\":\"ru\"}}}"));
            assertEquals("ru", languages.poll(5, TimeUnit.SECONDS));
            assertEquals("de", session.sourceLanguage());
            assertEquals("ru", mic.sourceLanguage());
            assertTrue(request().has("realtimeInput"));
            String audio = new JSONObject().put("serverContent",
                    new JSONObject().put("modelTurn", nativeAudio())).toString();
            assertTrue(speaker.send(audio));
            assertStatus(R.string.status_playing);
            assertNull(mic.pollCallAudio());
            assertTrue(outgoing.send(audio));
            byte[] frame = null;
            for (int i = 0; i < 100 && frame == null; i++) {
                Thread.sleep(10);
                frame = mic.pollCallAudio();
            }
            assertArrayEquals(java.util.Arrays.copyOf(pcmTone(), LiveTranslation.OUTPUT_CHUNK), frame);
            instrumentation.runOnMainSync(() -> mic.stop(0));
            assertEquals(Integer.valueOf(0), results.poll(5, TimeUnit.SECONDS));
            assertEquals("", mic.sourceLanguage());
            assertEquals("de", session.sourceLanguage());
            statuses.clear();
            assertTrue(speaker.send("{\"serverContent\":{\"interrupted\":true}}"));
            assertStatus(R.string.status_listening);
            assertTrue(speaker.send(audio));
            assertStatus(R.string.status_playing);
        } finally {
            instrumentation.runOnMainSync(() -> mic.stop(0));
        }
    }

    @Test
    public void callMixHonorsIndependentGainsAndSaturatesWithoutWrapping() {
        var random = new java.util.Random(402);
        byte[] translated = new byte[960];
        byte[] original = new byte[640];
        random.nextBytes(translated);
        random.nextBytes(original);
        byte[] unchanged = translated.clone();
        LiveTranslation.mixCallFrame(unchanged, original, 0, 100);
        assertArrayEquals(translated, unchanged);
        for (int level = 0; level <= 100; level++) {
            int other = random.nextInt(101);
            short a = (short) random.nextInt();
            short b = (short) random.nextInt();
            var input = ByteBuffer.wrap(original).order(ByteOrder.LITTLE_ENDIAN);
            var output = ByteBuffer.wrap(translated).order(ByteOrder.LITTLE_ENDIAN);
            while (input.hasRemaining()) input.putShort(a);
            while (output.hasRemaining()) output.putShort(b);
            LiveTranslation.mixCallFrame(translated, original, level, other);
            int expected = Math.max(-32768, Math.min(32767, (a * level + b * other) / 100));
            output.rewind();
            while (output.hasRemaining()) assertEquals(expected, output.getShort());
        }
        LiveTranslation.mixCallFrame(translated, original, 0, 0);
        assertArrayEquals(new byte[960], translated);
    }

    @Test
    public void callDeliversOnlyProviderPcmAndDropsInterruptedAudio() throws Exception {
        acceptWebSocket();
        BlockingQueue<Boolean> cleared = new LinkedBlockingQueue<>();
        var allowFlush = new java.util.concurrent.CountDownLatch(1);
        instrumentation.runOnMainSync(() -> {
            session = LiveTranslation.forCall(listener(), () -> {
                cleared.add(true);
                try {
                    allowFlush.await(2, TimeUnit.SECONDS);
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                }
            });
            session.start("auth_tokens/test-live-token", "en", false, client, endpoint, null);
        });
        WebSocket remote = connections.poll(5, TimeUnit.SECONDS);
        assertNotNull(remote);
        assertTrue(request().has("setup"));
        assertTrue(remote.send("{\"setupComplete\":{}}"));
        assertStatus(R.string.status_listening);
        assertTrue(request().has("realtimeInput"));
        assertNull(session.pollCallAudio());
        JSONObject audio = new JSONObject().put("serverContent", new JSONObject().put("modelTurn", nativeAudio()));
        assertTrue(remote.send(audio.toString()));
        byte[] first = null;
        for (int i = 0; first == null && i < 100; i++) {
            Thread.sleep(20);
            first = session.pollCallAudio();
        }
        assertArrayEquals(java.util.Arrays.copyOf(pcmTone(), LiveTranslation.OUTPUT_CHUNK), first);
        assertTrue(remote.send("{\"serverContent\":{\"interrupted\":true}}"));
        assertEquals(Boolean.TRUE, cleared.poll(5, TimeUnit.SECONDS));
        try {
            assertTrue(remote.send(audio.toString()));
            Thread.sleep(150);
            assertNull(session.pollCallAudio());
        } finally {
            allowFlush.countDown();
        }
        instrumentation.waitForIdleSync();
        assertArrayEquals(first, session.pollCallAudio());
        // Six 20 ms mic frames leave half a provider chunk pending across the gain change.
        session.setCallLevels(30, 80);
        int mixed = 0;
        for (int i = 0; i < 100 && mixed < 6; i++) {
            byte[] frame = session.pollCallAudio();
            if (frame == null) Thread.sleep(10);
            else {
                assertEquals(960, frame.length);
                mixed++;
            }
        }
        assertEquals(6, mixed);
        session.setCallLevels(0, 0);
        assertArrayEquals(new byte[960], session.pollCallAudio());
        assertTrue(remote.send("{\"serverContent\":{\"interrupted\":true}}"));
        assertEquals(Boolean.TRUE, cleared.poll(2, TimeUnit.SECONDS));
        instrumentation.waitForIdleSync();
        session.setCallLevels(0, 100);
        // Four half-second responses fill more than 24 chunks before the renderer starts pulling.
        for (int i = 0; i < 4; i++) assertTrue(remote.send(audio.toString()));
        Thread.sleep(250);
        int received = 0;
        for (int i = 0; i < 100 && received < 4 * 24_000; i++) {
            byte[] pcm = session.pollCallAudio();
            if (pcm == null) Thread.sleep(10);
            else received += pcm.length;
        }
        assertEquals(4 * 24_000, received);
        // The WebSocket reader must still handle interruptions while playout is stalled.
        for (int i = 0; i < 12; i++) assertTrue(remote.send(audio.toString()));
        assertTrue(remote.send("{\"serverContent\":{\"interrupted\":true}}"));
        assertEquals(Boolean.TRUE, cleared.poll(2, TimeUnit.SECONDS));
        assertNull(session.pollCallAudio());
        instrumentation.runOnMainSync(() -> session.stop(0));
        assertEquals(Integer.valueOf(0), results.poll(5, TimeUnit.SECONDS));
        assertNull(session.pollCallAudio());
    }

    @Test
    public void routesOnlyDuringSystemMicrophoneSession() throws Exception {
        String targetUid = InstrumentationRegistry.getArguments().getString("systemMicrophoneTargetUid");
        assumeTrue(BuildConfig.SYSTEM_MICROPHONE && targetUid != null);
        assertFalse(hasSystemMicrophoneRoute(targetUid));
        acceptWebSocket();
        instrumentation.runOnMainSync(() -> {
            session = new LiveTranslation(listener(), instrumentation.getTargetContext(), Integer.parseInt(targetUid));
            session.start("auth_tokens/test-live-token", "es", true, client, endpoint, null);
        });
        WebSocket connection = connections.poll(5, TimeUnit.SECONDS);
        assertNotNull(connection);
        assertTrue(request().has("setup"));
        assertFalse(hasSystemMicrophoneRoute(targetUid));

        assertTrue(connection.send("{\"setupComplete\":{}}"));
        assertStatus(R.string.status_listening);
        assertTrue(request().has("realtimeInput"));
        assertTrue(hasSystemMicrophoneRoute(targetUid));

        JSONObject event = new JSONObject().put("serverContent", new JSONObject().put("modelTurn", nativeAudio()));
        assertTrue(connection.send(event.toString()));
        assertStatus(R.string.status_playing);
        instrumentation.runOnMainSync(() -> session.stop(0));
        assertEquals(Integer.valueOf(0), results.poll(8, TimeUnit.SECONDS));
        assertFalse(hasSystemMicrophoneRoute(targetUid));
    }

    private boolean hasSystemMicrophoneRoute(String uid) throws Exception {
        var output = instrumentation.getUiAutomation().executeShellCommand("dumpsys media.audio_policy");
        try (var reader = new BufferedReader(new InputStreamReader(
                new ParcelFileDescriptor.AutoCloseInputStream(output), StandardCharsets.UTF_8))) {
            return reader.lines().anyMatch(line -> line.trim().endsWith("RULE_MATCH_UID " + uid));
        }
    }

    @Test
    public void clonedVoiceDistinguishesExpiredSessionFromVoiceAndQuotaErrors() throws Exception {
        BrokerClient broker = new BrokerClient(endpoint.newBuilder().encodedPath("/").build(), client);
        for (int[] outcome : new int[][]{{401, R.string.error_sign_in_again},
                {409, R.string.error_voice}, {429, R.string.error_broker_quota}, {502, R.string.error_voice}}) {
            server.enqueue(new MockResponse().setResponseCode(outcome[0]));
            VoiceClone voice = new VoiceClone(broker, "test-session");
            try {
                JSONObject transcript = new JSONObject().put("text", "Hello").put("finished", true);
                voice.accept(new JSONObject().put("outputTranscription", transcript),
                        (generation, pcm) -> true, results::add);
                assertEquals(Integer.valueOf(outcome[1]), results.poll(5, TimeUnit.SECONDS));
            } finally {
                voice.close();
            }
        }
    }

    @Test
    public void clonedVoiceSpeaksCompletedTranslationsAndCancelsInterruptedRequests() throws Exception {
        acceptWebSocket();
        server.enqueue(new MockResponse().setSocketPolicy(SocketPolicy.NO_RESPONSE));
        server.enqueue(new MockResponse().setHeader("Content-Type", "audio/wav").setBody(new Buffer().write(wavTone())));
        BrokerClient broker = new BrokerClient(endpoint.newBuilder().encodedPath("/").build(), client);
        start("es", false, new VoiceClone(broker, "test-broker-session"));
        assertNotNull(server.takeRequest(5, TimeUnit.SECONDS));
        WebSocket connection = connections.poll(5, TimeUnit.SECONDS);
        assertNotNull(connection);
        JSONObject setup = request().getJSONObject("setup");
        assertTrue(setup.has("outputAudioTranscription"));
        assertEquals(0, setup.getJSONObject("inputAudioTranscription").length());
        assertTrue(connection.send("{\"setupComplete\":{}}"));
        assertStatus(R.string.status_listening);

        JSONObject partial = new JSONObject().put("modelTurn", nativeAudio())
                .put("inputTranscription", new JSONObject().put("text", "original speech"))
                .put("outputTranscription", new JSONObject().put("text", "Primera "));
        assertTrue(connection.send(new JSONObject().put("serverContent", partial).toString()));
        assertNull(statuses.poll(250, TimeUnit.MILLISECONDS));
        assertNull(server.takeRequest(250, TimeUnit.MILLISECONDS));

        assertTrue(connection.send("{\"serverContent\":{\"outputTranscription\":{\"text\":\"frase\",\"finished\":true}}}"));
        assertSynthesis("Primera frase");

        assertTrue(connection.send("{\"serverContent\":{\"interrupted\":true}}"));
        assertTrue(connection.send("{\"serverContent\":{\"outputTranscription\":{\"text\":\"Segunda frase\"}}}"));
        assertSynthesis("Segunda frase");
        assertTrue(connection.send("{\"serverContent\":{\"turnComplete\":true}}"));
        assertStatus(R.string.status_listening);
        assertStatus(R.string.status_playing);
        assertNull(server.takeRequest(300, TimeUnit.MILLISECONDS));

        instrumentation.runOnMainSync(() -> session.stop(0));
        assertEquals(Integer.valueOf(0), results.poll(5, TimeUnit.SECONDS));
    }

    @Test
    public void liveSettingsReopenOnlyLatestMicChoiceAndStopCancelsTheHandoff() throws Exception {
        MainActivity screen = (MainActivity) activity;
        var prefs = activity.getSharedPreferences("audio_preferences", Activity.MODE_PRIVATE);
        boolean repeat = prefs.getBoolean("echo", false);
        boolean incoming = prefs.getBoolean("incoming_selected", false);
        Switch echo = (Switch) control("echo");
        View action = control("action");
        View microphone = control("microphoneTab");
        View speaker = control("incomingTab");
        // Keep the production Activity and audio callbacks. Only the transports and
        // the in-memory session are test fixtures, with no Google or Gemini traffic.
        field("broker").set(activity, new BrokerClient(endpoint.newBuilder().encodedPath("/").build(), client));
        field("brokerSession").set(activity, "fixture");
        try {
            for (boolean stopImmediately : new boolean[]{false, true}) {
                acceptWebSocket();
                session = new LiveTranslation(screen);
                field("session").set(activity, session);
                instrumentation.runOnMainSync(() -> {
                    microphone.performClick();
                    session.start("auth_tokens/local", "en", repeat, client, endpoint, null);
                });
                assertNotNull(server.takeRequest(3, TimeUnit.SECONDS));
                WebSocket socket = connections.poll(3, TimeUnit.SECONDS);
                assertNotNull(socket);
                assertTrue(request().has("setup"));
                assertTrue(socket.send("{\"setupComplete\":{}}"));
                assertTrue(request().has("realtimeInput"));
                if (!stopImmediately)
                    server.enqueue(new MockResponse().setResponseCode(429).setBody("too many token requests\n"));
                View target = control("target");
                View voice = control("voiceChoice");
                View source = control("incomingSource");
                View incomingTarget = control("incomingTarget");
                instrumentation.runOnMainSync(() -> {
                    assertTrue(target.isEnabled() && voice.isEnabled() && echo.isEnabled());
                    speaker.performClick();
                    assertTrue(source.isEnabled() && incomingTarget.isEnabled() && action.isShown());
                    microphone.performClick();
                    for (int i = 0; i < 5; i++) echo.performClick();
                    assertTrue(action.isEnabled());
                    if (stopImmediately) action.performClick();
                });
                if (!stopImmediately) {
                    var update = server.takeRequest(4, TimeUnit.SECONDS);
                    assertNotNull(update);
                    assertEquals("/v1/live-token", update.getPath());
                    assertEquals(!repeat, new JSONObject(update.getBody().readUtf8()).getBoolean("echoTargetLanguage"));
                    assertNull(server.takeRequest(350, TimeUnit.MILLISECONDS));
                    requests.clear();
                    assertTrue("keep sending during the broker refill", request().has("realtimeInput"));
                    instrumentation.runOnMainSync(() -> {
                        speaker.performClick();
                        // Losing focus while a settings change drains the old mic
                        // must be visible even if the other tab was open.
                        session.stop(0);
                        session.interrupt(R.string.error_focus);
                    });
                }
                assertNull(server.takeRequest(350, TimeUnit.MILLISECONDS));
                instrumentation.waitForIdleSync();
                assertNull(field("session").get(activity));
                assertNull(field("mintRequest").get(activity));
                if (!stopImmediately) {
                    var error = (android.widget.TextView) control("error");
                    assertTrue(microphone.isSelected() && error.isShown());
                    assertEquals(error.getContext().getString(R.string.error_focus), error.getText().toString());
                }
                instrumentation.runOnMainSync(() -> echo.setChecked(repeat));
                requests.clear();
            }
        } finally {
            prefs.edit().putBoolean("echo", repeat).putBoolean("incoming_selected", incoming).apply();
        }
    }

    private static java.lang.reflect.Field field(String name) throws ReflectiveOperationException {
        var field = MainActivity.class.getDeclaredField(name);
        field.setAccessible(true);
        return field;
    }

    private View control(String name) throws ReflectiveOperationException {
        return (View) field(name).get(activity);
    }

    @Test
    public void liveSettingsWaitOnlyForBrokerRefillAndCancelSupersededChanges() throws Exception {
        BrokerClient broker = new BrokerClient(endpoint.newBuilder().encodedPath("/").build(), client);
        BlockingQueue<Integer> replies = new LinkedBlockingQueue<>();
        BrokerClient.Result capture = (call, code, token) -> replies.add(code);
        server.enqueue(new MockResponse().setResponseCode(429).setBody("Gemini quota exhausted\n"));
        instrumentation.runOnMainSync(() -> broker.mint("fixture", "en", false, VoiceMode.NATIVE, capture));
        assertEquals(Integer.valueOf(429), replies.poll(3, TimeUnit.SECONDS));
        assertNotNull(server.takeRequest(2, TimeUnit.SECONDS));

        // All superseded requests must disappear, whether the broker has responded or not.
        for (String code : new String[]{"es", "fr", "de"}) {
            server.enqueue(new MockResponse().setResponseCode(429).setBody("too many token requests\n"));
            var request = new java.util.concurrent.atomic.AtomicReference<BrokerClient.PendingMint>();
            instrumentation.runOnMainSync(() -> request.set(broker.mint("fixture", code, true, VoiceMode.NATIVE, capture)));
            assertNotNull(server.takeRequest(2, TimeUnit.SECONDS));
            assertNull(replies.poll(150, TimeUnit.MILLISECONDS));
            instrumentation.runOnMainSync(request.get()::cancel);
        }
        server.enqueue(new MockResponse().setResponseCode(429).setBody("too many token requests\n"));
        server.enqueue(new MockResponse().setBody("{\"token\":\"auth_tokens/fixture\"}"));
        instrumentation.runOnMainSync(() -> broker.mint("fixture", "ru", true, VoiceMode.GEMINI, capture));
        assertEquals(Integer.valueOf(200), replies.poll(14, TimeUnit.SECONDS));
        for (int i = 0; i < 2; ++i) {
            var sent = server.takeRequest(2, TimeUnit.SECONDS);
            assertNotNull(sent);
            var body = new JSONObject(sent.getBody().readUtf8());
            assertEquals("ru", body.getString("targetLanguageCode"));
            assertEquals("gemini", body.getString("voiceMode"));
            assertTrue(body.getBoolean("echoTargetLanguage"));
        }
        assertNull(server.takeRequest(250, TimeUnit.MILLISECONDS));
        assertTrue(replies.isEmpty());
    }

    @Test
    public void cancellationDuringSetupDoesNotStartAudioAndAllowsAnotherSession() throws Exception {
        acceptWebSocket();
        start("ru", false);
        request();
        instrumentation.runOnMainSync(() -> session.stop(0));
        assertEquals(Integer.valueOf(0), results.poll(5, TimeUnit.SECONDS));
        assertNull(statuses.poll(250, TimeUnit.MILLISECONDS));
        assertNull(requests.poll(250, TimeUnit.MILLISECONDS));

        server.enqueue(new MockResponse().setResponseCode(403));
        start("en", false);
        assertEquals(Integer.valueOf(R.string.error_auth), results.poll(5, TimeUnit.SECONDS));
        assertNull(statuses.poll(250, TimeUnit.MILLISECONDS));
    }

    @Test
    public void opensPlaybackCaptureAfterSetupAndReportsCaptureFailure() throws Exception {
        BlockingQueue<AudioFormat> formats = new LinkedBlockingQueue<>();
        acceptWebSocket();
        start("ru", false, null, (format, bufferBytes) -> {
            formats.add(format);
            throw new IllegalStateException("Test capture is unavailable");
        }, () -> 90);
        request();
        WebSocket connection = connections.poll(5, TimeUnit.SECONDS);
        assertNotNull(connection);
        assertNull(formats.poll(250, TimeUnit.MILLISECONDS));

        assertTrue(connection.send("{\"setupComplete\":{}}"));
        AudioFormat format = formats.poll(5, TimeUnit.SECONDS);
        assertNotNull(format);
        assertEquals(16_000, format.getSampleRate());
        assertEquals(AudioFormat.CHANNEL_IN_MONO, format.getChannelMask());
        assertEquals(AudioFormat.ENCODING_PCM_16BIT, format.getEncoding());
        assertEquals(Integer.valueOf(R.string.error_audio), results.poll(5, TimeUnit.SECONDS));
        assertNull(statuses.poll(250, TimeUnit.MILLISECONDS));
    }

    @Test
    public void rejectsInvalidProviderAudioAndClosesTheSession() throws Exception {
        acceptWebSocket();
        start("en", false);
        request();
        WebSocket connection = connections.poll(5, TimeUnit.SECONDS);
        assertNotNull(connection);
        assertTrue(connection.send("{\"setupComplete\":{}}"));
        assertStatus(R.string.status_listening);
        assertTrue(connection.send("{\"serverContent\":{\"modelTurn\":{\"parts\":["
                + "{\"inlineData\":{\"mimeType\":\"audio/pcm;rate=8000\",\"data\":\"AAAA\"}}]}}}"));
        assertEquals(Integer.valueOf(R.string.error_protocol), results.poll(5, TimeUnit.SECONDS));
    }

    private void acceptWebSocket() {
        server.enqueue(new MockResponse().withWebSocketUpgrade(new WebSocketListener() {
            @Override
            public void onOpen(WebSocket webSocket, Response response) {
                connections.add(webSocket);
            }

            @Override
            public void onMessage(WebSocket webSocket, String text) {
                requests.add(text);
            }
        }));
    }

    private JSONObject request() throws Exception {
        String request = requests.poll(5, TimeUnit.SECONDS);
        assertNotNull(request);
        return new JSONObject(request);
    }

    private void assertStatus(int expected) throws InterruptedException {
        assertEquals(Integer.valueOf(expected), statuses.poll(8, TimeUnit.SECONDS));
    }

    private void assertSynthesis(String text) throws Exception {
        var request = server.takeRequest(5, TimeUnit.SECONDS);
        assertNotNull(request);
        assertEquals("POST", request.getMethod());
        assertEquals("/v1/voice", request.getPath());
        assertEquals("Bearer test-broker-session", request.getHeader("Authorization"));
        JSONObject body = new JSONObject(request.getBody().readUtf8());
        assertEquals(1, body.length());
        assertEquals(text, body.getString("text"));
    }

    private static JSONObject nativeAudio() throws Exception {
        JSONObject inline = new JSONObject().put("mimeType", "audio/pcm;rate=24000")
                .put("data", Base64.encodeToString(pcmTone(), Base64.NO_WRAP));
        return new JSONObject().put("parts", new JSONArray().put(new JSONObject().put("inlineData", inline)));
    }

    private static byte[] pcmTone() {
        ByteBuffer samples = ByteBuffer.allocate(24_000).order(ByteOrder.LITTLE_ENDIAN);
        while (samples.hasRemaining()) {
            short sample = (short) (4_000 * Math.sin(2 * Math.PI * 440 * (samples.position() / 2) / 24_000));
            samples.putShort(sample);
        }
        return samples.array();
    }

    static byte[] wavTone() {
        byte[] pcm = pcmTone();
        ByteBuffer wav = ByteBuffer.allocate(44 + pcm.length).order(ByteOrder.LITTLE_ENDIAN);
        wav.put("RIFF".getBytes(StandardCharsets.US_ASCII)).putInt(36 + pcm.length);
        wav.put("WAVEfmt ".getBytes(StandardCharsets.US_ASCII)).putInt(16).putShort((short) 1).putShort((short) 1);
        wav.putInt(24_000).putInt(48_000).putShort((short) 2).putShort((short) 16);
        wav.put("data".getBytes(StandardCharsets.US_ASCII)).putInt(pcm.length).put(pcm);
        return wav.array();
    }

    private void start(String language, boolean echo) {
        start(language, echo, null);
    }

    private void start(String language, boolean echo, VoiceClone voice) {
        assertEquals("The test installation must grant microphone access", PackageManager.PERMISSION_GRANTED,
                instrumentation.getTargetContext().checkSelfPermission(Manifest.permission.RECORD_AUDIO));
        start(language, echo, voice, null, null);
    }

    private void start(String language, boolean echo, VoiceClone voice,
                       LiveTranslation.AudioInput input, IntSupplier playbackVolume) {
        instrumentation.runOnMainSync(() -> {
            session = input == null ? new LiveTranslation(listener()) : new LiveTranslation(listener(), input, playbackVolume);
            session.start("auth_tokens/test-live-token", language, echo, client, endpoint, voice);
        });
    }

    private LiveTranslation.Listener listener() {
        return listener(() -> session);
    }

    private LiveTranslation.Listener listener(Supplier<LiveTranslation> stream) {
        return new LiveTranslation.Listener() {
            @Override
            public void onSourceLanguageChanged() {
                languages.add(stream.get().sourceLanguage());
            }

            @Override
            public void onStatus(int message) {
                statuses.add(message);
            }

            @Override
            public void onClosed(int message) {
                results.add(message);
            }
        };
    }
}
