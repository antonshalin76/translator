package com.translator.audio;

import org.json.JSONObject;
import org.junit.After;
import org.junit.Before;
import org.junit.Test;

import java.net.InetAddress;
import java.net.ProtocolException;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;

import okhttp3.OkHttpClient;
import okhttp3.Request;
import okhttp3.Response;
import okhttp3.WebSocket;
import okhttp3.WebSocketListener;
import okhttp3.mockwebserver.MockResponse;
import okhttp3.mockwebserver.MockWebServer;
import okhttp3.tls.HandshakeCertificates;
import okhttp3.tls.HeldCertificate;
import okio.ByteString;

import static org.junit.Assert.*;

public class LiveConnectionTest {
    private static final String READY = "{\"setupComplete\":{}}";
    private static final String AWAY = "{\"goAway\":{\"timeLeft\":\"5s\"}}";
    private final MockWebServer server = new MockWebServer();
    private final BlockingQueue<WebSocket> sockets = new LinkedBlockingQueue<>();
    private final BlockingQueue<String> input = new LinkedBlockingQueue<>();
    private final BlockingQueue<String> events = new LinkedBlockingQueue<>();
    private final BlockingQueue<BrokerClient.Result> renewals = new LinkedBlockingQueue<>();
    private final AtomicBoolean cancelled = new AtomicBoolean();
    private LiveConnection live;
    private WebSocket old;

    @Before public void start() throws Exception {
        HeldCertificate cert = new HeldCertificate.Builder().addSubjectAlternativeName("127.0.0.1").build();
        HandshakeCertificates tls = new HandshakeCertificates.Builder().heldCertificate(cert).build();
        HandshakeCertificates trust = new HandshakeCertificates.Builder().addTrustedCertificate(cert.certificate()).build();
        server.useHttps(tls.sslSocketFactory(), false);
        server.start(InetAddress.getByName("127.0.0.1"), 0);
        OkHttpClient client = LiveTranslation.HTTP.newBuilder()
                .sslSocketFactory(trust.sslSocketFactory(), trust.trustManager()).build();
        live = new LiveConnection(client, server.url("/live").newBuilder().host("127.0.0.1").build(),
                "setup", "en", true, (language, echo, result) -> {
                    events.add(language + ":" + echo);
                    renewals.add(result);
                    return () -> cancelled.set(true);
                }, new LiveConnection.Listener() {
                    public void ready() { events.add("ready"); }
                    public void content(JSONObject content) {
                        if (content.optBoolean("invalid")) throw new IllegalArgumentException();
                        events.add(content.optString("label"));
                    }
                    public void failed(int error) { events.add("error:" + error); }
                });
        accept();
        live.open("auth_tokens/one");
        old = handshake("one");
        assertTrue(old.send(READY));
        assertEquals("ready", take(events));
    }

    @After public void stop() throws Exception {
        if (live != null) live.close();
        server.shutdown();
    }

    private void accept() {
        server.enqueue(new MockResponse().withWebSocketUpgrade(new WebSocketListener() {
            @Override public void onOpen(WebSocket socket, Response response) { sockets.add(socket); }
            @Override public void onMessage(WebSocket socket, String message) { input.add(message); }
        }));
    }

    private static <T> T take(BlockingQueue<T> q) throws InterruptedException {
        T result = q.poll(5, TimeUnit.SECONDS);
        assertNotNull(result);
        return result;
    }

    private WebSocket handshake(String token) throws Exception {
        WebSocket socket = take(sockets);
        assertEquals("Token auth_tokens/" + token, server.takeRequest().getHeader("Authorization"));
        assertEquals("setup", take(input));
        return socket;
    }

    private BrokerClient.Result renewal() throws Exception {
        assertEquals("en:true", take(events));
        return take(renewals);
    }

    @Test public void warmHandoffKeepsOldAudioUntilSetupAndRejectsStaleEvents() throws Exception {
        assertTrue(old.send(AWAY));
        assertTrue(old.send(AWAY));
        accept();
        renewal().complete(null, 200, "auth_tokens/two");
        WebSocket next = handshake("two");
        assertTrue(live.send(fakeFrame("first"), true));
        assertEquals("first", take(input));
        assertTrue(next.send(READY));
        assertNull(input.poll(250, TimeUnit.MILLISECONDS));
        assertTrue(live.send(fakeFrame("still speaking"), true));
        assertEquals("still speaking", take(input));
        assertEquals(LiveConnection.END.wire(), take(input));
        assertTrue(old.send("{\"serverContent\":{\"label\":\"tail\",\"outputTranscription\":{\"text\":\"part\"}}}"));
        assertEquals("tail", take(events));
        assertTrue(old.send("{\"serverContent\":{\"label\":\"interrupt\",\"interrupted\":true}}"));
        assertEquals("interrupt", take(events));
        assertTrue(next.send("{\"serverContent\":{\"modelTurn\":{},\"label\":\"new\"}}"));
        assertEquals("new", take(events));
        assertTrue(live.send(fakeFrame("second"), true));
        assertEquals("second", take(input));
        assertNull(events.poll(200, TimeUnit.MILLISECONDS));
    }

    @Test public void unexpectedCloseForwardsOnlyUnsentFramesAndTurnEndOnce() throws Exception {
        assertTrue(live.send(fakeFrame("sent"), true));
        assertEquals("sent", take(input));
        assertTrue(old.close(1000, "ended"));
        BrokerClient.Result refresh = renewal();
        assertTrue(live.send(fakeFrame("one"), true));
        assertTrue(live.send(fakeFrame("two"), true));
        assertTrue(live.send(LiveConnection.END, false));
        accept();
        refresh.complete(null, 200, "auth_tokens/two");
        WebSocket next = handshake("two");
        assertTrue(next.send(READY));
        assertEquals("one", take(input));
        assertEquals("two", take(input));
        assertEquals(LiveConnection.END.wire(), take(input));
        assertNull(input.poll(200, TimeUnit.MILLISECONDS));
        assertNull(events.poll());
    }

    @Test public void finishingOneZoomTurnDoesNotCancelAnotherOutstandingTurn() throws Exception {
        for (String turn : new String[]{"one", "two"}) {
            assertTrue(live.send(fakeFrame(turn), true));
            assertTrue(live.send(LiveConnection.END, false));
            assertEquals(turn, take(input));
            assertEquals(LiveConnection.END.wire(), take(input));
        }
        assertTrue(old.send(AWAY));
        accept();
        renewal().complete(null, 200, "auth_tokens/two");
        WebSocket next = handshake("two");
        assertTrue(next.send(READY));
        assertTrue(next.send("{\"serverContent\":{\"label\":\"idle\",\"outputTranscription\":{}}}"));
        assertEquals("idle", take(events));
        assertTrue(old.send("{\"serverContent\":{\"label\":\"one\",\"turnComplete\":true}}"));
        assertEquals("one", take(events));
        assertTrue(next.send("{\"serverContent\":{\"label\":\"empty\",\"turnComplete\":true}}"));
        assertTrue(next.send("{\"serverContent\":{\"label\":\"still idle\"}}"));
        assertEquals("still idle", take(events));
        assertTrue(old.send("{\"serverContent\":{\"label\":\"two\",\"modelTurn\":{}}}"));
        assertEquals("two", take(events));
        assertTrue(next.send("{\"serverContent\":{\"label\":\"three\",\"modelTurn\":{}}}"));
        assertEquals("three", take(events));
    }

    @Test public void stopCancelsMintAndLateCompletionCannotReopen() throws Exception {
        assertTrue(old.send(AWAY));
        BrokerClient.Result result = renewal();
        live.close();
        assertTrue(cancelled.get());
        result.complete(null, 200, "auth_tokens/late");
        assertFalse(live.send(fakeFrame("after stop"), true));
        assertNull(server.takeRequest(300, TimeUnit.MILLISECONDS));
        assertNull(events.poll());
    }

    @Test public void quotaAfterLossDoesNotLoopOrReplayAudio() throws Exception {
        assertTrue(old.close(1012, "restart"));
        renewal().complete(null, 429, null);
        assertEquals("error:" + R.string.error_broker_quota, take(events));
        assertFalse(live.send(fakeFrame("rejected"), false));
        assertNull(renewals.poll(300, TimeUnit.MILLISECONDS));
    }

    @Test public void terminalFailureCancelsPendingMintBeforeOwnerStops() throws Exception {
        assertTrue(old.send(AWAY));
        BrokerClient.Result late = renewal();
        assertTrue(old.close(1008, "policy violation"));
        assertEquals("error:" + R.string.error_auth, take(events));
        assertTrue(cancelled.get());
        late.complete(null, 200, "auth_tokens/late");
        assertNull(server.takeRequest(300, TimeUnit.MILLISECONDS));
    }

    @Test public void rejectedRenewalRequestsSignInWithoutAnotherMint() throws Exception {
        assertTrue(old.send(AWAY));
        renewal().complete(null, 401, null);
        assertEquals("error:" + R.string.error_sign_in_again, take(events));
        assertFalse(live.send(fakeFrame("after rejection"), true));
        assertTrue(renewals.isEmpty());
    }

    @Test public void unavailableUpgradeRetriesWhileTheOldSocketStillWorks() throws Exception {
        server.enqueue(new MockResponse().setResponseCode(503));
        assertTrue(old.send(AWAY));
        renewal().complete(null, 200, "auth_tokens/unavailable");
        assertNotNull(server.takeRequest(5, TimeUnit.SECONDS));
        BrokerClient.Result warmRetry = renewal();
        assertTrue(live.send(fakeFrame("still active"), true));
        assertEquals("still active", take(input));

        server.enqueue(new MockResponse().setResponseCode(503));
        assertTrue(old.close(1000, "expired"));
        warmRetry.complete(null, 200, "auth_tokens/recover");
        assertNotNull(server.takeRequest(5, TimeUnit.SECONDS));
        assertTrue(live.send(fakeFrame("held"), true));
        accept();
        renewal().complete(null, 200, "auth_tokens/restored");
        WebSocket next = handshake("restored");
        assertTrue(next.send(READY));
        assertEquals("held", take(input));
        assertNull(events.poll());
    }

    @Test public void refusedWarmRenewalCannotMintAgainOnClose() throws Exception {
        assertTrue(old.send(AWAY));
        renewal().complete(null, 429, null);
        assertEquals("error:" + R.string.error_broker_quota, take(events));
        assertEquals(R.string.error_broker_quota, live.sendError());
        old.close(1000, "ended");
        assertNull(renewals.poll(500, TimeUnit.MILLISECONDS));
    }

    @Test public void temporaryBrokerOutageAfterLossPreservesPendingSpeech() throws Exception {
        assertTrue(old.close(1012, "restart"));
        renewal().complete(null, BrokerClient.UNREACHABLE, null);
        assertTrue(live.send(fakeFrame("unsent"), true));
        accept();
        renewal().complete(null, 200, "auth_tokens/two");
        WebSocket next = handshake("two");
        assertTrue(next.send(READY));
        assertEquals("unsent", take(input));
        assertNull(events.poll());
    }

    @Test public void ambiguousTokenPostIsNeverReplayed() throws Exception {
        assertTrue(old.close(1012, "restart"));
        renewal().complete(null, 0, null);
        assertEquals("error:" + R.string.error_broker, take(events));
        assertNull(renewals.poll(500, TimeUnit.MILLISECONDS));
    }

    @Test public void ambiguousWarmPostKeepsWorkingSocketWithoutAnotherMint() throws Exception {
        assertTrue(old.send(AWAY));
        renewal().complete(null, 502, null);
        assertTrue(old.send(AWAY));
        assertTrue(live.send(fakeFrame("last turn"), true));
        assertEquals("last turn", take(input));
        assertTrue(old.close(1000, "expired"));
        assertEquals("error:" + R.string.error_broker, take(events));
        assertNull(renewals.poll(750, TimeUnit.MILLISECONDS));
    }

    private WebSocket beginOverlap() throws Exception {
        assertTrue(old.send(AWAY));
        accept();
        renewal().complete(null, 200, "auth_tokens/two");
        WebSocket next = handshake("two");
        assertTrue(next.send(READY));
        assertTrue(next.send("{\"serverContent\":{\"label\":\"setup\"}}"));
        assertEquals("setup", take(events));
        return next;
    }

    @Test public void cancelledStagedTranscriptNeverReachesPlaybackOrFlushesOldSpeech() throws Exception {
        WebSocket next = beginOverlap();
        assertTrue(old.send("{\"serverContent\":{\"label\":\"old\",\"modelTurn\":{}}}"));
        assertEquals("old", take(events));
        assertTrue(next.send("{\"serverContent\":{\"label\":\"cancelled\",\"outputTranscription\":{\"text\":\"wait\"}}}"));
        assertTrue(next.send("{\"serverContent\":{\"label\":\"interrupt\",\"interrupted\":true}}"));
        assertTrue(next.send("{\"serverContent\":{\"label\":\"after\"}}"));
        assertEquals("after", take(events));
        // The cancelled transcript's one-second hold must not retire the old socket.
        assertNull(events.poll(1150, TimeUnit.MILLISECONDS));
        assertTrue(old.send("{\"serverContent\":{\"label\":\"done\",\"turnComplete\":true}}"));
        assertEquals("done", take(events));
        assertNull(events.poll(200, TimeUnit.MILLISECONDS));
    }

    @Test public void invalidStagedReplyStopsDeliveryOfThePacketReleasingIt() throws Exception {
        WebSocket next = beginOverlap();
        assertTrue(old.send("{\"serverContent\":{\"label\":\"old\",\"modelTurn\":{}}}"));
        assertEquals("old", take(events));
        assertTrue(next.send("{\"serverContent\":{\"invalid\":true,\"modelTurn\":{}}}"));
        assertTrue(next.send("{\"serverContent\":{\"label\":\"later\",\"modelTurn\":{}}}"));
        assertEquals("error:" + R.string.error_protocol, take(events));
        assertNull(events.poll(300, TimeUnit.MILLISECONDS));
    }

    @Test public void replacementPaddingDoesNotDisplaceSpeechOrTruncateItsTail() throws Exception {
        WebSocket next = beginOverlap();
        String padding = "{\"serverContent\":{\"label\":\"padding\",\"modelTurn\":{\"parts\":[{"
                + "\"inlineData\":{\"mimeType\":\"audio/pcm\",\"data\":\"AAAAAAAA\"}}]}}}";
        String speech = padding.replace("AAAAAAAA", "AD8APwA/").replace("padding", "speech");
        assertTrue(old.send(speech));
        assertEquals("speech", take(events));
        for (int n = 0; n < 10; n++) assertTrue(next.send(padding));
        assertTrue(next.send(speech.replace("speech", "next")));
        for (int n = 0; n < 10; n++) assertTrue(next.send(padding));
        assertTrue(next.send(padding.replace("\"modelTurn\"", "\"turnComplete\":true,\"modelTurn\"")
                .replace("padding", "boundary")));
        assertNull(events.poll(100, TimeUnit.MILLISECONDS));
        assertTrue(old.send(padding));
        assertTrue(old.send(speech.replace("speech", "tail")));
        assertEquals("tail", take(events));
        assertTrue(old.send(padding.replace("\"modelTurn\"", "\"turnComplete\":true,\"modelTurn\"")
                .replace("padding", "done")));
        assertEquals("done", take(events));
        assertEquals("next", events.poll(500, TimeUnit.MILLISECONDS));
        assertEquals("boundary", take(events));
        assertNull(events.poll(200, TimeUnit.MILLISECONDS));
    }

    @Test public void interruptionRetainsCompletedReplacementTurns() throws Exception {
        WebSocket next = beginOverlap();
        assertTrue(old.send("{\"serverContent\":{\"label\":\"old\",\"modelTurn\":{}}}"));
        assertEquals("old", take(events));
        String text = "{\"serverContent\":{\"label\":\"kept\",\"outputTranscription\":{\"text\":\"Hi\"}}}";
        assertTrue(next.send(text));
        assertTrue(next.send("{\"serverContent\":{\"label\":\"boundary\",\"turnComplete\":true}}"));
        assertTrue(next.send(text.replace("kept", "cancelled")));
        assertTrue(next.send("{\"serverContent\":{\"label\":\"interrupt\",\"interrupted\":true}}"));
        assertNull(events.poll(100, TimeUnit.MILLISECONDS));
        assertTrue(old.send("{\"serverContent\":{\"label\":\"end\",\"turnComplete\":true}}"));
        assertEquals("end", take(events));
        assertEquals("kept", take(events));
        assertEquals("boundary", take(events));
        assertNull(events.poll(200, TimeUnit.MILLISECONDS));
    }

    @Test public void transcriptFinalityDoesNotEndAudioOrPreventCancellation() throws Exception {
        WebSocket next = beginOverlap();
        String text = "{\"serverContent\":{\"label\":\"text\",\"outputTranscription\":{\"finished\":true}}}";
        assertTrue(old.send("{\"serverContent\":{\"label\":\"old\",\"modelTurn\":{}}}"));
        assertEquals("old", take(events));
        assertTrue(next.send("{\"serverContent\":{\"label\":\"partial\",\"modelTurn\":{}}}"));
        assertTrue(next.send(text));
        assertTrue(next.send("{\"serverContent\":{\"label\":\"generated\",\"generationComplete\":true}}"));
        assertNull(events.poll(100, TimeUnit.MILLISECONDS));
        assertTrue(old.send(text));
        assertEquals("text", take(events));
        assertTrue(old.send("{\"serverContent\":{\"label\":\"tail\",\"modelTurn\":{}}}"));
        assertEquals("tail", take(events));
        assertTrue(next.send("{\"serverContent\":{\"interrupted\":true}}"));
        assertTrue(next.send("{\"serverContent\":{\"label\":\"after\"}}"));
        assertEquals("after", take(events));
        assertNull(events.poll(200, TimeUnit.MILLISECONDS));
    }

    @Test public void completedOldSpeechDoesNotDelayReplacementAfterInitialGrace() throws Exception {
        WebSocket next = beginOverlap();
        assertNull(events.poll(600, TimeUnit.MILLISECONDS));
        assertTrue(old.send("{\"serverContent\":{\"label\":\"old\",\"modelTurn\":{}}}"));
        assertEquals("old", take(events));
        assertTrue(old.send("{\"serverContent\":{\"label\":\"done\",\"turnComplete\":true}}"));
        assertEquals("done", take(events));
        assertTrue(next.send("{\"serverContent\":{\"label\":\"next\",\"modelTurn\":{}}}"));
        assertEquals("next", events.poll(500, TimeUnit.MILLISECONDS));
    }

    @Test public void lateOldReplyCanArriveAfterFirstNewFragment() throws Exception {
        WebSocket next = beginOverlap();
        assertTrue(next.send("{\"serverContent\":{\"label\":\"new\",\"outputTranscription\":{\"text\":\"hi\"}}}"));
        assertTrue(next.send("{\"serverContent\":{\"label\":\"pcm\",\"modelTurn\":{\"parts\":[{"
                + "\"inlineData\":{\"mimeType\":\"audio/pcm\",\"data\":\"AD8APwA/\"}}]}}}"));
        assertNull(events.poll(100, TimeUnit.MILLISECONDS));
        assertTrue(old.send("{\"serverContent\":{\"label\":\"tail\",\"modelTurn\":{}}}"));
        assertEquals("tail", take(events));
        assertTrue(old.send("{\"serverContent\":{\"label\":\"done\",\"turnComplete\":true}}"));
        assertEquals("done", take(events));
        assertEquals("new", take(events));
        assertEquals("pcm", take(events));
    }

    @Test public void consecutiveHandoffsStageAtMostOneNewAudioPacketEach() throws Exception {
        String speech = "{\"serverContent\":{\"label\":\"voice\",\"modelTurn\":{\"parts\":[{"
                + "\"inlineData\":{\"mimeType\":\"audio/pcm\",\"data\":\"AD8APwA/\"}}]}}}";
        for (String id : new String[]{"two", "three"}) {
            assertTrue(old.send(AWAY));
            accept();
            renewal().complete(null, 200, "auth_tokens/" + id);
            WebSocket next = handshake(id);
            assertTrue(next.send(READY));
            assertTrue(next.send("{\"serverContent\":{\"label\":\"ready\"}}"));
            assertEquals("ready", take(events));
            assertTrue(old.send(speech));
            assertEquals("voice", take(events));
            assertTrue(next.send(speech.replace("voice", "head")));
            assertTrue(next.send(speech.replace("voice", "rest")));
            assertEquals("head", events.poll(750, TimeUnit.MILLISECONDS));
            assertEquals("rest", take(events));
            old = next;
        }
    }

    @Test public void hardClosePromotesPreparedSocketBeforeThePause() throws Exception {
        FakeSocket first = new FakeSocket();
        FakeSocket next = new FakeSocket();
        startControlled(first, next);
        live.onMessage(first, AWAY);
        take(renewals).complete(null, 200, "auth_tokens/two");
        assertTrue(live.send(fakeFrame("first"), true));
        assertEquals("first", take(first.received));
        live.onMessage(next, READY);
        assertTrue(first.received.isEmpty());
        // A server-side close alone does not mean that OkHttp has delivered it yet.
        live.onClosing(first, 1000, "no time left");
        assertTrue(live.send(fakeFrame("second"), true));
        assertEquals("second", next.received.poll());
        assertNull(renewals.poll());
    }

    private static final class FakeSocket implements WebSocket {
        final BlockingQueue<String> received = new LinkedBlockingQueue<>();
        boolean reject;
        volatile long queued;
        public Request request() { throw new UnsupportedOperationException(); }
        public long queueSize() { return queued; }
        public boolean send(String text) { return !reject && received.offer(text); }
        public boolean send(ByteString bytes) { throw new UnsupportedOperationException(); }
        public boolean close(int code, String reason) { return true; }
        public void cancel() { reject = true; }
    }

    private LiveConnection controlled(java.util.ArrayDeque<FakeSocket> pool) {
        return new LiveConnection((request, listener) -> pool.removeFirst(), server.url("/live"),
                "setup", "ru", false, (language, echo, result) -> {
                    renewals.add(result);
                    return () -> cancelled.set(true);
                }, new LiveConnection.Listener() {
                    public void ready() { events.add("ready"); }
                    public void content(JSONObject content) { fail(); }
                    public void failed(int error) { events.add("error:" + error); }
                });
    }

    private void startControlled(FakeSocket... sockets) throws Exception {
        live.close();
        live = controlled(new java.util.ArrayDeque<>(java.util.Arrays.asList(sockets)));
        live.open("auth_tokens/1");
        live.onMessage(sockets[0], READY);
        assertEquals("ready", take(events));
    }

    private static int capture(PlaybackStream playback, byte[] pcm, long now) throws Exception {
        return playback.capture((frame, offset, length) -> {
            if (pcm == null) return 0;
            int count = Math.min(length, pcm.length);
            System.arraycopy(pcm, 0, frame, offset, count);
            return count;
        }, now);
    }

    private static byte[] pulse(int level) {
        byte[] pcm = new byte[640];
        for (int i = 0; i < 320; i++) {
            int sample = i % 50 >= 10 ? 0 : (i % 100 < 50 ? level : -level);
            pcm[2 * i] = (byte) sample;
            pcm[2 * i + 1] = (byte) (sample >> 8);
        }
        return pcm;
    }

    @Test public void playbackQueuesConditionedFramesOnceAndResetsAfterPause() throws Exception {
        live.close();
        var pool = new java.util.ArrayDeque<FakeSocket>();
        FakeSocket first = new FakeSocket();
        FakeSocket second = new FakeSocket();
        pool.add(first);
        pool.add(second);
        PlaybackStream playback = new PlaybackStream(() -> live = controlled(pool), ignored -> {});
        for (int i = 0; i < 75; i++) assertEquals(0, capture(playback, pulse(4), i * 20L));
        long now = 1500;
        for (int level : new int[]{48, 100, 210, 240, 200}) {
            assertEquals(0, capture(playback, pulse(level), now));
            now += 20;
        }
        take(renewals).complete(null, 200, "auth_tokens/start");
        live.onMessage(first, READY);
        assertEquals("ready", take(events));
        assertEquals(80, first.received.size());
        for (int i = 0; i < 79; i++) first.received.remove();
        assertEquals(LiveTranslation.audioFrame(pulse(1600)).wire(), take(first.received));

        assertEquals(0, capture(playback, pulse(200), now + PlaybackStream.PAUSE_MS));
        take(renewals).complete(null, 200, "auth_tokens/resume");
        live.onMessage(second, READY);
        assertEquals("ready", take(events));
        assertEquals(LiveTranslation.audioFrame(pulse(200)).wire(), take(second.received));
        playback.close();
    }

    @Test public void playbackPausesResumesAndCancelsEveryTransport() throws Exception {
        live.close();
        var pool = new java.util.ArrayDeque<FakeSocket>();
        var status = new LinkedBlockingQueue<Integer>();
        PlaybackStream playback = new PlaybackStream(() -> live = controlled(pool), status::add);
        byte[] sound = new byte[640];
        sound[2] = 4;
        byte[] quiet = new byte[640];
        byte[] partial = {12, 0};
        assertEquals(0, capture(playback, partial, 0));
        assertEquals(0, capture(playback, null, 12_000));
        for (int t = 12_000; t < 180_000; t += 20) assertEquals(0, capture(playback, quiet, t));
        assertTrue(playback.waiting());
        assertTrue(status.isEmpty());
        assertTrue(renewals.isEmpty());
        for (int cycle = 0; cycle < 4; cycle++) {
            long t = 192_000L + cycle * 90_000L;
            FakeSocket socket = new FakeSocket();
            pool.add(socket);
            assertEquals(0, capture(playback, new byte[2], t - 12_000));
            assertEquals(0, capture(playback, new byte[]{4, 0}, t - 1));
            assertEquals(0, capture(playback, quiet, t));
            assertEquals(R.string.status_connecting, (int) take(status));
            assertEquals(0, capture(playback, quiet, t + 20));
            take(renewals).complete(null, 200, "auth_tokens/start");
            assertTrue(socket.received.isEmpty());
            live.onMessage(socket, READY);
            assertEquals("ready", take(events));
            assertEquals(LiveTranslation.audioFrame(sound).wire(), take(socket.received));
            assertEquals(LiveTranslation.audioFrame(quiet).wire(), take(socket.received));
            assertEquals(0, capture(playback, quiet, t + 11_998));
            assertFalse(socket.reject);
            assertEquals(LiveTranslation.audioFrame(quiet).wire(), take(socket.received));
            assertEquals(0, capture(playback, partial, t + 11_998));
            assertEquals(0, capture(playback, quiet, t + 12_000));
            assertEquals(LiveTranslation.audioFrame(java.util.Arrays.copyOf(partial, 640)).wire(), take(socket.received));
            live.onMessage(socket, AWAY);
            BrokerClient.Result renewing = take(renewals);
            cancelled.set(false);
            assertEquals(0, capture(playback, partial, t + 12_019));
            assertEquals(0, capture(playback, cycle % 2 == 0 ? null : quiet, t + 24_019));
            assertTrue(socket.reject);
            live.onFailure(socket, new java.io.IOException(), null);
            assertTrue(events.isEmpty());
            assertTrue(cancelled.get());
            renewing.complete(null, 200, "auth_tokens/late");
            assertEquals(R.string.status_waiting_audio, (int) take(status));
            assertEquals(0, capture(playback, quiet, t + 70_000));
            assertTrue(socket.received.isEmpty());
            assertTrue(playback.waiting());
            assertTrue(renewals.isEmpty());
        }
        playback.close();
        assertEquals(0, capture(playback, sound, 600_000));
        assertTrue(playback.waiting());
        assertTrue(status.isEmpty());
    }

    @Test public void playbackRetainsLatestUnsentFramesAndFullRecoveryBudget() throws Exception {
        live.close();
        var pool = new java.util.ArrayDeque<FakeSocket>();
        live = controlled(pool);
        for (int cycle = 0; cycle <= 3; cycle++) {
            FakeSocket socket = new FakeSocket();
            pool.add(socket);
            String payload = new String(new char[997]);
            for (int i = 100; i < 300; i++) assertTrue(live.sendPlayback(fakeFrame(payload + i), true));
            take(renewals).complete(null, 200, "auth_tokens/test");
            live.onMessage(socket, READY);
            if (cycle == 0) assertEquals("ready", take(events));
            assertEquals(150, socket.received.size());
            for (int i = 150; i < 300; i++) assertEquals(payload + i, socket.received.remove());
            if (cycle < 3) {
                live.onClosing(socket, 1001, "disconnected");
            } else {
                socket.queued = 40_000;
                for (int i = 100; i < 250; i++) assertTrue(live.sendPlayback(fakeFrame(payload + i), true));
                assertFalse(live.sendPlayback(fakeFrame(payload + 250), true));
                assertEquals(R.string.error_connection, live.sendError());
            }
        }
        assertTrue(events.isEmpty());
        assertTrue(renewals.isEmpty());
    }

    @Test public void playbackDoesNotRearmWhileAnAuthFailureIsInFlight() throws Exception {
        live.close();
        PlaybackStream playback = new PlaybackStream(() -> live = controlled(new java.util.ArrayDeque<>()), ignored -> {});
        byte[] sound = new byte[640];
        sound[1] = 20;
        assertEquals(0, capture(playback, sound, 0));
        take(renewals).complete(null, 401, null);
        assertEquals(R.string.error_sign_in_again, capture(playback, sound, 12_000));
        assertEquals("error:" + R.string.error_sign_in_again, take(events));
        assertTrue(renewals.isEmpty());
        playback.close();
    }

    @Test public void playbackPausePreservesAnUncertainWarmRenewal() throws Exception {
        FakeSocket socket = new FakeSocket();
        startControlled(socket);
        live.onMessage(socket, AWAY);
        take(renewals).complete(null, 503, null);
        assertTrue(live.sendPlayback(fakeFrame("still active"), true));
        assertEquals("still active", take(socket.received));
        assertEquals(R.string.error_broker, live.pausePlayback());
        assertTrue(socket.reject);
        assertTrue(renewals.isEmpty());
    }

    @Test public void playbackCancelsSlowAuthorizationAndOpeningOnStop() throws Exception {
        live.close();
        var pool = new java.util.ArrayDeque<FakeSocket>();
        PlaybackStream playback = new PlaybackStream(() -> live = controlled(pool), ignored -> {});
        byte[] sound = new byte[640];
        sound[1] = 20;
        for (int t = 0; t < 5000; t += 20) assertEquals(0, capture(playback, sound, t));
        BrokerClient.Result first = take(renewals);
        assertEquals(0, capture(playback, null, 17_000));
        assertTrue(cancelled.get());
        first.complete(null, 200, "auth_tokens/late");
        FakeSocket opening = new FakeSocket();
        pool.add(opening);
        assertEquals(0, capture(playback, sound, 18_000));
        take(renewals).complete(null, 200, "auth_tokens/start");
        playback.close();
        assertTrue(opening.reject);
        live.onMessage(opening, READY);
        assertTrue(events.isEmpty());
        assertTrue(opening.received.isEmpty());
        assertTrue(renewals.isEmpty());
    }

    @Test public void backlogDrainsInOrderWithoutDuplicatingEndOnHandoff() throws Exception {
        FakeSocket first = new FakeSocket();
        FakeSocket second = new FakeSocket();
        startControlled(first, second);
        first.queued = 40_000;
        assertTrue(live.send(fakeFrame("one"), true));
        assertTrue(live.send(fakeFrame("two"), true));
        assertTrue(live.send(LiveConnection.END, false));
        assertTrue(first.received.isEmpty());
        first.queued = 0;
        assertEquals("one", take(first.received));
        assertEquals("two", take(first.received));
        assertEquals(LiveConnection.END.wire(), take(first.received));
        live.onMessage(first, AWAY);
        take(renewals).complete(null, 200, "auth_tokens/2");
        live.onMessage(second, READY);
        assertTrue(live.send(fakeFrame("next turn"), true));
        assertEquals("next turn", take(second.received));
        assertTrue(first.received.isEmpty());
        assertTrue(second.received.isEmpty());
    }

    @Test public void zoomOwnsItsWindowsUntilTheWriterActuallyAcceptsThem() throws Exception {
        FakeSocket first = new FakeSocket();
        FakeSocket next = new FakeSocket();
        startControlled(first, next);
        first.queued = 40_000;
        assertFalse(live.send(fakeFrame("expired"), true, true));
        first.queued = 0;
        assertTrue(live.send(fakeFrame("current"), true, true));
        assertEquals("current", first.received.remove());
        first.reject = true;
        assertFalse(live.send(fakeFrame("rejected"), true, true));
        live.onClosing(first, 1000, "closed");
        assertFalse(live.send(fakeFrame("during setup"), true, true));
        take(renewals).complete(null, 200, "auth_tokens/2");
        live.onMessage(next, READY);
        assertTrue(next.received.isEmpty());
        assertTrue(live.send(fakeFrame("retried"), true, true));
        assertEquals("retried", next.received.remove());
        assertTrue(next.received.isEmpty());
    }

    @Test public void stalledZoomEndDoesNotBlockTheNextTurnOnPreparedSocket() throws Exception {
        checkStalledZoomEnd(false);
        checkStalledZoomEnd(true);
    }

    private void checkStalledZoomEnd(boolean readyFirst) throws Exception {
        FakeSocket first = new FakeSocket();
        FakeSocket next = new FakeSocket();
        startControlled(first, next);
        assertTrue(live.send(fakeFrame("one"), true, true));
        first.queued = 40_000;
        if (!readyFirst) assertTrue(live.send(LiveConnection.END, false));
        live.onMessage(first, AWAY);
        take(renewals).complete(null, 200, "auth_tokens/2");
        live.onMessage(next, READY);
        if (readyFirst) assertTrue(live.send(LiveConnection.END, false));
        assertTrue(live.send(fakeFrame("two"), true, true));
        assertEquals("one", first.received.remove());
        assertEquals(LiveConnection.END.wire(), first.received.remove());
        assertTrue(first.received.isEmpty());
        assertEquals("two", next.received.remove());
        assertTrue(next.received.isEmpty());
    }

    @Test public void warmHandoffWaitsForQueuedTurnEvenAfterSilence() throws Exception {
        FakeSocket first = new FakeSocket();
        FakeSocket next = new FakeSocket();
        startControlled(first, next);
        assertTrue(live.send(fakeFrame("prefix"), false));
        assertEquals("prefix", take(first.received));
        first.queued = 40_000;
        assertTrue(live.send(fakeFrame("tail"), false));
        assertTrue(live.send(LiveConnection.END, false));
        live.onMessage(first, AWAY);
        take(renewals).complete(null, 200, "auth_tokens/2");
        live.onMessage(next, READY);
        assertTrue(first.received.isEmpty());
        assertTrue(live.send(fakeFrame("new"), true));
        first.queued = 0;
        assertEquals("tail", take(first.received));
        assertEquals(LiveConnection.END.wire(), take(first.received));
        assertEquals("new", take(next.received));
        assertTrue(first.received.isEmpty());
    }

    @Test public void retiringStandbyNeverTakesOwnership() throws Exception {
        FakeSocket first = new FakeSocket();
        FakeSocket retiring = new FakeSocket();
        FakeSocket next = new FakeSocket();
        startControlled(first, retiring, next);
        assertTrue(live.send(fakeFrame("one"), true));
        live.onMessage(first, AWAY);
        take(renewals).complete(null, 200, "auth_tokens/2");
        live.onMessage(retiring, READY);
        live.onMessage(retiring, AWAY);
        assertTrue(retiring.reject);
        assertTrue(live.send(LiveConnection.END, false));
        take(renewals).complete(null, 200, "auth_tokens/3");
        live.onMessage(next, READY);
        assertTrue(live.send(fakeFrame("two"), true));
        assertEquals("one", take(first.received));
        assertEquals(LiveConnection.END.wire(), take(first.received));
        assertEquals("two", take(next.received));
        assertTrue(retiring.received.isEmpty());
    }

    @Test public void stalledWriterHandsUnsentBacklogToReadyReplacementBeforeOverflow() throws Exception {
        FakeSocket first = new FakeSocket();
        FakeSocket next = new FakeSocket();
        startControlled(first, next);
        assertTrue(live.send(fakeFrame("sent"), true));
        first.queued = 40_000;
        live.onMessage(first, AWAY);
        take(renewals).complete(null, 200, "auth_tokens/next");
        live.onMessage(next, READY);
        String frame = String.join("", java.util.Collections.nCopies(960, "a"));
        for (int i = 0; i < 180; i++) assertTrue(live.send(fakeFrame(frame + i), true));
        assertTrue(live.send(LiveConnection.END, false));
        assertEquals("sent", first.received.remove());
        assertEquals(LiveConnection.END.wire(), first.received.remove());
        for (int i = 0; i < 180; i++) assertEquals(frame + i, next.received.remove());
        assertEquals(LiveConnection.END.wire(), next.received.remove());
        assertTrue(next.received.isEmpty());
    }

    @Test public void idleExpiryRacingFirstFrameIsNotAnAuthRefusal() throws Exception {
        FakeSocket first = new FakeSocket();
        FakeSocket next = new FakeSocket();
        startControlled(first, next);
        first.reject = true;
        assertTrue(live.send(fakeFrame("new input"), true));
        live.onClosing(first, 1008, "Session closed due to client inactivity.");
        take(renewals).complete(null, 200, "auth_tokens/2");
        live.onMessage(next, READY);
        assertEquals("new input", take(next.received));
        live.onClosing(next, 1008, "policy violation");
        assertEquals("error:" + R.string.error_auth, take(events));
        assertTrue(renewals.isEmpty());
    }

    @Test public void intermittentFailedUpgradesHaveOneRecoveryBudget() throws Exception {
        FakeSocket first = new FakeSocket();
        FakeSocket[] attempts = {new FakeSocket(), new FakeSocket(), new FakeSocket()};
        startControlled(first, attempts[0], attempts[1], attempts[2]);
        live.onClosing(first, 1000, "expired");
        assertTrue(live.send(fakeFrame("unsent"), true));
        for (FakeSocket attempt : attempts) {
            take(renewals).complete(null, 200, "auth_tokens/next");
            live.onFailure(attempt, new java.io.IOException(), null);
        }
        assertEquals("error:" + R.string.error_connection, take(events));
        assertTrue(renewals.isEmpty());
    }

    @Test public void rejectedSendPromotesStandbyAndProtocolFailureDoesNotRenew() throws Exception {
        FakeSocket first = new FakeSocket();
        FakeSocket spare = new FakeSocket();
        FakeSocket replacement = new FakeSocket();
        startControlled(first, spare, replacement);
        live.onMessage(first, AWAY);
        take(renewals).complete(null, 200, "auth_tokens/2");
        assertTrue(live.send(fakeFrame("before"), true));
        live.onMessage(spare, READY);
        live.onClosing(spare, 1000, "closed during handoff");
        assertTrue(live.send(fakeFrame("after"), true));
        assertEquals("before", first.received.remove());
        assertEquals("after", first.received.remove());
        live.onMessage(first, AWAY);
        take(renewals).complete(null, 200, "auth_tokens/3");
        assertTrue(live.send(fakeFrame("speech"), true));
        live.onMessage(replacement, READY);
        first.reject = true;
        assertTrue(live.send(fakeFrame("unsent"), true));
        assertTrue(replacement.received.isEmpty());
        live.onClosing(first, 1000, "ended");
        assertEquals("unsent", take(replacement.received));
        live.onClosing(first, 1008, "stale");
        replacement.reject = true;
        assertTrue(live.send(fakeFrame("never retry"), true));
        live.onFailure(replacement, new ProtocolException(), null);
        assertEquals("error:" + R.string.error_protocol, take(events));
        assertNull(renewals.poll(750, TimeUnit.MILLISECONDS));
    }

    private void startObserved(VadObserver observer, FakeSocket... sockets) throws Exception {
        live.close();
        var pool = new java.util.ArrayDeque<>(java.util.Arrays.asList(sockets));
        live = new LiveConnection((request, listener) -> pool.removeFirst(), server.url("/live"),
                "setup", "ru", false, (language, echo, result) -> {
                    renewals.add(result);
                    return () -> cancelled.set(true);
                }, new LiveConnection.Listener() {
                    public void ready() { events.add("ready"); }
                    public void content(JSONObject content) { events.add(content.optString("label")); }
                    public void failed(int error) { events.add("error:" + error); }
                }, observer);
        live.open("auth_tokens/1");
        live.onMessage(sockets[0], READY);
        assertEquals("ready", take(events));
    }

    private static LiveConnection.Frame fakeFrame(String wire) {
        return new LiveConnection.Frame(wire, 0);
    }

    private static LiveConnection.Frame toneAudioFrame(int samples) throws Exception {
        byte[] pcm = new byte[samples * 2];
        for (int i = 0; i < samples; i++) {
            short v = (short) Math.round(Math.sin(2.0 * Math.PI * 1000.0 * i / 16000.0) * 16000.0);
            pcm[i * 2] = (byte) v;
            pcm[i * 2 + 1] = (byte) (v >> 8);
        }
        return LiveTranslation.audioFrame(pcm);
    }

    private static VadDetector.Engine testEnergyEngine() {
        return (input, h, c) -> {
            double sum = 0.0;
            for (int i = VadDetector.CONTEXT_SAMPLES; i < VadDetector.INPUT_SAMPLES; i++) {
                sum += input[i] * input[i];
            }
            return Math.sqrt(sum / VadDetector.WINDOW_SAMPLES) >= 0.05 ? 0.9f : 0.05f;
        };
    }

    @Test public void sourceGapSplitsAnalysisWithoutEndingTheCallOrDuplicatingPcm() throws Exception {
        VadObserver observer = new VadObserver(VadObserver.DIRECTION_INCOMING, 64,
                VadObserver::decodeWireAudio, LiveConnectionTest::testEnergyEngine, ignored -> {}, true);
        FakeSocket socket = new FakeSocket();
        startObserved(observer, socket);
        LiveConnection.Frame first = toneAudioFrame(640);
        LiveConnection.Frame next = toneAudioFrame(896);
        assertTrue(live.send(first, true, true));
        live.sourceGap();
        assertTrue(live.send(next, true, true));
        assertEquals(first.wire(), socket.received.remove());
        assertEquals(next.wire(), socket.received.remove());
        assertTrue(socket.received.isEmpty());
        live.close();
        VadObserver.Snapshot snap = observer.awaitClose(5_000);
        assertNotNull(snap);
        assertEquals(1536, snap.acceptedSamples());
        assertEquals(1024, snap.analysedSamples());
        assertEquals(512, snap.unanalysedSamples());
        assertEquals(1, snap.discontinuities());
    }

    @Test public void vadObserverTracksAcceptedWritesIgnoresRejectedSendsAndStandbyFailures() throws Exception {
        var logs = java.util.Collections.synchronizedList(new java.util.ArrayList<String>());
        VadObserver observer = new VadObserver(VadObserver.DIRECTION_MIC, 64,
                VadObserver::decodeWireAudio, LiveConnectionTest::testEnergyEngine, logs::add, true);
        FakeSocket first = new FakeSocket();
        FakeSocket spare = new FakeSocket();
        FakeSocket next = new FakeSocket();
        startObserved(observer, first, spare, next);

        LiveConnection.Frame speech = toneAudioFrame(512);
        assertTrue(live.send(speech, true, true));
        assertEquals(speech.wire(), first.received.remove());

        // Rejected caller-buffered send must not be observed.
        first.queued = 40_000;
        assertFalse(live.send(speech, true, true));
        first.queued = 0;

        // Standby creation and standby failure must not reset the active observer sequence.
        live.onMessage(first, AWAY);
        take(renewals).complete(null, 200, "auth_tokens/2");
        live.onMessage(spare, READY);
        live.onClosing(spare, 1000, "standby failed");

        assertTrue(live.send(speech, true, true));
        assertEquals(speech.wire(), first.received.remove());

        // Failed active write is queued for retry, not observed until accepted by replacement.
        first.reject = true;
        assertTrue(live.send(speech, true));
        assertTrue(first.received.isEmpty());
        live.onClosing(first, 1000, "active lost");
        take(renewals).complete(null, 200, "auth_tokens/3");
        live.onMessage(next, READY);
        assertEquals(speech.wire(), take(next.received));

        live.close();
        VadObserver.Snapshot snap = observer.awaitClose(5_000);
        assertNotNull(snap);
        assertFalse(snap.failed());
        assertEquals(3 * 512L, snap.acceptedSamples());
        assertEquals(3 * 512L, snap.analysedSamples());
        assertEquals(1, snap.discontinuities());
        assertEquals(2, snap.openings());
        assertEquals(java.util.Arrays.asList(
                new VadDetector.Range(0, 0L, 1024L),
                new VadDetector.Range(1, 0L, 512L)), snap.ranges());
        assertEquals(1, logs.size());
    }

    @Test public void vadObserverResetsOnPreparedPendingEndBypassAndCountsActiveTranscriptsOnce() throws Exception {
        checkVadPreparedEndBypass(false);
        checkVadPreparedEndBypass(true);
    }

    private void checkVadPreparedEndBypass(boolean readyFirst) throws Exception {
        var logs = java.util.Collections.synchronizedList(new java.util.ArrayList<String>());
        VadObserver observer = new VadObserver(VadObserver.DIRECTION_INCOMING, 64,
                VadObserver::decodeWireAudio, LiveConnectionTest::testEnergyEngine, logs::add, true);
        FakeSocket first = new FakeSocket();
        FakeSocket next = new FakeSocket();
        startObserved(observer, first, next);

        LiveConnection.Frame speech = toneAudioFrame(512);
        assertTrue(live.send(speech, true, true));
        assertEquals(speech.wire(), first.received.remove());

        // Stall writer so END queues and promote() sends END directly on draining, bypassing write().
        first.queued = 40_000;
        if (!readyFirst) assertTrue(live.send(LiveConnection.END, false));
        live.onMessage(first, AWAY);
        take(renewals).complete(null, 200, "auth_tokens/2");
        // Transcript on opening standby must be ignored.
        live.onMessage(next, "{\"serverContent\":{\"inputTranscription\":{\"text\":\"standby\"}}}");
        live.onMessage(next, READY);
        if (readyFirst) assertTrue(live.send(LiveConnection.END, false));
        assertEquals(LiveConnection.END.wire(), first.received.remove());

        // Late transcript on draining old socket must not count against the reset active sequence.
        live.onMessage(first, "{\"serverContent\":{\"label\":\"old\",\"modelTurn\":{},\"inputTranscription\":{\"text\":\"late-old\"}}}");
        assertEquals("old", take(events));
        // Language-only and blank transcripts must not count.
        live.onMessage(next, "{\"serverContent\":{\"label\":\"lang\",\"inputTranscription\":{\"languageCode\":\"en\"}}}");
        live.onMessage(next, "{\"serverContent\":{\"label\":\"blank\",\"inputTranscription\":{\"text\":\"   \"}}}");
        // The marker after END counts, but has no scored window on the new socket.
        live.onMessage(next, "{\"serverContent\":{\"label\":\"ghost\",\"inputTranscription\":{\"text\":\"ghost\"}}}");

        assertEquals("lang", take(events));
        assertEquals("blank", take(events));
        assertEquals("ghost", take(events));
        // Next speech frame starts sequence 1; staged overlap reply with transcript must count only once.
        assertTrue(live.send(speech, true, true));
        assertEquals(speech.wire(), next.received.remove());
        live.onMessage(next, "{\"serverContent\":{\"label\":\"staged\",\"modelTurn\":{},\"inputTranscription\":{\"text\":\"hello\"}}}");
        live.onMessage(first, "{\"serverContent\":{\"label\":\"done\",\"turnComplete\":true}}");
        assertEquals("done", take(events));
        assertEquals("staged", take(events));

        live.close();
        VadObserver.Snapshot snap = observer.awaitClose(5_000);
        assertNotNull(snap);
        assertFalse(snap.failed());
        assertEquals(VadObserver.DIRECTION_INCOMING, snap.direction());
        assertEquals(2 * 512L, snap.acceptedSamples());
        assertEquals(2 * 512L, snap.analysedSamples());
        assertEquals(1, snap.discontinuities());
        assertEquals(2, snap.openings());
        assertEquals(2, snap.transcriptEvents());
        assertEquals(0, snap.inactiveTranscriptEvents());
        assertEquals(java.util.Arrays.asList(
                new VadDetector.Range(0, 0L, 512L),
                new VadDetector.Range(1, 0L, 512L)), snap.ranges());
        assertEquals(1, logs.size());
        String logLine = logs.get(0);
        assertFalse(logLine.contains("standby"));
        assertFalse(logLine.contains("late-old"));
        assertFalse(logLine.contains("ghost"));
        assertFalse(logLine.contains("hello"));
        events.clear();
    }
}
