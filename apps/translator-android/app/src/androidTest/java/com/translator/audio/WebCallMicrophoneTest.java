package com.translator.audio;

import android.app.Activity;
import android.app.Instrumentation;
import android.content.Intent;
import android.net.Uri;
import android.os.Build;
import android.view.View;
import android.webkit.WebResourceRequest;
import android.webkit.WebResourceResponse;
import android.webkit.WebView;
import android.webkit.WebViewClient;

import androidx.test.platform.app.InstrumentationRegistry;

import org.junit.BeforeClass;
import org.junit.Test;

import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.TimeUnit;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertTrue;

public final class WebCallMicrophoneTest implements WebCallMicrophone.Controls {
    private final Instrumentation instrumentation = InstrumentationRegistry.getInstrumentation();
    private final BlockingQueue<Integer> states = new LinkedBlockingQueue<>();
    private final BlockingQueue<Boolean> tracks = new LinkedBlockingQueue<>();
    private final BlockingQueue<byte[]> frames = new LinkedBlockingQueue<>(40);
    private final BlockingQueue<int[]> receivers = new LinkedBlockingQueue<>();
    private final BlockingQueue<Boolean> idle = new LinkedBlockingQueue<>();
    private WebCallMicrophone microphone;
    private WebView web;

    @BeforeClass public static void useTestProfile() {
        if (Build.VERSION.SDK_INT >= 28) WebView.setDataDirectorySuffix("offline-call-test");
    }

    @Test
    public void restrictsEachBridgeToTheSelectedSiteAndMeeting() {
        for (CallSite site : CallSite.values()) {
            String page = page(site);
            assertTrue(site.allows(Uri.parse(page + "#chat"), page));
            for (CallSite other : CallSite.values()) {
                if (site != other) assertFalse(site.allows(Uri.parse(page(other)), page));
            }
            for (String replacement : new String[]{"http://site.invalid", site.origin + ".example",
                    site.origin + ":9000", site.origin + "@example.com", site.origin.replace("https:", "http:")}) {
                assertFalse(site.allows(Uri.parse(page.replace(site.origin, replacement)), page));
            }
        }
        assertFalse(CallSite.MEET.allows(Uri.parse("https://meet.google.com/xyz-abcd-xyz"), page(CallSite.MEET)));
        assertFalse(CallSite.ZOOM.allows(Uri.parse("https://app.zoom.us/wc/111111111/join"), page(CallSite.ZOOM)));
        for (String url : new String[]{"https://web.telegram.org.evil.example/k/", "http://web.telegram.org/k/",
                "https://web.telegram.org/k/../a/", "https://web.telegram.org/k/%2e%2e/a/",
                "https://example.com/k/", "https://web.telegram.org/a/", "https://web.telegram.org:9000/k/"}) {
            assertFalse(url, CallSite.TELEGRAM.allows(Uri.parse(url), page(CallSite.TELEGRAM)));
        }
    }

    private static String page(CallSite site) {
        return site.joinUrl(site == CallSite.MEET ? "abc-defg-hij" : "123456789");
    }

    @Test
    public void rebuildsOnlyKnownInvitesWithoutTrackingOrRedirects() {
        assertEquals("https://meet.google.com/abc-defg-hij", CallSite.MEET.joinUrl(" ABCDEFGHIJ "));
        assertEquals(page(CallSite.MEET), CallSite.MEET.joinUrl("https://meet.google.com/abc-defg-hij?authuser=2"));
        assertEquals(page(CallSite.MEET), CallSite.MEET.joinUrl("meet.google.com/abc-defg-hij/"));
        assertEquals("https://app.zoom.us/wc/123456789/join", CallSite.ZOOM.joinUrl("123 456 789"));
        assertEquals(page(CallSite.ZOOM), CallSite.ZOOM.joinUrl("us02web.zoom.us/j/123456789"));
        assertEquals(page(CallSite.ZOOM), CallSite.ZOOM.joinUrl("https://zoom.us/wc/join/123456789"));
        assertEquals(page(CallSite.ZOOM), CallSite.ZOOM.joinUrl(page(CallSite.ZOOM)));
        for (String scheme : new String[]{"", "https://"}) {
            assertEquals("https://app.zoom.us/wc/12345678901/join?pwd=x%2By", CallSite.ZOOM.joinUrl(
                    scheme + "us02web.zoom.us/j/12345678901?pwd=x%2By&redirect=https://example.com"));
            assertEquals(page(CallSite.ZOOM), CallSite.ZOOM.joinUrl(scheme + "zoom.us:443/j/123456789"));
            assertEquals(page(CallSite.MEET), CallSite.MEET.joinUrl(scheme + "meet.google.com/abc-defg-hij?t=01:00"));
            assertNull(CallSite.ZOOM.joinUrl(scheme + "zoom.us:8000/j/123456789"));
        }
        for (String input : new String[]{"", "abc-defg-hi", "12345678", "https://zoom.us.invalid/j/123456789",
                "meet.google.com.invalid/abc-defg-hij", "zoom.us@bad.example/j/123456789",
                "http://zoom.us/j/123456789", "https://meet.google.com.invalid/abc-defg-hij",
                "https://zoom.us@bad.example/j/123456789", "https://user@meet.google.com/abc-defg-hij",
                "https://zoom.us:8000/j/123456789", "intent://zoom.us/j/123456789"}) {
            assertNull(input, CallSite.MEET.joinUrl(input));
            assertNull(input, CallSite.ZOOM.joinUrl(input));
        }
    }

    @Test
    public void webViewBlocksAnExternalPageOnFirstLoadAndRetry() throws Exception {
        Activity main = instrumentation.startActivitySync(new Intent(instrumentation.getTargetContext(),
                MainActivity.class).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK));
        Activity call = instrumentation.startActivitySync(WebCallActivity.intent(main, CallSite.MEET,
                "https://outside.invalid/", VoiceMode.NATIVE, false, "en")
                .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK));
        try {
            for (int attempt = 0; attempt < 2; attempt++) {
                var matches = new ArrayList<View>();
                for (int i = 0; i < 40 && matches.isEmpty(); i++) {
                    Thread.sleep(100);
                    instrumentation.runOnMainSync(() -> call.getWindow().getDecorView()
                            .findViewsWithText(matches, "Retry", View.FIND_VIEWS_WITH_TEXT));
                }
                assertEquals(1, matches.size());
                View retry = matches.get(0);
                boolean firstAttempt = attempt == 0;
                instrumentation.runOnMainSync(() -> {
                    assertTrue(retry.isShown());
                    var banner = (android.view.ViewGroup) retry.getParent();
                    String status = ((android.widget.TextView) banner.getChildAt(0)).getText().toString();
                    assertTrue(status, status.contains("was blocked"));
                    if (firstAttempt) {
                        assertTrue(retry.performClick());
                        assertFalse(retry.isShown());
                    }
                });
            }
        } finally {
            instrumentation.runOnMainSync(call::finish);
            instrumentation.runOnMainSync(main::finish);
        }
    }

    @Test
    public void webViewSendsAudioAcrossPeerConnectionAndReleasesOnMuteAndStop() throws Exception {
        Activity activity = instrumentation.startActivitySync(new Intent(instrumentation.getTargetContext(),
                MainActivity.class).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK));
        try {
            for (CallSite site : CallSite.values()) checkAudio(activity, site);
        } finally {
            instrumentation.runOnMainSync(activity::finish);
        }
    }

    private void checkAudio(Activity activity, CallSite site) throws Exception {
        tracks.clear();
        frames.clear();
        try {
            instrumentation.runOnMainSync(() -> {
                web = new WebView(activity);
                activity.setContentView(web);
                web.getSettings().setJavaScriptEnabled(true);
                web.getSettings().setMediaPlaybackRequiresUserGesture(false);
                web.getSettings().setBlockNetworkLoads(true);
                microphone = new WebCallMicrophone(activity, this, "en", false, VoiceMode.NATIVE, site, page(site));
                microphone.setTranslate(false);
                try {
                    microphone.install(web);
                } catch (IOException e) {
                    throw new AssertionError(e);
                }
                web.setWebViewClient(new WebViewClient() {
                    @Override
                    public WebResourceResponse shouldInterceptRequest(WebView view, WebResourceRequest request) {
                        return new WebResourceResponse("text/html", "UTF-8", new ByteArrayInputStream(
                                "<!doctype html><title>Offline call</title>".getBytes(StandardCharsets.UTF_8)));
                    }
                });
                web.loadUrl(page(site));
            });
            expect(site.instructions);
            evaluate("""
                    window.result = "waiting";
                    (async () => {
                        const devices = navigator.mediaDevices;
                        if ((await devices.enumerateDevices()).some(d => d.kind === 'videoinput'))
                            throw new Error("Camera advertised");
                        for (const audio of [false, true]) {
                            const error = await devices.getUserMedia({audio, video: true}).then(
                                () => "unexpected camera", e => e.name);
                            if (error !== "NotFoundError") throw new Error(error);
                        }
                        const stream = await devices.getUserMedia({audio: true});
                        if (stream.getVideoTracks().length) throw new Error("Unexpected camera track");
                        window.track = stream.getAudioTracks()[0];
                        const local = window.local = new RTCPeerConnection({iceServers: []});
                        const remote = new RTCPeerConnection({iceServers: []});
                        const audio = new AudioContext();
                        await audio.resume();
                        const analyser = audio.createAnalyser();
                        analyser.fftSize = 4096;
                        analyser.smoothingTimeConstant = 0;
                        const silence = audio.createGain();
                        silence.gain.value = 0;
                        analyser.connect(silence).connect(audio.destination);
                        remote.ontrack = event => {
                            window.receivedTrack = event.track;
                            const received = new MediaStream([event.track]);
                            const player = window.player = new Audio();
                            player.volume = 0;
                            player.srcObject = received;
                            player.play();
                            audio.createMediaStreamSource(received).connect(analyser);
                        };
                        window.peak = () => {
                            const bins = new Float32Array(analyser.frequencyBinCount);
                            analyser.getFloatFrequencyData(bins);
                            const max = Math.max(...bins);
                            return max < -65 ? 0 : Math.round(bins.indexOf(max)*audio.sampleRate/analyser.fftSize);
                        };
                        window.tone = (mode, hz, rate) => {
                            const send = data => translatorMicrophone.onmessage({data});
                            send(mode);
                            const samples = new Int16Array(rate*2);
                            for (let i=0; i<samples.length; ++i) samples[i] = 11000*Math.sin(2*Math.PI*hz*i/rate);
                            send(samples.buffer);
                        };
                        for (const [a, b] of [[local, remote], [remote, local]]) {
                            a.onicecandidate = ({candidate}) => { if (candidate) b.addIceCandidate(candidate); };
                        }
                        window.negotiate = async () => {
                            await local.setLocalDescription(await local.createOffer());
                            await remote.setRemoteDescription(local.localDescription);
                            await remote.setLocalDescription(await remote.createAnswer());
                            await local.setRemoteDescription(remote.localDescription);
                        };
                        local.addTrack(track, stream);
                        await negotiate();
                        window.remote = remote;
                        for (let i = 0; i < 60; i++) {
                            const stats = [...(await remote.getStats()).values()];
                            if (stats.some(s => s.type === "inbound-rtp" && s.packetsReceived > 4)) {
                                window.result = "received";
                                return;
                            }
                            await new Promise(resolve => setTimeout(resolve, 100));
                        }
                        window.result = "no packets";
                    })().catch(error => window.result = error.name);
                    """);
            // A permission result delivered while hidden may resolve the track but must not capture.
            expect(R.string.web_call_paused);
            instrumentation.runOnMainSync(() -> {
                assertTrue(microphone.canResume());
                microphone.approve(true);
            });
            expect(R.string.web_call_original);
            // Editing translation settings while sending the original must not interrupt
            // that microphone or change which service receives it.
            instrumentation.runOnMainSync(() -> {
                for (String language : MainActivity.LANGUAGE_CODES) {
                    for (boolean repeat : new boolean[]{true, false}) {
                        microphone.setTarget(language, VoiceMode.NATIVE, repeat);
                    }
                }
                microphone.setTarget("en", VoiceMode.NATIVE, false);
            });
            assertNull(states.poll(100, TimeUnit.MILLISECONDS));
            String result = null;
            for (int i = 0; i < 80; i++) {
                result = evaluate("window.result");
                if (!"\"waiting\"".equals(result)) break;
                Thread.sleep(100);
            }
            assertEquals("\"received\"", result);
            assertEquals(Boolean.TRUE, tracks.poll(2, TimeUnit.SECONDS));
            evaluate("translatorMicrophone.postMessage(new ArrayBuffer(1024))");
            assertNull(frames.poll(80, TimeUnit.MILLISECONDS));
            instrumentation.runOnMainSync(() -> {
                microphone.setTranslate(true);
                microphone.setTranslate(false);
            });
            expect(R.string.web_call_original);
            evaluate("track.enabled = false");
            expect(R.string.web_call_muted);
            evaluate("track.enabled = true");
            expect(R.string.web_call_original);
            instrumentation.runOnMainSync(() -> microphone.pause(R.string.web_call_paused));
            expect(R.string.web_call_paused);
            evaluate("track.enabled = false; track.enabled = true");
            instrumentation.runOnMainSync(() -> {
                for (int repeat = 0; repeat < 3; repeat++) {
                    microphone.pause(R.string.web_call_paused);
                    microphone.approve(false);
                    microphone.setTranslate(true);
                    microphone.setTranslate(false);
                    assertTrue(microphone.canResume());
                }
            });
            assertEquals("\"live\"", evaluate("track.readyState"));
            // Drive the renderer with known PCM while native capture is paused. No audio leaves the device.
            evaluate("tone('original', 440, 16000)");
            expectFrequency(440);
            evaluate("tone('translated', 990, 24000)");
            expectFrequency(990);
            evaluate("translatorMicrophone.onmessage({data:'clear'})");
            expectFrequency(0);
            // A zero original level mutes local playback but still feeds the speaker translator.
            if (site == CallSite.WHATSAPP) {
                // Observe the per-receiver volume before the master gain, which stays at zero.
                evaluate("""
                        const connect = MediaStreamAudioSourceNode.prototype.connect;
                        MediaStreamAudioSourceNode.prototype.connect = function(node) {
                            if (node instanceof GainNode) window.playerLevel = node.gain;
                            return connect.apply(this, arguments);
                        };
                        player.volume = 0.4;
                        """);
            }
            instrumentation.runOnMainSync(() -> microphone.listen(0));
            if (site == CallSite.WHATSAPP) {
                expectPlayerLevel(40);
                evaluate("player.muted = true");
                expectPlayerLevel(0);
                evaluate("player.muted = false");
                expectPlayerLevel(40);
                evaluate("player.srcObject.removeTrack(receivedTrack)");
                expectPlayerLevel(0);
                evaluate("player.srcObject.addTrack(receivedTrack); player.play()");
                expectPlayerLevel(40);
                evaluate("player.pause()");
                expectPlayerLevel(0);
                evaluate("player.volume = 0; player.play()");
            }
            evaluate("tone('translated', 720, 24000)");
            expectRemoteTone(720);
            assertEquals("false", evaluate("Object.getOwnPropertyDescriptor(MediaStreamTrack.prototype, 'enabled').get.call(receivedTrack)"));
            expectFrequency(0);
            instrumentation.runOnMainSync(() -> microphone.listen(70));
            frames.clear();
            expectRemoteTone(720);
            instrumentation.runOnMainSync(() -> microphone.listen(-1));
            expectFrequency(720);
            evaluate("translatorMicrophone.onmessage({data:'clear'})");
            frames.clear();
            assertNull(frames.poll(130, TimeUnit.MILLISECONDS));
            if (site == CallSite.ZOOM) {
                instrumentation.runOnMainSync(() -> microphone.listen(0));
                evaluate("""
                        window.connection = value => {
                            Object.defineProperty(remote, 'connectionState', {configurable:true, value});
                            remote.dispatchEvent(new Event('connectionstatechange'));
                        };
                        connection('failed');
                        """);
                assertEquals(Boolean.FALSE, tracks.poll(2, TimeUnit.SECONDS));
                evaluate("connection('connected')");
                assertEquals(Boolean.TRUE, tracks.poll(2, TimeUnit.SECONDS));
                frames.clear();
                assertNull(frames.poll(150, TimeUnit.MILLISECONDS));
                instrumentation.runOnMainSync(() -> microphone.listen(0));
                assertEquals(LiveTranslation.REMOTE_FRAME_BYTES, frames.poll(2, TimeUnit.SECONDS).length);
                // Remove the last sender without closing the peer or ending its receiver track.
                evaluate("local.removeTrack(local.getSenders()[0]); negotiate()");
                assertEquals(Boolean.FALSE, tracks.poll(2, TimeUnit.SECONDS));
                evaluate("local.addTrack(track); negotiate()");
                assertEquals(Boolean.TRUE, tracks.poll(2, TimeUnit.SECONDS));
                frames.clear();
                assertNull(frames.poll(150, TimeUnit.MILLISECONDS));
                checkIndependentReceivers();
            }
            if (site == CallSite.MEET) {
                // Silence with packets is a valid call. A frozen receiver must release the graph.
                evaluate("""
                        const receiver = remote.getReceivers()[0];
                        const stats = receiver.getStats.bind(receiver);
                        window.reports = 0;
                        receiver.getStats = async () => {
                            const report = await stats();
                            if (!window.frozen) window.latest = report;
                            window.reports++;
                            return window.latest;
                        };
                        """);
                instrumentation.runOnMainSync(() -> microphone.listen(0));
                for (int i = 0; i < 40 && Integer.parseInt(evaluate("reports")) < 2; i++) Thread.sleep(150);
                assertTrue(Integer.parseInt(evaluate("reports")) >= 2);
                assertTrue(states.isEmpty());
                evaluate("window.frozen=true");
                assertEquals(Integer.valueOf(R.string.web_call_remote_error), states.poll(17, TimeUnit.SECONDS));
                assertEquals("true", evaluate("Object.getOwnPropertyDescriptor(MediaStreamTrack.prototype, 'enabled').get.call(receivedTrack)"));
            }
            instrumentation.runOnMainSync(() -> microphone.approve(true));
            expect(R.string.web_call_original);
            evaluate("track.stop()");
            expect(site.instructions);
            assertEquals("\"ended\"", evaluate("track.readyState"));
            // Zoom closes the device check before requesting a fresh stream for the meeting.
            evaluate("navigator.mediaDevices.getUserMedia({audio:true}).then(s => s.getTracks()[0].stop())");
            expect(R.string.web_call_paused);
            expect(site.instructions);
            evaluate("remote.close()");
            assertEquals(Boolean.FALSE, tracks.poll(2, TimeUnit.SECONDS));
        } finally {
            instrumentation.runOnMainSync(() -> {
                microphone.disconnect();
                ((android.view.ViewGroup) web.getParent()).removeView(web);
                web.destroy();
            });
        }
    }

    private void expectPlayerLevel(int expected) throws InterruptedException {
        String level = null;
        for (int i = 0; i < 20; i++) {
            level = evaluate("Math.round(window.playerLevel?.value * 100)");
            if (Integer.toString(expected).equals(level)) return;
            Thread.sleep(60);
        }
        assertEquals(Integer.toString(expected), level);
    }

    private void checkIndependentReceivers() throws Exception {
        evaluate("""
                window.synth = new AudioContext();
                synth.resume();
                window.extra = hz => {
                    const osc = synth.createOscillator();
                    osc.frequency.value = hz;
                    const destination = synth.createMediaStreamDestination();
                    osc.connect(destination);
                    osc.start();
                    return local.addTrack(destination.stream.getAudioTracks()[0]);
                };
                window.second = extra(420);
                window.third = extra(1050);
                negotiate();
                """);
        instrumentation.runOnMainSync(() -> microphone.listen(0, true));
        int first = receiverFor(420, 0);
        int second = receiverFor(1050, 0);
        assertTrue("Receiver IDs " + first + " and " + second, first > 0 && second > 0 && first != second);
        receiverFor(420, first);
        receiverFor(1050, second);
        evaluate("translatorMicrophone.postMessage('receiver-idle:0'); translatorMicrophone.postMessage('receiver-idle:1')");
        assertEquals(Boolean.TRUE, idle.poll(2, TimeUnit.SECONDS));
        assertNull(idle.poll(100, TimeUnit.MILLISECONDS));
        android.os.Bundle result = new android.os.Bundle();
        result.putInt("track420", first);
        result.putInt("track1050", second);
        instrumentation.sendStatus(2, result);
        assertTrue(frames.isEmpty());
        evaluate("local.removeTrack(second); negotiate()");
        assertEquals(first, receiverFor(-1, first));
        assertEquals(second, receiverFor(1050, second));
        evaluate("extra(420); extra(620); negotiate()");
        assertEquals(Integer.valueOf(R.string.web_call_tracks_limit), states.poll(4, TimeUnit.SECONDS));
        assertTrue(frames.isEmpty());
    }

    private int receiverFor(int hz, int id) throws InterruptedException {
        long end = System.nanoTime() + TimeUnit.SECONDS.toNanos(5);
        var consecutive = new java.util.HashMap<Integer, Integer>();
        while (System.nanoTime() < end) {
            int[] signal = receivers.poll(1, TimeUnit.SECONDS);
            if (signal == null || id != 0 && id != signal[0]) continue;
            if (hz < 0) {
                if (signal[1] == -1) return signal[0];
                continue;
            }
            // A partially filled first 32 ms block undercounts crossings on a high tone.
            if (Math.abs(signal[1] - hz) >= 50) consecutive.remove(signal[0]);
            else if (consecutive.merge(signal[0], 1, Integer::sum) >= 5) return signal[0];
        }
        throw new AssertionError("Missing receiver " + id + " at " + hz + ", matches " + consecutive);
    }

    private static int frequency(byte[] pcm) {
        if (pcm.length == 0) return -1;
        int crossings = 0;
        boolean negative = false;
        for (int i = 1; i < pcm.length; i += 2) {
            if (pcm[i] < -2) negative = true;
            if (negative && pcm[i] > 2) {
                crossings++;
                negative = false;
            }
        }
        return crossings * 16000 / 512;
    }

    private void expectRemoteTone(int hz) throws Exception {
        for (int attempt = 0; attempt < 36; attempt++) {
            byte[] pcm = frames.poll(1, TimeUnit.SECONDS);
            if (pcm == null) break;
            assertEquals(LiveTranslation.REMOTE_FRAME_BYTES, pcm.length);
            if (Math.abs(frequency(pcm) - hz) < 50) return;
        }
        throw new AssertionError("Missing remote tone " + hz);
    }

    private void expectFrequency(int hz) throws InterruptedException {
        int actual = -1;
        for (int i = 0; i < 20; i++) {
            Thread.sleep(80);
            actual = Integer.parseInt(evaluate("peak()"));
            if (Math.abs(actual - hz) < 15) return;
        }
        assertEquals("Remote audio frequency", hz, actual);
    }

    private String evaluate(String script) throws InterruptedException {
        BlockingQueue<String> result = new LinkedBlockingQueue<>();
        instrumentation.runOnMainSync(() -> web.evaluateJavascript(script, result::add));
        return result.poll(3, TimeUnit.SECONDS);
    }

    private void expect(int expected) throws InterruptedException {
        assertEquals(Integer.valueOf(expected), states.poll(8, TimeUnit.SECONDS));
    }

    @Override public void requestMicrophone() {
        microphone.approve(true, false);
    }

    @Override public void onRemoteTrack(boolean present) {
        tracks.add(present);
    }

    @Override public void onRemoteAudio(byte[] pcm) {
        frames.offer(pcm);
    }

    @Override public void onReceiverAudio(int id, byte[] pcm) {
        receivers.offer(new int[]{id, frequency(pcm)});
    }

    @Override public void onReceiverIdle() {
        idle.offer(true);
    }

    @Override public void onReceiverLimit() {
        states.add(R.string.web_call_tracks_limit);
    }

    @Override public void onRemoteError() {
        states.add(R.string.web_call_remote_error);
    }

    @Override public void onState(int message, boolean connected) {
        states.add(message);
    }
}
