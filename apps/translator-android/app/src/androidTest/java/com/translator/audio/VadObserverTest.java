package com.translator.audio;

import android.app.Instrumentation;
import android.os.Bundle;

import androidx.test.platform.app.InstrumentationRegistry;

import com.k2fsa.sherpa.onnx.WaveData;
import com.k2fsa.sherpa.onnx.WaveReader;

import org.junit.Test;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.regex.Pattern;

import static org.junit.Assert.*;

public class VadObserverTest {
    private static final Pattern LOG_PATTERN = Pattern.compile(
            "^direction=(mic|incoming)"
                    + " accepted_samples=\\d+"
                    + " analysed_samples=\\d+"
                    + " projected_samples=\\d+"
                    + " unanalysed_samples=\\d+"
                    + " dropped_frames=\\d+"
                    + " openings=\\d+"
                    + " discontinuities=\\d+"
                    + " transcript_events=\\d+"
                    + " inactive_transcript_events=\\d+"
                    + " max_infer_us=\\d+"
                    + " failed=(true|false)$");

    private static byte[] readSamplePcm(Instrumentation test, String assetName) {
        WaveData wave = WaveReader.Companion.readWave(test.getContext().getAssets(), assetName);
        assertEquals(VadDetector.SAMPLE_RATE, wave.getSampleRate());
        float[] samples = wave.getSamples();
        ByteBuffer pcm = ByteBuffer.allocate(samples.length * 2).order(ByteOrder.LITTLE_ENDIAN);
        for (float sample : samples) {
            int value = Math.max(Short.MIN_VALUE, Math.min(Short.MAX_VALUE, Math.round(sample * 32768.0f)));
            pcm.putShort((short) value);
        }
        return pcm.array();
    }

    private static byte[] concat(byte[]... parts) {
        int total = 0;
        for (byte[] part : parts) total += part.length;
        byte[] out = new byte[total];
        int pos = 0;
        for (byte[] part : parts) {
            System.arraycopy(part, 0, out, pos, part.length);
            pos += part.length;
        }
        return out;
    }

    private static VadObserver.Snapshot runRealOrt(byte[] pcm, int chunkSamples, String direction, List<String> logs)
            throws Exception {
        VadObserver observer = new VadObserver(
                direction,
                1024,
                VadObserver::decodeWireAudio,
                VadObserver::openOrtEngine,
                logs::add,
                true);
        int chunkBytes = chunkSamples * 2;
        for (int offset = 0; offset < pcm.length; offset += chunkBytes) {
            byte[] slice = Arrays.copyOfRange(pcm, offset, Math.min(pcm.length, offset + chunkBytes));
            observer.onFrame(LiveTranslation.audioFrame(slice));
        }
        observer.close();
        VadObserver.Snapshot snap = observer.awaitClose(15_000);
        assertNotNull(snap);
        return snap;
    }

    @Test
    public void packagedModelLoadsViaClassloaderAndVerifiesSha256() throws Exception {
        byte[] model = VadObserver.loadModelBytes();
        assertTrue(model.length > 100_000);
        assertTrue(VadDetector.verifySha256(model, VadDetector.MODEL_SHA256));

        byte[] tampered = model.clone();
        tampered[tampered.length / 2] ^= 1;
        assertFalse(VadDetector.verifySha256(tampered, VadDetector.MODEL_SHA256));
        assertThrows(IllegalStateException.class, () -> VadObserver.createOrtEngine(tampered));
    }

    @Test
    public void realOrtDetectsZoomAssetSpeechAndSilenceAcrossPartitions() throws Exception {
        Instrumentation test = InstrumentationRegistry.getInstrumentation();
        byte[] speech = readSamplePcm(test, "fangjun-sr-1.wav");
        byte[] leadSilence = new byte[VadDetector.SAMPLE_RATE * 2]; // 1 s silence
        byte[] trailSilence = new byte[VadDetector.SAMPLE_RATE * 2 * 4]; // 4 s silence
        byte[] stream = concat(leadSilence, speech, trailSilence);

        List<String> logs320 = Collections.synchronizedList(new ArrayList<>());
        List<String> logs512 = Collections.synchronizedList(new ArrayList<>());
        VadObserver.Snapshot by320 = runRealOrt(stream, 320, VadObserver.DIRECTION_MIC, logs320);
        VadObserver.Snapshot by512 = runRealOrt(stream, 512, VadObserver.DIRECTION_MIC, logs512);

        assertFalse(by320.failed());
        assertFalse(by512.failed());
        assertEquals(0, by320.droppedFrames());
        assertEquals(0, by512.droppedFrames());
        assertTrue("Expected speech detection on Zoom sample", by320.openings() >= 1);
        assertTrue(by320.projectedSamples() > 0 && by320.projectedSamples() <= by320.acceptedSamples());
        assertTrue(by320.maxInferNanos() > 0);
        assertEquals(by320.acceptedSamples(), by512.acceptedSamples());
        assertEquals(by320.analysedSamples(), by512.analysedSamples());
        assertEquals(by320.projectedSamples(), by512.projectedSamples());
        assertEquals(by320.openings(), by512.openings());
        assertEquals(by320.ranges(), by512.ranges());
        assertEquals(1, logs320.size());
        assertTrue("Log format mismatch: " + logs320.get(0), LOG_PATTERN.matcher(logs320.get(0)).matches());

        // Pure silence produces zero openings and zero projected samples.
        List<String> silenceLogs = Collections.synchronizedList(new ArrayList<>());
        VadObserver.Snapshot silence = runRealOrt(new byte[VadDetector.SAMPLE_RATE * 2 * 2], 320,
                VadObserver.DIRECTION_INCOMING, silenceLogs);
        assertFalse(silence.failed());
        assertEquals(0, silence.openings());
        assertEquals(0, silence.projectedSamples());
        assertTrue(silence.analysedSamples() > 0);
        assertEquals(1, silenceLogs.size());
        assertTrue(LOG_PATTERN.matcher(silenceLogs.get(0)).matches());

        Bundle metrics = new Bundle();
        metrics.putLong("maxInferUs", by320.maxInferNanos() / 1_000L);
        metrics.putLong("projectedSamples", by320.projectedSamples());
        metrics.putLong("acceptedSamples", by320.acceptedSamples());
        test.sendStatus(2, metrics);
    }

    @Test
    public void twoSimultaneousRealOrtObserversStayIsolatedInFullDuplex() throws Exception {
        Instrumentation test = InstrumentationRegistry.getInstrumentation();
        byte[] speech = readSamplePcm(test, "leijun-sr-1.wav");
        byte[] silence = new byte[speech.length];

        List<String> micLogs = Collections.synchronizedList(new ArrayList<>());
        List<String> inLogs = Collections.synchronizedList(new ArrayList<>());
        VadObserver mic = new VadObserver(VadObserver.DIRECTION_MIC, 1024,
                VadObserver::decodeWireAudio, VadObserver::openOrtEngine, micLogs::add, true);
        VadObserver incoming = new VadObserver(VadObserver.DIRECTION_INCOMING, 1024,
                VadObserver::decodeWireAudio, VadObserver::openOrtEngine, inLogs::add, true);

        int chunkBytes = 320 * 2;
        for (int offset = 0; offset < speech.length; offset += chunkBytes) {
            int end = Math.min(speech.length, offset + chunkBytes);
            mic.onFrame(LiveTranslation.audioFrame(Arrays.copyOfRange(speech, offset, end)));
            incoming.onFrame(LiveTranslation.audioFrame(Arrays.copyOfRange(silence, offset, end)));
        }
        mic.onInputTranscript();
        incoming.onInputTranscript();
        mic.close();
        incoming.close();

        VadObserver.Snapshot micSnap = mic.awaitClose(15_000);
        VadObserver.Snapshot inSnap = incoming.awaitClose(15_000);
        assertNotNull(micSnap);
        assertNotNull(inSnap);
        assertFalse(micSnap.failed());
        assertFalse(inSnap.failed());
        assertEquals(VadObserver.DIRECTION_MIC, micSnap.direction());
        assertEquals(VadObserver.DIRECTION_INCOMING, inSnap.direction());
        assertTrue(micSnap.openings() >= 1);
        assertTrue(micSnap.projectedSamples() > 0);
        assertEquals(1, micSnap.transcriptEvents());
        assertEquals(0, micSnap.inactiveTranscriptEvents());
        assertEquals(0, inSnap.openings());
        assertEquals(0, inSnap.projectedSamples());
        assertEquals(1, inSnap.transcriptEvents());
        assertEquals(1, inSnap.inactiveTranscriptEvents());
        assertEquals(1, micLogs.size());
        assertEquals(1, inLogs.size());
        assertTrue(LOG_PATTERN.matcher(micLogs.get(0)).matches());
        assertTrue(LOG_PATTERN.matcher(inLogs.get(0)).matches());
    }
}
