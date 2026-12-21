package com.translator.audio;

import org.junit.Test;

import java.util.ArrayList;
import java.util.List;

import static org.junit.Assert.*;

public class VoiceIdleTest {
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
        assertTrue(phrases.idleMillis() > 0 && phrases.idleMillis() < 650);
        phrases.accept("", true, spoken::add);
        assertEquals(List.of("I ordered 3.5 kilos. ” "), spoken);
        assertEquals(0, phrases.idleMillis());
    }
}
