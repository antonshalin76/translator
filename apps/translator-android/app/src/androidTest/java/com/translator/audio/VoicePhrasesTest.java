package com.translator.audio;

import org.junit.Test;

import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

public final class VoicePhrasesTest {
    @Test
    public void preservesLongUnicodeTranscriptAcrossFragmentBoundaries() {
        String sentence = "Una prueba con varias frases. Возвращаем весь перевод. この文も保持します。 ";
        String transcript = String.join("", Collections.nCopies(12, sentence))
                + String.join("", Collections.nCopies(183, "𠮷")) + " Fin.";
        assertTrue(transcript.getBytes(StandardCharsets.UTF_8).length > 1_600);

        for (int fragment = 1; fragment <= 100; fragment++) {
            VoicePhrases segmenter = new VoicePhrases();
            List<String> phrases = new ArrayList<>();
            for (int start = 0; start < transcript.length(); start += fragment) {
                int end = Math.min(transcript.length(), start + fragment);
                segmenter.accept(transcript.substring(start, end), false, phrases::add);
            }
            assertFalse(phrases.isEmpty());
            segmenter.accept("", true, phrases::add);
            segmenter.accept("", true, phrases::add);

            assertEquals(transcript, String.join("", phrases));
            for (String phrase : phrases) {
                assertTrue(StandardCharsets.UTF_8.newEncoder().canEncode(phrase));
                assertTrue(phrase.getBytes(StandardCharsets.UTF_8).length <= VoicePhrases.MAX_BYTES);
            }
        }
    }

    @Test
    public void prefersACompleteSentenceAndClearsTheRemainingTextOnInterruption() {
        VoicePhrases segmenter = new VoicePhrases();
        List<String> phrases = new ArrayList<>();
        String sentence = "Esta oración completa se conserva unida al preparar el fragmento de voz para la prueba. ";
        String continuation = "Otra oración comienza aquí y después de varias palabras queda pendiente su final";

        segmenter.accept(sentence, false, phrases::add);
        assertTrue(phrases.isEmpty());
        segmenter.accept(continuation, false, phrases::add);
        assertEquals(Collections.singletonList(sentence), phrases);

        segmenter.clear();
        segmenter.accept("Siguiente.", true, phrases::add);
        segmenter.accept("", true, phrases::add);
        assertEquals(Arrays.asList(sentence, "Siguiente."), phrases);
    }
}
