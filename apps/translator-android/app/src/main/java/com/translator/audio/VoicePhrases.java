package com.translator.audio;

import java.nio.charset.StandardCharsets;
import java.text.BreakIterator;
import java.util.Locale;
import java.util.function.Consumer;

final class VoicePhrases {
    static final int MAX_BYTES = 240;
    static final int TERMINAL_IDLE_MS = 250;
    private static final int SOFT_BYTES = 160;

    private final StringBuilder pending = new StringBuilder();
    private final BreakIterator sentences = BreakIterator.getSentenceInstance(Locale.ROOT);
    private final BreakIterator lines = BreakIterator.getLineInstance(Locale.ROOT);
    private final BreakIterator characters = BreakIterator.getCharacterInstance(Locale.ROOT);

    void accept(String delta, boolean finished, Consumer<String> emit) {
        for (int offset = 0; offset < delta.length();) {
            int end = offset + Math.min(MAX_BYTES, delta.length() - offset);
            if (end < delta.length() && Character.isHighSurrogate(delta.charAt(end - 1))) {
                end--;
            }
            pending.append(delta, offset, end);
            offset = end;
            drain(false, emit);
        }
        if (finished) {
            drain(true, emit);
        }
    }

    String pendingText() {
        return pending.toString();
    }

    void clear() {
        pending.setLength(0);
    }

    // Live Translate can leave 1–1.25 seconds between words, without a turn boundary.
    int idleMillis() {
        if (pending.length() == 0) return 0;
        for (int i = pending.length() - 1; i >= 0; i--) {
            char c = pending.charAt(i);
            if (Character.isWhitespace(c) || Character.isSpaceChar(c) || "\"')]}»”’".indexOf(c) >= 0) continue;
            if (c == '.' && i > 0 && Character.isDigit(pending.charAt(i - 1))) break;
            if (".!?。！？".indexOf(c) >= 0) return TERMINAL_IDLE_MS;
            break;
        }
        return 1600;
    }

    private void drain(boolean finished, Consumer<String> emit) {
        while (pending.length() != 0) {
            int complete = pending.length();
            if (!finished && Character.isHighSurrogate(pending.charAt(complete - 1))) {
                complete--;
            }
            String text = pending.substring(0, complete);
            int fit = utf8Prefix(text);
            boolean overflow = fit < text.length();
            if (!finished && !overflow && bytes(text) < SOFT_BYTES) {
                return;
            }

            int cut = fit;
            if (!finished || overflow) {
                // BreakIterator treats the current buffer end as a boundary even mid-sentence.
                int sentence = preceding(sentences, text, Math.min(fit + 1, text.length()));
                if (substantial(text, sentence)) {
                    cut = sentence;
                } else if (!overflow) {
                    return;
                } else {
                    int line = preceding(lines, text, fit + 1);
                    if (substantial(text, line)) {
                        cut = line;
                    } else {
                        int character = preceding(characters, text, fit + 1);
                        cut = character > 0 ? character : fit;
                    }
                }
            }

            String phrase = pending.substring(0, cut);
            pending.delete(0, cut);
            emit.accept(phrase);
        }
    }

    private static int preceding(BreakIterator iterator, String text, int offset) {
        iterator.setText(text);
        return iterator.preceding(offset);
    }

    private static boolean substantial(String text, int end) {
        return end > 0 && bytes(text.substring(0, end)) >= SOFT_BYTES / 2;
    }

    private static int bytes(String text) {
        return text.getBytes(StandardCharsets.UTF_8).length;
    }

    private static int utf8Prefix(String text) {
        int offset = 0;
        int bytes = 0;
        while (offset < text.length()) {
            int codePoint = text.codePointAt(offset);
            int width = codePoint <= 0x7f ? 1 : codePoint <= 0x7ff ? 2 : codePoint <= 0xffff ? 3 : 4;
            if (bytes + width > MAX_BYTES) {
                break;
            }
            bytes += width;
            offset += Character.charCount(codePoint);
        }
        return offset;
    }
}
