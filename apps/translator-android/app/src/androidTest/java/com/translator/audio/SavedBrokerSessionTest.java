package com.translator.audio;

import androidx.test.platform.app.InstrumentationRegistry;

import org.junit.Test;

import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.security.KeyStore;
import java.util.UUID;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertTrue;

public final class SavedBrokerSessionTest {
    @Test
    public void restoresOnlyAnUntamperedSessionForTheSameBrokerAndClient() throws Exception {
        var context = InstrumentationRegistry.getInstrumentation().getTargetContext();
        var directory = Files.createTempDirectory(context.getCacheDir().toPath(), "saved-broker-test");
        File file = directory.resolve("session").toFile();
        String alias = "translator.saved-broker-test." + UUID.randomUUID();
        String endpoint = "https://broker.example";
        String clientId = "test-client";
        String token = "synthetic-broker-token";
        var first = new SavedBrokerSession(file, alias, endpoint, clientId);
        try {
            assertNull(first.load());
            assertTrue(first.save(token));
            var restored = new SavedBrokerSession(file, alias, endpoint, clientId);
            assertEquals(token, restored.load());
            assertFalse(restored.save("invalid token"));
            assertEquals(token, restored.load());
            var blockedStaging = Files.createDirectory(directory.resolve("session.new"));
            var blocker = Files.createFile(blockedStaging.resolve("blocker"));
            try {
                assertFalse(restored.save("another-token"));
                assertEquals(token, restored.load());
            } finally {
                Files.delete(blocker);
                Files.delete(blockedStaging);
            }
            assertNull(new SavedBrokerSession(file, alias, "https://other.example", clientId).load());
            assertNull(new SavedBrokerSession(file, alias, endpoint, "other-client").load());

            byte[] contents = Files.readAllBytes(file.toPath());
            assertFalse(new String(contents, StandardCharsets.ISO_8859_1).contains(token));
            contents[contents.length - 1] ^= 1;
            Files.write(file.toPath(), contents);
            assertNull(restored.load());

            assertTrue(restored.save("replacement-token"));
            assertEquals("replacement-token", first.load());
            assertEquals("d4c83ca2e3ecd535cebfcbb60f0f609c", SavedBrokerSession.fingerprint(first.load()));
            assertFalse(first.replace(first.load(), "invalid token"));
            assertEquals("replacement-token", restored.load());
            assertTrue(first.replace(first.load(), "new-owner-token"));
            restored.clearIfCurrent("replacement-token");
            assertEquals("new-owner-token", restored.load());
            var attempts = new java.util.ArrayList<String>();
            restored.revokePrevious((old, confirmed) -> attempts.add(old)); // offline
            assertEquals(java.util.List.of("replacement-token"), attempts);
            first.revokePrevious((old, confirmed) -> {
                assertEquals("replacement-token", old);
                confirmed.run();
            });
            assertEquals("new-owner-token", first.load());
            assertTrue(first.replace(first.load(), null));
            assertNull(restored.load());
            restored.revokePrevious((old, confirmed) -> {
                attempts.add(old);
                confirmed.run();
            });
            restored.revokePrevious((old, confirmed) -> attempts.add(old));
            assertEquals(java.util.List.of("replacement-token", "new-owner-token"), attempts);
            assertTrue(first.save(token));
            restored.clearIfCurrent(token);
            assertNull(first.load());
        } finally {
            first.clear();
            Files.deleteIfExists(directory.resolve("session.new"));
            var keys = KeyStore.getInstance("AndroidKeyStore");
            keys.load(null);
            keys.deleteEntry(alias);
            Files.delete(directory);
        }
    }
}
