package com.translator.audio;

import okhttp3.HttpUrl;
import okhttp3.OkHttpClient;
import okhttp3.mockwebserver.MockResponse;
import okhttp3.mockwebserver.MockWebServer;
import okhttp3.tls.HandshakeCertificates;
import okhttp3.tls.HeldCertificate;

import org.json.JSONObject;
import org.junit.Test;

import java.net.InetAddress;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.TimeUnit;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;

public final class BrokerClientTest {
    private record Receipt(int status, String value) {}

    @Test
    public void usesServerNonceAndAuthorizesOnlyTheBrokerRequests() throws Exception {
        HeldCertificate certificate = new HeldCertificate.Builder().addSubjectAlternativeName("127.0.0.1").build();
        HandshakeCertificates serverTls = new HandshakeCertificates.Builder().heldCertificate(certificate).build();
        HandshakeCertificates clientTls = new HandshakeCertificates.Builder()
                .addTrustedCertificate(certificate.certificate()).build();
        try (MockWebServer server = new MockWebServer()) {
            server.useHttps(serverTls.sslSocketFactory(), false);
            server.start(InetAddress.getByName("127.0.0.1"), 0);
            OkHttpClient http = LiveTranslation.HTTP.newBuilder()
                    .sslSocketFactory(clientTls.sslSocketFactory(), clientTls.trustManager()).build();
            BrokerClient broker = new BrokerClient(HttpUrl.get("https://127.0.0.1:" + server.getPort()), http);
            ArrayBlockingQueue<Receipt> replies = new ArrayBlockingQueue<>(1);
            BrokerClient.Result capture = (call, status, value) -> replies.add(new Receipt(status, value));

            server.enqueue(new MockResponse().setBody("{\"nonce\":\"server-nonce\"}"));
            broker.challenge(capture);
            assertEquals(new Receipt(200, "server-nonce"), replies.poll(5, TimeUnit.SECONDS));
            var challenge = server.takeRequest(5, TimeUnit.SECONDS);
            assertNotNull(challenge);
            assertEquals("POST", challenge.getMethod());
            assertEquals("/v1/challenge", challenge.getPath());
            assertEquals(0, challenge.getBodySize());
            assertNull(challenge.getHeader("Authorization"));

            server.enqueue(new MockResponse().setBody("{\"sessionToken\":\"broker-session\"}"));
            broker.signIn("test-id-token", capture);
            assertEquals(new Receipt(200, "broker-session"), replies.poll(5, TimeUnit.SECONDS));
            var signIn = server.takeRequest(5, TimeUnit.SECONDS);
            assertNotNull(signIn);
            assertEquals("/v1/sign-in", signIn.getPath());
            assertEquals("test-id-token", new JSONObject(signIn.getBody().readUtf8()).getString("idToken"));
            assertNull(signIn.getHeader("Authorization"));

            server.enqueue(new MockResponse().setBody("{\"token\":\"auth_tokens/test-session\"}"));
            broker.mint("broker-session", "es", false, VoiceMode.GEMINI, capture);
            assertEquals(new Receipt(200, "auth_tokens/test-session"), replies.poll(5, TimeUnit.SECONDS));
            var mint = server.takeRequest(5, TimeUnit.SECONDS);
            assertNotNull(mint);
            assertEquals("/v1/live-token", mint.getPath());
            assertEquals("Bearer broker-session", mint.getHeader("Authorization"));
            assertNull(mint.getHeader("x-goog-api-key"));
            var config = new JSONObject(mint.getBody().readUtf8());
            assertEquals("es", config.getString("targetLanguageCode"));
            assertEquals("gemini", config.getString("voiceMode"));

            server.enqueue(new MockResponse().setResponseCode(401).setBody("{\"token\":\"invalid\"}"));
            broker.mint("expired-session", "en", false, VoiceMode.NATIVE, capture);
            assertEquals(new Receipt(401, null), replies.poll(5, TimeUnit.SECONDS));
            assertNotNull(server.takeRequest(5, TimeUnit.SECONDS));
            var confirmed = new ArrayBlockingQueue<Integer>(3);
            for (int code : new int[]{503, 204, 401}) {
                server.enqueue(new MockResponse().setResponseCode(code));
                broker.signOut("old-session", () -> confirmed.add(code));
                var logout = server.takeRequest(5, TimeUnit.SECONDS);
                assertNotNull(logout);
                assertEquals("DELETE", logout.getMethod());
                assertEquals("/v1/session", logout.getPath());
                assertEquals("Bearer old-session", logout.getHeader("Authorization"));
                if (code != 503) assertEquals(Integer.valueOf(code), confirmed.poll(5, TimeUnit.SECONDS));
            }
        }
    }
}
