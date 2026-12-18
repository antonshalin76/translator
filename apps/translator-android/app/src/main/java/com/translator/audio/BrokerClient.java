package com.translator.audio;

import android.os.Handler;
import android.os.Looper;

import org.json.JSONException;
import org.json.JSONObject;

import java.io.IOException;
import java.net.ConnectException;
import java.net.NoRouteToHostException;
import java.net.UnknownHostException;
import java.util.concurrent.TimeUnit;

import okhttp3.Call;
import okhttp3.Callback;
import okhttp3.HttpUrl;
import okhttp3.MediaType;
import okhttp3.OkHttpClient;
import okhttp3.Request;
import okhttp3.RequestBody;
import okhttp3.Response;

final class BrokerClient {
    private static final MediaType JSON = MediaType.get("application/json");
    private static final int MAX_RESPONSE = 16_384;
    private static final String MINT_BUSY = "too many token requests";
    static final int UNREACHABLE = -1;

    interface Result {
        void complete(Call call, int status, String value);
    }

    private final HttpUrl base;
    private final OkHttpClient http;
    private final Handler main = new Handler(Looper.getMainLooper());

    static BrokerClient configured() {
        HttpUrl url = HttpUrl.parse(BuildConfig.BROKER_URL);
        if (url == null || !url.isHttps() || !url.username().isEmpty() || !url.password().isEmpty()
                || url.query() != null || url.fragment() != null
                || !BuildConfig.GOOGLE_WEB_CLIENT_ID.endsWith(".apps.googleusercontent.com")) {
            return null;
        }
        return new BrokerClient(url, LiveTranslation.HTTP.newBuilder().callTimeout(12, TimeUnit.SECONDS).build());
    }

    BrokerClient(HttpUrl base, OkHttpClient http) {
        this.base = base;
        this.http = http;
    }

    Call challenge(Result result) {
        return send("POST", "v1/challenge", null, null, "nonce", result);
    }

    Call signIn(String idToken, Result result) {
        return send("POST", "v1/sign-in", null, json("idToken", idToken), "sessionToken", result);
    }

    interface PendingMint {
        void cancel();
    }

    interface Renewal {
        PendingMint mint(String language, boolean echo, Result result);
    }

    Renewal renewal(String session, String mode) {
        return (language, echo, result) -> mint(session, language, echo, mode, result);
    }

    static int translationError(int status, int defaultError) {
        return switch (status) {
            case 401 -> R.string.error_sign_in_again;
            case 409 -> R.string.error_voice;
            case 429 -> R.string.error_broker_quota;
            default -> defaultError;
        };
    }

    static final String SPEAKER = "speaker";

    PendingMint mint(String session, String language, boolean echo, VoiceMode voiceMode, Result result) {
        return mint(session, language, echo, voiceMode.wire, result);
    }

    PendingMint mint(String session, String language, boolean echo, String voiceMode, Result result) {
        JSONObject body = json("targetLanguageCode", language);
        try {
            body.put("echoTargetLanguage", echo);
            body.put("voiceMode", voiceMode);
        } catch (JSONException e) {
            throw new IllegalStateException(e);
        }
        // The broker refills one permit every 10 seconds. Both directions may change
        // together. Never retry a provider quota error or a request that may have succeeded.
        class Mint implements PendingMint, Runnable {
            private Call current;
            private int waits;
            private boolean cancelled;

            @Override public synchronized void run() {
                if (cancelled) return;
                current = send("POST", "v1/live-token", session, body, "token", (finished, code, token) -> {
                    synchronized (this) {
                        if (finished != current) return;
                        current = null;
                        if (code == 429 && MINT_BUSY.equals(token) && waits++ < 2) {
                            main.postDelayed(this, 10_100);
                            return;
                        }
                    }
                    // A WebSocket callback can hold the connection lock while cancelling.
                    result.complete(finished, code, code == 200 ? token : null);
                });
            }

            @Override public synchronized void cancel() {
                cancelled = true;
                main.removeCallbacks(this);
                if (current != null) current.cancel();
                current = null;
            }
        }
        Mint mint = new Mint();
        // Coalesce multiple controls updated in the same UI turn before spending a permit.
        main.post(mint);
        return mint;
    }

    void signOut(String session) {
        signOut(session, () -> {});
    }

    void signOut(String session, Runnable confirmed) {
        send("DELETE", "v1/session", session, null, null, (call, status, value) -> {
            if (status == 204 || status == 401) confirmed.run();
        });
    }

    Call voiceCall(String session, String text) {
        Call call = http.newCall(request("POST", "v1/voice", session, json("text", text))
                .newBuilder().header("Accept", VoicePcm.TYPE).build());
        call.timeout().timeout(32, TimeUnit.SECONDS);
        return call;
    }

    private Call send(String method, String path, String session, JSONObject body, String field, Result result) {
        Call call = http.newCall(request(method, path, session, body));
        call.enqueue(new Callback() {
            @Override
            public void onFailure(Call finished, IOException error) {
                // Only a failure before connecting is safe to retry for a single-use token.
                boolean unsent = path.equals("v1/live-token") && (error instanceof UnknownHostException
                        || error instanceof ConnectException || error instanceof NoRouteToHostException);
                main.post(() -> result.complete(finished, unsent ? UNREACHABLE : 0, null));
            }

            @Override
            public void onResponse(Call finished, Response response) {
                int status;
                String value = null;
                try (response) {
                    status = response.code();
                    if (status == 429 && path.equals("v1/live-token") && response.body() != null
                            && !response.body().source().request(128)
                            && MINT_BUSY.equals(response.body().string().trim())) {
                        value = MINT_BUSY;
                    } else if (status == 200 && field != null) {
                        var body = response.body();
                        if (body == null) {
                            throw new IOException("Empty response");
                        }
                        var payload = body.source();
                        if (payload.request(MAX_RESPONSE + 1)) {
                            throw new IOException("Oversized response");
                        }
                        value = new JSONObject(payload.readUtf8()).getString(field);
                        if (value.isEmpty() || value.length() > 4096
                                || value.chars().anyMatch(character -> character < 0x21 || character > 0x7e)) {
                            throw new IOException("Invalid credential");
                        }
                    }
                } catch (IOException | JSONException e) {
                    status = 502;
                    value = null;
                }
                int code = status;
                String credential = value;
                main.post(() -> result.complete(finished, code, credential));
            }
        });
        return call;
    }

    private Request request(String method, String path, String session, JSONObject body) {
        HttpUrl url = base.newBuilder().addPathSegments(path).build();
        RequestBody payload = body != null ? RequestBody.create(body.toString(), JSON)
                : method.equals("POST") ? RequestBody.create(new byte[0], null) : null;
        Request.Builder request = new Request.Builder().url(url)
                .method(method, payload);
        if (session != null) {
            request.header("Authorization", "Bearer " + session);
        }
        return request.build();
    }

    private static JSONObject json(String field, String value) {
        try {
            return new JSONObject().put(field, value);
        } catch (JSONException e) {
            throw new IllegalStateException(e);
        }
    }
}
