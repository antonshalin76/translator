package main

import (
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"reflect"
	"testing"
	"time"
)

func TestGeminiTokenIsSingleUseAndLockedToAudioTranslation(t *testing.T) {
	const key = "fixture-key"
	now := time.Date(2026, 12, 12, 8, 0, 0, 0, time.UTC)
	ts := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != "POST" || r.URL.Path != "/v1beta/auth_tokens" || r.Header.Get("x-goog-api-key") != key ||
			r.Header.Get("Content-Type") != "application/json" {
			t.Error("unexpected provider request method, path or headers")
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Errorf("bad request body: %v", err)
		}
		want := map[string]any{
			"uses": float64(1), "newSessionExpireTime": "2026-12-12T08:01:00Z", "expireTime": "2026-12-12T08:30:00Z",
			"bidiGenerateContentSetup": map[string]any{
				"model": "models/gemini-4-live-translate",
				"generationConfig": map[string]any{
					"responseModalities": []any{"AUDIO"}, "translationConfig": map[string]any{
						"targetLanguageCode": "zh-Hans", "echoTargetLanguage": true,
					},
				},
			},
		}
		if !reflect.DeepEqual(body, want) {
			t.Errorf("Gemini token constraints differ: %+v", body)
		}
		_, _ = w.Write([]byte(`{"name":"auth_tokens/fixture"}`))
	}))
	defer ts.Close()
	issue := geminiIssuer(ts.Client(), key, ts.URL+"/v1beta/auth_tokens")
	token, err := issue(t.Context(), liveTokenRequest{translationConfig: translationConfig{"zh-Hans", true}}, now)
	if err != nil || token != "auth_tokens/fixture" {
		t.Fatalf("could not issue synthetic token: %v", err)
	}
}

func TestGeminiErrorsAndInvalidTokenReplies(t *testing.T) {
	for _, test := range []struct {
		code int
		body string
		want error
	}{
		{429, `{"error":"private details"}`, errQuota},
		{403, `{"error":"private details"}`, errProviderAuth},
		{200, `{"name":"unexpected/fixture"}`, errProvider},
		{200, `{"name":"auth_tokens/bad\r\nvalue"}`, errProvider},
		{200, `{"name":"auth_tokens/fixture"} trailing`, errProvider},
	} {
		ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			w.WriteHeader(test.code)
			_, _ = w.Write([]byte(test.body))
		}))
		issue := geminiIssuer(ts.Client(), "fixture-key", ts.URL)
		_, err := issue(t.Context(), liveTokenRequest{translationConfig: translationConfig{"en", false}}, time.Now())
		ts.Close()
		if !errors.Is(err, test.want) {
			t.Errorf("HTTP %d and %s gave %v, want %v", test.code, test.body, err, test.want)
		}
	}
}

func TestBrokerConfigurationRequiresIdentityCredentialAndLoopback(t *testing.T) {
	values := map[string]string{
		"GOOGLE_WEB_CLIENT_ID":  "fixture.apps.googleusercontent.com",
		"GOOGLE_ALLOWED_EMAIL":  "Owner@Gmail.Com",
		"CREDENTIALS_DIRECTORY": "/run/credentials/translator",
	}
	getenv := func(name string) string { return values[name] }
	cfg, err := readConfig(getenv)
	if err != nil || cfg.listenAddr != "127.0.0.1:8766" || cfg.owner.email != "owner@gmail.com" ||
		cfg.keyFile != "/run/credentials/translator/gemini-api-key" {
		t.Fatalf("unexpected settings: %+v, %v", cfg, err)
	}
	for _, test := range []struct{ key, invalid string }{
		{"GOOGLE_ALLOWED_EMAIL", ""}, {"GOOGLE_ALLOWED_EMAIL", "invalid"}, {"GOOGLE_ALLOWED_SUB", "two-owners"},
		{"GOOGLE_WEB_CLIENT_ID", ""}, {"CREDENTIALS_DIRECTORY", ""}, {"GEMINI_API_KEY_FILE", "relative/path"},
		{"BROKER_LISTEN_ADDR", "0.0.0.0:8766"}, {"BROKER_LISTEN_ADDR", "127.0.0.1:0"}, {"BROKER_LISTEN_ADDR", "127.0.0.1:65536"},
	} {
		original := values[test.key]
		values[test.key] = test.invalid
		if _, err := readConfig(getenv); err == nil {
			t.Errorf("accepted invalid config %s=%q", test.key, test.invalid)
		}
		values[test.key] = original
	}
}
