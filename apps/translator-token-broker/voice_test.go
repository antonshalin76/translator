package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"io"
	insecurerand "math/rand"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"testing/quick"
	"time"
)

func TestVoiceRequiresSessionAndServerCredential(t *testing.T) {
	now := time.Now()
	b := newBroker(owner{}, nil, nil, time.Now)
	b.challenges["nonce"] = pendingChallenge{expires: now.Add(challengeTTL)}
	session, _ := b.createSession("nonce")
	h := b.handler()
	text := `{"text":"Hallo!"}`
	requireStatus(t, do(h, "POST", "/v1/voice", "", text), http.StatusUnauthorized)
	requireStatus(t, do(h, "POST", "/v1/voice", session, text), http.StatusConflict)

	calls := 0
	fixture := pcmWAV()
	b.synthesize = func(_ context.Context, text string) ([]byte, error) {
		if text != "Hallo!" {
			t.Fatal("phrase changed before synthesis")
		}
		calls++
		return fixture, nil
	}
	requireStatus(t, do(h, "POST", "/v1/voice", session, `{"text":" "}`), http.StatusBadRequest)
	requireStatus(t, do(h, "POST", "/v1/voice", session, `{"text":"Hallo!","voiceId":"other"}`), http.StatusBadRequest)
	requireStatus(t, do(h, "POST", "/v1/voice", session, `{"text":"`+strings.Repeat("é", 801)+`"}`), http.StatusBadRequest)
	requireStatus(t, do(h, "POST", "/v1/voice", session, "{\"text\":\"\xff\"}"), http.StatusBadRequest)
	result := do(h, "POST", "/v1/voice", session, text)
	requireStatus(t, result, http.StatusOK)
	if result.Header().Get("Content-Type") != "audio/wav" || !bytes.Equal(result.Body.Bytes(), fixture) || calls != 1 {
		t.Fatal("unexpected audio response or synthesis count")
	}

	b.synthesize = func(context.Context, string) ([]byte, error) { return nil, errProviderAuth }
	requireStatus(t, do(h, "POST", "/v1/voice", session, text), http.StatusBadGateway)
	b.synthesize = func(context.Context, string) ([]byte, error) { return nil, errQuota }
	requireStatus(t, do(h, "POST", "/v1/voice", session, text), http.StatusTooManyRequests)
	requireStatus(t, do(h, "POST", "/v1/voice", session, text), http.StatusTooManyRequests)
}

func TestLiveTokenVoiceModeContract(t *testing.T) {
	for _, row := range []struct {
		name          string
		options       string
		geminiEnabled bool
		status        int
		mode          voiceMode
	}{
		{"omitted defaults to native", "", false, http.StatusOK, voiceNative},
		{"native without credential", `,"voiceMode":"native"`, false, http.StatusOK, voiceNative},
		{"native with credential", `,"voiceMode":"native"`, true, http.StatusOK, voiceNative},
		{"gemini configured", `,"voiceMode":"gemini"`, true, http.StatusOK, voiceGemini},
		{"gemini unconfigured", `,"voiceMode":"gemini"`, false, http.StatusConflict, ""},
		{"device without credential", `,"voiceMode":"device"`, false, http.StatusOK, voiceDevice},
		{"device with credential", `,"voiceMode":"device"`, true, http.StatusOK, voiceDevice},
		{"speaker without credential", `,"voiceMode":"speaker"`, false, http.StatusOK, "speaker"},
		{"speaker with credential", `,"voiceMode":"speaker"`, true, http.StatusOK, "speaker"},
		{"unknown mode", `,"voiceMode":"other"`, true, http.StatusBadRequest, ""},
		{"empty mode", `,"voiceMode":""`, true, http.StatusBadRequest, ""},
		{"null mode", `,"voiceMode":null`, true, http.StatusBadRequest, ""},
		{"boolean mode", `,"voiceMode":true`, true, http.StatusBadRequest, ""},
		{"obsolete field", `,"voiceCloneEnabled":true`, true, http.StatusBadRequest, ""},
	} {
		t.Run(row.name, func(t *testing.T) {
			var issuedMode voiceMode
			b := newBroker(owner{}, nil, func(_ context.Context, request liveTokenRequest, _ time.Time) (string, error) {
				issuedMode = request.VoiceMode
				return "auth_tokens/fixture", nil
			}, time.Now)
			if row.geminiEnabled {
				b.synthesize = func(context.Context, string) ([]byte, error) {
					t.Fatal("token issuance must not synthesize audio")
					return nil, nil
				}
			}
			b.challenges["nonce"] = pendingChallenge{expires: b.now().Add(challengeTTL)}
			session, _ := b.createSession("nonce")
			requireStatus(t, do(b.handler(), "POST", "/v1/live-token", session,
				`{"targetLanguageCode":"de"`+row.options+`}`), row.status)
			requireStatus(t, do(b.handler(), "GET", "/healthz", "", ""), http.StatusOK)
			if issuedMode != row.mode {
				t.Errorf("issued mode %q, want %q", issuedMode, row.mode)
			}
		})
	}
}

func TestGeminiLocksTranscriptionForSelectedVoiceModes(t *testing.T) {
	for _, row := range []struct {
		mode          voiceMode
		transcription bool
	}{
		{voiceNative, false},
		{"speaker", false},
		{voiceGemini, true},
		{voiceDevice, true},
	} {
		t.Run(string(row.mode), func(t *testing.T) {
			ts := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var body map[string]any
				err := json.NewDecoder(r.Body).Decode(&body)
				setup, ok := body["bidiGenerateContentSetup"].(map[string]any)
				config, present := setup["outputAudioTranscription"]
				if err != nil || !ok || present != row.transcription || (present && !reflect.DeepEqual(config, map[string]any{})) {
					t.Errorf("unexpected locked transcription setting: present=%t, parse=%v", present, err)
				}
				want := map[string]any{
					"responseModalities": []any{"AUDIO"},
					"translationConfig":  map[string]any{"targetLanguageCode": "de", "echoTargetLanguage": false},
				}
				if row.mode == "speaker" {
					want["speechConfig"] = map[string]any{"voiceConfig": map[string]any{
						"prebuiltVoiceConfig": map[string]any{"voiceName": "Kore"},
					}}
				}
				if !reflect.DeepEqual(setup["generationConfig"], want) {
					t.Errorf("unexpected generation config: %+v", setup["generationConfig"])
				}
				_, _ = io.WriteString(w, `{"name":"auth_tokens/fixture"}`)
			}))
			defer ts.Close()
			issue := geminiIssuer(ts.Client(), "fixture-key", ts.URL)
			request := liveTokenRequest{translationConfig: translationConfig{TargetLanguageCode: "de"}, VoiceMode: row.mode}
			if _, err := issue(t.Context(), request, time.Now()); err != nil {
				t.Fatal(err)
			}
		})
	}
}

func TestGeminiVoiceUsesSavedVoiceAndReturnsCompleteWAV(t *testing.T) {
	const endpoint = "/v1beta/models/gemini-3.8-flash-lite-tts:generateContent"
	oversized := append(pcmWAV(), make([]byte, maxVoiceWAV+2-len(pcmWAV()))...)
	binary.LittleEndian.PutUint32(oversized[4:8], uint32(len(oversized)-8))
	binary.LittleEndian.PutUint32(oversized[40:44], uint32(len(oversized)-44))
	want := map[string]any{
		"contents": []any{map[string]any{"parts": []any{map[string]any{"text": "Hallo!"}}}},
		"generationConfig": map[string]any{
			"responseModalities": []any{"AUDIO"},
			"speechConfig":       map[string]any{"voiceConfig": map[string]any{"voice": "voice_fixture"}},
		},
	}
	for _, row := range []struct {
		name, mime string
		audio      []byte
		valid      bool
	}{
		{"PCM WAV", "audio/wav", pcmWAV(), true},
		{"missing RIFF", "audio/wav", []byte("not WAV"), false},
		{"wrong MIME", "audio/pcm", pcmWAV(), false},
		{"truncated", "audio/wav", pcmWAV()[:44], false},
		{"oversized", "audio/wav", oversized, false},
	} {
		t.Run(row.name, func(t *testing.T) {
			ts := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.Method != "POST" || r.URL.Path != endpoint || r.Header.Get("x-goog-api-key") != "fixture-key" {
					t.Error("unexpected synthesis endpoint or credentials")
				}
				var body map[string]any
				if json.NewDecoder(r.Body).Decode(&body) != nil || !reflect.DeepEqual(body, want) {
					t.Error("unexpected voice synthesis payload")
				}
				_ = json.NewEncoder(w).Encode(map[string]any{"candidates": []any{map[string]any{
					"content": map[string]any{"parts": []any{map[string]any{"inlineData": map[string]any{
						"mimeType": row.mime, "data": row.audio,
					}}}},
				}}})
			}))
			defer ts.Close()
			synthesize := geminiVoice(ts.Client(), "fixture-key", "voice_fixture", ts.URL+endpoint)
			data, err := synthesize(t.Context(), "Hallo!")
			if row.valid && (err != nil || !bytes.Equal(data, row.audio)) {
				t.Fatalf("unexpected synthesis output: %v", err)
			}
			if !row.valid && !errors.Is(err, errProvider) {
				t.Fatal("invalid provider output was accepted")
			}
		})
	}
}

func TestVoiceWAVRequiresCompleteRIFFEnvelope(t *testing.T) {
	property := func(size uint8, truncate uint8) bool {
		audio := pcmWAV()
		declared := uint32(32 + size%16)
		binary.LittleEndian.PutUint32(audio[4:8], declared)
		drop := int(truncate % 8)
		return validVoiceWAV(audio[:len(audio)-drop]) == (drop <= 4 && declared+uint32(drop) == 40)
	}
	if err := quick.Check(property, &quick.Config{MaxCount: 100, Rand: insecurerand.New(insecurerand.NewSource(3))}); err != nil {
		t.Fatal(err)
	}
}

func TestOptionalVoiceIDCredential(t *testing.T) {
	dir := t.TempDir()
	setting := map[string]string{"CREDENTIALS_DIRECTORY": dir}
	getenv := func(key string) string { return setting[key] }
	if id, err := readVoiceID(getenv); err != nil || id != "" {
		t.Fatal("missing systemd voice credential must keep personal voice disabled")
	}
	if err := os.WriteFile(filepath.Join(dir, "gemini-voice-id"), []byte("voice_fixture\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if id, err := readVoiceID(getenv); err != nil || id != "voice_fixture" {
		t.Fatal("existing systemd credential was not read")
	}
	setting["GEMINI_VOICE_ID_FILE"] = filepath.Join(dir, "missing-override")
	if _, err := readVoiceID(getenv); err == nil {
		t.Fatal("an explicit missing override must fail configuration")
	}
}

func pcmWAV() []byte {
	return []byte{
		'R', 'I', 'F', 'F', 40, 0, 0, 0, 'W', 'A', 'V', 'E',
		'f', 'm', 't', ' ', 16, 0, 0, 0, 1, 0, 1, 0,
		192, 93, 0, 0, 128, 187, 0, 0, 2, 0, 16, 0,
		'd', 'a', 't', 'a', 4, 0, 0, 0, 9, 0, 33, 0,
	}
}
