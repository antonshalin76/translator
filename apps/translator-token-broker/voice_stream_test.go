package main

import (
	"bytes"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	insecurerand "math/rand"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"testing/quick"
	"time"
)

const (
	streamMIME     = "application/vnd.translator.pcm"
	upstreamMIME   = "audio/l16; rate=24000; channels=1"
	streamEndpoint = "/v1beta/models/gemini-3.8-flash-lite-tts:streamGenerateContent"
	stopPacket     = `{"candidates":[{"content":{"parts":[{}],"role":"model"},"finishReason":"STOP"}],"usageMetadata":{"totalTokenCount":20}}`
)

func pcmPacket(pcm []byte) string {
	return fmt.Sprintf(`{"candidates":[{"content":{"parts":[{"inlineData":{"mimeType":%q,"data":%q}}]}}]}`, upstreamMIME, base64.StdEncoding.EncodeToString(pcm))
}

func TestVoiceStreamFragmentedLimit(t *testing.T) {
	const size = 2048
	body := "[" + strings.Repeat(pcmPacket(make([]byte, size))+",", maxVoiceWAV/size) + stopPacket + "]"
	total := 0
	err := decodeVoiceStream(strings.NewReader(body), func(pcm []byte) error {
		total += len(pcm)
		return nil
	})
	if err != nil || total != maxVoiceWAV {
		t.Fatalf("wire=%d decoded=%d want=%d err=%v", len(body), total, maxVoiceWAV, err)
	}
}

func streamFixture(t *testing.T, provider http.HandlerFunc) (*broker, string) {
	t.Helper()
	server := httptest.NewServer(provider)
	t.Cleanup(server.Close)
	b := newBroker(owner{}, nil, nil, time.Now)
	b.challenges["nonce"] = pendingChallenge{expires: b.now().Add(challengeTTL)}
	session, status := b.createSession("nonce")
	if status != http.StatusOK {
		t.Fatalf("session status %d", status)
	}
	client := upstreamClient(5 * time.Second)
	b.configureVoice(client, "fixture-key", "voice_fixture", server.URL+strings.TrimPrefix(geminiVoiceURL, "https://generativelanguage.googleapis.com"))
	return b, session
}

func streamRequest(t *testing.T, endpoint, session string) *http.Request {
	t.Helper()
	req, err := http.NewRequestWithContext(t.Context(), "POST", endpoint+"/v1/voice", strings.NewReader(`{"text":"Hallo!"}`))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Authorization", "Bearer "+session)
	req.Header.Set("Accept", streamMIME)
	return req
}

func readFrame(t *testing.T, body io.Reader) []byte {
	t.Helper()
	var n uint32
	if err := binary.Read(body, binary.BigEndian, &n); err != nil {
		t.Fatal(err)
	}
	if n > 64<<10 || n%2 != 0 {
		t.Fatalf("invalid PCM length %d", n)
	}
	frame := make([]byte, n)
	if _, err := io.ReadFull(body, frame); err != nil {
		t.Fatal(err)
	}
	return frame
}

func TestVoiceStreamDeliversPCMBeforeProviderFinishes(t *testing.T) {
	samples := make([]byte, 48000*2)
	for i := 0; i < len(samples); i += 2 {
		binary.LittleEndian.PutUint16(samples[i:], uint16(i/2+1))
	}
	const split = 3840
	release := make(chan struct{})
	b, session := streamFixture(t, func(w http.ResponseWriter, r *http.Request) {
		if r.Method != "POST" || r.URL.RequestURI() != streamEndpoint || r.Header.Get("x-goog-api-key") != "fixture-key" || r.Header.Get("Content-Type") != "application/json" {
			t.Error("unexpected streaming endpoint or headers")
		}
		var body map[string]any
		if json.NewDecoder(r.Body).Decode(&body) != nil {
			t.Error("invalid synthesis request")
		}
		encoded, _ := json.Marshal(body)
		if string(encoded) != `{"contents":[{"parts":[{"text":"Hallo!"}]}],"generationConfig":{"responseModalities":["AUDIO"],"speechConfig":{"voiceConfig":{"voice":"voice_fixture"}}}}` {
			t.Error("unexpected voice or text")
		}
		io.WriteString(w, "["+pcmPacket(samples[:split]))
		w.(http.Flusher).Flush()
		select {
		case <-release:
		case <-r.Context().Done():
			return
		}
		time.Sleep(100 * time.Millisecond)
		io.WriteString(w, ","+pcmPacket(samples[split:])+","+stopPacket+"]")
	})
	server := httptest.NewServer(b.handler())
	defer server.Close()
	start := time.Now()
	response, err := server.Client().Do(streamRequest(t, server.URL, session))
	if err != nil {
		t.Fatal(err)
	}
	defer response.Body.Close()
	if response.StatusCode != 200 || response.Header.Get("Content-Type") != streamMIME || response.Header.Get("Cache-Control") != "no-store" {
		t.Fatalf("unexpected response %s %s", response.Status, response.Header.Get("Content-Type"))
	}
	first := readFrame(t, response.Body)
	elapsed := time.Since(start)
	if !bytes.Equal(first, samples[:split]) {
		t.Fatal("first PCM changed")
	}
	requireStatus(t, do(b.handler(), "GET", "/healthz", "", ""), http.StatusOK)
	close(release)
	rest := append(readFrame(t, response.Body), readFrame(t, response.Body)...)
	if len(readFrame(t, response.Body)) != 0 || !bytes.Equal(rest, samples[split:]) {
		t.Fatal("missing terminator or changed PCM")
	}
	if n, err := response.Body.Read(make([]byte, 1)); n != 0 || err != io.EOF {
		t.Fatal("trailing data")
	}
	t.Logf("first %v, final %v, input %d samples, output %d, byte-for-byte identical", elapsed, time.Since(start), len(samples)/2, (len(first)+len(rest))/2)
}

func TestVoiceStreamRejectsProviderFailures(t *testing.T) {
	sample := []byte{1, 2}
	packet := pcmPacket(sample)
	valid := "[" + packet + "," + stopPacket + "]"
	for _, tc := range []struct {
		name   string
		status int
		body   string
		want   int
	}{
		{"quota", 429, "private error", 429},
		{"rejected key", 403, "private error", 502},
		{"redirect", 307, "private error", 502},
		{"not array", 200, packet, 502},
		{"no audio", 200, "[" + stopPacket + "]", 502},
		{"empty audio", 200, "[" + pcmPacket(nil) + "," + stopPacket + "]", 502},
		{"odd audio", 200, "[" + pcmPacket([]byte{1}) + "," + stopPacket + "]", 502},
		{"bad base64", 200, strings.Replace(valid, "AQI=", "!@#$", 1), 502},
		{"wrong sample rate", 200, strings.Replace(valid, "24000", "16000", 1), 502},
		{"stereo", 200, strings.Replace(valid, "channels=1", "channels=2", 1), 502},
		{"wrong codec", 200, strings.Replace(valid, "audio/l16", "audio/wav", 1), 502},
		{"interrupted", 200, "[" + packet + ",", 200},
		{"missing STOP", 200, "[" + packet + "]", 200},
		{"interrupted after STOP", 200, strings.TrimSuffix(valid, "]"), 200},
		{"trailing junk", 200, valid + " junk", 200},
		{"more after STOP", 200, "[" + packet + "," + stopPacket + "," + packet + "]", 200},
		{"truncated generation", 200, strings.Replace(valid, "STOP", "MAX_TOKENS", 1), 200},
		{"provider error", 200, "[" + packet + `,{"error":"private error"}]`, 200},
		{"error with STOP", 200, strings.Replace(valid, `"usageMetadata"`, `"error":"private error","usageMetadata"`, 1), 200},
		{"invalid final part", 200, strings.Replace(valid, "[{}]", "[null]", 1), 200},
		{"text on STOP", 200, strings.Replace(valid, "[{}]", `[{"text":"private error"}]`, 1), 200},
		{"oversized PCM total", 200, "[" + packet + "," + pcmPacket(make([]byte, maxVoiceWAV)) + "," + stopPacket + "]", 200},
		{"oversized chunked body", 200, valid + strings.Repeat(" ", maxStreamResponse), 200},
	} {
		t.Run(tc.name, func(t *testing.T) {
			b, session := streamFixture(t, func(w http.ResponseWriter, _ *http.Request) {
				w.WriteHeader(tc.status)
				io.WriteString(w, tc.body)
			})
			w := httptest.NewRecorder()
			b.handler().ServeHTTP(w, streamRequest(t, "", session))
			requireStatus(t, w, tc.want)
			if tc.want == 200 {
				if !w.Flushed || !bytes.Equal(w.Body.Bytes(), []byte{0, 0, 0, 2, 1, 2}) {
					t.Fatalf("partial output changed or incorrectly terminated (%d bytes)", w.Body.Len())
				}
			} else if w.Flushed || w.Header().Get("Content-Type") == streamMIME || strings.Contains(w.Body.String(), "private error") {
				t.Fatal("flushed audio or leaked provider error")
			}
		})
	}
}

func TestVoiceStreamRejectsOversizeBeforeAudio(t *testing.T) {
	b, session := streamFixture(t, func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Length", fmt.Sprint(maxStreamResponse+1))
		io.WriteString(w, "["+pcmPacket([]byte{1, 2}))
	})
	w := httptest.NewRecorder()
	b.handler().ServeHTTP(w, streamRequest(t, "", session))
	requireStatus(t, w, 502)
	if w.Flushed {
		t.Fatal("provider Content-Length limit was ignored")
	}
}

func TestVoiceStreamRequiresSessionAndSharesVoiceBudget(t *testing.T) {
	b, session := streamFixture(t, func(w http.ResponseWriter, _ *http.Request) {
		io.WriteString(w, "["+pcmPacket([]byte{1, 2})+","+stopPacket+"]")
	})
	h := b.handler()
	check := func(token string, status int) {
		t.Helper()
		w := httptest.NewRecorder()
		h.ServeHTTP(w, streamRequest(t, "", token))
		requireStatus(t, w, status)
		if status == 200 && !bytes.Equal(w.Body.Bytes(), []byte{0, 0, 0, 2, 1, 2, 0, 0, 0, 0}) {
			t.Fatal("invalid complete stream")
		}
	}
	check("", 401)
	stream := b.streamVoice
	b.streamVoice = nil
	check(session, 409)
	b.streamVoice = stream
	for range cap(b.voiceSlots) {
		b.voiceSlots <- struct{}{}
	}
	check(session, 429)
	for range cap(b.voiceSlots) {
		<-b.voiceSlots
	}
	for range 3 {
		check(session, 200)
	}
	requireStatus(t, do(h, "POST", "/v1/voice", session, `{"text":"Hallo!"}`), 429)
	requireStatus(t, do(h, "GET", "/healthz", "", ""), 200)
}

func TestVoiceStreamRevocationAndDisconnect(t *testing.T) {
	for _, action := range []string{"sign out before audio", "sign out before tail", "sign out before STOP", "disconnect"} {
		t.Run(action, func(t *testing.T) {
			ready, release, cancelled := make(chan struct{}), make(chan struct{}), make(chan struct{})
			packet := pcmPacket([]byte{1, 2})
			b, session := streamFixture(t, func(w http.ResponseWriter, r *http.Request) {
				io.Copy(io.Discard, r.Body)
				close(ready)
				if action != "sign out before audio" {
					io.WriteString(w, "["+packet)
					w.(http.Flusher).Flush()
				}
				select {
				case <-r.Context().Done():
					close(cancelled)
					return
				case <-release:
				}
				if action == "sign out before audio" {
					io.WriteString(w, "[")
				} else {
					io.WriteString(w, ",")
				}
				if action != "sign out before STOP" {
					io.WriteString(w, packet+",")
				}
				io.WriteString(w, stopPacket+"]")
			})
			h := b.handler()
			if action == "sign out before audio" {
				w := httptest.NewRecorder()
				done := make(chan struct{})
				req := streamRequest(t, "", session)
				go func() { defer close(done); h.ServeHTTP(w, req) }()
				select {
				case <-ready:
				case <-time.After(2 * time.Second):
					t.Fatal("provider not called")
				}
				requireStatus(t, do(h, "DELETE", "/v1/session", session, ""), 204)
				close(release)
				<-done
				requireStatus(t, w, 401)
				if w.Flushed {
					t.Fatal("revoked stream was flushed")
				}
				return
			}
			server := httptest.NewServer(h)
			defer server.Close()
			response, err := server.Client().Do(streamRequest(t, server.URL, session))
			if err != nil {
				t.Fatal(err)
			}
			defer response.Body.Close()
			if !bytes.Equal(readFrame(t, response.Body), []byte{1, 2}) {
				t.Fatal("unexpected first frame")
			}
			if action == "disconnect" {
				response.Body.Close()
				select {
				case <-cancelled:
				case <-time.After(2 * time.Second):
					t.Fatal("client disconnect did not cancel provider")
				}
				return
			}
			requireStatus(t, do(h, "DELETE", "/v1/session", session, ""), 204)
			close(release)
			if tail, err := io.ReadAll(response.Body); err != nil || len(tail) != 0 {
				t.Fatalf("signed-out stream received %d extra bytes, err %v", len(tail), err)
			}
		})
	}
}

func TestVoiceStreamFrameBoundariesPreserveSamples(t *testing.T) {
	property := func(count, split uint16) bool {
		samples := make([]byte, 2*(2+int(count)))
		for i := 0; i < len(samples); i += 2 {
			binary.LittleEndian.PutUint16(samples[i:], uint16(i/2))
		}
		cut := 2 * (1 + int(split)%(1+int(count)))
		last := strings.Replace(pcmPacket(samples[cut:]), `"content":`, `"finishReason":"STOP","content":`, 1)
		body := "[" + pcmPacket(samples[:cut]) + "," + last + "]"
		var got []byte
		err := decodeVoiceStream(strings.NewReader(body), func(pcm []byte) error {
			if len(pcm) == 0 || len(pcm) > 64<<10 || len(pcm)%2 != 0 {
				return errProvider
			}
			got = append(got, pcm...)
			return nil
		})
		return err == nil && bytes.Equal(got, samples)
	}
	if err := quick.Check(property, &quick.Config{MaxCount: 100, Rand: insecurerand.New(insecurerand.NewSource(11))}); err != nil {
		t.Fatal(err)
	}
}

func TestVoiceStreamExactLimitAndFinalMetadata(t *testing.T) {
	for _, final := range []string{
		`{"candidates":[{"finishReason":"STOP"}]}`,
		strings.Replace(stopPacket, `[{}]`, `[{"text":""}]`, 1),
		strings.Replace(stopPacket, `[{}]`, `[{"inlineData":{"mimeType":"audio/l16; rate=24000; channels=1","data":""}}]`, 1),
	} {
		count := 0
		body := "[" + pcmPacket(make([]byte, 1536<<10)) + "," + final + "]"
		err := decodeVoiceStream(strings.NewReader(body), func(pcm []byte) error {
			if len(pcm) != 64<<10 {
				t.Fatalf("invalid length %d", len(pcm))
			}
			count++
			return nil
		})
		if err != nil || count != 24 {
			t.Fatalf("exact limit: %d frames, %v", count, err)
		}
	}
}
