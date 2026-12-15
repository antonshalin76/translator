package main

import (
	"context"
	"encoding/binary"
	"errors"
	"net/http"
	"strconv"
	"strings"
)

const (
	geminiVoiceURL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.8-flash-lite-tts:generateContent"
	maxVoiceText   = 1600
	maxVoiceWAV    = 1536 << 10
)

func (b *broker) voice(w http.ResponseWriter, r *http.Request) {
	session := sessionKey(r)
	if !b.validSession(session) {
		http.Error(w, "sign-in required", http.StatusUnauthorized)
		return
	}
	if b.synthesize == nil {
		http.Error(w, "personal voice is not configured", http.StatusConflict)
		return
	}
	var request struct {
		Text string `json:"text"`
	}
	if !readJSON(w, r, 10<<10, &request) || len(request.Text) > maxVoiceText || strings.TrimSpace(request.Text) == "" {
		http.Error(w, "invalid translation text", http.StatusBadRequest)
		return
	}
	select {
	case b.voiceSlots <- struct{}{}:
		defer func() { <-b.voiceSlots }()
	default:
		http.Error(w, "too many voice requests", http.StatusTooManyRequests)
		return
	}
	if !b.voiceRate.AllowN(b.now(), 1) {
		http.Error(w, "too many voice requests", http.StatusTooManyRequests)
		return
	}

	wav, err := b.synthesize(r.Context(), request.Text)
	switch {
	case errors.Is(err, errQuota):
		http.Error(w, "Gemini voice quota exhausted", http.StatusTooManyRequests)
	case errors.Is(err, errProviderAuth):
		http.Error(w, "Gemini voice credentials rejected", http.StatusBadGateway)
	case err != nil:
		http.Error(w, "Gemini personal voice is unavailable", http.StatusBadGateway)
	case !b.validSession(session):
		http.Error(w, "sign-in required", http.StatusUnauthorized)
	default:
		w.Header().Set("Content-Type", "audio/wav")
		w.Header().Set("Content-Length", strconv.Itoa(len(wav)))
		_, _ = w.Write(wav)
	}
}

func geminiVoice(client *http.Client, key, voiceID, endpoint string) func(context.Context, string) ([]byte, error) {
	return func(ctx context.Context, text string) ([]byte, error) {
		request := map[string]any{
			"contents": []any{map[string]any{"parts": []map[string]string{{"text": text}}}},
			"generationConfig": map[string]any{
				"responseModalities": []string{"AUDIO"},
				"speechConfig":       map[string]any{"voiceConfig": map[string]string{"voice": voiceID}},
			},
		}
		var reply struct {
			Candidates []struct {
				Content struct {
					Parts []struct {
						InlineData struct {
							MIMEType string `json:"mimeType"`
							Data     []byte `json:"data"`
						} `json:"inlineData"`
					} `json:"parts"`
				} `json:"content"`
			} `json:"candidates"`
		}
		const maxProviderResponse = maxVoiceWAV*4/3 + (64 << 10)
		if err := postGemini(ctx, client, key, endpoint, request, maxProviderResponse, &reply); err != nil {
			return nil, err
		}
		if len(reply.Candidates) != 1 || len(reply.Candidates[0].Content.Parts) != 1 {
			return nil, errProvider
		}
		inline := reply.Candidates[0].Content.Parts[0].InlineData
		if inline.MIMEType != "audio/wav" || !validVoiceWAV(inline.Data) {
			return nil, errProvider
		}
		return inline.Data, nil
	}
}

// Android validates the PCM format through its platform decoder.
func validVoiceWAV(wav []byte) bool {
	return len(wav) >= 44 && len(wav) <= maxVoiceWAV && string(wav[:4]) == "RIFF" &&
		string(wav[8:12]) == "WAVE" && binary.LittleEndian.Uint32(wav[4:8]) == uint32(len(wav)-8)
}
