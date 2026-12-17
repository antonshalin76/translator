package main

import (
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"net/http"
	"strconv"
	"strings"
)

const (
	geminiVoiceURL      = "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.8-flash-lite-tts"
	maxVoiceText        = 1600
	maxVoiceWAV         = 1536 << 10
	maxProviderResponse = maxVoiceWAV*4/3 + (64 << 10)
)

func (b *broker) configureVoice(client *http.Client, key, voiceID, modelURL string) {
	b.synthesize = geminiVoice(client, key, voiceID, modelURL+":generateContent")
	b.streamVoice = geminiVoiceStream(client, key, voiceID, modelURL+":streamGenerateContent")
}

func (b *broker) voice(w http.ResponseWriter, r *http.Request) {
	session := sessionKey(r)
	if !b.validSession(session) {
		http.Error(w, "sign-in required", http.StatusUnauthorized)
		return
	}
	stream := r.Header.Get("Accept") == voicePCM
	if (stream && b.streamVoice == nil) || (!stream && b.synthesize == nil) {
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

	if stream {
		b.sendPCM(w, r, session, request.Text)
		return
	}
	wav, err := b.synthesize(r.Context(), request.Text)
	if err != nil {
		voiceError(w, err)
		return
	}
	if !b.validSession(session) {
		http.Error(w, "sign-in required", http.StatusUnauthorized)
		return
	}
	w.Header().Set("Content-Type", "audio/wav")
	w.Header().Set("Content-Length", strconv.Itoa(len(wav)))
	_, _ = w.Write(wav)
}

func voiceError(w http.ResponseWriter, err error) {
	switch {
	case errors.Is(err, errQuota):
		http.Error(w, "Gemini voice quota exhausted", http.StatusTooManyRequests)
	case errors.Is(err, errProviderAuth):
		http.Error(w, "Gemini voice credentials rejected", http.StatusBadGateway)
	default:
		http.Error(w, "Gemini personal voice is unavailable", http.StatusBadGateway)
	}
}

func voiceRequest(text, voiceID string) map[string]any {
	return map[string]any{
		"contents": []any{map[string]any{"parts": []map[string]string{{"text": text}}}},
		"generationConfig": map[string]any{
			"responseModalities": []string{"AUDIO"},
			"speechConfig":       map[string]any{"voiceConfig": map[string]string{"voice": voiceID}},
		},
	}
}

type voiceReply struct {
	Error      json.RawMessage `json:"error"`
	Candidates []struct {
		FinishReason string `json:"finishReason"`
		Content      struct {
			Parts []*struct {
				Text       string    `json:"text"`
				InlineData voiceData `json:"inlineData"`
			} `json:"parts"`
		} `json:"content"`
	} `json:"candidates"`
}

type voiceData struct {
	MIMEType string `json:"mimeType"`
	Data     string `json:"data"`
}

func (reply voiceReply) audio() (voiceData, bool, error) {
	if len(reply.Error) != 0 || len(reply.Candidates) != 1 {
		return voiceData{}, false, errProvider
	}
	candidate := reply.Candidates[0]
	stop := candidate.FinishReason == "STOP"
	if !stop && candidate.FinishReason != "" {
		return voiceData{}, false, errProvider
	}
	parts := candidate.Content.Parts
	if stop && len(parts) == 0 {
		return voiceData{}, true, nil
	}
	if len(parts) != 1 || parts[0] == nil || parts[0].Text != "" {
		return voiceData{}, false, errProvider
	}
	return parts[0].InlineData, stop, nil
}

func (data voiceData) decode(limit int) ([]byte, error) {
	if len(data.Data) > base64.StdEncoding.EncodedLen(limit) {
		return nil, errProvider
	}
	decoded, err := base64.StdEncoding.DecodeString(data.Data)
	if err != nil || len(decoded) == 0 || len(decoded) > limit {
		return nil, errProvider
	}
	return decoded, nil
}

func geminiVoice(client *http.Client, key, voiceID, endpoint string) func(context.Context, string) ([]byte, error) {
	return func(ctx context.Context, text string) ([]byte, error) {
		var reply voiceReply
		if err := postGemini(ctx, client, key, endpoint, voiceRequest(text, voiceID), maxProviderResponse, &reply); err != nil {
			return nil, err
		}
		inline, _, err := reply.audio()
		if err != nil || inline.MIMEType != "audio/wav" {
			return nil, errProvider
		}
		wav, err := inline.decode(maxVoiceWAV)
		if err != nil || !validVoiceWAV(wav) {
			return nil, errProvider
		}
		return wav, nil
	}
}

// Android validates the PCM format through its platform decoder.
func validVoiceWAV(wav []byte) bool {
	return len(wav) >= 44 && len(wav) <= maxVoiceWAV && string(wav[:4]) == "RIFF" &&
		string(wav[8:12]) == "WAVE" && binary.LittleEndian.Uint32(wav[4:8]) == uint32(len(wav)-8)
}
