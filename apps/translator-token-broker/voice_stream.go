package main

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"io"
	"mime"
	"net/http"
)

const (
	voicePCM    = "application/vnd.translator.pcm"
	maxPCMFrame = 64 << 10
	// Each base64 packet has its own JSON envelope. PCM is capped separately.
	maxStreamResponse = 2 * maxVoiceWAV
)

func (b *broker) sendPCM(w http.ResponseWriter, r *http.Request, session, text string) {
	controller := http.NewResponseController(w)
	started := false
	send := func(pcm []byte) error {
		frame := make([]byte, 4+len(pcm))
		binary.BigEndian.PutUint32(frame, uint32(len(pcm)))
		copy(frame[4:], pcm)
		if r.Context().Err() != nil || !b.validSession(session) {
			return errProvider
		}
		if !started {
			w.Header().Set("Content-Type", voicePCM)
			started = true
		}
		if _, err := w.Write(frame); err != nil {
			return err
		}
		return controller.Flush()
	}
	err := b.streamVoice(r.Context(), text, send)
	if started {
		// A missing zero-length terminator signals failure after headers have been sent.
		if err == nil {
			_ = send(nil)
		}
		return
	}
	if !b.validSession(session) {
		http.Error(w, "sign-in required", http.StatusUnauthorized)
		return
	}
	voiceError(w, err)
}

func geminiVoiceStream(client *http.Client, key, voiceID, endpoint string) func(context.Context, string, func([]byte) error) error {
	return func(ctx context.Context, text string, send func([]byte) error) error {
		body, err := openGemini(ctx, client, key, endpoint, voiceRequest(text, voiceID), maxStreamResponse)
		if err != nil {
			return err
		}
		defer body.Close()
		return decodeVoiceStream(body, send)
	}
}

func decodeVoiceStream(body io.Reader, send func([]byte) error) error {
	limited := &io.LimitedReader{R: body, N: maxStreamResponse + 1}
	decoder := json.NewDecoder(limited)
	if token, err := decoder.Token(); err != nil || token != json.Delim('[') {
		return errProvider
	}
	total := 0
	stopped := false
	for decoder.More() {
		var packet voiceReply
		if stopped || decoder.Decode(&packet) != nil {
			return errProvider
		}
		inline, stop, err := packet.audio()
		if err != nil {
			return err
		}
		stopped = stop
		if inline.MIMEType != "" || inline.Data != "" {
			media, params, err := mime.ParseMediaType(inline.MIMEType)
			if err != nil || media != "audio/l16" || params["rate"] != "24000" || params["channels"] != "1" || len(params) != 2 {
				return errProvider
			}
		}
		if stopped && inline.Data == "" {
			continue
		}
		pcm, err := inline.decode(maxVoiceWAV - total)
		if err != nil || len(pcm)%2 != 0 {
			return errProvider
		}
		total += len(pcm)
		for len(pcm) > 0 {
			n := min(len(pcm), maxPCMFrame)
			if err := send(pcm[:n]); err != nil {
				return err
			}
			pcm = pcm[n:]
		}
	}
	if token, err := decoder.Token(); err != nil || token != json.Delim(']') || !stopped || total == 0 {
		return errProvider
	}
	if _, err := decoder.Token(); err != io.EOF || limited.N == 0 {
		return errProvider
	}
	return nil
}
