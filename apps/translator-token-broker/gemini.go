package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"strings"
	"time"
)

const (
	geminiTokenURL = "https://generativelanguage.googleapis.com/v1beta/auth_tokens"
	geminiModel    = "models/gemini-4-live-translate"
)

var (
	errQuota        = errors.New("Gemini quota exhausted")
	errProvider     = errors.New("Gemini request failed")
	errProviderAuth = errors.New("Gemini credentials were rejected")
)

type translationConfig struct {
	TargetLanguageCode string `json:"targetLanguageCode"`
	EchoTargetLanguage bool   `json:"echoTargetLanguage"`
}

type voiceMode string

const (
	voiceNative voiceMode = "native"
	voiceGemini voiceMode = "gemini"
	voiceDevice voiceMode = "device"
)

func (m *voiceMode) UnmarshalJSON(data []byte) error {
	var value string
	if err := json.Unmarshal(data, &value); err != nil {
		return err
	}
	switch mode := voiceMode(value); mode {
	case voiceNative, voiceGemini, voiceDevice:
		*m = mode
		return nil
	default:
		return errors.New("invalid voice mode")
	}
}

type liveTokenRequest struct {
	translationConfig
	VoiceMode voiceMode `json:"voiceMode"`
}

func supportedLanguage(code string) bool {
	switch code {
	case "en", "ru", "de", "es", "fr", "it", "pt-BR", "pl", "uk", "tr",
		"zh-Hans", "ja", "ko", "ar", "hi", "nl", "sv", "cs", "he", "vi":
		return true
	}
	return false
}

type liveSetup struct {
	Model                    string           `json:"model"`
	GenerationConfig         generationConfig `json:"generationConfig"`
	OutputAudioTranscription *struct{}        `json:"outputAudioTranscription,omitempty"`
}

type generationConfig struct {
	ResponseModalities []string          `json:"responseModalities"`
	TranslationConfig  translationConfig `json:"translationConfig"`
}

type mintRequest struct {
	Uses                 int       `json:"uses"`
	NewSessionExpireTime time.Time `json:"newSessionExpireTime"`
	ExpireTime           time.Time `json:"expireTime"`
	Setup                liveSetup `json:"bidiGenerateContentSetup"`
}

func geminiIssuer(client *http.Client, key, endpoint string) func(context.Context, liveTokenRequest, time.Time) (string, error) {
	return func(ctx context.Context, options liveTokenRequest, now time.Time) (string, error) {
		request := mintRequest{
			Uses:                 1,
			NewSessionExpireTime: now.UTC().Add(time.Minute),
			ExpireTime:           now.UTC().Add(30 * time.Minute),
			Setup: liveSetup{
				Model: geminiModel,
				GenerationConfig: generationConfig{
					ResponseModalities: []string{"AUDIO"}, TranslationConfig: options.translationConfig,
				},
			},
		}
		if options.VoiceMode == voiceGemini || options.VoiceMode == voiceDevice {
			request.Setup.OutputAudioTranscription = &struct{}{}
		}
		var reply struct {
			Name string `json:"name"`
		}
		if err := postGemini(ctx, client, key, endpoint, request, 16<<10, &reply); err != nil {
			return "", err
		}
		value, ok := strings.CutPrefix(reply.Name, "auth_tokens/")
		if !ok || !validSecret(value, 4096) {
			return "", errProvider
		}
		return reply.Name, nil
	}
}

func postGemini(ctx context.Context, client *http.Client, key, endpoint string, payload any, maxResponse int64, reply any) error {
	body, err := json.Marshal(payload)
	if err != nil {
		return errProvider
	}
	request, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(body))
	if err != nil {
		return errProvider
	}
	// Transport must not replay these requests on a reused connection.
	request.GetBody = nil
	request.Header.Set("Content-Type", "application/json")
	request.Header.Set("x-goog-api-key", key)
	response, err := client.Do(request)
	if err != nil {
		return errProvider
	}
	defer response.Body.Close()
	switch response.StatusCode {
	case http.StatusOK:
	case http.StatusTooManyRequests:
		return errQuota
	case http.StatusUnauthorized, http.StatusForbidden:
		return errProviderAuth
	default:
		return errProvider
	}
	result, err := io.ReadAll(io.LimitReader(response.Body, maxResponse+1))
	if err != nil || int64(len(result)) > maxResponse || json.Unmarshal(result, reply) != nil {
		return errProvider
	}
	return nil
}
