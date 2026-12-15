package main

import (
	"context"
	"errors"
	"log"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/coreos/go-oidc/v3/oidc"
)

const (
	googleIssuer    = "https://accounts.google.com"
	googleJWKS      = "https://www.googleapis.com/oauth2/v3/certs"
	upstreamTimeout = 8 * time.Second
	voiceTimeout    = 25 * time.Second
)

type config struct {
	listenAddr string
	audience   string
	owner      owner
	keyFile    string
}

func readConfig(getenv func(string) string) (config, error) {
	cfg := config{
		listenAddr: getenv("BROKER_LISTEN_ADDR"),
		audience:   strings.TrimSpace(getenv("GOOGLE_WEB_CLIENT_ID")),
		owner: owner{
			email:   strings.ToLower(strings.TrimSpace(getenv("GOOGLE_ALLOWED_EMAIL"))),
			subject: strings.TrimSpace(getenv("GOOGLE_ALLOWED_SUB")),
		},
		keyFile: getenv("GEMINI_API_KEY_FILE"),
	}
	if cfg.listenAddr == "" {
		cfg.listenAddr = "127.0.0.1:8766"
	}
	host, port, err := net.SplitHostPort(cfg.listenAddr)
	portNumber, portErr := strconv.ParseUint(port, 10, 16)
	if err != nil || portErr != nil || !net.ParseIP(host).IsLoopback() || portNumber == 0 {
		return config{}, errors.New("BROKER_LISTEN_ADDR must specify a loopback IP and port")
	}
	clientID, ok := strings.CutSuffix(cfg.audience, ".apps.googleusercontent.com")
	if !ok || !validSecret(clientID, 256) || strings.ContainsAny(clientID, "/:") {
		return config{}, errors.New("GOOGLE_WEB_CLIENT_ID must be a Google OAuth client ID")
	}
	if (cfg.owner.email == "") == (cfg.owner.subject == "") {
		return config{}, errors.New("set either GOOGLE_ALLOWED_EMAIL or GOOGLE_ALLOWED_SUB")
	}
	if cfg.owner.email != "" {
		user, domain, _ := strings.Cut(cfg.owner.email, "@")
		if user == "" || domain == "" || strings.Contains(domain, "@") || !validSecret(cfg.owner.email, 254) {
			return config{}, errors.New("GOOGLE_ALLOWED_EMAIL must be an email address")
		}
	}
	if cfg.owner.subject != "" && !validSecret(cfg.owner.subject, 255) {
		return config{}, errors.New("GOOGLE_ALLOWED_SUB is malformed")
	}
	if cfg.keyFile == "" {
		if dir := getenv("CREDENTIALS_DIRECTORY"); dir != "" {
			cfg.keyFile = filepath.Join(dir, "gemini-api-key")
		}
	}
	if !filepath.IsAbs(cfg.keyFile) {
		return config{}, errors.New("configure an absolute Gemini credential file path")
	}
	return cfg, nil
}

func validSecret(value string, maxBytes int) bool {
	if value == "" || len(value) > maxBytes {
		return false
	}
	for _, c := range value {
		if c < '!' || c > '~' {
			return false
		}
	}
	return true
}

func readCredential(path string) (string, error) {
	if !filepath.IsAbs(path) {
		return "", errors.New("credential file path must be absolute")
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return "", err
	}
	value := strings.TrimSpace(string(raw))
	if !validSecret(value, 4096) {
		return "", errors.New("credential file contains an invalid value")
	}
	return value, nil
}

func readVoiceID(getenv func(string) string) (string, error) {
	if path := getenv("GEMINI_VOICE_ID_FILE"); path != "" {
		return readCredential(path)
	}
	if dir := getenv("CREDENTIALS_DIRECTORY"); dir != "" {
		id, err := readCredential(filepath.Join(dir, "gemini-voice-id"))
		if !errors.Is(err, os.ErrNotExist) {
			return id, err
		}
	}
	return "", nil
}

func upstreamClient(timeout time.Duration) *http.Client {
	return &http.Client{
		Timeout: timeout,
		CheckRedirect: func(*http.Request, []*http.Request) error {
			return http.ErrUseLastResponse
		},
	}
}

func main() {
	cfg, err := readConfig(os.Getenv)
	if err != nil {
		log.Fatal(err)
	}
	apiKey, err := readCredential(cfg.keyFile)
	if err != nil {
		log.Fatal("could not read the Gemini credential file")
	}
	voiceID, err := readVoiceID(os.Getenv)
	if err != nil {
		log.Fatal("could not read the Gemini personal voice credential file")
	}

	upstream := upstreamClient(upstreamTimeout)
	jwks := oidc.NewRemoteKeySet(oidc.ClientContext(context.Background(), upstream), googleJWKS)
	verifier := oidc.NewVerifier(googleIssuer, jwks, &oidc.Config{ClientID: cfg.audience})
	broker := newBroker(cfg.owner, googleVerifier(verifier), geminiIssuer(upstream, apiKey, geminiTokenURL), time.Now)
	if err := broker.openSessions(os.Getenv("STATE_DIRECTORY"), cfg.audience); err != nil {
		log.Fatal("could not initialize the private login registry: ", err)
	}
	if voiceID != "" {
		broker.synthesize = geminiVoice(upstreamClient(voiceTimeout), apiKey, voiceID, geminiVoiceURL)
	}
	server := &http.Server{
		Addr: cfg.listenAddr, Handler: broker.handler(),
		ReadHeaderTimeout: 3 * time.Second, ReadTimeout: 6 * time.Second,
		WriteTimeout: 35 * time.Second, IdleTimeout: 15 * time.Second,
		MaxHeaderBytes: 16 << 10,
	}
	log.Printf("listening at %s", server.Addr)
	log.Fatal(server.ListenAndServe())
}
