package main

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/base64"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/netip"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"github.com/coreos/go-oidc/v3/oidc"
	"golang.org/x/time/rate"
)

const (
	challengeTTL         = 2 * time.Minute
	maxPendingChallenges = 64
	maxSessions          = 64
	credentialBytes      = 32
)

type identity struct {
	subject       string
	nonce         string
	Email         string `json:"email"`
	EmailVerified bool   `json:"email_verified"`
	HostedDomain  string `json:"hd"`
}

type owner struct {
	subject string
	email   string
}

func (o owner) allows(id identity) bool {
	if id.subject == "" {
		return false
	}
	if o.subject != "" {
		return id.subject == o.subject
	}
	if o.email == "" || !id.EmailVerified || !strings.EqualFold(o.email, id.Email) {
		return false
	}
	_, domain, _ := strings.Cut(o.email, "@")
	return domain == "gmail.com" || strings.EqualFold(domain, id.HostedDomain)
}

func googleVerifier(verifier *oidc.IDTokenVerifier) func(context.Context, string) (identity, error) {
	return func(ctx context.Context, rawToken string) (identity, error) {
		token, err := verifier.Verify(ctx, rawToken)
		if err != nil {
			return identity{}, err
		}
		if len(token.Audience) != 1 {
			return identity{}, errors.New("unexpected Google token audience")
		}
		id := identity{subject: token.Subject, nonce: token.Nonce}
		err = token.Claims(&id)
		return id, err
	}
}

type broker struct {
	owner       owner
	verify      func(context.Context, string) (identity, error)
	issueToken  func(context.Context, liveTokenRequest, time.Time) (string, error)
	synthesize  func(context.Context, string) ([]byte, error)
	streamVoice func(context.Context, string, func([]byte) error) error
	now         func() time.Time
	mintRate    *rate.Limiter
	voiceRate   *rate.Limiter
	voiceSlots  chan struct{}

	mu                  sync.Mutex
	challenges          map[string]pendingChallenge
	authClients         map[netip.Addr]*authClient
	activeVerifications int
	sessions            map[string]time.Time
	sessionFile         string
	sessionScope        string
}

func newBroker(owner owner, verify func(context.Context, string) (identity, error),
	issueToken func(context.Context, liveTokenRequest, time.Time) (string, error), now func() time.Time) *broker {
	return &broker{
		owner: owner, verify: verify, issueToken: issueToken, now: now,
		// A Zoom call can start the microphone and three incoming voices together.
		mintRate:    rate.NewLimiter(rate.Every(10*time.Second), 4),
		voiceRate:   rate.NewLimiter(rate.Every(3*time.Second), 3),
		voiceSlots:  make(chan struct{}, 2),
		challenges:  make(map[string]pendingChallenge),
		authClients: make(map[netip.Addr]*authClient),
		sessions:    make(map[string]time.Time),
	}
}

func (b *broker) handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /healthz", func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusOK)
	})
	mux.HandleFunc("POST /v1/challenge", b.challenge)
	mux.HandleFunc("POST /v1/sign-in", b.signIn)
	mux.HandleFunc("DELETE /v1/session", b.signOut)
	mux.HandleFunc("POST /v1/live-token", b.liveToken)
	mux.HandleFunc("POST /v1/voice", b.voice)
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Cache-Control", "no-store")
		mux.ServeHTTP(w, r)
	})
}

func (b *broker) challenge(w http.ResponseWriter, r *http.Request) {
	clientIP := requestIP(r)
	if b.allowAuthRequest(clientIP) == nil {
		http.Error(w, "too many sign-in requests", http.StatusTooManyRequests)
		return
	}
	if _, err := io.ReadAll(http.MaxBytesReader(w, r.Body, 0)); err != nil {
		http.Error(w, "expected an empty request body", http.StatusBadRequest)
		return
	}

	nonce, ok := b.createChallenge(clientIP)
	if !ok {
		http.Error(w, "too many pending sign-ins", http.StatusTooManyRequests)
		return
	}
	respond(w, "nonce", nonce)
}

func (b *broker) signIn(w http.ResponseWriter, r *http.Request) {
	client := b.allowAuthRequest(requestIP(r))
	if client == nil {
		http.Error(w, "too many sign-in requests", http.StatusTooManyRequests)
		return
	}
	var request struct {
		IDToken string `json:"idToken"`
	}
	if !readJSON(w, r, 12<<10, &request) || !validSecret(request.IDToken, 10<<10) {
		http.Error(w, "invalid sign-in request", http.StatusBadRequest)
		return
	}
	if !b.beginVerification(client) {
		http.Error(w, "too many sign-in requests", http.StatusTooManyRequests)
		return
	}
	defer b.endVerification(client)

	ctx, cancel := context.WithTimeout(r.Context(), upstreamTimeout)
	defer cancel()
	id, err := b.verify(ctx, request.IDToken)
	if err != nil || id.subject == "" || id.nonce == "" {
		http.Error(w, "invalid Google sign-in", http.StatusUnauthorized)
		return
	}
	if !b.owner.allows(id) {
		http.Error(w, "Google account is not allowed", http.StatusForbidden)
		return
	}
	sessionToken, status := b.createSession(id.nonce)
	if status != http.StatusOK {
		http.Error(w, "could not complete Google sign-in", status)
		return
	}
	respond(w, "sessionToken", sessionToken)
}

func (b *broker) createSession(nonce string) (string, int) {
	b.mu.Lock()
	defer b.mu.Unlock()
	now := b.now()
	if !now.Before(b.challenges[nonce].expires) {
		return "", http.StatusUnauthorized
	}
	if len(b.sessions) >= maxSessions {
		return "", http.StatusTooManyRequests
	}
	delete(b.challenges, nonce)
	token := randomCredential()
	key := digest(token)
	b.sessions[key] = now.UTC()
	if err := b.saveSessions(); err != nil {
		delete(b.sessions, key)
		return "", http.StatusServiceUnavailable
	}
	return token, http.StatusOK
}

func (b *broker) signOut(w http.ResponseWriter, r *http.Request) {
	token := sessionKey(r)
	b.mu.Lock()
	defer b.mu.Unlock()
	created, valid := b.sessions[token]
	if !valid {
		http.Error(w, "sign-in required", http.StatusUnauthorized)
		return
	}
	delete(b.sessions, token)
	if err := b.saveSessions(); err != nil {
		b.sessions[token] = created
		http.Error(w, "could not save sign-out", http.StatusServiceUnavailable)
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

func (b *broker) liveToken(w http.ResponseWriter, r *http.Request) {
	token := sessionKey(r)
	if !b.validSession(token) {
		http.Error(w, "sign-in required", http.StatusUnauthorized)
		return
	}
	options := liveTokenRequest{VoiceMode: voiceNative}
	if !readJSON(w, r, 512, &options) || !supportedLanguage(options.TargetLanguageCode) {
		http.Error(w, "invalid translation settings", http.StatusBadRequest)
		return
	}
	if options.VoiceMode == voiceGemini && b.synthesize == nil {
		http.Error(w, "personal voice is not configured", http.StatusConflict)
		return
	}
	now := b.now()
	if !b.mintRate.AllowN(now, 1) {
		http.Error(w, "too many token requests", http.StatusTooManyRequests)
		return
	}
	live, err := b.issueToken(r.Context(), options, now)
	if errors.Is(err, errQuota) {
		http.Error(w, "Gemini quota exhausted", http.StatusTooManyRequests)
		return
	}
	if err != nil {
		http.Error(w, "Gemini could not issue a token", http.StatusBadGateway)
		return
	}
	if !b.validSession(token) {
		http.Error(w, "sign-in required", http.StatusUnauthorized)
		return
	}
	respond(w, "token", live)
}

func (b *broker) validSession(token string) bool {
	b.mu.Lock()
	defer b.mu.Unlock()
	_, valid := b.sessions[token]
	return valid
}

func randomCredential() string {
	var bytes [credentialBytes]byte
	rand.Read(bytes[:])
	return base64.RawURLEncoding.EncodeToString(bytes[:])
}

func sessionKey(r *http.Request) string {
	token, ok := strings.CutPrefix(r.Header.Get("Authorization"), "Bearer ")
	if !ok || len(token) != base64.RawURLEncoding.EncodedLen(credentialBytes) {
		return ""
	}
	return digest(token)
}

func readJSON(w http.ResponseWriter, r *http.Request, limit int64, dst any) bool {
	body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, limit))
	if err != nil || !utf8.Valid(body) {
		return false
	}
	decoder := json.NewDecoder(bytes.NewReader(body))
	decoder.DisallowUnknownFields()
	return decoder.Decode(dst) == nil && decoder.Decode(new(any)) == io.EOF
}

func respond(w http.ResponseWriter, field, value string) {
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(map[string]string{field: value})
}
