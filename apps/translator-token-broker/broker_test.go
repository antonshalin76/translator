package main

import (
	"context"
	"crypto"
	"crypto/rand"
	"crypto/rsa"
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"errors"
	insecurerand "math/rand"
	"net/http"
	"net/http/httptest"
	"net/netip"
	"strings"
	"sync"
	"testing"
	"testing/quick"
	"time"

	"github.com/coreos/go-oidc/v3/oidc"
)

func TestBrokerSessionLifecycle(t *testing.T) {
	now := time.Now()
	b := newBroker(owner{email: "account@gmail.com"}, nil, nil, func() time.Time { return now })
	h := b.handler()
	challenge := do(h, "POST", "/v1/challenge", "", "")
	requireStatus(t, challenge, http.StatusOK)
	nonce := field(t, challenge, "nonce")
	b.verify = func(_ context.Context, token string) (identity, error) {
		switch token {
		case "account":
			return identity{subject: "owner", nonce: nonce, Email: "Account@gmail.com", EmailVerified: true}, nil
		case "other-account":
			return identity{subject: "other", nonce: nonce, Email: "other@gmail.com", EmailVerified: true}, nil
		default:
			return identity{}, errors.New("verification failed")
		}
	}
	calls := 0
	b.issueToken = func(_ context.Context, options liveTokenRequest, _ time.Time) (string, error) {
		calls++
		if options.translationConfig != (translationConfig{"es", true}) {
			t.Fatalf("unexpected translation config: %+v", options.translationConfig)
		}
		return "auth_tokens/fake", nil
	}

	requireStatus(t, do(h, "POST", "/v1/sign-in", "", `{"idToken":"tampered"}`), http.StatusUnauthorized)
	requireStatus(t, do(h, "POST", "/v1/sign-in", "", `{"idToken":"other-account"}`), http.StatusForbidden)
	settings := `{"targetLanguageCode":"es","echoTargetLanguage":true}`
	requireStatus(t, do(h, "POST", "/v1/live-token", "", settings), http.StatusUnauthorized)
	signIn := do(h, "POST", "/v1/sign-in", "", `{"idToken":"account"}`)
	requireStatus(t, signIn, http.StatusOK)
	session := field(t, signIn, "sessionToken")
	requireStatus(t, do(h, "POST", "/v1/sign-in", "", `{"idToken":"account"}`), http.StatusUnauthorized)

	requireStatus(t, do(h, "POST", "/v1/live-token", session, `{"targetLanguageCode":"es","model":"other"}`), http.StatusBadRequest)
	requireStatus(t, do(h, "POST", "/v1/live-token", session, `{"targetLanguageCode":"unsupported"}`), http.StatusBadRequest)
	minted := do(h, "POST", "/v1/live-token", session, settings)
	requireStatus(t, minted, http.StatusOK)
	if token := field(t, minted, "token"); token != "auth_tokens/fake" || calls != 1 {
		t.Fatalf("unexpected token responses or number of upstream calls: %d", calls)
	}
	requireStatus(t, do(h, "DELETE", "/v1/session", session, ""), http.StatusNoContent)
	requireStatus(t, do(h, "POST", "/v1/live-token", session, settings), http.StatusUnauthorized)
}

func TestAuthenticationLimitsAreIsolatedByClient(t *testing.T) {
	var nonce string
	now := time.Now()
	b := newBroker(owner{subject: "owner"}, func(_ context.Context, token string) (identity, error) {
		if token != "legitimate" {
			return identity{}, errors.New("invalid sign-in")
		}
		return identity{subject: "owner", nonce: nonce}, nil
	}, nil, func() time.Time { return now })
	h := b.handler()
	const (
		proxy   = "127.0.0.1:1234"
		flooder = "198.51.100.11"
		client  = "198.51.100.12"
		roaming = "2001:db8::1"
	)
	pending := 0
	for range 8 {
		response := doAuth(h, "/v1/challenge", proxy, flooder, "")
		if response.Code == http.StatusOK {
			pending++
		} else {
			requireStatus(t, response, http.StatusTooManyRequests)
		}
	}
	requireStatus(t, doAuth(h, "/v1/sign-in", proxy, flooder, `{"idToken":"attempt"}`), http.StatusTooManyRequests)
	challenge := doAuth(h, "/v1/challenge", proxy, client, "")
	requireStatus(t, challenge, http.StatusOK)
	nonce = field(t, challenge, "nonce")
	requireStatus(t, doAuth(h, "/v1/sign-in", proxy, roaming, `{"idToken":"legitimate"}`), http.StatusOK)
	requireStatus(t, doAuth(h, "/v1/sign-in", proxy, client, `{"idToken":"legitimate"}`), http.StatusUnauthorized)
	if pending == 0 || pending >= 8 {
		t.Fatalf("one client received %d outstanding challenges", pending)
	}
}

func TestAuthenticationUsesForwardedIPOnlyForLoopbackProxy(t *testing.T) {
	b := newBroker(owner{}, nil, nil, time.Now)
	h := b.handler()
	const directPeer = "198.51.100.20:1234"
	for _, claimedIP := range []string{
		"198.51.100.1", "198.51.100.2", "198.51.100.3", "198.51.100.4",
	} {
		requireStatus(t, doAuth(h, "/v1/challenge", directPeer, claimedIP, ""), http.StatusOK)
	}
	requireStatus(t, doAuth(h, "/v1/challenge", directPeer, "198.51.100.5", ""), http.StatusTooManyRequests)
	requireStatus(t, doAuth(h, "/v1/challenge", "198.51.100.21:1234", "", ""), http.StatusOK)
}

func TestAuthClientCacheIsBoundedAndReclaimsIdleEntries(t *testing.T) {
	now := time.Now()
	b := newBroker(owner{}, nil, nil, func() time.Time { return now })
	for i := range maxAuthClients {
		ip := netip.AddrFrom4([4]byte{198, 51, byte(i >> 8), byte(i)})
		if b.allowAuthRequest(ip) == nil {
			t.Fatalf("auth cache filled after %d entries", i)
		}
	}
	newIP := netip.MustParseAddr("2001:db8::1")
	if b.allowAuthRequest(newIP) != nil || len(b.authClients) != maxAuthClients {
		t.Fatal("auth state exceeded the bound")
	}
	now = now.Add(authClientTTL)
	if b.allowAuthRequest(newIP) == nil || len(b.authClients) != 1 {
		t.Fatal("expired auth state was not reclaimed")
	}
}

func TestChallengeBudgetRecoversAfterExpiry(t *testing.T) {
	property := func(delays []uint8) bool {
		now := time.Unix(1000, 0)
		b := newBroker(owner{}, nil, nil, func() time.Time { return now })
		ip := netip.MustParseAddr("198.51.100.20")
		var issued []time.Time
		for _, delay := range delays {
			now = now.Add(time.Duration(delay%41) * time.Second)
			for len(issued) > 0 && now.Sub(issued[0]) >= 2*time.Minute {
				issued = issued[1:]
			}
			_, ok := b.createChallenge(ip)
			if ok != (len(issued) < 4) {
				return false
			}
			if ok {
				issued = append(issued, now)
			}
		}
		return len(b.challenges) == len(issued)
	}
	if err := quick.Check(property, &quick.Config{MaxCount: 100, Rand: insecurerand.New(insecurerand.NewSource(4))}); err != nil {
		t.Fatal(err)
	}
}

func TestVerificationReservesCapacityForOtherClients(t *testing.T) {
	b := newBroker(owner{}, nil, nil, time.Now)
	firstClient := b.allowAuthRequest(netip.MustParseAddr("198.51.100.20"))
	if !b.beginVerification(firstClient) || b.beginVerification(firstClient) {
		t.Fatal("first client must be allowed one active verification")
	}
	for i := range maxActiveVerifications - 1 {
		client := b.allowAuthRequest(netip.AddrFrom4([4]byte{192, 0, 2, byte(i + 1)}))
		if !b.beginVerification(client) {
			t.Fatal("a distinct client must have access to a free slot")
		}
	}
	lastClient := b.allowAuthRequest(netip.MustParseAddr("198.51.100.21"))
	if b.beginVerification(lastClient) {
		t.Fatal("global verification limit was exceeded")
	}
	b.endVerification(firstClient)
	if !b.beginVerification(lastClient) {
		t.Fatal("completed verification did not release its slot")
	}
}

func TestGoogleVerificationRunsBeforeOwnerAuthorization(t *testing.T) {
	const audience = "fake.apps.googleusercontent.com"
	now := time.Now()
	key, err := rsa.GenerateKey(rand.Reader, 2048)
	if err != nil {
		t.Fatal(err)
	}
	wrongSigningKey, err := rsa.GenerateKey(rand.Reader, 2048)
	if err != nil {
		t.Fatal(err)
	}
	verifier := googleVerifier(oidc.NewVerifier(googleIssuer, &oidc.StaticKeySet{PublicKeys: []crypto.PublicKey{&key.PublicKey}},
		&oidc.Config{ClientID: audience, Now: func() time.Time { return now }}))
	for _, row := range []struct {
		name     string
		issuer   string
		aud      any
		expires  time.Time
		key      *rsa.PrivateKey
		accepted bool
	}{
		{"canonical issuer", googleIssuer, audience, now.Add(time.Minute), key, true},
		{"Google legacy issuer", "accounts.google.com", audience, now.Add(time.Minute), key, true},
		{"wrong audience", googleIssuer, "unrelated", now.Add(time.Minute), key, false},
		{"multiple audiences", googleIssuer, []string{audience, "unrelated"}, now.Add(time.Minute), key, false},
		{"wrong issuer", "https://attacker.invalid", audience, now.Add(time.Minute), key, false},
		{"expired token", googleIssuer, audience, now.Add(-time.Second), key, false},
		{"bad signature", googleIssuer, audience, now.Add(time.Minute), wrongSigningKey, false},
	} {
		t.Run(row.name, func(t *testing.T) {
			encoded := signFixture(t, row.key, map[string]any{
				"iss": row.issuer, "aud": row.aud, "exp": row.expires.Unix(),
				"iat": now.Unix(), "sub": "some-subject", "nonce": "proof",
				"email": "member@example.com", "email_verified": true, "hd": "example.com",
			})
			claims, err := verifier(t.Context(), encoded)
			if (err == nil) != row.accepted {
				t.Fatalf("accepted = %v, want %v: %v", err == nil, row.accepted, err)
			}
			if row.accepted && (claims.nonce != "proof" || claims.subject != "some-subject" ||
				!(owner{email: "member@example.com"}).allows(claims)) {
				t.Fatalf("incorrect verified claims: %+v", claims)
			}
		})
	}
}

func TestOwnerRequiresAuthoritativeIdentity(t *testing.T) {
	for _, row := range []struct {
		owner    owner
		claims   identity
		accepted bool
	}{
		{owner{subject: "stable"}, identity{subject: "stable"}, true},
		{owner{subject: "stable"}, identity{subject: "other", Email: "owner@gmail.com", EmailVerified: true}, false},
		{owner{email: "owner@gmail.com"}, identity{subject: "stable", Email: "owner@gmail.com"}, false},
		{owner{email: "owner@example.com"}, identity{subject: "stable", Email: "owner@example.com", EmailVerified: true}, false},
		{owner{email: "owner@example.com"}, identity{subject: "stable", Email: "owner@example.com", EmailVerified: true, HostedDomain: "other.example.com"}, false},
		{owner{email: "owner@example.com"}, identity{subject: "stable", Email: "owner@example.com", EmailVerified: true, HostedDomain: "example.com"}, true},
	} {
		if result := row.owner.allows(row.claims); result != row.accepted {
			t.Errorf("authorization result = %v, want %v for synthetic claims %+v", result, row.accepted, row.claims)
		}
	}
}

func TestConcurrentNonceExchangeIssuesOneSession(t *testing.T) {
	b := newBroker(owner{}, nil, nil, time.Now)
	b.challenges["challenge"] = pendingChallenge{expires: b.now().Add(challengeTTL)}
	outcomes := make(chan int, 16)
	var group sync.WaitGroup
	for range cap(outcomes) {
		group.Go(func() {
			_, status := b.createSession("challenge")
			outcomes <- status
		})
	}
	group.Wait()
	close(outcomes)
	successes := 0
	for status := range outcomes {
		switch status {
		case http.StatusOK:
			successes++
		case http.StatusUnauthorized:
		default:
			t.Fatalf("unexpected exchange status %d", status)
		}
	}
	if successes != 1 || len(b.sessions) != 1 {
		t.Fatalf("%d exchanges issued %d sessions, want one", successes, len(b.sessions))
	}
}

func TestNonceOnlyIssuesOnceBeforeExpiry(t *testing.T) {
	property := func(delays []uint8) bool {
		if len(delays) > 64 {
			delays = delays[:64]
		}
		base := time.Unix(1000, 0)
		now := base
		b := newBroker(owner{}, nil, nil, func() time.Time { return now })
		b.challenges["nonce"] = pendingChallenge{expires: base.Add(challengeTTL)}
		used := false
		for _, delay := range delays {
			now = now.Add(time.Duration(delay) * time.Second)
			_, status := b.createSession("nonce")
			wantSuccess := !used && now.Sub(base) < 120*time.Second
			if (status == http.StatusOK) != wantSuccess {
				return false
			}
			used = used || wantSuccess
		}
		return true
	}
	if err := quick.Check(property, &quick.Config{MaxCount: 100, Rand: insecurerand.New(insecurerand.NewSource(1))}); err != nil {
		t.Fatal(err)
	}
}

func TestLiveTokenBurstForMicrophoneAndThreeVoices(t *testing.T) {
	now := time.Unix(1000, 0)
	b := newBroker(owner{}, nil, func(context.Context, liveTokenRequest, time.Time) (string, error) {
		return "auth_tokens/fake", nil
	}, func() time.Time { return now })
	b.challenges["nonce"] = pendingChallenge{expires: now.Add(challengeTTL)}
	session, _ := b.createSession("nonce")
	h := b.handler()
	mint := func(status int) {
		t.Helper()
		requireStatus(t, do(h, "POST", "/v1/live-token", session, `{"targetLanguageCode":"ru"}`), status)
	}
	for range 4 {
		mint(http.StatusOK)
	}
	mint(http.StatusTooManyRequests)
	now = now.Add(9 * time.Second)
	mint(http.StatusTooManyRequests)
	now = now.Add(time.Second)
	mint(http.StatusOK)
	mint(http.StatusTooManyRequests)
}

func TestMintRateBudget(t *testing.T) {
	property := func(delays []uint8) bool {
		if len(delays) > 64 {
			delays = delays[:64]
		}
		base := time.Unix(1000, 0)
		now := base
		issued := 0
		b := newBroker(owner{}, nil, func(context.Context, liveTokenRequest, time.Time) (string, error) {
			issued++
			return "auth_tokens/fake", nil
		}, func() time.Time { return now })
		b.challenges["nonce"] = pendingChallenge{expires: base.Add(challengeTTL)}
		session, _ := b.createSession("nonce")
		h := b.handler()
		accepted := 0
		for _, delay := range delays {
			now = now.Add(time.Duration(delay%16) * time.Second)
			response := do(h, "POST", "/v1/live-token", session, `{"targetLanguageCode":"en"}`)
			switch response.Code {
			case http.StatusOK:
				accepted++
			case http.StatusTooManyRequests:
			default:
				return false
			}
			if issued != accepted || issued > 4+int(now.Sub(base)/(10*time.Second)) {
				return false
			}
		}
		return true
	}
	if err := quick.Check(property, &quick.Config{MaxCount: 100, Rand: insecurerand.New(insecurerand.NewSource(2))}); err != nil {
		t.Fatal(err)
	}
}

func TestPersistentSessionAndProviderFailures(t *testing.T) {
	now := time.Now()
	issueErr := errQuota
	b := newBroker(owner{}, nil, func(context.Context, liveTokenRequest, time.Time) (string, error) {
		return "", issueErr
	}, func() time.Time { return now })
	b.challenges["nonce"] = pendingChallenge{expires: now.Add(challengeTTL)}
	session, _ := b.createSession("nonce")
	settings := `{"targetLanguageCode":"en"}`
	h := b.handler()
	requireStatus(t, do(h, "POST", "/v1/live-token", session, settings), http.StatusTooManyRequests)
	issueErr = errors.New("private upstream details")
	got := do(h, "POST", "/v1/live-token", session, settings)
	requireStatus(t, got, http.StatusBadGateway)
	if strings.Contains(got.Body.String(), "private upstream details") {
		t.Fatal("upstream error was disclosed")
	}
	now = now.AddDate(10, 0, 0)
	requireStatus(t, do(h, "POST", "/v1/live-token", session, settings), http.StatusBadGateway)
	requireStatus(t, do(h, "DELETE", "/v1/session", session, ""), http.StatusNoContent)
	requireStatus(t, do(h, "POST", "/v1/live-token", session, settings), http.StatusUnauthorized)
}

func do(h http.Handler, method, path, session, body string) *httptest.ResponseRecorder {
	req := httptest.NewRequest(method, path, strings.NewReader(body))
	if session != "" {
		req.Header.Set("Authorization", "Bearer "+session)
	}
	response := httptest.NewRecorder()
	h.ServeHTTP(response, req)
	return response
}

func doAuth(h http.Handler, path, peer, clientIP, body string) *httptest.ResponseRecorder {
	req := httptest.NewRequest(http.MethodPost, path, strings.NewReader(body))
	req.RemoteAddr = peer
	req.Header.Set("X-Translator-Client-IP", clientIP)
	response := httptest.NewRecorder()
	h.ServeHTTP(response, req)
	return response
}

func field(t *testing.T, response *httptest.ResponseRecorder, name string) string {
	t.Helper()
	var data map[string]string
	if err := json.Unmarshal(response.Body.Bytes(), &data); err != nil || data[name] == "" {
		t.Fatalf("missing response field %s", name)
	}
	return data[name]
}

func requireStatus(t *testing.T, response *httptest.ResponseRecorder, want int) {
	t.Helper()
	if response.Code != want {
		t.Fatalf("HTTP status = %d, want %d: %s", response.Code, want, response.Body.String())
	}
	if response.Header().Get("Cache-Control") != "no-store" {
		t.Fatal("missing no-store")
	}
}

func signFixture(t *testing.T, key *rsa.PrivateKey, claims map[string]any) string {
	t.Helper()
	payload, err := json.Marshal(claims)
	if err != nil {
		t.Fatal(err)
	}
	encode := base64.RawURLEncoding.EncodeToString
	raw := encode([]byte(`{"alg":"RS256","typ":"JWT"}`)) + "." + encode(payload)
	digest := sha256.Sum256([]byte(raw))
	sig, err := rsa.SignPKCS1v15(rand.Reader, key, crypto.SHA256, digest[:])
	if err != nil {
		t.Fatal(err)
	}
	return raw + "." + encode(sig)
}
