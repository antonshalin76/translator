package main

import (
	"bytes"
	"context"
	"encoding/json"
	"math/rand"
	"net/http"
	"os"
	"path/filepath"
	"testing"
	"testing/quick"
	"time"
)

func privateState(t *testing.T) string {
	t.Helper()
	dir := filepath.Join(t.TempDir(), "state")
	if err := os.Mkdir(dir, 0700); err != nil {
		t.Fatal(err)
	}
	return dir
}

func startStoredBroker(t *testing.T, dir, subject, audience string) *broker {
	t.Helper()
	b := newBroker(owner{subject: subject}, nil, func(context.Context, liveTokenRequest, time.Time) (string, error) {
		return "auth_tokens/test", nil
	}, time.Now)
	if err := b.openSessions(dir, audience); err != nil {
		t.Fatal(err)
	}
	return b
}

func signInFixture(t *testing.T, b *broker) string {
	t.Helper()
	b.challenges["nonce"] = pendingChallenge{expires: b.now().Add(challengeTTL)}
	token, status := b.createSession("nonce")
	if token == "" || status != http.StatusOK {
		t.Fatal("fixture could not sign in")
	}
	return token
}

func TestSessionRegistryRestartAndRevocation(t *testing.T) {
	dir := privateState(t)
	restart := func() *broker { return startStoredBroker(t, dir, "owner", "app") }
	b := restart()
	first, second := signInFixture(t, b), signInFixture(t, b)
	info, err := os.Stat(b.sessionFile)
	if err != nil || info.Mode().Perm() != 0600 {
		t.Fatal("session file must be private")
	}
	data, err := os.ReadFile(b.sessionFile)
	if err != nil || bytes.Contains(data, []byte(first)) || bytes.Contains(data, []byte(second)) {
		t.Fatal("unexpected registry contents")
	}
	const settings = `{"targetLanguageCode":"en"}`
	h := restart().handler()
	requireStatus(t, do(h, "POST", "/v1/live-token", first, settings), http.StatusOK)
	requireStatus(t, do(h, "DELETE", "/v1/session", first, ""), http.StatusNoContent)
	h = restart().handler()
	requireStatus(t, do(h, "POST", "/v1/live-token", first, settings), http.StatusUnauthorized)
	requireStatus(t, do(h, "POST", "/v1/live-token", second, settings), http.StatusOK)
	other := startStoredBroker(t, dir, "owner", "other-app")
	if other.validSession(digest(second)) || restart().validSession(digest(second)) {
		t.Fatal("a change in Google client must revoke previous logins")
	}
	third := signInFixture(t, restart())
	if startStoredBroker(t, dir, "another-owner", "app").validSession(digest(third)) {
		t.Fatal("a different owner retained a previous login")
	}
}

func TestOfflineRevocationAndStorageErrors(t *testing.T) {
	dir := privateState(t)
	b := startStoredBroker(t, dir, "owner", "app")
	lost, kept := signInFixture(t, b), signInFixture(t, b)
	data, err := os.ReadFile(b.sessionFile)
	var saved loginRegistry
	if err != nil || json.Unmarshal(data, &saved) != nil {
		t.Fatal("could not load offline registry")
	}
	delete(saved.Sessions, digest(lost))
	data, err = json.Marshal(saved)
	if err != nil || os.WriteFile(b.sessionFile, data, 0600) != nil {
		t.Fatal("could not revoke lost phone")
	}
	b = startStoredBroker(t, dir, "owner", "app")
	if b.validSession(digest(lost)) || !b.validSession(digest(kept)) {
		t.Fatal("targeted revocation did not survive restart")
	}
	path := b.sessionFile
	b.sessionFile = filepath.Join(dir, "missing", "registry")
	requireStatus(t, do(b.handler(), "DELETE", "/v1/session", kept, ""), http.StatusServiceUnavailable)
	b.challenges["nonce"] = pendingChallenge{expires: b.now().Add(challengeTTL)}
	if token, code := b.createSession("nonce"); code != http.StatusServiceUnavailable || token != "" ||
		len(b.sessions) != 1 || !b.validSession(digest(kept)) {
		t.Fatal("failed write changed active sessions")
	}
	if err := os.WriteFile(path, []byte("{"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := b.openSessions(dir, "app"); err == nil {
		t.Fatal("accepted a damaged login registry")
	}
}

func TestLoginDurationDoesNotAffectRevocation(t *testing.T) {
	property := func(years uint8, revoke bool) bool {
		now := time.Unix(1000, 0)
		b := newBroker(owner{}, nil, nil, func() time.Time { return now })
		session := signInFixture(t, b)
		now = now.AddDate(int(years), 0, 1)
		if revoke {
			do(b.handler(), "DELETE", "/v1/session", session, "")
		}
		now = now.AddDate(1, 0, 0)
		return b.validSession(digest(session)) == !revoke
	}
	if err := quick.Check(property, &quick.Config{MaxCount: 100, Rand: rand.New(rand.NewSource(5))}); err != nil {
		t.Fatal(err)
	}
}

func TestFullRegistryPreservesSignInsUntilExplicitRemoval(t *testing.T) {
	dir := privateState(t)
	restart := func() *broker { return startStoredBroker(t, dir, "owner", "app") }
	b := restart()
	var logins []string
	for i := 0; i < maxSessions; i++ {
		logins = append(logins, signInFixture(t, b))
	}
	b.challenges["next"] = pendingChallenge{expires: b.now().Add(challengeTTL)}
	if token, code := b.createSession("next"); code != http.StatusTooManyRequests || token != "" {
		t.Fatal("an extra login bypassed the registry limit")
	}
	b = restart()
	for _, login := range logins {
		if !b.validSession(digest(login)) {
			t.Fatal("denied sign-in invalidated an existing login")
		}
	}
	requireStatus(t, do(b.handler(), "DELETE", "/v1/session", logins[0], ""), http.StatusNoContent)
	signInFixture(t, b)
	if len(restart().sessions) != maxSessions {
		t.Fatal("an explicitly released slot could not be reused")
	}
}
