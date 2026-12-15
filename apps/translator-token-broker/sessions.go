package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"time"
)

// Single-writer registry for the configured owner. Values are issue times for
// device identification, never expiry dates. The bearer stays on the phone.
type loginRegistry struct {
	Scope    string               `json:"scope"`
	Sessions map[string]time.Time `json:"sessions"`
}

func digest(value string) string {
	sum := sha256.Sum256([]byte(value))
	return hex.EncodeToString(sum[:])
}

func (b *broker) openSessions(dir, audience string) error {
	if !filepath.IsAbs(dir) {
		return errors.New("STATE_DIRECTORY must point to a private absolute directory")
	}
	info, err := os.Stat(dir)
	if err != nil || !info.IsDir() || info.Mode().Perm()&0077 != 0 {
		return errors.New("STATE_DIRECTORY must be accessible only to the service")
	}
	b.sessionFile = filepath.Join(dir, "sessions.json")
	b.sessionScope = digest(audience + "\x00" + b.owner.subject + "\x00" + b.owner.email)
	data, err := os.ReadFile(b.sessionFile)
	if errors.Is(err, os.ErrNotExist) {
		return b.saveSessions()
	}
	if err != nil {
		return err
	}
	var saved loginRegistry
	if json.Unmarshal(data, &saved) != nil || saved.Sessions == nil || len(saved.Sessions) > maxSessions ||
		!validDigest(saved.Scope) {
		return errors.New("invalid login registry")
	}
	for key := range saved.Sessions {
		if !validDigest(key) {
			return errors.New("invalid login entry")
		}
	}
	if saved.Scope != b.sessionScope {
		// An owner or OAuth client change invalidates all previous grants.
		clear(b.sessions)
		return b.saveSessions()
	}
	b.sessions = saved.Sessions
	return nil
}

func validDigest(key string) bool {
	_, err := hex.DecodeString(key)
	return len(key) == 2*sha256.Size && err == nil
}

// Called before serving or under b.mu. Publish the new file only after its
// entire contents have been written. A failed write leaves the old file intact.
func (b *broker) saveSessions() error {
	if b.sessionFile == "" { // isolated in-memory broker tests
		return nil
	}
	f, err := os.CreateTemp(filepath.Dir(b.sessionFile), ".logins-*")
	if err != nil {
		return err
	}
	defer os.Remove(f.Name())
	err = json.NewEncoder(f).Encode(loginRegistry{b.sessionScope, b.sessions})
	if err == nil {
		err = f.Sync()
	}
	if closeErr := f.Close(); err == nil {
		err = closeErr
	}
	if err != nil {
		return err
	}
	return os.Rename(f.Name(), b.sessionFile)
}
