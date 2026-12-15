package main

import (
	"net/http"
	"net/netip"
	"time"

	"golang.org/x/time/rate"
)

const (
	proxyClientIPHeader    = "X-Translator-Client-IP"
	authClientTTL          = 5 * time.Minute
	maxAuthClients         = 512
	maxChallengesPerClient = 4
	maxActiveVerifications = 4
)

type authClient struct {
	rate      *rate.Limiter
	lastSeen  time.Time
	verifying bool
}

type pendingChallenge struct {
	client  netip.Addr
	expires time.Time
}

func requestIP(r *http.Request) netip.Addr {
	peer, _ := netip.ParseAddrPort(r.RemoteAddr)
	ip := peer.Addr().Unmap()
	if ip.IsLoopback() {
		// Caddy replaces this header rather than forwarding a caller's value.
		if forwarded, err := netip.ParseAddr(r.Header.Get(proxyClientIPHeader)); err == nil && forwarded.Zone() == "" {
			return forwarded.Unmap()
		}
	}
	return ip
}

func (b *broker) allowAuthRequest(ip netip.Addr) *authClient {
	b.mu.Lock()
	defer b.mu.Unlock()
	now := b.now()

	client := b.authClients[ip]
	if client == nil {
		for address, tracked := range b.authClients {
			if !tracked.verifying && now.Sub(tracked.lastSeen) >= authClientTTL {
				delete(b.authClients, address)
			}
		}
		if len(b.authClients) >= maxAuthClients {
			return nil
		}
		client = &authClient{rate: rate.NewLimiter(rate.Every(2*time.Second), 8)}
		b.authClients[ip] = client
	}
	client.lastSeen = now
	if !client.rate.AllowN(now, 1) {
		return nil
	}
	return client
}

func (b *broker) createChallenge(ip netip.Addr) (string, bool) {
	b.mu.Lock()
	defer b.mu.Unlock()
	now := b.now()

	clientPending := 0
	for nonce, challenge := range b.challenges {
		if !now.Before(challenge.expires) {
			delete(b.challenges, nonce)
		} else if challenge.client == ip {
			clientPending++
		}
	}
	if clientPending >= maxChallengesPerClient || len(b.challenges) >= maxPendingChallenges {
		return "", false
	}
	nonce := randomCredential()
	b.challenges[nonce] = pendingChallenge{client: ip, expires: now.Add(challengeTTL)}
	return nonce, true
}

func (b *broker) beginVerification(client *authClient) bool {
	b.mu.Lock()
	defer b.mu.Unlock()
	if client.verifying || b.activeVerifications >= maxActiveVerifications {
		return false
	}
	client.verifying = true
	b.activeVerifications++
	return true
}

func (b *broker) endVerification(client *authClient) {
	b.mu.Lock()
	defer b.mu.Unlock()
	client.verifying = false
	b.activeVerifications--
}
