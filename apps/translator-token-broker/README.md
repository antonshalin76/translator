# Translator token service

The Android app authenticates with Google Credential Manager. This service
validates the signed ID token, one-time challenge, and configured owner. It
returns a revocable device login and mints a constrained, single-use Gemini
Live Translate credential when the user starts audio translation.
The broker allows a burst of four credentials for the microphone and three
incoming Zoom voices. It replenishes one permit every ten seconds across
all signed-in devices. Google provider quotas still apply.

Update the broker before updating Android. The incoming `speaker` token
constrains Live Translate to Kore. The `native` microphone token leaves voice
replication to the model. Older clients can still use their previous modes.

For a saved Gemini voice, `POST /v1/voice` defaults to WAV. An exact
`Accept: application/vnd.translator.pcm` requests streamed mono PCM16LE
at 24 kHz. Each frame has a four-byte big-endian byte count followed by
at most 65,536 bytes of whole samples. The broker caps decoded audio at
1.5 MiB per request and the streamed provider JSON at 3 MiB to accommodate
repeated packet headers. Only a zero count after audio
indicates success. Treat an early disconnect as failure and avoid replaying
the phrase. Keep proxy response buffering off for this route.

## Configuration

- `GOOGLE_WEB_CLIENT_ID` must be the Web OAuth client ID used by Android.
- Set exactly one of `GOOGLE_ALLOWED_SUB` or `GOOGLE_ALLOWED_EMAIL`. Email uses
  a verified Gmail address or an exact, verified Google Workspace domain.
- The server listens at `127.0.0.1:8766` by default. Put it behind a trusted
  HTTPS endpoint.
- Keep the API key in the `gemini-api-key` systemd credential.
- Configure the optional `gemini-voice-id` credential for Gemini voice cloning.
  This mode sends the translated phrase to Gemini TTS with the configured voice.

The `deploy/` samples use systemd and Caddy. The environment files, key, and
voice ID belong under `/etc/translator-token-broker`. Put the credential files
under root ownership with mode 0600. For an installation without Gemini voice
cloning, omit the `gemini-voice-id` line from the systemd unit.

## Persistent sign-in

The systemd unit provisions a private directory at
`/var/lib/translator-token-broker`. For manual runs set `STATE_DIRECTORY` to
an absolute, service-owned directory with mode 0700. Run a single broker per
directory. The broker stores only SHA-256 login hashes and issue times in
`sessions.json` (0600), scoped to the configured owner and OAuth client.
Logins survive restarts with no age limit. Upgrading the old in-memory service
requires one sign-in. Changing the configured owner or OAuth client revokes
all previous logins. Google ID tokens and Gemini credentials still expire.

The existing hard limit is 64 logins. A switch authenticates the replacement
before retiring the previous login. At capacity an additional login is refused,
including a switch, and the existing login remains valid. Sign out an unused
device to free a slot. For a lost device, stop the service, then
match the login IDs on all retained phones under **Google account** against
the first 32 hex digits of the keys in `sessions`. Each ID must match exactly
one key. Preserve the matches. Only after confirming the lost entry, remove
its full key from `sessions` and atomically replace the file in the same
directory, preserving ownership and mode. Start the service and check
`/healthz` and the retained devices. Do not guess from timestamps or restore
an outdated registry that could re-enable revoked logins.

## Checks

```bash
go test -race ./...
go vet ./...
CGO_ENABLED=0 go build -trimpath -o translator-token-broker .
```
