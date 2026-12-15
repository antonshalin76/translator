# Translator token service

The Android app authenticates with Google Credential Manager. This service
validates the signed ID token, one-time challenge, and configured owner. It
returns an in-memory session token and mints a constrained, single-use Gemini
Live Translate credential when the user starts audio translation.

## Configuration

- `GOOGLE_WEB_CLIENT_ID` must be the Web OAuth client ID used by Android.
- Set exactly one of `GOOGLE_ALLOWED_SUB` or `GOOGLE_ALLOWED_EMAIL`. Email uses
  a verified Gmail address or an exact, verified Google Workspace domain.
- The server listens at `127.0.0.1:8766` by default. Put it behind a trusted
  HTTPS endpoint.
- Keep the API key in the `gemini-api-key` systemd credential.
- Configure the optional `gemini-voice-id` credential for Gemini voice cloning.
  This mode sends the translated phrase to Gemini TTS with the configured voice.
  Device synthesis keeps the sample and the synthesized waveform on Android.

The `deploy/` samples use systemd and Caddy. The environment files, key, and
voice ID belong under `/etc/translator-token-broker`. Put the credential files
under root ownership with mode 0600. For an installation without Gemini voice
cloning, omit the `gemini-voice-id` line from the systemd unit.

```bash
go test -race ./...
go vet ./...
CGO_ENABLED=0 go build -trimpath -o translator-token-broker .
```
