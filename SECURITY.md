# Security Policy

## Supported Scope

Security reports are accepted for the current `main` branch and recent tagged releases after the first public release.

## Reporting

Send security reports to Anton Shalin at `anton.shalin@gmail.com`.

Do not include real meeting audio, transcripts, translation text, API keys, bearer tokens, private call links, or screenshots containing private data in a public issue. Use a private report channel for sensitive details.

## Project Security Model

- The control API is local-only and must bind to loopback addresses.
- Control requests use a bearer token stored in the user runtime directory.
- The Tauri frontend must not store provider credentials or raw PCM.
- Cloud speech translation (`gemini-4-live-translate` on Google Gemini Live API) runs only while the user explicitly starts a translation or round-trip session, and the UI/status always surfaces `audio_leaves_machine: true`.
- Audio, transcripts, and translations are not persisted by default.
- Debug capture and debug text are explicit opt-in modes (off by default) and must remain isolated from normal status/SSE responses.

## Secret Handling

Use `.env` or a user-level service override outside the repository for local credentials (`GEMINI_API_KEY`) and server-side replicated voice identifiers (`VOICE_ID`). `.env` is ignored; `.env.example` documents variable names without values. `VOICE_ID` never leaves the Python sidecar except as boolean `voice_clone_available` status.

If a real key is ever committed or pasted into a public issue, rotate it immediately before continuing work.
