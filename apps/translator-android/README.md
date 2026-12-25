# Translator for Android

Sign in with your Google account, choose a target language, and start speaking.
The status shows the last spoken language Gemini detected for that stream.
In a translated call, microphone and incoming audio have separate indicators.
Incoming participants share one indicator when their audio is mixed.

Inside a call, **Hear** defaults to a single mixed stream. With the participants'
consent, you can select separate WebRTC tracks in the same prompt. Each incoming
track starts an independent Gemini session when speech arrives. Up to three
can run alongside the outgoing microphone, with separate charges. A track
can contain several people, a duplicate mix or a new speaker after a switch.
The tracks share your incoming language and volume settings. During setup
each receiver keeps up to 5.12 seconds of the most recent audio. It sends
the first buffered frame as soon as the connection is ready. A transport
failure or timeout allows one retry per receiver. A stalled track releases
its session after 12 seconds of inactivity at the next check. Returning
speech can start a new session while another track stays active.
A fourth track stops incoming translation and restores
site audio. To use a single mix, enable **Hear** again and select mixed audio.

For [Zoom voices](../translator-zoom/README.md), open a Zoom call inside Translator,
turn on **Hear** and select the voice matching option. Up to three anonymous
voices get independent Gemini sessions, each with a language and delay indicator.
The incoming target and levels apply to all three. This adds buffering and
may confuse overlapping speech. Get consent before sending audio to Gemini.

The app translates its own microphone input and plays the result on the device.
Use headphones to reduce feedback. You can change the target language and
outgoing voice during translation.

Sign-in persists across app and server restarts until you sign out or switch
accounts under **Google account**. Canceling a switch keeps the previous login.
The Android Keystore protects the saved login. Offline sign-out takes effect
locally immediately. Translator retries server revocation the next time it
opens. A server-side revocation or clearing app data requires a fresh sign-in.

## Calls inside Translator

On a stock phone, open **Microphone**, choose the target language and voice,
then choose a service under **Call with translation**.

| Service | How to start |
| --- | --- |
| Telegram | Sign in to Telegram Web K and use the phone icon in a chat. |
| WhatsApp | Link WhatsApp Web with your phone number or QR code, then call from a chat. Pinch to zoom the desktop page. |
| Google Meet | Paste a `meet.google.com` link or a meeting code such as `abc-defg-hij`. |
| Zoom | Enter a 9–11 digit meeting ID or a `zoom.us/j/…` invitation. A `pwd` parameter is passed to the Zoom Web App. |

Google Meet and Zoom require a meeting that allows browser guests. Join from
the embedded page and select the meeting's audio. Translator's Google sign-in
does not sign you into a meeting. The messaging services keep their own web
sessions. Use the service's settings to sign out or unlink a device.

Confirm the native microphone prompt when you are ready. A service may ask
for access during its pre-join screen and again when it reopens the microphone.
Only audio is available. Requests that require a camera are declined.

The two switches at the top of the call control translation independently.
**Me → EN** starts on and translates what you say. Turning this switch off
sends your original voice directly to the call. **Hear RU** starts off. With
the participants' consent, turn it on and confirm to send the remote WebRTC
audio to a separate Gemini session. This translation uses the standard voice
and plays only on your phone. Use headphones to prevent acoustic feedback.

Open **Sound** during a call to select each target language, the outgoing voice,
whether to repeat speech in the target language, and the four volume levels.
Languages, repeat and levels are remembered. A voice change here applies to
the current call. Volume changes apply immediately. A language, repeat or voice
change reconnects only its own translation session. Audio may pause briefly.

| Direction | Original | Translation |
| --- | ---: | ---: |
| Microphone → other participants | 0% | 100% |
| Other participants → speaker | 70% | 90% |

The levels apply while that direction is translated. A nonzero microphone
original level mixes your own voice into what other participants hear.
Turning a translation switch off restores the corresponding original sound
at normal volume. Muting a volume does not stop cloud processing.
If outgoing translation fails, its track stays silent until you resume.
If incoming translation fails or the last receiver ends, the app restores
normal site audio and switches incoming translation off.

Incoming translation needs an audio track on the main call page's WebRTC
connection. It waits if the service uses a different transport or a separate
frame. It never opens another microphone or captures the screen or other apps.

The call buffers up to 64 chunks of Gemini audio (about five seconds at full
chunk size). If playback falls further behind, it discards the oldest audio
to keep the conversation current. An interruption clears queued audio.

Keep the call window open. Use **Pause mic** in Translator to stop microphone
capture and outgoing translation. The incoming switch remains independent.
A site's mute button may silence the call while keeping the
microphone open. When the site disables its outgoing microphone track,
Translator releases the phone microphone. After leaving the call screen,
enable each direction again as needed. Closing the window ends both sessions.
Use a current Android System WebView. Calls made in separate
apps use their own microphone input and bypass Translator.

## Incoming audio

On Android 10 or later, choose **Incoming audio**, select the source app and
target language, then start translation and approve Android's capture prompt.
Open the selected app and play the media. Translator keeps running when you
switch apps and sends only eligible playback from the selected app to Gemini.
Until that app produces sound, capture stays local and no Live token is requested.
After 12 seconds of digital silence or missing audio, Translator closes the
incoming Live connection. Playback resumes translation automatically with the
same capture grant. Background sound counts as activity, even without speech.
During setup and reconnection the most recent three seconds of unsent audio are buffered.
Longer connection delays can clip the beginning. This applies to **Incoming
audio** only. Microphone and embedded call sessions run independently.
Change the source app or target language in Translator during playback. The
service keeps the current Android capture grant and replaces the audio session.
The incoming translation uses Gemini's voice. Adjust its volume in Translator
and adjust the original in the source app or Android sound controls. Stop from
Translator, the service notification when available, or Android's capture control.

## Live settings

You can edit either tab while translating. The stop button always identifies
the active direction. Changing microphone language, repeat or an available
voice automatically reconnects the microphone. Cloud cloning asks for
confirmation. Account changes require an idle mic.

The broker permits four immediate sessions and refills one slot every 10 seconds.
If all four have been used, Translator can wait twice for a slot. When changing
microphone language or repeat, the current stream continues during that wait.
Changing the source app, incoming language or voice stops the previous stream immediately. A newer
selection supersedes the previous one. Stop cancels pending changes.
Gemini quota errors are reported immediately.

## Outgoing voices

| Outgoing voice | Where synthesis runs |
| --- | --- |
| Live · match speaker tone | Gemini Live Translate, directly from the microphone |
| Gemini voice clone | Gemini TTS on the Translator server, using the configured saved voice |
| Pocket TTS · my voice on device (EN) | Full English model on ARM64, with a private WAV. See [setup and checks](../../docs/pocket-tts.md). |

When translating, the microphone stream goes directly to Gemini. In the Gemini voice clone mode,
the app also sends translated text to the Translator server for synthesis.
The updated [broker](../translator-token-broker/README.md) streams the result.
The app prebuffers at least 320 ms when the stream can keep up, or waits
for the end of a short phrase. Incoming translation always uses Kore.

For Pocket, choose English as the microphone target, then select Pocket TTS.
To change to another target, select a different voice first. Changing the
incoming language independently is always allowed. A Pocket fault stops that
direction without sending the reference or requesting cloud voice synthesis.

The Android build no longer offers Qwen3-TTS 1.7B. On a POCO X3 Pro it
took 15.68 seconds to render 1.84 seconds of speech even after warmup.
Upgrading leaves previously downloaded models and voice samples in private
app storage. It neither uploads the sample nor opts you into cloud cloning.

## Build and test

Use a full JDK 17 and Android SDK Platform 36. The app targets 64-bit Android
8.0 or later. For Zoom the Gradle build runs
`scripts/translator-zoom-assets` with Bash, curl and sha256sum, and packages
the pinned WeSpeaker model and sherpa-onnx library. Speech examples are only
included in the test APK. The [speech detector](../../docs/vad.md) uses a
separate verified model for passive measurements in each direction.

Register an Android OAuth client for `com.translator.audio` and the signing
certificate's SHA-1. Create a Web OAuth client in the same Google Cloud project.
Use the Web client ID in both the app and the
[Translator server](../translator-token-broker/README.md).

```bash
export TRANSLATOR_BROKER_URL=https://your-translator-host
export TRANSLATOR_GOOGLE_WEB_CLIENT_ID=your-web-client-id.apps.googleusercontent.com
./gradlew :app:testDebugUnitTest :app:assembleDebug :app:lintDebug
./gradlew :app:connectedDebugAndroidTest
adb install -r app/build/outputs/apk/debug/app-debug.apk
# Only on a disposable test device. This flow clears app data.
maestro test .maestro/voice-modes.yaml
```

Use the normal Gradle build above for the APKs in `build/outputs`. An IDE build
with an injected ABI may write only to `build/intermediates` and leave previous
output APKs in place.

The TLS fixtures test broker requests, microphone playback, and interruption.
`WebCallMicrophoneTest` validates links and cross-site isolation. It uses two
local WebRTC peers on offline test pages for all four services. It checks
16 kHz and 24 kHz fixtures, silence after a flush, receiver PCM at zero local
volume and original audio restoration. The TLS tests also run two simultaneous
language sessions and verify that stopping the mic keeps the listener alive.
The tests require an unlocked device and
microphone access. It does not place a live call.

To check the configured broker and a saved login on an idle test phone,
run the following after installing both debug APKs. This explicit network
test opens one incoming Gemini connection and supplies no audio.

```bash
adb -d shell am instrument -w -e liveSpeaker true \
  -e class com.translator.audio.LiveTranslationTest#liveBrokerAcceptsSavedLoginAndIncomingVoice \
  com.translator.audio.test/androidx.test.runner.AndroidJUnitRunner
```

For a live check, start a voice call from the embedded page and confirm that
the **Translate** switch stays visible. Ask a consenting participant to verify
the language they hear. This check passed in Telegram Web K for Russian
speech translated to English on a POCO X3 Pro running stock Android 12. Calls started in the
standalone Telegram app bypassed Translator on the same phone.

## Separate system virtual microphone prototype

The standard APK and its embedded calls do not require this prototype.

The Android 16 system variant adds **Virtual microphone** to the microphone
settings. Select the destination app and start translation before that app
opens its recorder. Translator sends translated PCM to an Android audio-policy
mix scoped to the chosen UID. The route is created after Gemini is ready and
removed when translation stops. The translation service keeps running while the
destination app is in the foreground.

Build with an Android 16 System SDK JAR and the same broker and Google settings
as the standard build.

```bash
export TRANSLATOR_ANDROID_SYSTEM_JAR=/path/to/android-36-system.jar
./gradlew :app:assembleSystemDebug :app:lintSystemDebug
```

Install the system APK as a privileged app in a test image with
`app/src/system/privapp-permissions-translator.xml` in the same partition's
permissions directory. The test image grants `MODIFY_AUDIO_ROUTING` for the
selected UID's route and `CAPTURE_AUDIO_OUTPUT` to keep the physical microphone
available during simultaneous recording. This route starts before the target app
opens its microphone. Apps that explicitly select a physical input need separate
verification.
