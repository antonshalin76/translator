use serde::{Deserialize, Deserializer, Serialize, Serializer};
use thiserror::Error;
use uuid::Uuid;

pub const DEFAULT_GEMINI_MODEL_ID: &str = "gemini-4-live-translate";
pub const DEFAULT_VOICE_CLONE_TTS_MODEL: &str = "gemini-3.8-flash-lite-tts";
pub const LOCAL_QWEN3_TTS_1_7B_MODEL: &str = "local-qwen3-tts-1.7b";
pub const LOCAL_POCKET_TTS_MODEL: &str = "local-pocket-tts-en";
pub const SUPPORTED_VOICE_CLONE_TTS_MODELS: &[&str] = &[
    "gemini-3.8-flash-lite-tts",
    "gemini-3.8-flash-tts",
    LOCAL_QWEN3_TTS_1_7B_MODEL,
    LOCAL_POCKET_TTS_MODEL,
];
pub const LOCAL_QWEN3_SUPPORTED_TARGET_LANGUAGES: &[&str] = &[
    "en", "ru", "de", "es", "fr", "it", "pt-BR", "ja", "ko", "zh-Hans",
];

pub fn is_local_voice_clone_tts_model(model: &str) -> bool {
    matches!(model, LOCAL_QWEN3_TTS_1_7B_MODEL | LOCAL_POCKET_TTS_MODEL)
}

pub const SUPPORTED_TARGET_LANGUAGES: &[&str] = &[
    "en", "ru", "de", "es", "fr", "it", "pt-BR", "pl", "uk", "tr", "zh-Hans", "ja", "ko", "ar",
    "hi", "nl", "sv", "cs", "he", "vi",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AudioDirection {
    #[serde(rename = "microphone")]
    Microphone,
    #[serde(rename = "speaker")]
    Speaker,
}

#[derive(Debug, Error, PartialEq, Eq)]
#[error("invalid BCP-47 target language code")]
pub struct TargetLanguageError;

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize)]
#[serde(transparent)]
pub struct TargetLanguageCode(String);

impl TargetLanguageCode {
    pub fn try_new(code: impl Into<String>) -> Result<Self, TargetLanguageError> {
        let code = code.into();
        if SUPPORTED_TARGET_LANGUAGES.contains(&code.as_str()) {
            Ok(Self(code))
        } else {
            Err(TargetLanguageError)
        }
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl<'de> Deserialize<'de> for TargetLanguageCode {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = String::deserialize(deserializer)?;
        Self::try_new(raw).map_err(serde::de::Error::custom)
    }
}

pub fn is_pinned_gemini_model_id(model_id: &str) -> bool {
    model_id == DEFAULT_GEMINI_MODEL_ID
}

fn deserialize_pinned_gemini_model_id<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: Deserializer<'de>,
{
    let raw = String::deserialize(deserializer)?;
    if is_pinned_gemini_model_id(&raw) {
        Ok(raw)
    } else {
        Err(serde::de::Error::custom("unsupported Gemini model_id"))
    }
}

#[derive(Debug, Error, PartialEq, Eq)]
#[error("unsupported voice clone TTS model")]
pub struct VoiceCloneTtsModelError;

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize)]
#[serde(transparent)]
pub struct VoiceCloneTtsModel(String);

impl VoiceCloneTtsModel {
    pub fn try_new(model: impl Into<String>) -> Result<Self, VoiceCloneTtsModelError> {
        let model = model.into();
        if SUPPORTED_VOICE_CLONE_TTS_MODELS.contains(&model.as_str()) {
            Ok(Self(model))
        } else {
            Err(VoiceCloneTtsModelError)
        }
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    pub fn is_local(&self) -> bool {
        is_local_voice_clone_tts_model(&self.0)
    }

    pub fn is_local_pocket(&self) -> bool {
        self.0 == LOCAL_POCKET_TTS_MODEL
    }

    pub fn supports_target_language(&self, target_language: &TargetLanguageCode) -> bool {
        !self.is_local_pocket() || target_language.as_str() == "en"
    }
}

impl Default for VoiceCloneTtsModel {
    fn default() -> Self {
        Self(DEFAULT_VOICE_CLONE_TTS_MODEL.to_owned())
    }
}

impl<'de> Deserialize<'de> for VoiceCloneTtsModel {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = String::deserialize(deserializer)?;
        Self::try_new(raw).map_err(serde::de::Error::custom)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SampleFormat {
    #[serde(rename = "s16le")]
    S16Le,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum PcmFormatError {
    #[error("unsupported sample rate")]
    SampleRate,
    #[error("unsupported channel count")]
    Channels,
    #[error("unsupported frame duration")]
    FrameDuration,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PcmFormat {
    sample_rate_hz: u32,
    channels: u8,
    sample_format: SampleFormat,
    frame_duration_ms: u16,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct UncheckedPcmFormat {
    sample_rate_hz: u32,
    channels: u8,
    sample_format: SampleFormat,
    frame_duration_ms: u16,
}

impl<'de> Deserialize<'de> for PcmFormat {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let unchecked = UncheckedPcmFormat::deserialize(deserializer)?;
        Self::try_new(
            unchecked.sample_rate_hz,
            unchecked.channels,
            unchecked.sample_format,
            unchecked.frame_duration_ms,
        )
        .map_err(serde::de::Error::custom)
    }
}

impl PcmFormat {
    pub fn try_new(
        sample_rate_hz: u32,
        channels: u8,
        sample_format: SampleFormat,
        frame_duration_ms: u16,
    ) -> Result<Self, PcmFormatError> {
        if !matches!(sample_rate_hz, 16_000 | 24_000 | 48_000) {
            return Err(PcmFormatError::SampleRate);
        }
        if !matches!(channels, 1 | 2) {
            return Err(PcmFormatError::Channels);
        }
        if !matches!(frame_duration_ms, 20 | 40 | 60 | 80 | 100) {
            return Err(PcmFormatError::FrameDuration);
        }
        Ok(Self {
            sample_rate_hz,
            channels,
            sample_format,
            frame_duration_ms,
        })
    }

    pub fn sample_rate_hz(&self) -> u32 {
        self.sample_rate_hz
    }

    pub fn channels(&self) -> u8 {
        self.channels
    }

    pub fn sample_format(&self) -> SampleFormat {
        self.sample_format
    }

    pub fn frame_duration_ms(&self) -> u16 {
        self.frame_duration_ms
    }
}

macro_rules! define_schema_version {
    ($name:ident, $wire_value:literal) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
        pub enum $name {
            #[serde(rename = $wire_value)]
            V1,
        }
    };
}

define_schema_version!(OpenSessionVersion, "translator.provider.open_session.v1");
define_schema_version!(
    SessionOpenedVersion,
    "translator.provider.session_opened.v1"
);
define_schema_version!(
    ProviderProbeRequestVersion,
    "translator.provider.probe_request.v1"
);
define_schema_version!(
    ProviderProbeResponseVersion,
    "translator.provider.probe_response.v1"
);
define_schema_version!(CloseSessionVersion, "translator.provider.close_session.v1");
define_schema_version!(
    CancelUtteranceVersion,
    "translator.provider.cancel_utterance.v1"
);
define_schema_version!(
    UpdateDebugTextVersion,
    "translator.provider.update_debug_text.v1"
);
define_schema_version!(ProviderInputVersion, "translator.provider.input.v1");
define_schema_version!(
    ProviderAudioDeltaVersion,
    "translator.provider.audio_delta.v1"
);
define_schema_version!(
    ProviderTranscriptDeltaVersion,
    "translator.provider.transcript_delta.v1"
);
define_schema_version!(
    ProviderTranslationDeltaVersion,
    "translator.provider.translation_delta.v1"
);
define_schema_version!(
    ProviderUtteranceFinalVersion,
    "translator.provider.utterance_final.v1"
);
define_schema_version!(
    SessionClosedVersion,
    "translator.provider.session_closed.v1"
);
define_schema_version!(ProviderHealthVersion, "translator.provider.health.v1");
define_schema_version!(ProviderLatencyVersion, "translator.provider.latency.v1");
define_schema_version!(ProviderErrorVersion, "translator.provider.error.v1");

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct OpenProviderSession {
    pub schema_version: OpenSessionVersion,
    pub session_id: Uuid,
    pub provider_id: ProviderId,
    pub model_id: String,
    pub direction_id: AudioDirection,
    pub target_language_code: TargetLanguageCode,
    pub echo_target_language: bool,
    pub requested_input_format: PcmFormat,
    pub requested_output_format: PcmFormat,
    pub debug_text_enabled: bool,
    pub voice_clone_enabled: bool,
    pub voice_clone_tts_model: VoiceCloneTtsModel,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct UncheckedOpenProviderSession {
    schema_version: OpenSessionVersion,
    session_id: Uuid,
    provider_id: ProviderId,
    #[serde(deserialize_with = "deserialize_pinned_gemini_model_id")]
    model_id: String,
    direction_id: AudioDirection,
    target_language_code: TargetLanguageCode,
    echo_target_language: bool,
    requested_input_format: PcmFormat,
    requested_output_format: PcmFormat,
    debug_text_enabled: bool,
    #[serde(default)]
    voice_clone_enabled: bool,
    #[serde(default)]
    voice_clone_tts_model: VoiceCloneTtsModel,
}

impl<'de> Deserialize<'de> for OpenProviderSession {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let unchecked = UncheckedOpenProviderSession::deserialize(deserializer)?;
        if unchecked.voice_clone_enabled && unchecked.direction_id != AudioDirection::Microphone {
            return Err(serde::de::Error::custom(
                "voice_clone_enabled is supported only for microphone direction",
            ));
        }
        if unchecked.voice_clone_enabled
            && !unchecked
                .voice_clone_tts_model
                .supports_target_language(&unchecked.target_language_code)
        {
            return Err(serde::de::Error::custom(
                "voice_clone_tts_model does not support the requested target_language_code",
            ));
        }
        Ok(Self {
            schema_version: unchecked.schema_version,
            session_id: unchecked.session_id,
            provider_id: unchecked.provider_id,
            model_id: unchecked.model_id,
            direction_id: unchecked.direction_id,
            target_language_code: unchecked.target_language_code,
            echo_target_language: unchecked.echo_target_language,
            requested_input_format: unchecked.requested_input_format,
            requested_output_format: unchecked.requested_output_format,
            debug_text_enabled: unchecked.debug_text_enabled,
            voice_clone_enabled: unchecked.voice_clone_enabled,
            voice_clone_tts_model: unchecked.voice_clone_tts_model,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProviderCapabilities {
    pub audio_output: RequiredTrue,
    pub transcript_delta: bool,
    pub translation_delta: bool,
    pub cancellation: bool,
    pub cloud_egress: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RequiredTrue;

impl Serialize for RequiredTrue {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_bool(true)
    }
}

impl<'de> Deserialize<'de> for RequiredTrue {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        if bool::deserialize(deserializer)? {
            Ok(Self)
        } else {
            Err(serde::de::Error::custom("value must be true"))
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProviderSessionOpened {
    pub schema_version: SessionOpenedVersion,
    pub session_id: Uuid,
    pub direction_id: AudioDirection,
    pub event_sequence: u64,
    pub negotiated_input_format: PcmFormat,
    pub negotiated_output_format: PcmFormat,
    pub capabilities: ProviderCapabilities,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProviderProbeRequest {
    pub schema_version: ProviderProbeRequestVersion,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProviderProbeResponse {
    pub schema_version: ProviderProbeResponseVersion,
    pub generation_id: Uuid,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CloseRequestReason {
    UserStop,
    RouteRemoved,
    DeviceUnavailable,
    ProviderSwitch,
    DaemonShutdown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionCloseReason {
    UserStop,
    RouteRemoved,
    DeviceUnavailable,
    ProviderSwitch,
    DaemonShutdown,
    ProviderFailure,
    CloseTimeout,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CloseProviderSession {
    pub schema_version: CloseSessionVersion,
    pub session_id: Uuid,
    pub reason: CloseRequestReason,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CancelReason {
    LatencyPolicy,
    RouteRemoved,
    UserInterrupt,
    QueueOverflow,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CancelUtterance {
    pub schema_version: CancelUtteranceVersion,
    pub session_id: Uuid,
    pub direction_id: AudioDirection,
    pub utterance_id: Uuid,
    pub reason: CancelReason,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UpdateDebugText {
    pub schema_version: UpdateDebugTextVersion,
    pub session_id: Uuid,
    pub enabled: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProviderInputFrame {
    pub schema_version: ProviderInputVersion,
    pub session_id: Uuid,
    pub direction_id: AudioDirection,
    pub stream_id: Uuid,
    pub utterance_id: Uuid,
    pub sequence: u64,
    pub capture_monotonic_ns: u64,
    #[serde(flatten)]
    pub format: PcmFormat,
    pub target_language_code: TargetLanguageCode,
    pub pcm: Vec<u8>,
    pub end_of_utterance: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProviderAudioDelta {
    pub schema_version: ProviderAudioDeltaVersion,
    pub session_id: Uuid,
    pub direction_id: AudioDirection,
    pub stream_id: Uuid,
    pub utterance_id: Uuid,
    pub sequence: u64,
    pub event_sequence: u64,
    pub provider_monotonic_ns: u64,
    #[serde(flatten)]
    pub format: PcmFormat,
    pub pcm: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProviderTranscriptDelta {
    pub schema_version: ProviderTranscriptDeltaVersion,
    pub session_id: Uuid,
    pub direction_id: AudioDirection,
    pub stream_id: Uuid,
    pub utterance_id: Uuid,
    pub event_sequence: u64,
    pub text: String,
    pub is_final: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProviderTranslationDelta {
    pub schema_version: ProviderTranslationDeltaVersion,
    pub session_id: Uuid,
    pub direction_id: AudioDirection,
    pub stream_id: Uuid,
    pub utterance_id: Uuid,
    pub event_sequence: u64,
    pub text: String,
    pub stable_prefix: bool,
    pub is_final: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UtteranceOutcome {
    Completed,
    Cancelled,
    Dropped,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProviderUtteranceFinal {
    pub schema_version: ProviderUtteranceFinalVersion,
    pub session_id: Uuid,
    pub direction_id: AudioDirection,
    pub stream_id: Uuid,
    pub utterance_id: Uuid,
    pub event_sequence: u64,
    pub final_audio_sequence: Option<u64>,
    pub outcome: UtteranceOutcome,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProviderSessionClosed {
    pub schema_version: SessionClosedVersion,
    pub session_id: Uuid,
    pub direction_id: AudioDirection,
    pub event_sequence: u64,
    pub reason: SessionCloseReason,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ProviderId {
    Gemini,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderState {
    Starting,
    Ready,
    Degraded,
    Backpressure,
    Restarting,
    Unavailable,
    Closed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModelKind {
    #[serde(rename = "speech_to_speech")]
    SpeechToSpeech,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelState {
    NotLoaded,
    Loading,
    Ready,
    Failed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ComputeDevice {
    Cloud,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelHealth {
    pub kind: ModelKind,
    pub id: String,
    pub state: ModelState,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub device: Option<ComputeDevice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub safe_error_code: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProviderQueues {
    pub provider_input_buffered_ms: u32,
    pub provider_output_buffered_ms: u32,
    pub queue_lag_ms: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProviderRetry {
    pub attempt: u32,
    pub next_retry_after_ms: u32,
    pub reason_code: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SafeErrorSummary {
    pub code: crate::SafeErrorCode,
    pub message: crate::SafeMessage,
    pub retryable: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProviderHealth {
    pub schema_version: ProviderHealthVersion,
    pub session_id: Uuid,
    pub direction_id: AudioDirection,
    pub event_sequence: u64,
    pub provider_id: ProviderId,
    pub provider_name: String,
    pub state: ProviderState,
    pub models: Vec<ModelHealth>,
    pub queues: ProviderQueues,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub retry: Option<ProviderRetry>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub safe_error: Option<SafeErrorSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_language: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProviderLatency {
    pub schema_version: ProviderLatencyVersion,
    pub session_id: Uuid,
    pub direction_id: AudioDirection,
    pub stream_id: Uuid,
    pub event_sequence: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub utterance_id: Option<Uuid>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub asr_first_text_ms: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub asr_final_text_ms: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mt_first_text_ms: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tts_first_audio_ms: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provider_total_ms: Option<u32>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pocket_tts_model_contract_is_local_english_only() {
        let pocket = VoiceCloneTtsModel::try_new(LOCAL_POCKET_TTS_MODEL).unwrap();
        assert!(pocket.is_local());
        assert!(pocket.is_local_pocket());
        assert!(is_local_voice_clone_tts_model(LOCAL_POCKET_TTS_MODEL));

        let qwen = VoiceCloneTtsModel::try_new(LOCAL_QWEN3_TTS_1_7B_MODEL).unwrap();
        assert!(qwen.is_local());
        assert!(!qwen.is_local_pocket());

        let cloud = VoiceCloneTtsModel::default();
        assert!(!cloud.is_local());
        assert!(!cloud.is_local_pocket());

        let en = TargetLanguageCode::try_new("en").unwrap();
        let ru = TargetLanguageCode::try_new("ru").unwrap();
        assert!(pocket.supports_target_language(&en));
        assert!(!pocket.supports_target_language(&ru));
        assert!(qwen.supports_target_language(&en));
        assert!(qwen.supports_target_language(&ru));
        assert!(cloud.supports_target_language(&ru));
    }

    #[test]
    fn open_provider_session_guards_pocket_tts_to_english_microphone() {
        let base = serde_json::json!({
            "schema_version": "translator.provider.open_session.v1",
            "session_id": Uuid::new_v4(),
            "provider_id": "gemini",
            "model_id": DEFAULT_GEMINI_MODEL_ID,
            "direction_id": "microphone",
            "target_language_code": "en",
            "echo_target_language": false,
            "requested_input_format": {
                "sample_rate_hz": 16000,
                "channels": 1,
                "sample_format": "s16le",
                "frame_duration_ms": 20
            },
            "requested_output_format": {
                "sample_rate_hz": 24000,
                "channels": 1,
                "sample_format": "s16le",
                "frame_duration_ms": 20
            },
            "debug_text_enabled": false,
            "voice_clone_enabled": true,
            "voice_clone_tts_model": LOCAL_POCKET_TTS_MODEL
        });

        let ok: OpenProviderSession = serde_json::from_value(base.clone())
            .expect("English microphone Pocket TTS session should deserialize");
        assert_eq!(ok.voice_clone_tts_model.as_str(), LOCAL_POCKET_TTS_MODEL);
        assert!(ok.voice_clone_enabled);

        let mut non_english_enabled = base.clone();
        non_english_enabled["target_language_code"] = serde_json::json!("ru");
        assert!(serde_json::from_value::<OpenProviderSession>(non_english_enabled).is_err());

        let mut non_english_disabled = base.clone();
        non_english_disabled["target_language_code"] = serde_json::json!("ru");
        non_english_disabled["voice_clone_enabled"] = serde_json::json!(false);
        let disabled: OpenProviderSession = serde_json::from_value(non_english_disabled)
            .expect("non-English session with disabled Pocket clone should deserialize");
        assert!(!disabled.voice_clone_enabled);
        assert_eq!(
            disabled.voice_clone_tts_model.as_str(),
            LOCAL_POCKET_TTS_MODEL
        );

        let mut speaker_enabled = base;
        speaker_enabled["direction_id"] = serde_json::json!("speaker");
        assert!(serde_json::from_value::<OpenProviderSession>(speaker_enabled).is_err());
    }
}
