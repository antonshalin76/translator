use std::fmt;

use serde::Serialize;
use thiserror::Error;
use translator_audio::{PcmFrame, PcmFrameError, StreamPcmFormat};
use translator_core::{AudioDirection, TargetLanguageCode};
use translator_ipc::{
    ProviderSessionContract, ProviderValidationError,
    provider::{
        AudioDirection as ProviderDirection, CloseProviderSession, CloseRequestReason,
        OpenProviderSession, PcmFormat, ProviderId as ProviderProviderId, ProviderRequest,
        SafeErrorCode, SampleFormat, UpdateDebugText, UtteranceOutcome as ProviderUtteranceOutcome,
        provider_event, provider_request,
    },
};
use uuid::Uuid;

use crate::{ProviderStreamCoordinator, ProviderStreamCoordinatorError, WatchdogAction};

const OPEN_SCHEMA: &str = "translator.provider.open_session.v1";
const INPUT_SCHEMA: &str = "translator.provider.input.v1";
const CLOSE_SCHEMA: &str = "translator.provider.close_session.v1";
const DEBUG_SCHEMA: &str = "translator.provider.update_debug_text.v1";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DirectionRuntimeConfig {
    pub direction: AudioDirection,
    pub target_language: TargetLanguageCode,
    pub echo_target_language: bool,
    pub debug_text_enabled: bool,
    pub model_id: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SafeProviderErrorCode {
    ProviderUnavailable,
    UnsupportedLanguage,
    QueueOverflow,
    Cancelled,
    ProviderAuthFailed,
    RateLimited,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TerminalOutcome {
    Completed,
    Cancelled,
    Dropped,
}

#[derive(Clone, PartialEq, Eq)]
pub enum DirectionEffect {
    Playback {
        stream_id: Uuid,
        utterance_id: Uuid,
        frame: PcmFrame,
    },
    DebugTranscript {
        utterance_id: Uuid,
        text: String,
        is_final: bool,
    },
    DebugTranslation {
        utterance_id: Uuid,
        text: String,
        is_final: bool,
    },
    Latency {
        utterance_id: Option<Uuid>,
        tts_first_audio_ms: Option<u32>,
        provider_total_ms: Option<u32>,
    },
    ProviderError {
        utterance_id: Option<Uuid>,
        code: SafeProviderErrorCode,
        retryable: bool,
    },
    UtteranceTerminalOutcome {
        utterance_id: Uuid,
        outcome: TerminalOutcome,
    },
    UtteranceTerminal {
        utterance_id: Uuid,
    },
    SessionClosed,
}

impl fmt::Debug for DirectionEffect {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Playback {
                stream_id,
                utterance_id,
                frame,
            } => formatter
                .debug_struct("Playback")
                .field("stream_id", stream_id)
                .field("utterance_id", utterance_id)
                .field("sequence", &frame.sequence())
                .finish(),
            Self::DebugTranscript {
                utterance_id,
                is_final,
                ..
            } => formatter
                .debug_struct("DebugTranscript")
                .field("utterance_id", utterance_id)
                .field("text", &"[REDACTED]")
                .field("is_final", is_final)
                .finish(),
            Self::DebugTranslation {
                utterance_id,
                is_final,
                ..
            } => formatter
                .debug_struct("DebugTranslation")
                .field("utterance_id", utterance_id)
                .field("text", &"[REDACTED]")
                .field("is_final", is_final)
                .finish(),
            Self::Latency {
                utterance_id,
                tts_first_audio_ms,
                provider_total_ms,
            } => formatter
                .debug_struct("Latency")
                .field("utterance_id", utterance_id)
                .field("tts_first_audio_ms", tts_first_audio_ms)
                .field("provider_total_ms", provider_total_ms)
                .finish(),
            Self::ProviderError {
                utterance_id,
                code,
                retryable,
            } => formatter
                .debug_struct("ProviderError")
                .field("utterance_id", utterance_id)
                .field("code", code)
                .field("retryable", retryable)
                .finish(),
            Self::UtteranceTerminalOutcome {
                utterance_id,
                outcome,
            } => formatter
                .debug_struct("UtteranceTerminalOutcome")
                .field("utterance_id", utterance_id)
                .field("outcome", outcome)
                .finish(),
            Self::UtteranceTerminal { utterance_id } => formatter
                .debug_struct("UtteranceTerminal")
                .field("utterance_id", utterance_id)
                .finish(),
            Self::SessionClosed => formatter.write_str("SessionClosed"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DirectionWatchdogEffect {
    Send(ProviderRequest),
    PurgeAndSend(ProviderRequest),
    RestartSidecar,
}

#[derive(Debug, PartialEq, Eq, Error)]
pub enum DirectionSessionError {
    #[error("capture frame format does not match provider input contract")]
    InvalidInputFormat,
    #[error("provider audio frame is invalid")]
    InvalidProviderAudio,
    #[error("provider metadata is invalid")]
    InvalidProviderMetadata,
    #[error(transparent)]
    Coordinator(#[from] ProviderStreamCoordinatorError),
}

impl From<PcmFrameError> for DirectionSessionError {
    fn from(_: PcmFrameError) -> Self {
        Self::InvalidProviderAudio
    }
}

pub struct DirectionSession {
    config: DirectionRuntimeConfig,
    contract: ProviderSessionContract,
    coordinator: ProviderStreamCoordinator,
    utterance_id: Uuid,
    next_input_sequence: u64,
    stream_registered: bool,
}

impl DirectionSession {
    pub fn new(config: DirectionRuntimeConfig) -> Self {
        let session_id = Uuid::new_v4();
        let stream_id = Uuid::new_v4();
        let utterance_id = Uuid::new_v4();
        let contract = ProviderSessionContract {
            session_id,
            stream_id,
            provider_id: ProviderProviderId::Gemini,
            direction_id: provider_direction(config.direction),
            target_language_code: config.target_language.clone(),
            echo_target_language: config.echo_target_language,
            model_id: Some(config.model_id.clone()),
            input_format: provider_input_pcm_format(),
            output_format: provider_output_pcm_format(),
            debug_text_enabled: config.debug_text_enabled,
        };
        let coordinator = ProviderStreamCoordinator::new(contract.clone());
        Self {
            config,
            contract,
            coordinator,
            utterance_id,
            next_input_sequence: 0,
            stream_registered: false,
        }
    }

    pub const fn session_id(&self) -> Uuid {
        self.contract.session_id
    }

    pub const fn stream_id(&self) -> Uuid {
        self.contract.stream_id
    }

    pub const fn utterance_id(&self) -> Uuid {
        self.utterance_id
    }

    pub const fn provider_contract(&self) -> &ProviderSessionContract {
        &self.contract
    }

    pub fn open_request(&self) -> ProviderRequest {
        ProviderRequest {
            request: Some(provider_request::Request::OpenSession(
                OpenProviderSession {
                    schema_version: OPEN_SCHEMA.into(),
                    session_id: self.session_id().to_string(),
                    provider_id: self.contract.provider_id.into(),
                    model_id: self.config.model_id.clone(),
                    direction_id: self.contract.direction_id.into(),
                    target_language_code: self.contract.target_language_code.as_str().to_owned(),
                    echo_target_language: self.config.echo_target_language,
                    requested_input_format: Some(self.contract.input_format),
                    requested_output_format: Some(self.contract.output_format),
                    debug_text_enabled: self.config.debug_text_enabled,
                },
            )),
        }
    }

    pub fn handle_capture_frame(
        &mut self,
        frame: PcmFrame,
    ) -> Result<ProviderRequest, DirectionSessionError> {
        if frame.format() != StreamPcmFormat::provider_input_default() {
            return Err(DirectionSessionError::InvalidInputFormat);
        }
        let capture_monotonic_ns = frame.capture_monotonic_ns();
        self.ensure_stream_registered(capture_monotonic_ns)?;
        let request = ProviderRequest {
            request: Some(provider_request::Request::InputFrame(
                translator_ipc::provider::ProviderInputFrame {
                    schema_version: INPUT_SCHEMA.into(),
                    session_id: self.session_id().to_string(),
                    direction_id: self.contract.direction_id.into(),
                    stream_id: self.stream_id().to_string(),
                    utterance_id: self.utterance_id.to_string(),
                    sequence: self.next_input_sequence,
                    capture_monotonic_ns,
                    sample_rate_hz: frame.format().sample_rate_hz(),
                    channels: u32::from(frame.format().channels()),
                    sample_format: SampleFormat::S16le.into(),
                    frame_duration_ms: u32::from(frame.format().frame_duration_ms()),
                    target_language_code: self.contract.target_language_code.as_str().to_owned(),
                    pcm: frame.into_pcm(),
                    end_of_utterance: false,
                },
            )),
        };
        self.next_input_sequence = self.next_input_sequence.saturating_add(1);
        Ok(request)
    }

    pub fn update_debug_text_request(&mut self, enabled: bool) -> ProviderRequest {
        self.config.debug_text_enabled = enabled;
        self.coordinator.set_debug_text_enabled(enabled);
        ProviderRequest {
            request: Some(provider_request::Request::UpdateDebugText(
                UpdateDebugText {
                    schema_version: DEBUG_SCHEMA.into(),
                    session_id: self.session_id().to_string(),
                    enabled,
                },
            )),
        }
    }

    pub fn handle_provider_event(
        &mut self,
        event: &translator_ipc::provider::ProviderEvent,
        now_ns: u64,
    ) -> Result<Vec<DirectionEffect>, DirectionSessionError> {
        if let Err(error) = self.coordinator.validate_event(event, now_ns) {
            if error
                == ProviderStreamCoordinatorError::Validation(
                    ProviderValidationError::CancelledAudio,
                )
            {
                return Ok(Vec::new());
            }
            return Err(error.into());
        }
        let Some(kind) = event.event.as_ref() else {
            return Ok(Vec::new());
        };
        match kind {
            provider_event::Event::SessionOpened(_) => {
                self.ensure_stream_registered(now_ns)?;
                Ok(Vec::new())
            }
            provider_event::Event::AudioDelta(value) => {
                let stream_id =
                    Uuid::parse_str(&value.stream_id).map_err(|_| Self::invalid_audio())?;
                let utterance_id =
                    Uuid::parse_str(&value.utterance_id).map_err(|_| Self::invalid_audio())?;
                let pcm = self
                    .coordinator
                    .consume_receive_audio(stream_id, utterance_id)?;
                let frame = PcmFrame::try_new(
                    value.sequence,
                    value.provider_monotonic_ns,
                    StreamPcmFormat::provider_output_default(),
                    pcm,
                )?;
                Ok(vec![DirectionEffect::Playback {
                    stream_id,
                    utterance_id,
                    frame,
                }])
            }
            provider_event::Event::TranscriptDelta(value) => {
                Ok(vec![DirectionEffect::DebugTranscript {
                    utterance_id: parse_utterance(&value.utterance_id)?,
                    text: value.text.clone(),
                    is_final: value.is_final,
                }])
            }
            provider_event::Event::TranslationDelta(value) => {
                Ok(vec![DirectionEffect::DebugTranslation {
                    utterance_id: parse_utterance(&value.utterance_id)?,
                    text: value.text.clone(),
                    is_final: value.is_final,
                }])
            }
            provider_event::Event::Latency(value) => Ok(vec![DirectionEffect::Latency {
                utterance_id: value
                    .utterance_id
                    .as_deref()
                    .map(parse_utterance)
                    .transpose()?,
                tts_first_audio_ms: value.tts_first_audio_ms,
                provider_total_ms: value.provider_total_ms,
            }]),
            provider_event::Event::Error(value) => Ok(vec![DirectionEffect::ProviderError {
                utterance_id: value
                    .utterance_id
                    .as_deref()
                    .map(parse_utterance)
                    .transpose()?,
                code: safe_provider_error_code(value.code)?,
                retryable: value.retryable,
            }]),
            provider_event::Event::UtteranceFinal(value) => {
                let utterance_id = parse_utterance(&value.utterance_id)?;
                let outcome = terminal_outcome(value.outcome)?;
                Ok(vec![
                    DirectionEffect::UtteranceTerminalOutcome {
                        utterance_id,
                        outcome,
                    },
                    DirectionEffect::UtteranceTerminal { utterance_id },
                ])
            }
            provider_event::Event::SessionClosed(_) => Ok(vec![DirectionEffect::SessionClosed]),
            provider_event::Event::Health(_) => Ok(Vec::new()),
        }
    }

    pub fn poll(
        &mut self,
        now_ns: u64,
    ) -> Result<Vec<DirectionWatchdogEffect>, DirectionSessionError> {
        let actions = self.coordinator.poll(now_ns)?;
        let effects = actions
            .into_iter()
            .filter_map(|action| match action {
                WatchdogAction::CloseProviderSession { .. } => {
                    Some(DirectionWatchdogEffect::PurgeAndSend(
                        self.close_request(CloseRequestReason::ProviderSwitch),
                    ))
                }
                WatchdogAction::RestartSidecar { .. } => {
                    Some(DirectionWatchdogEffect::RestartSidecar)
                }
                WatchdogAction::CancelUtterance { .. } => None,
            })
            .collect();
        Ok(effects)
    }

    pub fn close_request(&self, reason: CloseRequestReason) -> ProviderRequest {
        ProviderRequest {
            request: Some(provider_request::Request::CloseSession(
                CloseProviderSession {
                    schema_version: CLOSE_SCHEMA.into(),
                    session_id: self.session_id().to_string(),
                    reason: reason.into(),
                },
            )),
        }
    }

    fn ensure_stream_registered(&mut self, now_ns: u64) -> Result<(), DirectionSessionError> {
        if !self.stream_registered {
            self.coordinator
                .start_utterance(self.stream_id(), self.utterance_id, now_ns)?;
            self.stream_registered = true;
        }
        Ok(())
    }

    const fn invalid_audio() -> DirectionSessionError {
        DirectionSessionError::InvalidProviderAudio
    }
}

fn parse_utterance(value: &str) -> Result<Uuid, DirectionSessionError> {
    Uuid::parse_str(value).map_err(|_| DirectionSessionError::InvalidProviderAudio)
}

fn safe_provider_error_code(value: i32) -> Result<SafeProviderErrorCode, DirectionSessionError> {
    match SafeErrorCode::try_from(value)
        .map_err(|_| DirectionSessionError::InvalidProviderMetadata)?
    {
        SafeErrorCode::ProviderUnavailable => Ok(SafeProviderErrorCode::ProviderUnavailable),
        SafeErrorCode::UnsupportedLanguage => Ok(SafeProviderErrorCode::UnsupportedLanguage),
        SafeErrorCode::QueueOverflow => Ok(SafeProviderErrorCode::QueueOverflow),
        SafeErrorCode::Cancelled => Ok(SafeProviderErrorCode::Cancelled),
        SafeErrorCode::ProviderAuthFailed => Ok(SafeProviderErrorCode::ProviderAuthFailed),
        SafeErrorCode::RateLimited => Ok(SafeProviderErrorCode::RateLimited),
        SafeErrorCode::Unspecified => Err(DirectionSessionError::InvalidProviderMetadata),
    }
}

fn terminal_outcome(value: i32) -> Result<TerminalOutcome, DirectionSessionError> {
    match ProviderUtteranceOutcome::try_from(value)
        .map_err(|_| DirectionSessionError::InvalidProviderMetadata)?
    {
        ProviderUtteranceOutcome::Completed => Ok(TerminalOutcome::Completed),
        ProviderUtteranceOutcome::Cancelled => Ok(TerminalOutcome::Cancelled),
        ProviderUtteranceOutcome::Dropped => Ok(TerminalOutcome::Dropped),
        ProviderUtteranceOutcome::Unspecified => {
            Err(DirectionSessionError::InvalidProviderMetadata)
        }
    }
}

const fn provider_input_pcm_format() -> PcmFormat {
    let input = StreamPcmFormat::provider_input_default();
    PcmFormat {
        sample_rate_hz: input.sample_rate_hz(),
        channels: input.channels() as u32,
        sample_format: SampleFormat::S16le as i32,
        frame_duration_ms: input.frame_duration_ms() as u32,
    }
}

const fn provider_output_pcm_format() -> PcmFormat {
    let output = StreamPcmFormat::provider_output_default();
    PcmFormat {
        sample_rate_hz: output.sample_rate_hz(),
        channels: output.channels() as u32,
        sample_format: SampleFormat::S16le as i32,
        frame_duration_ms: output.frame_duration_ms() as u32,
    }
}

const fn provider_direction(value: AudioDirection) -> ProviderDirection {
    match value {
        AudioDirection::Microphone => ProviderDirection::Microphone,
        AudioDirection::Speaker => ProviderDirection::Speaker,
    }
}
