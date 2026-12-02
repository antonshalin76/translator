use std::collections::{HashMap, VecDeque};

use thiserror::Error;
use translator_ipc::{
    ProviderEventValidator, ProviderSessionContract, ProviderValidationError,
    provider::{ProviderEvent, UtteranceOutcome, provider_event},
};
use uuid::Uuid;

pub const MAX_RECEIVE_BUFFERED_MS: u32 = 10_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum WatchdogError {
    #[error("watchdog utterance is unknown")]
    UnknownUtterance,
    #[error("watchdog utterance already exists")]
    DuplicateUtterance,
    #[error("watchdog stream does not match")]
    StreamMismatch,
    #[error("watchdog expected a completed or dropped final")]
    InvalidOutcome,
    #[error("watchdog session is terminal")]
    SessionTerminal,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SessionPhase {
    Active,
    Terminal,
}

#[derive(Clone)]
pub struct ProviderAudioWatchdog {
    session_id: Uuid,
    utterances: HashMap<Uuid, Uuid>,
    session_phase: SessionPhase,
}

impl ProviderAudioWatchdog {
    pub fn new(session_id: Uuid) -> Self {
        Self {
            session_id,
            utterances: HashMap::new(),
            session_phase: SessionPhase::Active,
        }
    }

    pub fn start_utterance(
        &mut self,
        stream_id: Uuid,
        utterance_id: Uuid,
        _capture_ns: u64,
    ) -> Result<(), WatchdogError> {
        self.require_active_session()?;
        if self.utterances.contains_key(&utterance_id) {
            return Err(WatchdogError::DuplicateUtterance);
        }
        self.utterances.insert(utterance_id, stream_id);
        Ok(())
    }

    pub fn record_completed_final(
        &mut self,
        stream_id: Uuid,
        utterance_id: Uuid,
    ) -> Result<(), WatchdogError> {
        self.require_active_session()?;
        let watched_stream = self
            .utterances
            .get(&utterance_id)
            .copied()
            .ok_or(WatchdogError::UnknownUtterance)?;
        if watched_stream != stream_id {
            return Err(WatchdogError::StreamMismatch);
        }
        self.utterances.remove(&utterance_id);
        Ok(())
    }

    pub fn disarm_utterance(
        &mut self,
        stream_id: Uuid,
        utterance_id: Uuid,
    ) -> Result<(), WatchdogError> {
        let watched_stream = self
            .utterances
            .get(&utterance_id)
            .copied()
            .ok_or(WatchdogError::UnknownUtterance)?;
        if watched_stream != stream_id {
            return Err(WatchdogError::StreamMismatch);
        }
        self.utterances.remove(&utterance_id);
        Ok(())
    }

    pub fn disarm_session(&mut self) {
        self.utterances.clear();
        self.session_phase = SessionPhase::Terminal;
    }

    pub fn record_session_closed(&mut self, session_id: Uuid) -> Result<(), WatchdogError> {
        if session_id != self.session_id {
            return Err(WatchdogError::StreamMismatch);
        }
        self.disarm_session();
        Ok(())
    }

    pub fn active_utterance_count(&self) -> usize {
        self.utterances.len()
    }

    fn check_audio_delta(&self, stream_id: Uuid, utterance_id: Uuid) -> Result<(), WatchdogError> {
        self.require_active_session()?;
        let watched_stream = self
            .utterances
            .get(&utterance_id)
            .copied()
            .ok_or(WatchdogError::UnknownUtterance)?;
        if watched_stream != stream_id {
            return Err(WatchdogError::StreamMismatch);
        }
        Ok(())
    }

    fn check_final(
        &self,
        stream_id: Uuid,
        utterance_id: Uuid,
        outcome: UtteranceOutcome,
    ) -> Result<(), WatchdogError> {
        self.require_active_session()?;
        let watched_stream = self
            .utterances
            .get(&utterance_id)
            .copied()
            .ok_or(WatchdogError::UnknownUtterance)?;
        if watched_stream != stream_id {
            return Err(WatchdogError::StreamMismatch);
        }
        match outcome {
            UtteranceOutcome::Completed | UtteranceOutcome::Dropped => Ok(()),
            UtteranceOutcome::Cancelled | UtteranceOutcome::Unspecified => {
                Err(WatchdogError::InvalidOutcome)
            }
        }
    }

    fn session_accepts_events(&self) -> bool {
        self.session_phase == SessionPhase::Active
    }

    fn require_active_session(&self) -> Result<(), WatchdogError> {
        if self.session_phase == SessionPhase::Active {
            Ok(())
        } else {
            Err(WatchdogError::SessionTerminal)
        }
    }
}

#[derive(Debug, PartialEq, Eq, Error)]
pub enum ProviderStreamCoordinatorError {
    #[error(transparent)]
    Watchdog(#[from] WatchdogError),
    #[error(transparent)]
    Validation(#[from] ProviderValidationError),
    #[error("provider receive buffer is empty")]
    ReceiveBufferEmpty,
    #[error("provider event identifier is invalid")]
    InvalidIdentifier,
}

pub struct ProviderStreamCoordinator {
    watchdog: ProviderAudioWatchdog,
    validator: ProviderEventValidator,
    receive_buffers: HashMap<(Uuid, Uuid), ReceiveBuffer>,
    dropped_receive_frames: u64,
}

#[derive(Default)]
struct ReceiveBuffer {
    frames: VecDeque<BufferedFrame>,
    buffered_ms: u32,
}

struct BufferedFrame {
    pcm: Vec<u8>,
    duration_ms: u32,
}

impl ProviderStreamCoordinator {
    pub fn new(contract: ProviderSessionContract) -> Self {
        Self {
            watchdog: ProviderAudioWatchdog::new(contract.session_id),
            validator: ProviderEventValidator::new(contract),
            receive_buffers: HashMap::new(),
            dropped_receive_frames: 0,
        }
    }

    pub fn set_debug_text_enabled(&mut self, enabled: bool) {
        self.validator.set_debug_text_enabled(enabled);
    }

    pub fn start_utterance(
        &mut self,
        stream_id: Uuid,
        utterance_id: Uuid,
        capture_ns: u64,
    ) -> Result<(), ProviderStreamCoordinatorError> {
        self.watchdog
            .start_utterance(stream_id, utterance_id, capture_ns)?;
        if let Err(error) = self.validator.record_input(utterance_id, capture_ns) {
            let _ = self.watchdog.disarm_utterance(stream_id, utterance_id);
            return Err(error.into());
        }
        Ok(())
    }

    fn buffer_receive_audio(
        &mut self,
        stream_id: Uuid,
        utterance_id: Uuid,
        pcm: Vec<u8>,
        frame_duration_ms: u32,
    ) {
        if frame_duration_ms > MAX_RECEIVE_BUFFERED_MS {
            self.dropped_receive_frames = self.dropped_receive_frames.saturating_add(1);
            return;
        }
        let buffer = self
            .receive_buffers
            .entry((stream_id, utterance_id))
            .or_default();
        while buffer.buffered_ms.saturating_add(frame_duration_ms) > MAX_RECEIVE_BUFFERED_MS {
            let Some(evicted) = buffer.frames.pop_front() else {
                break;
            };
            buffer.buffered_ms = buffer.buffered_ms.saturating_sub(evicted.duration_ms);
            self.dropped_receive_frames = self.dropped_receive_frames.saturating_add(1);
        }
        buffer.buffered_ms = buffer.buffered_ms.saturating_add(frame_duration_ms);
        buffer.frames.push_back(BufferedFrame {
            pcm,
            duration_ms: frame_duration_ms,
        });
    }

    pub fn consume_receive_audio(
        &mut self,
        stream_id: Uuid,
        utterance_id: Uuid,
    ) -> Result<Vec<u8>, ProviderStreamCoordinatorError> {
        let key = (stream_id, utterance_id);
        let buffer = self
            .receive_buffers
            .get_mut(&key)
            .ok_or(ProviderStreamCoordinatorError::ReceiveBufferEmpty)?;
        let frame = buffer
            .frames
            .pop_front()
            .ok_or(ProviderStreamCoordinatorError::ReceiveBufferEmpty)?;
        buffer.buffered_ms = buffer.buffered_ms.saturating_sub(frame.duration_ms);
        if buffer.frames.is_empty() {
            self.receive_buffers.remove(&key);
        }
        Ok(frame.pcm)
    }

    pub fn receive_buffered_frames(&self, stream_id: Uuid, utterance_id: Uuid) -> usize {
        self.receive_buffers
            .get(&(stream_id, utterance_id))
            .map_or(0, |buffer| buffer.frames.len())
    }

    pub const fn dropped_receive_frames(&self) -> u64 {
        self.dropped_receive_frames
    }

    pub fn validate_event(
        &mut self,
        event: &ProviderEvent,
        now_ns: u64,
    ) -> Result<(), ProviderStreamCoordinatorError> {
        let event_kind = event
            .event
            .as_ref()
            .ok_or(ProviderValidationError::MissingEvent)?;
        if !self.watchdog.session_accepts_events()
            && !matches!(event_kind, provider_event::Event::SessionClosed(_))
        {
            return Err(WatchdogError::SessionTerminal.into());
        }
        match event_kind {
            provider_event::Event::AudioDelta(value) => {
                let stream_id = parse_uuid(&value.stream_id)?;
                let utterance_id = parse_uuid(&value.utterance_id)?;
                self.watchdog.check_audio_delta(stream_id, utterance_id)?;
                self.validator.validate(event, now_ns)?;
                self.buffer_receive_audio(
                    stream_id,
                    utterance_id,
                    value.pcm.clone(),
                    value.frame_duration_ms,
                );
            }
            provider_event::Event::UtteranceFinal(value) => {
                let stream_id = parse_uuid(&value.stream_id)?;
                let utterance_id = parse_uuid(&value.utterance_id)?;
                let outcome = UtteranceOutcome::try_from(value.outcome)
                    .map_err(|_| ProviderValidationError::InvalidOutcome)?;
                self.watchdog
                    .check_final(stream_id, utterance_id, outcome)?;
                self.validator.validate(event, now_ns)?;
                self.watchdog
                    .record_completed_final(stream_id, utterance_id)?;
                if outcome != UtteranceOutcome::Completed {
                    self.receive_buffers.remove(&(stream_id, utterance_id));
                }
            }
            provider_event::Event::SessionClosed(value) => {
                self.validator.validate(event, now_ns)?;
                self.watchdog
                    .record_session_closed(parse_uuid(&value.session_id)?)?;
                self.receive_buffers.clear();
            }
            _ => self.validator.validate(event, now_ns)?,
        }
        Ok(())
    }

    pub fn watchdog(&self) -> &ProviderAudioWatchdog {
        &self.watchdog
    }
}

fn parse_uuid(value: &str) -> Result<Uuid, ProviderStreamCoordinatorError> {
    Uuid::parse_str(value).map_err(|_| ProviderStreamCoordinatorError::InvalidIdentifier)
}
