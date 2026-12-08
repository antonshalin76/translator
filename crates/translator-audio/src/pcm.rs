use std::{collections::VecDeque, process::Stdio, time::Duration};

use thiserror::Error;
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    process::{Child, ChildStdin, ChildStdout, Command},
};
use uuid::Uuid;
use webrtc_vad::{SampleRate, Vad, VadMode};

const MAX_BUFFERED_MS: u32 = 400;
const CAPTURE_LATENCY_MS: u16 = 20;
const CAPTURE_PROCESS_TIME_MS: u16 = 10;
const PLAYBACK_LATENCY_MS: u16 = 160;
const PLAYBACK_PROCESS_TIME_MS: u16 = 20;
pub const PLAYBACK_WRITE_TIMEOUT: Duration = Duration::from_secs(2);
const DEFAULT_SPEECH_CONFIRMATION_FRAMES: usize = 10;
const MIN_SPEECH_CONFIRMATION_FRAMES: usize = 3;
const MAX_SPEECH_CONFIRMATION_FRAMES: usize = 25;
const END_OF_UTTERANCE_SILENCE_FRAMES: usize = 15;
const ADAPTIVE_END_OF_UTTERANCE_SILENCE_FRAMES: usize = 6;
const DEFAULT_MIN_UTTERANCE_FRAMES: usize = 125;
const MIN_MIN_UTTERANCE_FRAMES: usize = 50;
const DEFAULT_MAX_UTTERANCE_FRAMES: usize = 300;
const MIN_MAX_UTTERANCE_FRAMES: usize = 200;
const MAX_MAX_UTTERANCE_FRAMES: usize = 1_500;
const DEFAULT_MIN_VOICE_RMS: f64 = 300.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamPcmFormat {
    sample_rate_hz: u32,
    channels: u8,
    frame_duration_ms: u16,
}

impl StreamPcmFormat {
    pub const fn provider_default() -> Self {
        Self::provider_input_default()
    }

    pub const fn provider_input_default() -> Self {
        Self {
            sample_rate_hz: 16_000,
            channels: 1,
            frame_duration_ms: 20,
        }
    }

    pub const fn provider_output_default() -> Self {
        Self {
            sample_rate_hz: 24_000,
            channels: 1,
            frame_duration_ms: 20,
        }
    }

    pub const fn sample_rate_hz(self) -> u32 {
        self.sample_rate_hz
    }

    pub const fn channels(self) -> u8 {
        self.channels
    }

    pub const fn frame_duration_ms(self) -> u16 {
        self.frame_duration_ms
    }

    pub const fn frame_bytes(self) -> usize {
        (self.sample_rate_hz as usize * self.channels as usize * 2)
            * self.frame_duration_ms as usize
            / 1_000
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PcmFrame {
    sequence: u64,
    capture_monotonic_ns: u64,
    format: StreamPcmFormat,
    pcm: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum PcmFrameError {
    #[error("PCM frame byte length does not match its format")]
    InvalidByteLength,
}

impl PcmFrame {
    pub fn try_new(
        sequence: u64,
        capture_monotonic_ns: u64,
        format: StreamPcmFormat,
        pcm: Vec<u8>,
    ) -> Result<Self, PcmFrameError> {
        if pcm.len() != format.frame_bytes() {
            return Err(PcmFrameError::InvalidByteLength);
        }
        Ok(Self {
            sequence,
            capture_monotonic_ns,
            format,
            pcm,
        })
    }

    pub const fn sequence(&self) -> u64 {
        self.sequence
    }

    pub const fn capture_monotonic_ns(&self) -> u64 {
        self.capture_monotonic_ns
    }

    pub const fn format(&self) -> StreamPcmFormat {
        self.format
    }

    pub fn pcm(&self) -> &[u8] {
        &self.pcm
    }

    pub fn into_pcm(self) -> Vec<u8> {
        self.pcm
    }
}

#[derive(Debug)]
pub struct BoundedPcmQueue {
    frames: VecDeque<PcmFrame>,
    max_buffered_ms: u32,
    buffered_ms: u32,
    dropped_frames: u64,
}

impl Default for BoundedPcmQueue {
    fn default() -> Self {
        Self::with_capacity_ms(MAX_BUFFERED_MS)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("PCM queue exceeds maximum capacity")]
pub struct PcmQueueOverflow(pub PcmFrame);

impl BoundedPcmQueue {
    pub const fn with_capacity_ms(max_buffered_ms: u32) -> Self {
        Self {
            frames: VecDeque::new(),
            max_buffered_ms,
            buffered_ms: 0,
            dropped_frames: 0,
        }
    }

    pub fn push(&mut self, frame: PcmFrame) -> Result<(), PcmQueueOverflow> {
        let duration_ms = u32::from(frame.format.frame_duration_ms);
        if self.buffered_ms.saturating_add(duration_ms) > self.max_buffered_ms {
            self.dropped_frames = self.dropped_frames.saturating_add(1);
            return Err(PcmQueueOverflow(frame));
        }
        self.buffered_ms += duration_ms;
        self.frames.push_back(frame);
        Ok(())
    }

    pub fn push_dropping_oldest(&mut self, frame: PcmFrame) -> u64 {
        let duration_ms = u32::from(frame.format.frame_duration_ms);
        if duration_ms > self.max_buffered_ms {
            self.dropped_frames = self.dropped_frames.saturating_add(1);
            return 1;
        }
        let mut evicted = 0_u64;
        while self.buffered_ms.saturating_add(duration_ms) > self.max_buffered_ms {
            let Some(dropped) = self.pop() else {
                break;
            };
            let _ = dropped;
            self.dropped_frames = self.dropped_frames.saturating_add(1);
            evicted = evicted.saturating_add(1);
        }
        self.buffered_ms += duration_ms;
        self.frames.push_back(frame);
        evicted
    }

    pub fn pop(&mut self) -> Option<PcmFrame> {
        let frame = self.frames.pop_front()?;
        self.buffered_ms = self
            .buffered_ms
            .saturating_sub(u32::from(frame.format.frame_duration_ms));
        Some(frame)
    }

    pub fn clear(&mut self) {
        self.frames.clear();
        self.buffered_ms = 0;
    }

    pub const fn buffered_ms(&self) -> u32 {
        self.buffered_ms
    }

    pub const fn dropped_frames(&self) -> u64 {
        self.dropped_frames
    }

    pub fn len(&self) -> usize {
        self.frames.len()
    }

    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CaptureEvent {
    SpeechStarted {
        stream_id: Uuid,
        utterance_id: Uuid,
        capture_monotonic_ns: u64,
    },
    Frame {
        stream_id: Uuid,
        utterance_id: Uuid,
        frame: PcmFrame,
        end_of_utterance: bool,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum VadError {
    #[error("VAD requires 16 kHz mono 20 ms S16LE PCM")]
    UnsupportedFormat,
    #[error("VAD rejected the PCM frame")]
    InvalidFrame,
}

pub trait VoiceDetector {
    fn is_voice(&mut self, samples: &[i16]) -> Result<bool, VadError>;
}

pub struct WebRtcVoiceDetector {
    vad: Vad,
    min_voice_rms: f64,
}

impl WebRtcVoiceDetector {
    pub fn aggressive() -> Self {
        Self {
            vad: Vad::new_with_rate_and_mode(SampleRate::Rate16kHz, VadMode::VeryAggressive),
            min_voice_rms: configured_min_voice_rms(),
        }
    }
}

impl Default for WebRtcVoiceDetector {
    fn default() -> Self {
        Self::aggressive()
    }
}

impl VoiceDetector for WebRtcVoiceDetector {
    fn is_voice(&mut self, samples: &[i16]) -> Result<bool, VadError> {
        let vad_voice = self
            .vad
            .is_voice_segment(samples)
            .map_err(|()| VadError::InvalidFrame)?;
        Ok(vad_voice && rms(samples) >= self.min_voice_rms)
    }
}

fn configured_min_voice_rms() -> f64 {
    std::env::var("TRANSLATOR_VAD_MIN_RMS")
        .ok()
        .and_then(|value| value.parse::<f64>().ok())
        .filter(|value| value.is_finite() && *value >= 0.0)
        .unwrap_or(DEFAULT_MIN_VOICE_RMS)
}

fn configured_speech_confirmation_frames() -> usize {
    std::env::var("TRANSLATOR_VAD_CONFIRMATION_FRAMES")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|value| {
            (MIN_SPEECH_CONFIRMATION_FRAMES..=MAX_SPEECH_CONFIRMATION_FRAMES).contains(value)
        })
        .unwrap_or(DEFAULT_SPEECH_CONFIRMATION_FRAMES)
}

fn configured_max_utterance_frames() -> usize {
    std::env::var("TRANSLATOR_VAD_MAX_UTTERANCE_MS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .map(|value| value / StreamPcmFormat::provider_default().frame_duration_ms as usize)
        .filter(|value| (MIN_MAX_UTTERANCE_FRAMES..=MAX_MAX_UTTERANCE_FRAMES).contains(value))
        .unwrap_or(DEFAULT_MAX_UTTERANCE_FRAMES)
}

fn configured_min_utterance_frames(max_utterance_frames: usize) -> usize {
    std::env::var("TRANSLATOR_VAD_MIN_UTTERANCE_MS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .map(|value| value / StreamPcmFormat::provider_default().frame_duration_ms as usize)
        .filter(|value| *value >= MIN_MIN_UTTERANCE_FRAMES)
        .map(|value| value.min(max_utterance_frames))
        .unwrap_or(DEFAULT_MIN_UTTERANCE_FRAMES.min(max_utterance_frames))
}

fn configured_adaptive_silence_frames() -> usize {
    std::env::var("TRANSLATOR_VAD_ADAPTIVE_SILENCE_MS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .map(|value| value / StreamPcmFormat::provider_default().frame_duration_ms as usize)
        .map(|value| value.clamp(1, END_OF_UTTERANCE_SILENCE_FRAMES))
        .unwrap_or(ADAPTIVE_END_OF_UTTERANCE_SILENCE_FRAMES)
}

pub fn pcm_rms_i16(pcm: &[u8]) -> f64 {
    let sample_count = pcm.len() / 2;
    if sample_count == 0 {
        return 0.0;
    }
    let power = pcm
        .chunks_exact(2)
        .map(|bytes| f64::from(i16::from_le_bytes([bytes[0], bytes[1]])))
        .map(|sample| sample * sample)
        .sum::<f64>()
        / sample_count as f64;
    power.sqrt()
}

fn rms(samples: &[i16]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let power = samples
        .iter()
        .map(|sample| f64::from(*sample) * f64::from(*sample))
        .sum::<f64>()
        / samples.len() as f64;
    power.sqrt()
}

pub struct SpeechSegmenter<D> {
    stream_id: Uuid,
    detector: D,
    speech_confirmation_frames: usize,
    utterance_id: Option<Uuid>,
    pending_speech: Vec<PcmFrame>,
    trailing_silence: Vec<PcmFrame>,
    active_frames: usize,
    min_utterance_frames: usize,
    max_utterance_frames: usize,
    adaptive_silence_frames: usize,
    rearm_silence_frames: Option<usize>,
}

impl<D: VoiceDetector> SpeechSegmenter<D> {
    pub fn new(stream_id: Uuid, detector: D) -> Self {
        Self::with_confirmation_frames(stream_id, detector, configured_speech_confirmation_frames())
    }

    #[doc(hidden)]
    pub fn with_confirmation_frames(
        stream_id: Uuid,
        detector: D,
        speech_confirmation_frames: usize,
    ) -> Self {
        let max_utterance_frames = configured_max_utterance_frames();
        Self::with_confirmation_and_adaptive_frames(
            stream_id,
            detector,
            speech_confirmation_frames,
            configured_min_utterance_frames(max_utterance_frames),
            max_utterance_frames,
            configured_adaptive_silence_frames(),
        )
    }

    #[doc(hidden)]
    pub fn with_confirmation_and_max_frames(
        stream_id: Uuid,
        detector: D,
        speech_confirmation_frames: usize,
        max_utterance_frames: usize,
    ) -> Self {
        Self::with_confirmation_and_adaptive_frames(
            stream_id,
            detector,
            speech_confirmation_frames,
            max_utterance_frames,
            max_utterance_frames,
            END_OF_UTTERANCE_SILENCE_FRAMES,
        )
    }

    #[doc(hidden)]
    pub fn with_confirmation_and_adaptive_frames(
        stream_id: Uuid,
        detector: D,
        speech_confirmation_frames: usize,
        min_utterance_frames: usize,
        max_utterance_frames: usize,
        adaptive_silence_frames: usize,
    ) -> Self {
        let speech_confirmation_frames = speech_confirmation_frames.clamp(
            MIN_SPEECH_CONFIRMATION_FRAMES,
            MAX_SPEECH_CONFIRMATION_FRAMES,
        );
        let max_utterance_frames =
            max_utterance_frames.clamp(MIN_MAX_UTTERANCE_FRAMES, MAX_MAX_UTTERANCE_FRAMES);
        let min_utterance_frames =
            min_utterance_frames.clamp(speech_confirmation_frames, max_utterance_frames);
        let adaptive_silence_frames =
            adaptive_silence_frames.clamp(1, END_OF_UTTERANCE_SILENCE_FRAMES);
        Self {
            stream_id,
            detector,
            speech_confirmation_frames,
            utterance_id: None,
            pending_speech: Vec::with_capacity(speech_confirmation_frames),
            trailing_silence: Vec::with_capacity(END_OF_UTTERANCE_SILENCE_FRAMES),
            active_frames: 0,
            min_utterance_frames,
            max_utterance_frames,
            adaptive_silence_frames,
            rearm_silence_frames: None,
        }
    }

    pub const fn stream_id(&self) -> Uuid {
        self.stream_id
    }

    pub fn process(&mut self, frame: PcmFrame) -> Result<Vec<CaptureEvent>, VadError> {
        if frame.format != StreamPcmFormat::provider_default() {
            return Err(VadError::UnsupportedFormat);
        }
        let samples = s16le_samples(frame.pcm());
        let voice = self.detector.is_voice(&samples)?;
        if let Some(silence_frames) = self.rearm_silence_frames {
            let silence_frames = if voice {
                0
            } else {
                silence_frames.saturating_add(1)
            };
            self.rearm_silence_frames =
                (silence_frames < END_OF_UTTERANCE_SILENCE_FRAMES).then_some(silence_frames);
            return Ok(Vec::new());
        }
        if let Some(utterance_id) = self.utterance_id {
            return Ok(self.process_active(frame, voice, utterance_id));
        }
        Ok(self.process_idle(frame, voice))
    }

    fn process_idle(&mut self, frame: PcmFrame, voice: bool) -> Vec<CaptureEvent> {
        if !voice {
            self.pending_speech.clear();
            return Vec::new();
        }
        self.pending_speech.push(frame);
        if self.pending_speech.len() < self.speech_confirmation_frames {
            return Vec::new();
        }
        let utterance_id = Uuid::new_v4();
        self.utterance_id = Some(utterance_id);
        self.active_frames = self.pending_speech.len();
        let capture_monotonic_ns = self.pending_speech[0].capture_monotonic_ns;
        let mut events = Vec::with_capacity(self.pending_speech.len() + 1);
        events.push(CaptureEvent::SpeechStarted {
            stream_id: self.stream_id,
            utterance_id,
            capture_monotonic_ns,
        });
        events.extend(
            self.pending_speech
                .drain(..)
                .map(|frame| CaptureEvent::Frame {
                    stream_id: self.stream_id,
                    utterance_id,
                    frame,
                    end_of_utterance: false,
                }),
        );
        events
    }

    fn process_active(
        &mut self,
        frame: PcmFrame,
        voice: bool,
        utterance_id: Uuid,
    ) -> Vec<CaptureEvent> {
        if voice {
            self.active_frames = self.active_frames.saturating_add(1);
            let mut events = self
                .trailing_silence
                .drain(..)
                .map(|frame| CaptureEvent::Frame {
                    stream_id: self.stream_id,
                    utterance_id,
                    frame,
                    end_of_utterance: false,
                })
                .collect::<Vec<_>>();
            events.push(CaptureEvent::Frame {
                stream_id: self.stream_id,
                utterance_id,
                frame,
                end_of_utterance: false,
            });
            if self.active_frames >= self.max_utterance_frames {
                self.finish_forced_utterance(&mut events);
            }
            return events;
        }
        self.trailing_silence.push(frame);
        self.active_frames = self.active_frames.saturating_add(1);
        let silence_frames = if self.active_frames >= self.min_utterance_frames {
            self.adaptive_silence_frames
        } else {
            END_OF_UTTERANCE_SILENCE_FRAMES
        };
        if self.trailing_silence.len() < silence_frames {
            if self.active_frames >= self.max_utterance_frames {
                return self.finish_with_trailing_silence(utterance_id, true);
            }
            return Vec::new();
        }
        self.finish_with_trailing_silence(utterance_id, false)
    }

    fn finish_with_trailing_silence(
        &mut self,
        utterance_id: Uuid,
        forced: bool,
    ) -> Vec<CaptureEvent> {
        let last = self
            .trailing_silence
            .pop()
            .expect("EOU silence threshold is non-zero");
        let mut events = self
            .trailing_silence
            .drain(..)
            .map(|frame| CaptureEvent::Frame {
                stream_id: self.stream_id,
                utterance_id,
                frame,
                end_of_utterance: false,
            })
            .collect::<Vec<_>>();
        events.push(CaptureEvent::Frame {
            stream_id: self.stream_id,
            utterance_id,
            frame: last,
            end_of_utterance: true,
        });
        self.utterance_id = None;
        self.active_frames = 0;
        if forced {
            self.rearm_silence_frames = Some(0);
        }
        events
    }

    fn finish_forced_utterance(&mut self, events: &mut [CaptureEvent]) {
        let CaptureEvent::Frame {
            end_of_utterance, ..
        } = events
            .last_mut()
            .expect("an active voice frame always emits a capture frame")
        else {
            unreachable!("an active voice frame cannot emit SpeechStarted");
        };
        *end_of_utterance = true;
        self.utterance_id = None;
        self.active_frames = 0;
    }
}

fn s16le_samples(bytes: &[u8]) -> Vec<i16> {
    bytes
        .chunks_exact(2)
        .map(|sample| i16::from_le_bytes([sample[0], sample[1]]))
        .collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PulsePcmOperation {
    Capture,
    Playback,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PulsePcmCommand {
    operation: PulsePcmOperation,
    program: &'static str,
    arguments: Vec<String>,
}

impl PulsePcmCommand {
    pub fn capture(device: &str, stream_name: &str) -> Self {
        Self::new(
            PulsePcmOperation::Capture,
            "parec",
            device,
            stream_name,
            StreamPcmFormat::provider_input_default().sample_rate_hz(),
        )
    }

    pub fn playback(device: &str, stream_name: &str) -> Self {
        Self::playback_with_rate(
            device,
            stream_name,
            StreamPcmFormat::provider_input_default().sample_rate_hz(),
        )
    }

    pub fn playback_provider_output(device: &str, stream_name: &str) -> Self {
        Self::playback_with_rate(
            device,
            stream_name,
            StreamPcmFormat::provider_output_default().sample_rate_hz(),
        )
    }

    pub fn playback_with_rate(device: &str, stream_name: &str, sample_rate_hz: u32) -> Self {
        Self::new(
            PulsePcmOperation::Playback,
            "pacat",
            device,
            stream_name,
            sample_rate_hz,
        )
    }

    pub fn virtual_peer_playback(device: &str, session_id: Uuid) -> Self {
        let mut command = Self::new(
            PulsePcmOperation::Playback,
            "pacat",
            device,
            "translator-virtual-peer",
            StreamPcmFormat::provider_input_default().sample_rate_hz(),
        );
        command.arguments.retain(|argument| {
            argument != "--client-name=translator-daemon"
                && !argument.starts_with("--property=module-stream-restore.id=")
        });
        command
            .arguments
            .push("--client-name=translator-virtual-peer".to_owned());
        command
            .arguments
            .push("--property=module-stream-restore.id=translator-virtual-peer".to_owned());
        command
            .arguments
            .push("--property=translator.test_profile=human_round_trip".to_owned());
        command.arguments.push(format!(
            "--property=translator.self_test_session={session_id}"
        ));
        command
    }

    fn new(
        operation: PulsePcmOperation,
        program: &'static str,
        device: &str,
        stream_name: &str,
        sample_rate_hz: u32,
    ) -> Self {
        let (mode, latency_ms, process_time_ms) = match operation {
            PulsePcmOperation::Capture => ("--record", CAPTURE_LATENCY_MS, CAPTURE_PROCESS_TIME_MS),
            PulsePcmOperation::Playback => (
                "--playback",
                PLAYBACK_LATENCY_MS,
                PLAYBACK_PROCESS_TIME_MS,
            ),
        };
        Self {
            operation,
            program,
            arguments: vec![
                mode.to_owned(),
                format!("--device={device}"),
                "--raw".to_owned(),
                "--format=s16le".to_owned(),
                format!("--rate={sample_rate_hz}"),
                "--channels=1".to_owned(),
                "--channel-map=mono".to_owned(),
                format!("--latency-msec={latency_ms}"),
                format!("--process-time-msec={process_time_ms}"),
                "--client-name=translator-daemon".to_owned(),
                format!("--stream-name={stream_name}"),
                "--property=translator.owner=true".to_owned(),
                "--property=media.role=communication".to_owned(),
                format!("--property=module-stream-restore.id=translator-daemon:{stream_name}"),
            ],
        }
    }

    pub const fn program(&self) -> &str {
        self.program
    }

    pub fn arguments(&self) -> &[String] {
        &self.arguments
    }
}

#[derive(Debug, Error)]
pub enum PulsePcmError {
    #[error("PCM worker could not be started")]
    Start,
    #[error("PCM worker pipe is unavailable")]
    PipeUnavailable,
    #[error("PCM capture failed")]
    Capture,
    #[error("PCM playback failed")]
    Playback,
    #[error("PCM worker could not be stopped")]
    Stop,
}

pub struct PulsePcmCapture {
    child: Child,
    output: ChildStdout,
    format: StreamPcmFormat,
    pending: Vec<u8>,
    filled: usize,
}

impl PulsePcmCapture {
    pub fn spawn(command: &PulsePcmCommand) -> Result<Self, PulsePcmError> {
        if command.operation != PulsePcmOperation::Capture {
            return Err(PulsePcmError::Start);
        }
        let mut child = Command::new(command.program)
            .args(&command.arguments)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .map_err(|_| PulsePcmError::Start)?;
        let output = child.stdout.take().ok_or(PulsePcmError::PipeUnavailable)?;
        let format = StreamPcmFormat::provider_default();
        Ok(Self {
            child,
            output,
            format,
            pending: vec![0; format.frame_bytes()],
            filled: 0,
        })
    }

    pub async fn read_frame(
        &mut self,
        sequence: u64,
        capture_monotonic_ns: u64,
    ) -> Result<PcmFrame, PulsePcmError> {
        read_frame_from_reader(
            &mut self.output,
            &mut self.pending,
            &mut self.filled,
            self.format,
            sequence,
            capture_monotonic_ns,
        )
        .await
    }

    pub async fn stop(&mut self) -> Result<(), PulsePcmError> {
        stop_child(&mut self.child).await
    }
}

async fn read_frame_from_reader<R: tokio::io::AsyncRead + Unpin>(
    reader: &mut R,
    pending: &mut Vec<u8>,
    filled: &mut usize,
    format: StreamPcmFormat,
    sequence: u64,
    capture_monotonic_ns: u64,
) -> Result<PcmFrame, PulsePcmError> {
    let frame_bytes = format.frame_bytes();
    while *filled < frame_bytes {
        let read_bytes = reader
            .read(&mut pending[*filled..frame_bytes])
            .await
            .map_err(|_| PulsePcmError::Capture)?;
        if read_bytes == 0 {
            return Err(PulsePcmError::Capture);
        }
        *filled += read_bytes;
    }
    *filled = 0;
    let pcm = std::mem::replace(pending, vec![0; frame_bytes]);
    PcmFrame::try_new(sequence, capture_monotonic_ns, format, pcm)
        .map_err(|_| PulsePcmError::Capture)
}

pub struct PulsePcmPlayback {
    child: Child,
    input: ChildStdin,
}

impl PulsePcmPlayback {
    pub fn spawn(command: &PulsePcmCommand) -> Result<Self, PulsePcmError> {
        if command.operation != PulsePcmOperation::Playback {
            return Err(PulsePcmError::Start);
        }
        let mut child = Command::new(command.program)
            .args(&command.arguments)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .map_err(|_| PulsePcmError::Start)?;
        let input = child.stdin.take().ok_or(PulsePcmError::PipeUnavailable)?;
        Ok(Self { child, input })
    }

    pub async fn write_frame(&mut self, frame: &PcmFrame) -> Result<(), PulsePcmError> {
        self.write_frame_timeout(frame, PLAYBACK_WRITE_TIMEOUT)
            .await
    }

    pub async fn write_frame_timeout(
        &mut self,
        frame: &PcmFrame,
        timeout: Duration,
    ) -> Result<(), PulsePcmError> {
        match tokio::time::timeout(timeout, self.input.write_all(frame.pcm())).await {
            Ok(Ok(())) => Ok(()),
            Ok(Err(_)) | Err(_) => {
                let _ = stop_child(&mut self.child).await;
                Err(PulsePcmError::Playback)
            }
        }
    }

    pub async fn flush(&mut self) -> Result<(), PulsePcmError> {
        match tokio::time::timeout(PLAYBACK_WRITE_TIMEOUT, self.input.flush()).await {
            Ok(Ok(())) => Ok(()),
            Ok(Err(_)) | Err(_) => {
                let _ = stop_child(&mut self.child).await;
                Err(PulsePcmError::Playback)
            }
        }
    }

    pub fn process_identity(&self) -> Option<crate::ProcessIdentity> {
        crate::ProcessIdentity::inspect(self.child.id()?)
    }

    pub async fn finish(mut self, timeout: Duration) -> Result<(), PulsePcmError> {
        let finish = async {
            self.input
                .shutdown()
                .await
                .map_err(|_| PulsePcmError::Playback)?;
            drop(self.input);
            match self.child.wait().await {
                Ok(status) if status.success() => Ok(()),
                Ok(_) | Err(_) => Err(PulsePcmError::Playback),
            }
        };
        match tokio::time::timeout(timeout, finish).await {
            Ok(result) => result,
            Err(_) => {
                let _ = self.child.kill().await;
                Err(PulsePcmError::Stop)
            }
        }
    }

    pub async fn stop(&mut self) -> Result<(), PulsePcmError> {
        stop_child(&mut self.child).await
    }
}

async fn stop_child(child: &mut Child) -> Result<(), PulsePcmError> {
    if child.try_wait().map_err(|_| PulsePcmError::Stop)?.is_some() {
        return Ok(());
    }
    child.kill().await.map_err(|_| PulsePcmError::Stop)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shell_playback(script: &str) -> PulsePcmPlayback {
        let mut child = Command::new("sh")
            .args(["-c", script])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let input = child.stdin.take().unwrap();
        PulsePcmPlayback { child, input }
    }

    #[test]
    fn rms_tracks_frame_energy_for_vad_gate() {
        assert_eq!(rms(&[]), 0.0);
        assert_eq!(rms(&[300, -300, 300, -300]), 300.0);
        assert!(rms(&[0, 0, 600, -600]) > DEFAULT_MIN_VOICE_RMS);
    }

    #[tokio::test]
    async fn playback_finish_accepts_a_clean_eof_exit() {
        let mut playback = shell_playback("cat >/dev/null");
        playback.input.write_all(b"pcm").await.unwrap();

        playback.finish(Duration::from_secs(1)).await.unwrap();
    }

    #[tokio::test]
    async fn playback_finish_bounds_the_complete_shutdown_and_wait_sequence() {
        let playback = shell_playback("exec sleep 5");
        let started = std::time::Instant::now();

        assert!(matches!(
            playback
                .finish(Duration::from_millis(50))
                .await
                .unwrap_err(),
            PulsePcmError::Stop
        ));
        assert!(started.elapsed() < Duration::from_secs(1));
    }

    #[tokio::test]
    async fn playback_write_frame_bounds_stalled_pipe_and_kills_child() {
        let mut playback = shell_playback("exec sleep 30");
        let format = StreamPcmFormat::provider_output_default();
        let frame = PcmFrame::try_new(0, 0, format, vec![0x5a_u8; format.frame_bytes()]).unwrap();

        let result = tokio::time::timeout(Duration::from_secs(3), async {
            for _ in 0..256 {
                playback.write_frame(&frame).await?;
            }
            Ok::<(), PulsePcmError>(())
        })
        .await;

        let write_err = result
            .expect("write_frame must time out internally instead of hanging forever on stalled pipe")
            .unwrap_err();
        assert!(matches!(write_err, PulsePcmError::Playback));
        assert!(
            playback.child.try_wait().unwrap().is_some(),
            "stalled playback child must be killed and reaped after write timeout"
        );
    }

    #[tokio::test]
    async fn capture_read_frame_preserves_partial_bytes_across_select_cancellation() {
        let format = StreamPcmFormat::provider_default();
        let frame_bytes = format.frame_bytes();
        let expected: Vec<u8> = (0..(frame_bytes * 2))
            .map(|idx| u8::try_from((idx * 37 + 11) % 251).unwrap())
            .collect();
        let (mut writer, mut reader) = tokio::io::duplex(256);
        let mut pending = vec![0; frame_bytes];
        let mut filled = 0_usize;

        writer.write_all(&expected[..171]).await.unwrap();
        let (cancel_tx, cancel_rx) = tokio::sync::oneshot::channel::<()>();
        let _ = cancel_tx.send(());
        tokio::select! {
            biased;
            _ = read_frame_from_reader(&mut reader, &mut pending, &mut filled, format, 0, 100) => {
                panic!("first partial chunk must not complete a full frame");
            }
            _ = cancel_rx => {}
        }
        assert_eq!(filled, 171);

        writer.write_all(&expected[171..344]).await.unwrap();
        let (cancel_tx2, cancel_rx2) = tokio::sync::oneshot::channel::<()>();
        let _ = cancel_tx2.send(());
        tokio::select! {
            biased;
            _ = read_frame_from_reader(&mut reader, &mut pending, &mut filled, format, 0, 200) => {
                panic!("second partial chunk must not complete a full frame");
            }
            _ = cancel_rx2 => {}
        }
        assert_eq!(filled, 344);

        let expected_tail = expected.clone();
        let writer_task = tokio::spawn(async move {
            writer.write_all(&expected_tail[344..]).await.unwrap();
        });

        let frame0 = read_frame_from_reader(&mut reader, &mut pending, &mut filled, format, 0, 300)
            .await
            .unwrap();
        let frame1 = read_frame_from_reader(&mut reader, &mut pending, &mut filled, format, 1, 400)
            .await
            .unwrap();
        writer_task.await.unwrap();

        assert_eq!(frame0.pcm(), &expected[..frame_bytes]);
        assert_eq!(frame1.pcm(), &expected[frame_bytes..(frame_bytes * 2)]);
        assert_eq!(filled, 0);
    }
}
