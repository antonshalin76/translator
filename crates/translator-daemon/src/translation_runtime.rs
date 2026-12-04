use std::{
    collections::VecDeque,
    fs,
    num::NonZeroU32,
    os::unix::fs::MetadataExt,
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc as std_mpsc,
    },
    thread,
    time::Duration,
};

use axum::http::StatusCode;
use rustix::time::{ClockId, clock_gettime};
use thiserror::Error;
use tokio::sync::{Notify, oneshot, watch};
use translator_audio::{
    AEC_SINK, AEC_SOURCE, AecCapability, BoundedPcmQueue, GraphHealth, MIC_OUT_SINK, OutputMode,
    PulsePcmCapture, PulsePcmCommand, PulsePcmPlayback, REMOTE_IN_SINK, pcm_rms_i16,
};
use translator_core::{AudioDirection, ProviderId, is_pinned_gemini_model_id};
use translator_ipc::{
    ProviderStreamClient,
    provider::{CloseRequestReason, ProviderState, provider_event},
    wait_provider_ready,
};

use crate::{
    AudioOperationGate, AudioOperationLease, CLOSE_ACK_TIMEOUT, ControlFailure, DirectionEffect,
    DirectionRuntimeConfig, DirectionSession, ProcessSidecarRuntime, RuntimeSnapshot, RuntimeStore,
    SafeProviderErrorCode, SidecarSupervisor, TerminalOutcome, TranslationController,
};

const PROVIDER_READY_TIMEOUT: Duration = Duration::from_secs(15);
const START_ACK_TIMEOUT: Duration = Duration::from_secs(45);
const STOP_TIMEOUT: Duration = Duration::from_secs(15);
const DIRECTION_OPEN_TIMEOUT: Duration = Duration::from_secs(15);
const PLAYBACK_QUEUE_CAPACITY_MS: u32 = 10_000;
const MAX_RUNTIME_RESTARTS: usize = 3;
const SPEECH_ONSET_RMS: f64 = 250.0;
const SPEECH_SILENCE_RMS: f64 = 100.0;
const SPEECH_RESET_SILENT_FRAMES: u32 = 25;

#[derive(Debug, Default)]
struct SpeechOnsetDetector {
    in_speech: bool,
    quiet_frames: u32,
}

impl SpeechOnsetDetector {
    fn observe_pcm(&mut self, pcm: &[u8]) -> bool {
        let energy = pcm_rms_i16(pcm);
        if !self.in_speech && energy >= SPEECH_ONSET_RMS {
            self.in_speech = true;
            self.quiet_frames = 0;
            return true;
        }
        if self.in_speech {
            if energy < SPEECH_SILENCE_RMS {
                self.quiet_frames = self.quiet_frames.saturating_add(1);
                if self.quiet_frames >= SPEECH_RESET_SILENT_FRAMES {
                    self.in_speech = false;
                    self.quiet_frames = 0;
                }
            } else {
                self.quiet_frames = 0;
            }
        }
        false
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum DuplexRuntimeError {
    #[error("duplex runtime configuration is unavailable")]
    InvalidConfiguration,
    #[error("duplex runtime could not start")]
    StartFailed,
    #[error("duplex runtime could not stop")]
    StopFailed,
}

pub trait ActiveDuplexRuntime: Send {
    fn stop(&mut self) -> Result<(), DuplexRuntimeError>;

    fn stop_for_reconfigure(&mut self) -> Result<Option<AudioOperationLease>, DuplexRuntimeError> {
        self.stop().map(|()| None)
    }

    fn is_finished(&self) -> bool {
        false
    }
}

pub trait DuplexRunner: Send + Sync {
    fn start(
        &self,
        snapshot: RuntimeSnapshot,
    ) -> Result<Box<dyn ActiveDuplexRuntime>, DuplexRuntimeError>;

    fn start_with_lease(
        &self,
        snapshot: RuntimeSnapshot,
        lease: AudioOperationLease,
    ) -> Result<(Box<dyn ActiveDuplexRuntime>, Option<AudioOperationLease>), DuplexRuntimeError>
    {
        self.start(snapshot).map(|runtime| (runtime, Some(lease)))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DuplexRuntimeEvent {
    SpeechStarted {
        direction: AudioDirection,
        utterance_id: uuid::Uuid,
        capture_monotonic_ns: u64,
    },
    AudioFrame {
        direction: AudioDirection,
        utterance_id: uuid::Uuid,
        sequence: u64,
        provider_monotonic_ns: u64,
        observed_monotonic_ns: u64,
        queue_lag_ms: u32,
    },
    ProviderError {
        direction: AudioDirection,
        utterance_id: Option<uuid::Uuid>,
        code: SafeProviderErrorCode,
        retryable: bool,
    },
    UtteranceTerminalOutcome {
        direction: AudioDirection,
        utterance_id: uuid::Uuid,
        outcome: TerminalOutcome,
    },
    UtteranceTerminal {
        direction: AudioDirection,
        utterance_id: uuid::Uuid,
    },
    GenerationRestart {
        attempt: NonZeroU32,
    },
}

pub trait DuplexRuntimeObserver: Send + Sync {
    fn observe(&self, event: DuplexRuntimeEvent);
}

struct NoopDuplexRuntimeObserver;

impl DuplexRuntimeObserver for NoopDuplexRuntimeObserver {
    fn observe(&self, _event: DuplexRuntimeEvent) {}
}

#[derive(Debug, Clone)]
pub struct ProcessDuplexConfig {
    pub python: PathBuf,
    pub sidecar_root: PathBuf,
    pub socket_path: PathBuf,
    pub expected_uid: u32,
}

impl ProcessDuplexConfig {
    pub fn from_runtime(
        python: PathBuf,
        sidecar_root: PathBuf,
        socket_path: PathBuf,
    ) -> Result<Self, DuplexRuntimeError> {
        let parent = socket_path
            .parent()
            .ok_or(DuplexRuntimeError::InvalidConfiguration)?;
        let expected_uid = fs::metadata(parent)
            .map_err(|_| DuplexRuntimeError::InvalidConfiguration)?
            .uid();
        Ok(Self {
            python,
            sidecar_root,
            socket_path,
            expected_uid,
        })
    }
}

pub struct ProcessDuplexRunner {
    config: ProcessDuplexConfig,
    observer: Arc<dyn DuplexRuntimeObserver>,
    store: Option<RuntimeStore>,
}

impl ProcessDuplexRunner {
    pub fn new(config: ProcessDuplexConfig) -> Self {
        Self {
            config,
            observer: Arc::new(NoopDuplexRuntimeObserver),
            store: None,
        }
    }

    pub fn with_store(config: ProcessDuplexConfig, store: RuntimeStore) -> Self {
        Self {
            config,
            observer: Arc::new(NoopDuplexRuntimeObserver),
            store: Some(store),
        }
    }

    pub fn with_observer(
        config: ProcessDuplexConfig,
        observer: Arc<dyn DuplexRuntimeObserver>,
    ) -> Self {
        Self {
            config,
            observer,
            store: None,
        }
    }

    pub fn start_with_audio_targets(
        &self,
        snapshot: RuntimeSnapshot,
        targets: DuplexAudioTargets,
    ) -> Result<Box<dyn ActiveDuplexRuntime>, DuplexRuntimeError> {
        let launch = DuplexLaunch::try_with_audio_targets(snapshot, targets)?;
        self.start_launch(launch, None)
    }

    fn start_launch(
        &self,
        launch: DuplexLaunch,
        mut lease: Option<AudioOperationLease>,
    ) -> Result<Box<dyn ActiveDuplexRuntime>, DuplexRuntimeError> {
        if launch.bypass_only() {
            return Ok(Box::new(BypassActiveDuplex::new(lease, self.store.clone())));
        }
        let config = self.config.clone();
        let observer = self.observer.clone();
        let store = self.store.clone();
        let finished = Arc::new(AtomicBool::new(false));
        let thread_finished = Arc::clone(&finished);
        let keep_lease_on_stop = Arc::new(AtomicBool::new(false));
        let thread_keep_lease = Arc::clone(&keep_lease_on_stop);
        let (stop_sender, stop_receiver) = watch::channel(false);
        let (ack_sender, ack_receiver) = std_mpsc::sync_channel(1);
        let (done_sender, done_receiver) = std_mpsc::sync_channel(1);
        let lifecycle = RunLifecycle::new(store.clone());
        let worker_lifecycle = lifecycle.clone();
        let thread = thread::Builder::new()
            .name("translator-duplex-runtime".into())
            .spawn(move || {
                let _worker_drop = RunLifecycleDrop(worker_lifecycle.clone());
                let runtime = tokio::runtime::Builder::new_multi_thread()
                    .worker_threads(2)
                    .enable_all()
                    .build();
                let result = match runtime {
                    Ok(runtime) => runtime.block_on(run_process_duplex(
                        config,
                        launch,
                        stop_receiver,
                        ack_sender,
                        observer,
                        store,
                        &worker_lifecycle,
                    )),
                    Err(_) => {
                        let _ = ack_sender.send(Err(DuplexRuntimeError::StartFailed));
                        Err(DuplexRuntimeError::StartFailed)
                    }
                };
                // Clear translation_running before returning/releasing lease or signaling thread_finished.
                worker_lifecycle.finish();
                let returned_lease = take_worker_stop_lease(result, &mut lease, &thread_keep_lease);
                thread_finished.store(true, Ordering::Release);
                let _ = done_sender.send((result, returned_lease));
            })
            .map_err(|_| DuplexRuntimeError::StartFailed)?;
        match ack_receiver.recv_timeout(START_ACK_TIMEOUT) {
            Ok(Ok(())) => Ok(Box::new(ProcessActiveDuplex {
                stop_sender,
                done_receiver,
                thread: Some(thread),
                finished,
                keep_lease_on_stop,
            })),
            Ok(Err(error)) => {
                lifecycle.abort_start();
                let _ = stop_sender.send(true);
                drop(ack_receiver);
                let _ = thread.join();
                Err(error)
            }
            Err(_) => {
                lifecycle.abort_start();
                let _ = stop_sender.send(true);
                drop(ack_receiver);
                let _ = thread.join();
                Err(DuplexRuntimeError::StartFailed)
            }
        }
    }
}

impl DuplexRunner for ProcessDuplexRunner {
    fn start(
        &self,
        snapshot: RuntimeSnapshot,
    ) -> Result<Box<dyn ActiveDuplexRuntime>, DuplexRuntimeError> {
        let launch = DuplexLaunch::try_from(snapshot)?;
        self.start_launch(launch, None)
    }

    fn start_with_lease(
        &self,
        snapshot: RuntimeSnapshot,
        lease: AudioOperationLease,
    ) -> Result<(Box<dyn ActiveDuplexRuntime>, Option<AudioOperationLease>), DuplexRuntimeError>
    {
        let launch = DuplexLaunch::try_from(snapshot)?;
        let active = self.start_launch(launch, Some(lease))?;
        Ok((active, None))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RunLifecycleState {
    Starting,
    Running,
    Ended,
}

#[derive(Clone)]
struct RunLifecycle {
    state: Arc<Mutex<RunLifecycleState>>,
    store: Option<RuntimeStore>,
}

impl RunLifecycle {
    fn new(store: Option<RuntimeStore>) -> Self {
        Self {
            state: Arc::new(Mutex::new(RunLifecycleState::Starting)),
            store,
        }
    }

    fn commit_running(&self, stop: &watch::Receiver<bool>) -> bool {
        let mut state = self.state.lock().expect("run lifecycle mutex poisoned");
        if *state != RunLifecycleState::Starting || *stop.borrow() {
            *state = RunLifecycleState::Ended;
            return false;
        }
        *state = RunLifecycleState::Running;
        if let Some(store) = self.store.as_ref() {
            store.set_translation_running(true);
        }
        true
    }

    fn abort_start(&self) {
        let mut state = self.state.lock().expect("run lifecycle mutex poisoned");
        if *state == RunLifecycleState::Starting {
            *state = RunLifecycleState::Ended;
        }
    }

    fn finish(&self) {
        let mut state = self.state.lock().expect("run lifecycle mutex poisoned");
        let was_running = *state == RunLifecycleState::Running;
        *state = RunLifecycleState::Ended;
        if was_running && let Some(store) = self.store.as_ref() {
            store.set_translation_running(false);
        }
    }
}

struct RunLifecycleDrop(RunLifecycle);

impl Drop for RunLifecycleDrop {
    fn drop(&mut self) {
        self.0.finish();
    }
}

fn take_worker_stop_lease(
    result: Result<(), DuplexRuntimeError>,
    lease: &mut Option<AudioOperationLease>,
    keep_lease_on_stop: &AtomicBool,
) -> Option<AudioOperationLease> {
    if result.is_ok() && keep_lease_on_stop.load(Ordering::Acquire) {
        lease.take()
    } else {
        if let Some(mut held_lease) = lease.take() {
            let _ = held_lease.release();
        }
        None
    }
}

struct ProcessActiveDuplex {
    stop_sender: watch::Sender<bool>,
    done_receiver:
        std_mpsc::Receiver<(Result<(), DuplexRuntimeError>, Option<AudioOperationLease>)>,
    thread: Option<thread::JoinHandle<()>>,
    finished: Arc<AtomicBool>,
    keep_lease_on_stop: Arc<AtomicBool>,
}

impl ProcessActiveDuplex {
    fn finish_stop(&mut self) -> Result<Option<AudioOperationLease>, DuplexRuntimeError> {
        let _ = self.stop_sender.send(true);
        let (result, returned_lease) = self
            .done_receiver
            .recv_timeout(STOP_TIMEOUT)
            .map_err(|_| DuplexRuntimeError::StopFailed)?;
        if let Some(thread) = self.thread.take() {
            thread.join().map_err(|_| DuplexRuntimeError::StopFailed)?;
        }
        Ok(if result.is_ok() { returned_lease } else { None })
    }
}

impl ActiveDuplexRuntime for ProcessActiveDuplex {
    fn stop(&mut self) -> Result<(), DuplexRuntimeError> {
        let _ = self.finish_stop()?;
        Ok(())
    }

    fn stop_for_reconfigure(&mut self) -> Result<Option<AudioOperationLease>, DuplexRuntimeError> {
        self.keep_lease_on_stop.store(true, Ordering::Release);
        self.finish_stop()
    }

    fn is_finished(&self) -> bool {
        self.finished.load(Ordering::Acquire)
    }
}

struct BypassActiveDuplex {
    lease: Option<AudioOperationLease>,
    store: Option<RuntimeStore>,
    stopped: bool,
}

impl BypassActiveDuplex {
    fn new(lease: Option<AudioOperationLease>, store: Option<RuntimeStore>) -> Self {
        if let Some(store) = store.as_ref() {
            store.set_translation_running(true);
        }
        Self {
            lease,
            store,
            stopped: false,
        }
    }

    fn shutdown(&mut self) {
        if self.stopped {
            return;
        }
        self.stopped = true;
        if let Some(store) = self.store.as_ref() {
            store.set_translation_running(false);
        }
        if let Some(mut lease) = self.lease.take() {
            let _ = lease.release();
        }
    }
}

impl ActiveDuplexRuntime for BypassActiveDuplex {
    fn stop(&mut self) -> Result<(), DuplexRuntimeError> {
        self.shutdown();
        Ok(())
    }

    fn stop_for_reconfigure(&mut self) -> Result<Option<AudioOperationLease>, DuplexRuntimeError> {
        let lease = self.lease.take();
        self.shutdown();
        Ok(lease)
    }
}

impl Drop for BypassActiveDuplex {
    fn drop(&mut self) {
        self.shutdown();
    }
}

impl Drop for ProcessActiveDuplex {
    fn drop(&mut self) {
        let _ = self.stop_sender.send(true);
    }
}

pub struct DuplexRuntimeHandle {
    runner: Arc<dyn DuplexRunner>,
    gate: AudioOperationGate,
    active: Mutex<Option<ActiveProductionRuntime>>,
}

struct ActiveProductionRuntime {
    runtime: Box<dyn ActiveDuplexRuntime>,
    lease: Option<AudioOperationLease>,
}

const fn map_start_error(error: DuplexRuntimeError) -> ControlFailure {
    ControlFailure {
        status: match error {
            DuplexRuntimeError::InvalidConfiguration => StatusCode::CONFLICT,
            DuplexRuntimeError::StartFailed | DuplexRuntimeError::StopFailed => {
                StatusCode::SERVICE_UNAVAILABLE
            }
        },
        code: match error {
            DuplexRuntimeError::InvalidConfiguration => "translation_precondition_failed",
            DuplexRuntimeError::StartFailed | DuplexRuntimeError::StopFailed => {
                "translation_start_failed"
            }
        },
    }
}

impl DuplexRuntimeHandle {
    pub fn with_runner(runner: Arc<dyn DuplexRunner>) -> Self {
        Self::with_runner_and_gate(runner, AudioOperationGate::new())
    }

    pub fn with_runner_and_gate(runner: Arc<dyn DuplexRunner>, gate: AudioOperationGate) -> Self {
        Self {
            runner,
            gate,
            active: Mutex::new(None),
        }
    }

    fn reap_finished(state: &mut Option<ActiveProductionRuntime>) {
        if state
            .as_ref()
            .is_some_and(|active| active.runtime.is_finished())
            && let Some(mut finished) = state.take()
        {
            let _ = finished.runtime.stop();
        }
    }

    fn stop_active(&self) -> Result<(), DuplexRuntimeError> {
        let mut state = self.active.lock().expect("duplex runtime mutex poisoned");
        Self::reap_finished(&mut state);
        let mut active = state.take().ok_or(DuplexRuntimeError::StopFailed)?;
        active.runtime.stop()
    }
}

impl TranslationController for DuplexRuntimeHandle {
    fn start(&self, snapshot: RuntimeSnapshot) -> Result<(), ControlFailure> {
        let mut state = self.active.lock().expect("duplex runtime mutex poisoned");
        Self::reap_finished(&mut state);
        if state.is_some() {
            return Err(ControlFailure {
                status: StatusCode::CONFLICT,
                code: "translation_already_running",
            });
        }
        let lease = self.gate.acquire_production().map_err(|_| ControlFailure {
            status: StatusCode::CONFLICT,
            code: "audio_operation_busy",
        })?;
        let (active, remaining_lease) = self
            .runner
            .start_with_lease(snapshot, lease)
            .map_err(map_start_error)?;
        *state = Some(ActiveProductionRuntime {
            runtime: active,
            lease: remaining_lease,
        });
        Ok(())
    }

    fn stop(&self) -> Result<(), ControlFailure> {
        self.stop_active().map_err(|_| ControlFailure {
            status: StatusCode::CONFLICT,
            code: "translation_not_running",
        })
    }

    fn is_running(&self) -> bool {
        let mut state = self.active.lock().expect("duplex runtime mutex poisoned");
        Self::reap_finished(&mut state);
        state.is_some()
    }

    fn reconfigure(&self, snapshot: RuntimeSnapshot) -> Result<(), ControlFailure> {
        let mut state = self.active.lock().expect("duplex runtime mutex poisoned");
        Self::reap_finished(&mut state);
        let Some(mut previous) = state.take() else {
            return Ok(());
        };
        let held_lease = previous.lease.take();
        let reclaimed_lease =
            previous
                .runtime
                .stop_for_reconfigure()
                .map_err(|_| ControlFailure {
                    status: StatusCode::SERVICE_UNAVAILABLE,
                    code: "translation_stop_failed",
                })?;
        let lease = match (held_lease, reclaimed_lease) {
            (Some(lease), _) | (None, Some(lease)) => lease,
            (None, None) => return Ok(()),
        };
        let (active, remaining_lease) = self
            .runner
            .start_with_lease(snapshot, lease)
            .map_err(map_start_error)?;
        *state = Some(ActiveProductionRuntime {
            runtime: active,
            lease: remaining_lease,
        });
        Ok(())
    }
}

impl Drop for DuplexRuntimeHandle {
    fn drop(&mut self) {
        if let Ok(state) = self.active.get_mut()
            && let Some(mut active) = state.take()
        {
            let _ = active.runtime.stop();
        }
    }
}

#[derive(Clone)]
struct DirectionLaunch {
    runtime: DirectionRuntimeConfig,
    capture_device: String,
    playback_device: String,
    capture_stream_name: &'static str,
    playback_stream_name: &'static str,
}

struct DuplexLaunch {
    microphone: Option<DirectionLaunch>,
    speaker: Option<DirectionLaunch>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DuplexAudioTargets {
    pub microphone_capture: String,
    pub microphone_playback: String,
    pub speaker_capture: String,
    pub speaker_playback: String,
}

pub fn resolve_duplex_audio_targets(
    snapshot: &RuntimeSnapshot,
) -> Result<DuplexAudioTargets, DuplexRuntimeError> {
    let devices = snapshot
        .devices
        .as_ref()
        .ok_or(DuplexRuntimeError::InvalidConfiguration)?;
    let source = devices
        .source
        .selected
        .as_ref()
        .filter(|device| device.available)
        .ok_or(DuplexRuntimeError::InvalidConfiguration)?
        .name
        .clone();
    let sink = devices
        .sink
        .selected
        .as_ref()
        .filter(|device| device.available)
        .ok_or(DuplexRuntimeError::InvalidConfiguration)?
        .name
        .clone();
    let (microphone_capture, speaker_playback) = match &devices.acoustic.mode {
        OutputMode::Headphones | OutputMode::OpenSpeaker
            if matches!(
                &devices.acoustic.aec_capability,
                AecCapability::ValidatedFor {
                    source_name,
                    sink_name,
                } if source_name == &source && sink_name == &sink
            ) =>
        {
            (AEC_SOURCE.to_owned(), AEC_SINK.to_owned())
        }
        OutputMode::Headphones | OutputMode::OpenSpeaker | OutputMode::UnknownUnsafe => {
            (source, sink)
        }
    };
    Ok(DuplexAudioTargets {
        microphone_capture,
        microphone_playback: MIC_OUT_SINK.to_owned(),
        speaker_capture: format!("{REMOTE_IN_SINK}.monitor"),
        speaker_playback,
    })
}

impl TryFrom<RuntimeSnapshot> for DuplexLaunch {
    type Error = DuplexRuntimeError;

    fn try_from(snapshot: RuntimeSnapshot) -> Result<Self, Self::Error> {
        validate_launch_snapshot(&snapshot)?;
        let targets = resolve_duplex_audio_targets(&snapshot)?;
        Self::try_with_audio_targets(snapshot, targets)
    }
}

impl DuplexLaunch {
    fn try_with_audio_targets(
        snapshot: RuntimeSnapshot,
        targets: DuplexAudioTargets,
    ) -> Result<Self, DuplexRuntimeError> {
        validate_launch_snapshot(&snapshot)?;
        validate_explicit_audio_targets(&targets)?;
        let microphone = if direction_enabled(&snapshot, AudioDirection::Microphone)? {
            Some(direction_launch(
                &snapshot,
                AudioDirection::Microphone,
                targets.microphone_capture,
                targets.microphone_playback,
                "translator-outgoing-capture",
                "translator-outgoing-playback",
            )?)
        } else {
            None
        };
        let speaker = if direction_enabled(&snapshot, AudioDirection::Speaker)? {
            Some(direction_launch(
                &snapshot,
                AudioDirection::Speaker,
                targets.speaker_capture,
                targets.speaker_playback,
                "translator-incoming-capture",
                "translator-incoming-playback",
            )?)
        } else {
            None
        };
        Ok(Self {
            microphone,
            speaker,
        })
    }

    const fn bypass_only(&self) -> bool {
        self.microphone.is_none() && self.speaker.is_none()
    }
}

fn validate_launch_snapshot(snapshot: &RuntimeSnapshot) -> Result<(), DuplexRuntimeError> {
    if snapshot.provider_id != ProviderId::Gemini
        || !snapshot.audio_leaves_machine
        || !is_pinned_gemini_model_id(&snapshot.model_id)
        || snapshot
            .audio_graph
            .as_ref()
            .is_none_or(|graph| graph.health != GraphHealth::Ready)
    {
        return Err(DuplexRuntimeError::InvalidConfiguration);
    }
    for direction in [AudioDirection::Microphone, AudioDirection::Speaker] {
        let mut states = snapshot
            .directions
            .iter()
            .filter(|state| state.direction_id == direction);
        let state = states
            .next()
            .ok_or(DuplexRuntimeError::InvalidConfiguration)?;
        if states.next().is_some() {
            return Err(DuplexRuntimeError::InvalidConfiguration);
        }
        if direction == AudioDirection::Speaker && state.voice_clone_enabled {
            return Err(DuplexRuntimeError::InvalidConfiguration);
        }
        if direction == AudioDirection::Microphone
            && state.enabled
            && state.voice_clone_enabled
            && !snapshot.voice_clone_available
        {
            return Err(DuplexRuntimeError::InvalidConfiguration);
        }
    }
    Ok(())
}

fn direction_enabled(
    snapshot: &RuntimeSnapshot,
    direction: AudioDirection,
) -> Result<bool, DuplexRuntimeError> {
    snapshot
        .directions
        .iter()
        .find(|state| state.direction_id == direction)
        .map(|state| state.enabled)
        .ok_or(DuplexRuntimeError::InvalidConfiguration)
}

fn validate_explicit_audio_targets(targets: &DuplexAudioTargets) -> Result<(), DuplexRuntimeError> {
    if [
        targets.microphone_capture.as_str(),
        targets.microphone_playback.as_str(),
        targets.speaker_capture.as_str(),
        targets.speaker_playback.as_str(),
    ]
    .into_iter()
    .any(|name| name.trim().is_empty())
    {
        return Err(DuplexRuntimeError::InvalidConfiguration);
    }
    Ok(())
}

fn direction_launch(
    snapshot: &RuntimeSnapshot,
    direction: AudioDirection,
    capture_device: String,
    playback_device: String,
    capture_stream_name: &'static str,
    playback_stream_name: &'static str,
) -> Result<DirectionLaunch, DuplexRuntimeError> {
    let state = snapshot
        .directions
        .iter()
        .find(|candidate| candidate.direction_id == direction)
        .ok_or(DuplexRuntimeError::InvalidConfiguration)?;
    Ok(DirectionLaunch {
        runtime: DirectionRuntimeConfig {
            direction,
            target_language: state.target_language.clone(),
            echo_target_language: state.echo_target_language,
            debug_text_enabled: snapshot.debug_text_enabled,
            model_id: snapshot.model_id.clone(),
            voice_clone_enabled: direction == AudioDirection::Microphone
                && state.voice_clone_enabled,
            voice_clone_tts_model: state.voice_clone_tts_model.clone(),
        },
        capture_device,
        playback_device,
        capture_stream_name,
        playback_stream_name,
    })
}

struct PreparedDirection {
    launch: DirectionLaunch,
    session: DirectionSession,
    provider: ProviderStreamClient,
    capture: PulsePcmCapture,
    playback: Option<PulsePcmPlayback>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DirectionExit {
    Stopped,
    RestartRequired,
    Fatal,
}

async fn shutdown_fatal(
    supervisor: &mut SidecarSupervisor<ProcessSidecarRuntime>,
    store: Option<&RuntimeStore>,
    mark_provider_unready: bool,
    lifecycle: &RunLifecycle,
) {
    let _ = supervisor.shutdown().await;
    if mark_provider_unready && let Some(store) = store {
        store.set_provider_ready(false);
    }
    lifecycle.finish();
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct QueuedPlaybackMetadata {
    utterance_id: uuid::Uuid,
    sequence: u64,
    provider_monotonic_ns: u64,
    enqueued_monotonic_ns: u64,
}

async fn run_process_duplex(
    config: ProcessDuplexConfig,
    launch: DuplexLaunch,
    mut stop: watch::Receiver<bool>,
    ack: std_mpsc::SyncSender<Result<(), DuplexRuntimeError>>,
    observer: Arc<dyn DuplexRuntimeObserver>,
    store: Option<RuntimeStore>,
    lifecycle: &RunLifecycle,
) -> Result<(), DuplexRuntimeError> {
    let runtime = ProcessSidecarRuntime::new(
        config.python,
        config.sidecar_root,
        config.socket_path.clone(),
        config.expected_uid,
    )
    .map_err(|_| DuplexRuntimeError::StartFailed)?;
    let mut supervisor = SidecarSupervisor::new(runtime);
    if let Err(error) = supervisor.start().await {
        let _ = ack.send(Err(DuplexRuntimeError::StartFailed));
        tracing::error!(event = "provider_start_failed", code = ?error);
        return Err(DuplexRuntimeError::StartFailed);
    }
    let sidecar_launch = supervisor
        .launch()
        .cloned()
        .ok_or(DuplexRuntimeError::StartFailed)?;
    let ready_result = tokio::select! {
        _ = wait_for_stop(&mut stop) => {
            let _ = supervisor.shutdown().await;
            return Ok(());
        }
        result = wait_provider_ready(
            &config.socket_path,
            &sidecar_launch.token,
            sidecar_launch.generation_id,
            PROVIDER_READY_TIMEOUT,
        ) => result,
    };
    if let Err(error) = ready_result {
        if let Some(store) = store.as_ref() {
            store.set_provider_ready(false);
        }
        let _ = ack.send(Err(DuplexRuntimeError::StartFailed));
        tracing::error!(event = "provider_unavailable", code = ?error);
        let _ = supervisor.shutdown().await;
        return Err(DuplexRuntimeError::StartFailed);
    }
    if let Some(store) = store.as_ref() {
        store.set_provider_ready(true);
    }
    tracing::info!(event = "provider_ready");

    let mut restart_count = 0;
    let mut ack = Some(ack);
    loop {
        if *stop.borrow() {
            let _ = supervisor.shutdown().await;
            return Ok(());
        }
        let Some(sidecar_launch) = supervisor.launch().cloned() else {
            if let Some(ack) = ack.take() {
                let _ = ack.send(Err(DuplexRuntimeError::StartFailed));
            }
            shutdown_fatal(&mut supervisor, store.as_ref(), true, lifecycle).await;
            return Err(DuplexRuntimeError::StartFailed);
        };
        let (microphone, speaker) = tokio::select! {
            _ = wait_for_stop(&mut stop) => {
                let _ = supervisor.shutdown().await;
                return Ok(());
            }
            results = async {
                tokio::join!(
                    prepare_optional_direction(
                        sync_direction_debug_text(launch.microphone.clone(), store.as_ref()),
                        &config.socket_path,
                        &sidecar_launch.token,
                    ),
                    prepare_optional_direction(
                        sync_direction_debug_text(launch.speaker.clone(), store.as_ref()),
                        &config.socket_path,
                        &sidecar_launch.token,
                    ),
                )
            } => results,
        };
        let (microphone, speaker) = match (microphone, speaker) {
            (Ok(microphone), Ok(speaker)) => (microphone, speaker),
            (microphone, speaker) => {
                tracing::error!(
                    event = "duplex_direction_prepare_failed",
                    microphone_ready = microphone.is_ok(),
                    speaker_ready = speaker.is_ok()
                );
                if let Some(ack) = ack.take() {
                    let _ = ack.send(Err(DuplexRuntimeError::StartFailed));
                }
                shutdown_fatal(&mut supervisor, store.as_ref(), false, lifecycle).await;
                return Err(DuplexRuntimeError::StartFailed);
            }
        };
        if microphone.is_none() && speaker.is_none() {
            if let Some(ack) = ack.take() {
                let _ = ack.send(Err(DuplexRuntimeError::StartFailed));
            }
            shutdown_fatal(&mut supervisor, store.as_ref(), false, lifecycle).await;
            return Err(DuplexRuntimeError::StartFailed);
        }
        let microphone_id = microphone
            .as_ref()
            .map(|direction| direction.session.session_id());
        let speaker_id = speaker
            .as_ref()
            .map(|direction| direction.session.session_id());
        for session_id in [microphone_id, speaker_id].into_iter().flatten() {
            if supervisor.register_session(session_id).is_err() {
                if let Some(ack) = ack.take() {
                    let _ = ack.send(Err(DuplexRuntimeError::StartFailed));
                }
                shutdown_fatal(&mut supervisor, store.as_ref(), false, lifecycle).await;
                return Err(DuplexRuntimeError::StartFailed);
            }
        }
        if let Some(ack) = ack.take() {
            if !lifecycle.commit_running(&stop) {
                let _ = supervisor.shutdown().await;
                return Ok(());
            }
            let _ = ack.send(Ok(()));
        }

        let (generation_stop_sender, generation_stop) = watch::channel(false);
        let restart_session = match (microphone, speaker) {
            (Some(microphone), Some(speaker)) => {
                let Some(microphone_id) = microphone_id else {
                    shutdown_fatal(&mut supervisor, store.as_ref(), false, lifecycle).await;
                    return Err(DuplexRuntimeError::StartFailed);
                };
                let Some(speaker_id) = speaker_id else {
                    shutdown_fatal(&mut supervisor, store.as_ref(), false, lifecycle).await;
                    return Err(DuplexRuntimeError::StartFailed);
                };
                let microphone_future = run_direction(
                    microphone,
                    stop.clone(),
                    generation_stop.clone(),
                    observer.clone(),
                    store.clone(),
                );
                let speaker_future = run_direction(
                    speaker,
                    stop.clone(),
                    generation_stop,
                    observer.clone(),
                    store.clone(),
                );
                tokio::pin!(microphone_future);
                tokio::pin!(speaker_future);
                enum Finished {
                    Stop,
                    Microphone(Result<DirectionExit, DuplexRuntimeError>),
                    Speaker(Result<DirectionExit, DuplexRuntimeError>),
                }
                let finished = tokio::select! {
                    _ = wait_for_stop(&mut stop) => Finished::Stop,
                    result = &mut microphone_future => Finished::Microphone(result),
                    result = &mut speaker_future => Finished::Speaker(result),
                };
                match finished {
                    Finished::Stop => {
                        let _ = generation_stop_sender.send(true);
                        let _ = tokio::join!(&mut microphone_future, &mut speaker_future);
                        let _ = supervisor.shutdown().await;
                        return Ok(());
                    }
                    Finished::Microphone(result) => {
                        let _ = generation_stop_sender.send(true);
                        let _ = speaker_future.await;
                        if matches!(result, Ok(DirectionExit::Stopped)) && *stop.borrow() {
                            let _ = supervisor.shutdown().await;
                            return Ok(());
                        }
                        if matches!(result, Ok(DirectionExit::Fatal)) {
                            shutdown_fatal(&mut supervisor, store.as_ref(), false, lifecycle).await;
                            return Err(DuplexRuntimeError::StartFailed);
                        }
                        microphone_id
                    }
                    Finished::Speaker(result) => {
                        let _ = generation_stop_sender.send(true);
                        let _ = microphone_future.await;
                        if matches!(result, Ok(DirectionExit::Stopped)) && *stop.borrow() {
                            let _ = supervisor.shutdown().await;
                            return Ok(());
                        }
                        if matches!(result, Ok(DirectionExit::Fatal)) {
                            shutdown_fatal(&mut supervisor, store.as_ref(), false, lifecycle).await;
                            return Err(DuplexRuntimeError::StartFailed);
                        }
                        speaker_id
                    }
                }
            }
            (Some(direction), None) | (None, Some(direction)) => {
                let session_id = direction.session.session_id();
                let direction_future = run_direction(
                    direction,
                    stop.clone(),
                    generation_stop,
                    observer.clone(),
                    store.clone(),
                );
                tokio::pin!(direction_future);
                enum Finished {
                    Stop,
                    Direction(Result<DirectionExit, DuplexRuntimeError>),
                }
                let finished = tokio::select! {
                    _ = wait_for_stop(&mut stop) => Finished::Stop,
                    result = &mut direction_future => Finished::Direction(result),
                };
                match finished {
                    Finished::Stop => {
                        let _ = generation_stop_sender.send(true);
                        let _ = direction_future.await;
                        let _ = supervisor.shutdown().await;
                        return Ok(());
                    }
                    Finished::Direction(result) => {
                        if matches!(result, Ok(DirectionExit::Stopped)) && *stop.borrow() {
                            let _ = supervisor.shutdown().await;
                            return Ok(());
                        }
                        if matches!(result, Ok(DirectionExit::Fatal)) {
                            shutdown_fatal(&mut supervisor, store.as_ref(), false, lifecycle).await;
                            return Err(DuplexRuntimeError::StartFailed);
                        }
                        session_id
                    }
                }
            }
            (None, None) => {
                shutdown_fatal(&mut supervisor, store.as_ref(), false, lifecycle).await;
                return Err(DuplexRuntimeError::StartFailed);
            }
        };
        if *stop.borrow() {
            let _ = supervisor.shutdown().await;
            return Ok(());
        }

        if register_fault_restart(&mut restart_count, observer.as_ref()).is_err() {
            shutdown_fatal(&mut supervisor, store.as_ref(), false, lifecycle).await;
            return Err(DuplexRuntimeError::StartFailed);
        }
        tracing::warn!(event = "duplex_generation_restart", attempt = restart_count);
        let close_result = tokio::select! {
            _ = wait_for_stop(&mut stop) => {
                let _ = supervisor.shutdown().await;
                return Ok(());
            }
            result = supervisor.close_session(restart_session, std::future::pending()) => result,
        };
        if close_result.is_err() {
            shutdown_fatal(&mut supervisor, store.as_ref(), false, lifecycle).await;
            return Err(DuplexRuntimeError::StartFailed);
        }
        let Some(sidecar_launch) = supervisor.launch().cloned() else {
            shutdown_fatal(&mut supervisor, store.as_ref(), true, lifecycle).await;
            return Err(DuplexRuntimeError::StartFailed);
        };
        let restart_ready = tokio::select! {
            _ = wait_for_stop(&mut stop) => {
                let _ = supervisor.shutdown().await;
                return Ok(());
            }
            result = wait_provider_ready(
                &config.socket_path,
                &sidecar_launch.token,
                sidecar_launch.generation_id,
                PROVIDER_READY_TIMEOUT,
            ) => result,
        };
        if restart_ready.is_err() {
            shutdown_fatal(&mut supervisor, store.as_ref(), true, lifecycle).await;
            return Err(DuplexRuntimeError::StartFailed);
        }
    }
}

fn sync_direction_debug_text(
    launch: Option<DirectionLaunch>,
    store: Option<&RuntimeStore>,
) -> Option<DirectionLaunch> {
    let mut launch = launch?;
    if let Some(store) = store {
        launch.runtime.debug_text_enabled = store.snapshot().debug_text_enabled;
    }
    Some(launch)
}

async fn prepare_optional_direction(
    launch: Option<DirectionLaunch>,
    socket_path: &std::path::Path,
    token: &str,
) -> Result<Option<PreparedDirection>, DuplexRuntimeError> {
    match launch {
        Some(launch) => prepare_direction(launch, socket_path, token)
            .await
            .map(Some),
        None => Ok(None),
    }
}

async fn prepare_direction(
    launch: DirectionLaunch,
    socket_path: &std::path::Path,
    token: &str,
) -> Result<PreparedDirection, DuplexRuntimeError> {
    let direction = launch.runtime.direction;
    tracing::info!(event = "direction_prepare_started", direction = ?direction);
    let mut session = DirectionSession::new(launch.runtime.clone());
    let mut provider = ProviderStreamClient::open(socket_path, token, session.open_request())
        .await
        .map_err(|_| direction_start_error(direction, "provider_stream_open"))?;
    tokio::time::timeout(DIRECTION_OPEN_TIMEOUT, async {
        let mut opened = false;
        let mut ready = false;
        while !opened || !ready {
            let event = provider
                .next_event()
                .await
                .map_err(|_| direction_start_error(direction, "provider_event_receive"))?
                .ok_or_else(|| direction_start_error(direction, "provider_event_closed"))?;
            match event.event.as_ref() {
                Some(provider_event::Event::SessionOpened(_)) => opened = true,
                Some(provider_event::Event::Health(health)) => {
                    tracing::info!(
                        event = "provider_health_observed",
                        direction = ?direction,
                        state = health.state,
                        model_states = ?health.models.iter().map(|model| model.state).collect::<Vec<_>>()
                    );
                    ready = ProviderState::try_from(health.state)
                        .is_ok_and(provider_state_is_operational);
                }
                _ => {}
            }
            session
                .handle_provider_event(&event, monotonic_ns())
                .map_err(|_| direction_start_error(direction, "provider_event_validation"))?;
        }
        Ok::<(), DuplexRuntimeError>(())
    })
    .await
    .map_err(|_| direction_start_error(direction, "provider_open_timeout"))??;
    let capture = PulsePcmCapture::spawn(&PulsePcmCommand::capture(
        &launch.capture_device,
        launch.capture_stream_name,
    ))
    .map_err(|_| direction_start_error(direction, "capture_spawn"))?;
    let playback = PulsePcmPlayback::spawn(&PulsePcmCommand::playback_provider_output(
        &launch.playback_device,
        launch.playback_stream_name,
    ))
    .map_err(|_| direction_start_error(direction, "playback_spawn"))?;
    tracing::info!(event = "direction_prepare_ready", direction = ?direction);
    Ok(PreparedDirection {
        launch,
        session,
        provider,
        capture,
        playback: Some(playback),
    })
}

fn direction_start_error(direction: AudioDirection, stage: &'static str) -> DuplexRuntimeError {
    tracing::error!(
        event = "direction_prepare_stage_failed",
        direction = ?direction,
        stage
    );
    DuplexRuntimeError::StartFailed
}

const fn provider_state_is_operational(state: ProviderState) -> bool {
    matches!(state, ProviderState::Ready | ProviderState::Degraded)
}

struct PlaybackBufferState {
    queue: BoundedPcmQueue,
    metadata: VecDeque<QueuedPlaybackMetadata>,
    closed: bool,
}

#[derive(Clone)]
struct PlaybackBuffer {
    state: Arc<Mutex<PlaybackBufferState>>,
    notify: Arc<Notify>,
}

impl PlaybackBuffer {
    fn new(capacity_ms: u32) -> Self {
        Self {
            state: Arc::new(Mutex::new(PlaybackBufferState {
                queue: BoundedPcmQueue::with_capacity_ms(capacity_ms),
                metadata: VecDeque::new(),
                closed: false,
            })),
            notify: Arc::new(Notify::new()),
        }
    }

    fn push_frame(&self, frame: translator_audio::PcmFrame, metadata: QueuedPlaybackMetadata) {
        let mut state = self.state.lock().expect("playback buffer mutex poisoned");
        if state.closed {
            return;
        }
        let state_ref = &mut *state;
        push_playback_frame(
            &mut state_ref.queue,
            &mut state_ref.metadata,
            frame,
            metadata,
        );
        drop(state);
        self.notify.notify_one();
    }

    fn close(&self) {
        let mut state = self.state.lock().expect("playback buffer mutex poisoned");
        state.closed = true;
        state.queue.clear();
        state.metadata.clear();
        drop(state);
        self.notify.notify_one();
    }

    async fn pop_next(&self) -> Option<(translator_audio::PcmFrame, QueuedPlaybackMetadata)> {
        loop {
            {
                let mut state = self.state.lock().expect("playback buffer mutex poisoned");
                if state.closed {
                    return None;
                }
                if let Some(frame) = state.queue.pop() {
                    let metadata = state
                        .metadata
                        .pop_front()
                        .expect("playback metadata synchronized with queue");
                    return Some((frame, metadata));
                }
            }
            self.notify.notified().await;
        }
    }
}

fn spawn_playback_worker(
    direction_id: AudioDirection,
    playback_device: String,
    playback_stream_name: &'static str,
    mut playback: Option<PulsePcmPlayback>,
    buffer: PlaybackBuffer,
    observer: Arc<dyn DuplexRuntimeObserver>,
) -> (
    tokio::task::JoinHandle<()>,
    oneshot::Receiver<DuplexRuntimeError>,
) {
    let (error_tx, error_rx) = oneshot::channel();
    let handle = tokio::spawn(async move {
        while let Some((frame, metadata)) = buffer.pop_next().await {
            if playback.is_none() {
                match PulsePcmPlayback::spawn(&PulsePcmCommand::playback_provider_output(
                    &playback_device,
                    playback_stream_name,
                )) {
                    Ok(spawned) => playback = Some(spawned),
                    Err(_) => {
                        let _ = error_tx
                            .send(direction_runtime_error(direction_id, "playback_respawn"));
                        break;
                    }
                }
            }
            let write_result = playback
                .as_mut()
                .expect("playback is present")
                .write_frame(&frame)
                .await;
            if observe_playback_write(
                write_result,
                direction_id,
                metadata,
                monotonic_ns(),
                observer.as_ref(),
            )
            .is_err()
            {
                let _ = error_tx.send(direction_runtime_error(direction_id, "playback_write"));
                break;
            }
        }
        if let Some(mut handle) = playback.take() {
            let _ = handle.stop().await;
        }
    });
    (handle, error_rx)
}

async fn run_direction(
    mut direction: PreparedDirection,
    mut stop: watch::Receiver<bool>,
    mut generation_stop: watch::Receiver<bool>,
    observer: Arc<dyn DuplexRuntimeObserver>,
    store: Option<RuntimeStore>,
) -> Result<DirectionExit, DuplexRuntimeError> {
    let mut capture_sequence = 0;
    let mut onset_detector = SpeechOnsetDetector::default();
    let mut debug_text_rx = store.as_ref().map(RuntimeStore::subscribe_debug_text);
    if let Some(enabled) = debug_text_rx.as_mut().map(|rx| *rx.borrow_and_update())
        && enabled != direction.session.debug_text_enabled()
    {
        let request = direction.session.update_debug_text_request(enabled);
        direction.provider.send(request).await.map_err(|_| {
            direction_runtime_error(
                direction.launch.runtime.direction,
                "debug_text_initial_sync",
            )
        })?;
    }

    let playback_buffer = PlaybackBuffer::new(PLAYBACK_QUEUE_CAPACITY_MS);
    let initial_playback = direction.playback.take();
    let (playback_task, mut playback_error_rx) = spawn_playback_worker(
        direction.launch.runtime.direction,
        direction.launch.playback_device.clone(),
        direction.launch.playback_stream_name,
        initial_playback,
        playback_buffer.clone(),
        Arc::clone(&observer),
    );
    let mut playback_task = Some(playback_task);

    let exit_result: Result<DirectionExit, DuplexRuntimeError> = 'run_loop: loop {
        tokio::select! {
            biased;
            _ = wait_for_stop(&mut stop) => {
                playback_buffer.close();
                if let Some(task) = playback_task.take() {
                    let _ = task.await;
                }
                let _ = close_direction(
                    &mut direction,
                    CloseRequestReason::DaemonShutdown,
                )
                .await;
                break 'run_loop Ok(DirectionExit::Stopped);
            }
            _ = wait_for_stop(&mut generation_stop) => {
                playback_buffer.close();
                if let Some(task) = playback_task.take() {
                    let _ = task.await;
                }
                close_direction(
                    &mut direction,
                    CloseRequestReason::ProviderSwitch,
                )
                .await?;
                break 'run_loop Ok(DirectionExit::RestartRequired);
            }
            playback_result = &mut playback_error_rx => {
                match playback_result {
                    Ok(error) => break 'run_loop Err(error),
                    Err(_) => break 'run_loop Err(direction_runtime_error(
                        direction.launch.runtime.direction,
                        "playback_worker_stopped",
                    )),
                }
            }
            changed = wait_debug_text_change(&mut debug_text_rx) => {
                if changed && let Some(enabled) = debug_text_rx.as_ref().map(|rx| *rx.borrow()) {
                    let request = direction.session.update_debug_text_request(enabled);
                    if direction.provider.send(request).await.is_err() {
                        break 'run_loop Err(direction_runtime_error(
                            direction.launch.runtime.direction,
                            "debug_text_update_send",
                        ));
                    }
                }
            }
            event = direction.provider.next_event() => {
                let event = match event {
                    Ok(Some(event)) => event,
                    Ok(None) => break 'run_loop Err(direction_runtime_error(
                        direction.launch.runtime.direction,
                        "provider_event_closed",
                    )),
                    Err(error) => {
                        tracing::error!(
                            event = "direction_runtime_stage_failed",
                            direction = ?direction.launch.runtime.direction,
                            stage = "provider_event_receive",
                            error = ?error
                        );
                        break 'run_loop Err(DuplexRuntimeError::StartFailed);
                    }
                };
                let effects = match direction.session.handle_provider_event(&event, monotonic_ns()) {
                    Ok(effects) => effects,
                    Err(error) => {
                        tracing::error!(
                            event = "direction_runtime_stage_failed",
                            direction = ?direction.launch.runtime.direction,
                            stage = "provider_event_validation",
                            error = ?error
                        );
                        break 'run_loop Err(DuplexRuntimeError::StartFailed);
                    }
                };
                for effect in effects {
                    match effect {
                        DirectionEffect::Playback {
                            utterance_id,
                            frame,
                            ..
                        } => {
                            let metadata = QueuedPlaybackMetadata {
                                utterance_id,
                                sequence: frame.sequence(),
                                provider_monotonic_ns: frame.capture_monotonic_ns(),
                                enqueued_monotonic_ns: monotonic_ns(),
                            };
                            playback_buffer.push_frame(frame, metadata);
                        }
                        DirectionEffect::DebugTranscript { text, is_final, .. } => {
                            if let Some(store) = store.as_ref() {
                                store.record_live_debug_text(
                                    direction.launch.runtime.direction,
                                    Some((text, is_final)),
                                    None,
                                );
                            }
                        }
                        DirectionEffect::DebugTranslation { text, is_final, .. } => {
                            if let Some(store) = store.as_ref() {
                                store.record_live_debug_text(
                                    direction.launch.runtime.direction,
                                    None,
                                    Some((text, is_final)),
                                );
                            }
                        }
                        DirectionEffect::Latency { .. } => {}
                        DirectionEffect::ProviderError {
                            utterance_id,
                            code,
                            retryable,
                        } => {
                            tracing::warn!(
                                event = "direction_provider_error",
                                direction = ?direction.launch.runtime.direction,
                                utterance_id = ?utterance_id,
                                code = ?code,
                                retryable
                            );
                            observer.observe(DuplexRuntimeEvent::ProviderError {
                                direction: direction.launch.runtime.direction,
                                utterance_id,
                                code,
                                retryable,
                            });
                            if !retryable {
                                break 'run_loop Ok(DirectionExit::Fatal);
                            }
                        }
                        DirectionEffect::UtteranceTerminalOutcome {
                            utterance_id,
                            outcome,
                        } => {
                            observer.observe(DuplexRuntimeEvent::UtteranceTerminalOutcome {
                                direction: direction.launch.runtime.direction,
                                utterance_id,
                                outcome,
                            });
                        }
                        DirectionEffect::UtteranceTerminal { utterance_id } => {
                            observer.observe(DuplexRuntimeEvent::UtteranceTerminal {
                                direction: direction.launch.runtime.direction,
                                utterance_id,
                            });
                        }
                        DirectionEffect::SessionClosed => {
                            break 'run_loop Ok(DirectionExit::RestartRequired);
                        }
                    }
                }
            }
            frame = direction.capture.read_frame(capture_sequence, monotonic_ns()) => {
                let frame = match frame {
                    Ok(frame) => frame,
                    Err(_) => break 'run_loop Err(direction_runtime_error(
                        direction.launch.runtime.direction,
                        "capture_read",
                    )),
                };
                capture_sequence = capture_sequence.saturating_add(1);
                if onset_detector.observe_pcm(frame.pcm()) {
                    observer.observe(DuplexRuntimeEvent::SpeechStarted {
                        direction: direction.launch.runtime.direction,
                        utterance_id: direction.session.utterance_id(),
                        capture_monotonic_ns: frame.capture_monotonic_ns(),
                    });
                }
                let request = match direction.session.handle_capture_frame(frame) {
                    Ok(request) => request,
                    Err(_) => break 'run_loop Err(direction_runtime_error(
                        direction.launch.runtime.direction,
                        "capture_session",
                    )),
                };
                if direction.provider.send(request).await.is_err() {
                    break 'run_loop Err(direction_runtime_error(
                        direction.launch.runtime.direction,
                        "capture_provider_send",
                    ));
                }
            }
        }
    };
    playback_buffer.close();
    if let Some(task) = playback_task.take() {
        let _ = task.await;
    }
    exit_result
}

fn push_playback_frame(
    playback_queue: &mut BoundedPcmQueue,
    playback_metadata: &mut VecDeque<QueuedPlaybackMetadata>,
    frame: translator_audio::PcmFrame,
    metadata: QueuedPlaybackMetadata,
) {
    let evicted = playback_queue.push_dropping_oldest(frame);
    for _ in 0..evicted {
        let _ = playback_metadata.pop_front();
    }
    playback_metadata.push_back(metadata);
}

async fn wait_debug_text_change(rx: &mut Option<watch::Receiver<bool>>) -> bool {
    match rx {
        Some(receiver) => receiver.changed().await.is_ok(),
        None => std::future::pending().await,
    }
}

fn duration_ms(start_ns: u64, end_ns: u64) -> u32 {
    u32::try_from(end_ns.saturating_sub(start_ns) / 1_000_000).unwrap_or(u32::MAX)
}

fn direction_runtime_error(direction: AudioDirection, stage: &'static str) -> DuplexRuntimeError {
    tracing::error!(
        event = "direction_runtime_stage_failed",
        direction = ?direction,
        stage
    );
    DuplexRuntimeError::StartFailed
}

fn observe_playback_write<E>(
    write_result: Result<(), E>,
    direction: AudioDirection,
    metadata: QueuedPlaybackMetadata,
    observed_monotonic_ns: u64,
    observer: &dyn DuplexRuntimeObserver,
) -> Result<(), E> {
    write_result?;
    observer.observe(DuplexRuntimeEvent::AudioFrame {
        direction,
        utterance_id: metadata.utterance_id,
        sequence: metadata.sequence,
        provider_monotonic_ns: metadata.provider_monotonic_ns,
        observed_monotonic_ns,
        queue_lag_ms: duration_ms(metadata.enqueued_monotonic_ns, observed_monotonic_ns),
    });
    Ok(())
}

async fn close_direction(
    direction: &mut PreparedDirection,
    reason: CloseRequestReason,
) -> Result<(), DuplexRuntimeError> {
    let _ = direction.capture.stop().await;
    if let Some(playback) = direction.playback.as_mut() {
        let _ = playback.stop().await;
    }
    direction.playback = None;
    direction
        .provider
        .send(direction.session.close_request(reason))
        .await
        .map_err(|_| DuplexRuntimeError::StartFailed)?;
    tokio::time::timeout(CLOSE_ACK_TIMEOUT, async {
        loop {
            let event = direction
                .provider
                .next_event()
                .await
                .map_err(|_| DuplexRuntimeError::StartFailed)?
                .ok_or(DuplexRuntimeError::StartFailed)?;
            let closed = direction
                .session
                .handle_provider_event(&event, monotonic_ns())
                .map_err(|_| DuplexRuntimeError::StartFailed)?
                .into_iter()
                .any(|effect| effect == DirectionEffect::SessionClosed);
            if closed {
                return Ok(());
            }
        }
    })
    .await
    .map_err(|_| DuplexRuntimeError::StartFailed)?
}

fn register_fault_restart(
    fault_restarts: &mut usize,
    observer: &dyn DuplexRuntimeObserver,
) -> Result<(), DuplexRuntimeError> {
    *fault_restarts = fault_restarts.saturating_add(1);
    if *fault_restarts > MAX_RUNTIME_RESTARTS {
        return Err(DuplexRuntimeError::StartFailed);
    }
    let attempt = NonZeroU32::new(
        u32::try_from(*fault_restarts).map_err(|_| DuplexRuntimeError::StartFailed)?,
    )
    .ok_or(DuplexRuntimeError::StartFailed)?;
    observer.observe(DuplexRuntimeEvent::GenerationRestart { attempt });
    Ok(())
}

async fn wait_for_stop(stop: &mut watch::Receiver<bool>) {
    while !*stop.borrow() {
        if stop.changed().await.is_err() {
            return;
        }
    }
}

fn monotonic_ns() -> u64 {
    let time = clock_gettime(ClockId::Monotonic);
    let seconds = u64::try_from(time.tv_sec).unwrap_or(0);
    let nanos = u64::try_from(time.tv_nsec).unwrap_or(0);
    seconds.saturating_mul(1_000_000_000).saturating_add(nanos)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;
    use translator_audio::{AudioGraphState, StreamPcmFormat};

    #[derive(Default)]
    struct RecordingObserver {
        events: Mutex<Vec<DuplexRuntimeEvent>>,
    }

    impl DuplexRuntimeObserver for RecordingObserver {
        fn observe(&self, event: DuplexRuntimeEvent) {
            self.events.lock().unwrap().push(event);
        }
    }

    fn ready_snapshot() -> RuntimeSnapshot {
        let mut snapshot = RuntimeSnapshot {
            audio_graph: Some(AudioGraphState {
                health: GraphHealth::Ready,
                endpoints: Vec::new(),
                owned_module_ids: Vec::new(),
                safe_error: None,
            }),
            ..RuntimeSnapshot::default()
        };
        for direction in &mut snapshot.directions {
            direction.enabled = true;
            direction.echo_target_language = false;
        }
        snapshot
    }

    #[test]
    fn explicit_audio_targets_are_preserved_without_production_device_resolution() {
        let targets = DuplexAudioTargets {
            microphone_capture: "benchmark_ru_source.monitor".to_owned(),
            microphone_playback: "benchmark_mic_sink".to_owned(),
            speaker_capture: "benchmark_remote_sink.monitor".to_owned(),
            speaker_playback: "benchmark_headphones".to_owned(),
        };

        let launch = DuplexLaunch::try_with_audio_targets(ready_snapshot(), targets).unwrap();
        let microphone = launch.microphone.as_ref().unwrap();
        let speaker = launch.speaker.as_ref().unwrap();

        assert_eq!(microphone.capture_device, "benchmark_ru_source.monitor");
        assert_eq!(microphone.playback_device, "benchmark_mic_sink");
        assert_eq!(microphone.runtime.target_language.as_str(), "en");
        assert!(!microphone.runtime.echo_target_language);
        assert_eq!(speaker.capture_device, "benchmark_remote_sink.monitor");
        assert_eq!(speaker.playback_device, "benchmark_headphones");
        assert_eq!(speaker.runtime.target_language.as_str(), "ru");
        assert!(DuplexLaunch::try_from(ready_snapshot()).is_err());
    }

    #[test]
    fn explicit_audio_targets_reject_empty_names() {
        let targets = DuplexAudioTargets {
            microphone_capture: " ".to_owned(),
            microphone_playback: MIC_OUT_SINK.to_owned(),
            speaker_capture: format!("{REMOTE_IN_SINK}.monitor"),
            speaker_playback: "benchmark_headphones".to_owned(),
        };

        assert!(DuplexLaunch::try_with_audio_targets(ready_snapshot(), targets).is_err());
    }

    #[test]
    fn gemini_provider_requires_cloud_egress_visibility() {
        let mut snapshot = ready_snapshot();
        snapshot.audio_leaves_machine = false;

        assert!(
            DuplexLaunch::try_with_audio_targets(
                snapshot,
                DuplexAudioTargets {
                    microphone_capture: "benchmark_ru_source.monitor".to_owned(),
                    microphone_playback: MIC_OUT_SINK.to_owned(),
                    speaker_capture: format!("{REMOTE_IN_SINK}.monitor"),
                    speaker_playback: "benchmark_headphones".to_owned(),
                },
            )
            .is_err()
        );
    }

    #[test]
    fn disabled_direction_and_all_disabled_launch_behave_correctly() {
        let mut snapshot = ready_snapshot();
        snapshot.directions[1].enabled = false;
        let targets = DuplexAudioTargets {
            microphone_capture: "benchmark_ru_source.monitor".to_owned(),
            microphone_playback: MIC_OUT_SINK.to_owned(),
            speaker_capture: format!("{REMOTE_IN_SINK}.monitor"),
            speaker_playback: "benchmark_headphones".to_owned(),
        };

        let single =
            DuplexLaunch::try_with_audio_targets(snapshot.clone(), targets.clone()).unwrap();
        assert!(single.microphone.is_some());
        assert!(single.speaker.is_none());

        snapshot.directions[0].enabled = false;
        let bypass = DuplexLaunch::try_with_audio_targets(snapshot, targets.clone()).unwrap();
        assert!(bypass.bypass_only());

        let default_ready = RuntimeSnapshot {
            audio_graph: Some(AudioGraphState {
                health: GraphHealth::Ready,
                endpoints: Vec::new(),
                owned_module_ids: Vec::new(),
                safe_error: None,
            }),
            ..RuntimeSnapshot::default()
        };
        let default_launch = DuplexLaunch::try_with_audio_targets(default_ready, targets).unwrap();
        assert!(default_launch.microphone.is_none());
        let speaker = default_launch.speaker.as_ref().unwrap();
        assert_eq!(speaker.runtime.target_language.as_str(), "ru");
        assert!(speaker.runtime.echo_target_language);
    }

    #[test]
    fn voice_clone_launch_propagates_to_microphone_and_requires_availability() {
        let targets = DuplexAudioTargets {
            microphone_capture: "benchmark_ru_source.monitor".to_owned(),
            microphone_playback: MIC_OUT_SINK.to_owned(),
            speaker_capture: format!("{REMOTE_IN_SINK}.monitor"),
            speaker_playback: "benchmark_headphones".to_owned(),
        };
        let mut snapshot = ready_snapshot();
        snapshot.directions[0].voice_clone_enabled = true;
        snapshot.directions[0].voice_clone_tts_model =
            translator_core::VoiceCloneTtsModel::try_new("gemini-3.8-flash-tts").unwrap();
        assert!(DuplexLaunch::try_with_audio_targets(snapshot.clone(), targets.clone()).is_err());

        snapshot.voice_clone_available = true;
        let launch =
            DuplexLaunch::try_with_audio_targets(snapshot.clone(), targets.clone()).unwrap();
        assert!(
            launch
                .microphone
                .as_ref()
                .unwrap()
                .runtime
                .voice_clone_enabled
        );
        assert_eq!(
            launch
                .microphone
                .as_ref()
                .unwrap()
                .runtime
                .voice_clone_tts_model
                .as_str(),
            "gemini-3.8-flash-tts"
        );
        assert!(!launch.speaker.as_ref().unwrap().runtime.voice_clone_enabled);

        snapshot.directions[1].voice_clone_enabled = true;
        assert!(DuplexLaunch::try_with_audio_targets(snapshot, targets).is_err());
    }

    #[test]
    fn playback_queue_eviction_keeps_metadata_aligned() {
        let format = StreamPcmFormat::provider_output_default();
        let mut queue = BoundedPcmQueue::with_capacity_ms(40);
        let mut metadata = VecDeque::new();
        let uid = uuid::Uuid::new_v4();

        for seq in 0..3_u64 {
            let frame = translator_audio::PcmFrame::try_new(
                seq,
                seq * 20_000_000,
                format,
                vec![seq as u8; format.frame_bytes()],
            )
            .unwrap();
            push_playback_frame(
                &mut queue,
                &mut metadata,
                frame,
                QueuedPlaybackMetadata {
                    utterance_id: uid,
                    sequence: seq,
                    provider_monotonic_ns: seq * 20_000_000,
                    enqueued_monotonic_ns: seq * 20_000_000,
                },
            );
        }

        assert_eq!(queue.buffered_ms(), 40);
        assert_eq!(queue.pop().unwrap().sequence(), 1);
        assert_eq!(metadata.pop_front().unwrap().sequence, 1);
        assert_eq!(queue.pop().unwrap().sequence(), 2);
        assert_eq!(metadata.pop_front().unwrap().sequence, 2);
        assert!(queue.is_empty());
        assert!(metadata.is_empty());
    }

    #[tokio::test]
    async fn playback_buffer_evicts_oldest_when_consumer_is_paused() {
        let format = StreamPcmFormat::provider_output_default();
        let buffer = PlaybackBuffer::new(40);
        let uid = uuid::Uuid::new_v4();

        for seq in 0..4_u64 {
            let frame = translator_audio::PcmFrame::try_new(
                seq,
                seq * 20_000_000,
                format,
                vec![seq as u8; format.frame_bytes()],
            )
            .unwrap();
            buffer.push_frame(
                frame,
                QueuedPlaybackMetadata {
                    utterance_id: uid,
                    sequence: seq,
                    provider_monotonic_ns: seq * 20_000_000,
                    enqueued_monotonic_ns: seq * 20_000_000,
                },
            );
        }

        let (f1, m1) = buffer.pop_next().await.unwrap();
        let (f2, m2) = buffer.pop_next().await.unwrap();
        assert_eq!((f1.sequence(), m1.sequence), (2, 2));
        assert_eq!((f2.sequence(), m2.sequence), (3, 3));
        buffer.close();
        assert!(buffer.pop_next().await.is_none());
    }

    #[test]
    fn fault_restart_budget_is_bounded_by_max_runtime_restarts() {
        let mut fault_restarts = 0;
        let observer = RecordingObserver::default();
        for expected in 1..=MAX_RUNTIME_RESTARTS {
            register_fault_restart(&mut fault_restarts, &observer).unwrap();
            assert_eq!(fault_restarts, expected);
        }
        assert_eq!(
            register_fault_restart(&mut fault_restarts, &observer),
            Err(DuplexRuntimeError::StartFailed)
        );
    }

    #[test]
    fn speech_onset_detector_ignores_leading_silence_and_resets_after_pause() {
        let mut detector = SpeechOnsetDetector::default();
        let silent = vec![0_u8; 640];
        let mut audible = Vec::with_capacity(640);
        for _ in 0..320 {
            audible.extend_from_slice(&2000_i16.to_le_bytes());
        }

        for _ in 0..30 {
            assert!(!detector.observe_pcm(&silent));
        }

        assert!(detector.observe_pcm(&audible));
        assert!(!detector.observe_pcm(&audible));

        for _ in 0..24 {
            assert!(!detector.observe_pcm(&silent));
        }
        assert!(!detector.observe_pcm(&audible));

        for _ in 0..25 {
            assert!(!detector.observe_pcm(&silent));
        }
        assert!(detector.observe_pcm(&audible));
    }

    #[test]
    fn process_active_duplex_stop_succeeds_after_runtime_thread_exited_with_error() {
        let (stop_sender, _stop_receiver) = watch::channel(false);
        let (done_sender, done_receiver) = std_mpsc::sync_channel(1);
        let finished = Arc::new(AtomicBool::new(false));
        let finished_thread = Arc::clone(&finished);
        let keep_lease_on_stop = Arc::new(AtomicBool::new(false));
        let thread = thread::spawn(move || {
            finished_thread.store(true, Ordering::Release);
            let _ = done_sender.send((Err(DuplexRuntimeError::StartFailed), None));
        });
        let mut active = ProcessActiveDuplex {
            stop_sender,
            done_receiver,
            thread: Some(thread),
            finished,
            keep_lease_on_stop,
        };
        assert_eq!(active.stop(), Ok(()));
        assert!(active.is_finished());
    }

    #[test]
    fn process_active_duplex_stop_for_reconfigure_releases_lease_on_fatal_error_and_retains_on_ok()
    {
        let gate = AudioOperationGate::new();

        // Case A: fatal teardown race returns Ok(None) and releases AudioOperationGate lease.
        let mut lease_a = Some(gate.acquire_production().unwrap());
        let (stop_tx_a, mut stop_rx_a) = watch::channel(false);
        let (done_tx_a, done_rx_a) = std_mpsc::sync_channel(1);
        let finished_a = Arc::new(AtomicBool::new(false));
        let finished_a_worker = Arc::clone(&finished_a);
        let keep_a = Arc::new(AtomicBool::new(false));
        let keep_a_worker = Arc::clone(&keep_a);
        let thread_a = thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .build()
                .unwrap();
            rt.block_on(wait_for_stop(&mut stop_rx_a));
            let result = Err(DuplexRuntimeError::StartFailed);
            let returned = take_worker_stop_lease(result, &mut lease_a, &keep_a_worker);
            finished_a_worker.store(true, Ordering::Release);
            let _ = done_tx_a.send((result, returned));
        });
        let mut active_a = ProcessActiveDuplex {
            stop_sender: stop_tx_a,
            done_receiver: done_rx_a,
            thread: Some(thread_a),
            finished: finished_a,
            keep_lease_on_stop: keep_a,
        };
        let returned_a = active_a.stop_for_reconfigure().unwrap();
        assert!(returned_a.is_none());
        assert!(active_a.is_finished());
        let round_trip_a = gate.acquire_human_round_trip(uuid::Uuid::new_v4()).unwrap();
        drop(round_trip_a);

        // Case B: clean stop_for_reconfigure retains Some(lease) while keeping gate busy.
        let mut lease_b = Some(gate.acquire_production().unwrap());
        let (stop_tx_b, mut stop_rx_b) = watch::channel(false);
        let (done_tx_b, done_rx_b) = std_mpsc::sync_channel(1);
        let finished_b = Arc::new(AtomicBool::new(false));
        let finished_b_worker = Arc::clone(&finished_b);
        let keep_b = Arc::new(AtomicBool::new(false));
        let keep_b_worker = Arc::clone(&keep_b);
        let thread_b = thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .build()
                .unwrap();
            rt.block_on(wait_for_stop(&mut stop_rx_b));
            let result = Ok(());
            let returned = take_worker_stop_lease(result, &mut lease_b, &keep_b_worker);
            finished_b_worker.store(true, Ordering::Release);
            let _ = done_tx_b.send((result, returned));
        });
        let mut active_b = ProcessActiveDuplex {
            stop_sender: stop_tx_b,
            done_receiver: done_rx_b,
            thread: Some(thread_b),
            finished: finished_b,
            keep_lease_on_stop: keep_b,
        };
        let returned_b = active_b.stop_for_reconfigure().unwrap();
        assert!(returned_b.is_some());
        assert!(gate.acquire_human_round_trip(uuid::Uuid::new_v4()).is_err());
        drop(returned_b);
        let round_trip_b = gate.acquire_human_round_trip(uuid::Uuid::new_v4()).unwrap();
        drop(round_trip_b);
    }

    #[test]
    fn start_ack_timeout_covers_concurrent_startup_budget() {
        assert!(START_ACK_TIMEOUT >= PROVIDER_READY_TIMEOUT + DIRECTION_OPEN_TIMEOUT);
    }

    #[test]
    fn run_lifecycle_prevents_commit_after_abort_and_clears_once() {
        let store = RuntimeStore::default();
        let (_stop_tx, stop_rx) = watch::channel(false);

        let aborted = RunLifecycle::new(Some(store.clone()));
        aborted.abort_start();
        assert!(!aborted.commit_running(&stop_rx));
        assert!(!store.snapshot().translation_running);

        let (stopped_tx, stopped_rx) = watch::channel(true);
        drop(stopped_tx);
        let pre_stopped = RunLifecycle::new(Some(store.clone()));
        assert!(!pre_stopped.commit_running(&stopped_rx));
        assert!(!store.snapshot().translation_running);

        let running = RunLifecycle::new(Some(store.clone()));
        assert!(running.commit_running(&stop_rx));
        assert!(store.snapshot().translation_running);
        {
            let _drop_guard = RunLifecycleDrop(running.clone());
        }
        assert!(!store.snapshot().translation_running);
        running.finish();
        assert!(!store.snapshot().translation_running);
    }
}
