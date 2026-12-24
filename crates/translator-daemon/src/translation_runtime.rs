use std::{
    collections::VecDeque,
    ffi::OsString,
    fs,
    num::NonZeroU32,
    os::unix::fs::MetadataExt,
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc as std_mpsc,
    },
    thread,
    time::Duration,
};

use axum::http::StatusCode;
use rustix::time::{ClockId, clock_gettime};
use thiserror::Error;
use tokio::sync::{Notify, mpsc, oneshot, watch};
use translator_audio::{
    AEC_SINK, AEC_SOURCE, AecCapability, BoundedPcmQueue, GraphHealth, MIC_OUT_SINK, OutputMode,
    PcmFrame, PulsePcmCapture, PulsePcmCommand, PulsePcmPlayback, REMOTE_IN_SINK, StreamPcmFormat,
    pcm_rms_i16,
};
use translator_core::{AudioDirection, ProviderId, is_pinned_gemini_model_id};
use translator_ipc::{
    ProviderClientError, ProviderStreamClient,
    provider::{CloseRequestReason, ProviderState, provider_event},
    wait_provider_ready,
};

use crate::{
    AudioOperationGate, AudioOperationLease, CLOSE_ACK_TIMEOUT, CloseOutcome, ControlFailure,
    DirectionEffect, DirectionRuntimeConfig, DirectionSession, ProcessSidecarRuntime,
    RuntimeSnapshot, RuntimeStore, SafeProviderErrorCode, SidecarSupervisor, TerminalOutcome,
    TranslationController,
};

const PROVIDER_READY_TIMEOUT: Duration = Duration::from_secs(15);
const PROVIDER_HEALTHCHECK_TIMEOUT: Duration = Duration::from_secs(2);
const START_ACK_TIMEOUT: Duration = Duration::from_secs(45);
const STOP_TIMEOUT: Duration = Duration::from_secs(15);
const PLAYBACK_TASK_STOP_TIMEOUT: Duration = Duration::from_secs(2);
const DIRECTION_STOP_TIMEOUT: Duration = Duration::from_secs(5);
const DIRECTION_OPEN_TIMEOUT: Duration = Duration::from_secs(15);
const PLAYBACK_QUEUE_CAPACITY_MS: u32 = 10_000;
const PLAYBACK_PREROLL_FRAMES: usize = 4;
const PLAYBACK_PREROLL_MAX_WAIT: Duration = Duration::from_millis(100);
const PLAYBACK_IDLE_FADEOUT_DELAY: Duration = Duration::from_millis(260);
const PLAYBACK_TAIL_FLUSH_FRAMES: usize = 7;
const PLAYBACK_TAIL_FLUSH_STEP: Duration = Duration::from_millis(20);
const PLAYBACK_FADE_MS: usize = 10;
const PLAYBACK_SILENCE_RMS: f64 = 16.0;
const PLAYBACK_SILENCE_HANGOVER_FRAMES: usize = 4;
const PLAYBACK_SILENCE_KEEP_CUSHION: Duration = Duration::from_millis(560);
const MAX_RUNTIME_RESTARTS: u32 = 3;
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InPlaceReconfigure {
    Applied,
    RuntimeExited,
}

pub trait ActiveDuplexRuntime: Send {
    fn stop(&mut self) -> Result<(), DuplexRuntimeError>;

    fn stop_for_reconfigure(&mut self) -> Result<Option<AudioOperationLease>, DuplexRuntimeError> {
        self.stop().map(|()| None)
    }

    fn reconfigure(
        &mut self,
        _snapshot: RuntimeSnapshot,
    ) -> Option<Result<InPlaceReconfigure, DuplexRuntimeError>> {
        None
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
    pub sidecar_env: Vec<(OsString, OsString)>,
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
            sidecar_env: Vec::new(),
        })
    }

    pub fn with_sidecar_env(mut self, sidecar_env: Vec<(OsString, OsString)>) -> Self {
        self.sidecar_env = sidecar_env;
        self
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
        let launch = DuplexLaunch::try_with_audio_targets(snapshot, targets.clone())?;
        self.start_launch(launch, None, Some(targets))
    }

    fn start_launch(
        &self,
        launch: DuplexLaunch,
        mut lease: Option<AudioOperationLease>,
        explicit_targets: Option<DuplexAudioTargets>,
    ) -> Result<Box<dyn ActiveDuplexRuntime>, DuplexRuntimeError> {
        if launch.bypass_only() {
            return Ok(Box::new(BypassActiveDuplex::new(lease, self.store.clone())));
        }
        let config = self.config.clone();
        let observer = self.observer.clone();
        let store = self.store.clone();
        // Explicit targets (self-tests) do not use the routed application monitor.
        let incoming_route = store
            .as_ref()
            .filter(|_| explicit_targets.is_none())
            .map(RuntimeStore::subscribe_incoming_route);
        let finished = Arc::new(AtomicBool::new(false));
        let thread_finished = Arc::clone(&finished);
        let keep_lease_on_stop = Arc::new(AtomicBool::new(false));
        let thread_keep_lease = Arc::clone(&keep_lease_on_stop);
        let (stop_sender, stop_receiver) = watch::channel(false);
        let (reconfigure_tx, reconfigure_rx) = mpsc::unbounded_channel();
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
                        reconfigure_rx,
                        ack_sender,
                        observer,
                        store,
                        incoming_route,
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
        // Only the receiver can tell whether the acknowledgment beat its deadline.
        let reply = ack_receiver
            .recv_timeout(START_ACK_TIMEOUT)
            .unwrap_or(Err(DuplexRuntimeError::StartFailed));
        let started = lifecycle.accept_start(reply, *stop_sender.borrow());
        match started {
            Ok(()) => Ok(Box::new(ProcessActiveDuplex {
                stop_sender,
                reconfigure_tx,
                explicit_targets,
                done_receiver,
                thread: Some(thread),
                finished,
                keep_lease_on_stop,
            })),
            Err(error) => {
                let _ = stop_sender.send(true);
                drop(ack_receiver);
                if done_receiver.recv_timeout(STOP_TIMEOUT).is_ok() {
                    let _ = thread.join();
                }
                Err(error)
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
        self.start_launch(launch, None, None)
    }

    fn start_with_lease(
        &self,
        snapshot: RuntimeSnapshot,
        lease: AudioOperationLease,
    ) -> Result<(Box<dyn ActiveDuplexRuntime>, Option<AudioOperationLease>), DuplexRuntimeError>
    {
        let launch = DuplexLaunch::try_from(snapshot)?;
        let active = self.start_launch(launch, Some(lease), None)?;
        Ok((active, None))
    }
}

#[derive(Debug, PartialEq, Eq)]
enum RunLifecycleState {
    Starting(Vec<AudioDirection>),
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
            state: Arc::new(Mutex::new(RunLifecycleState::Starting(Vec::new()))),
            store,
        }
    }

    fn accept_start(
        &self,
        reply: Result<(), DuplexRuntimeError>,
        stopped: bool,
    ) -> Result<(), DuplexRuntimeError> {
        let mut state = self.state.lock().expect("run lifecycle mutex poisoned");
        let RunLifecycleState::Starting(suspended) = &*state else {
            return Err(DuplexRuntimeError::StartFailed);
        };
        if stopped || reply.is_err() {
            *state = RunLifecycleState::Ended;
            return Err(reply.err().unwrap_or(DuplexRuntimeError::StartFailed));
        }
        if let Some(store) = self.store.as_ref() {
            store.update_translation_running(true, suspended);
        }
        *state = RunLifecycleState::Running;
        Ok(())
    }

    fn suspend(&self, direction: AudioDirection) {
        let mut state = self.state.lock().expect("run lifecycle mutex poisoned");
        match &mut *state {
            // Each parked slot stays closed until a reconfiguration after start.
            RunLifecycleState::Starting(suspended) => suspended.push(direction),
            RunLifecycleState::Running => {
                if let Some(store) = &self.store {
                    store.set_direction_error(direction, Some("direction_unavailable"));
                }
            }
            RunLifecycleState::Ended => {}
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

struct ReconfigureRequest {
    launch: DuplexLaunch,
    reply_tx: std_mpsc::SyncSender<Result<(), DuplexRuntimeError>>,
}

struct ProcessActiveDuplex {
    stop_sender: watch::Sender<bool>,
    reconfigure_tx: mpsc::UnboundedSender<ReconfigureRequest>,
    explicit_targets: Option<DuplexAudioTargets>,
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

    fn reconfigure(
        &mut self,
        snapshot: RuntimeSnapshot,
    ) -> Option<Result<InPlaceReconfigure, DuplexRuntimeError>> {
        if self.is_finished() {
            return Some(Ok(InPlaceReconfigure::RuntimeExited));
        }
        let launch = match self.explicit_targets.clone() {
            Some(targets) => DuplexLaunch::try_with_audio_targets(snapshot, targets),
            None => DuplexLaunch::try_from(snapshot),
        };
        let launch = match launch {
            Ok(launch) => launch,
            Err(error) => return Some(Err(error)),
        };
        let (reply_tx, reply_rx) = std_mpsc::sync_channel(1);
        if self
            .reconfigure_tx
            .send(ReconfigureRequest { launch, reply_tx })
            .is_err()
        {
            return Some(Ok(InPlaceReconfigure::RuntimeExited));
        }
        match reply_rx.recv_timeout(START_ACK_TIMEOUT) {
            Ok(Ok(())) => Some(Ok(InPlaceReconfigure::Applied)),
            Ok(Err(error)) => Some(Err(error)),
            Err(std_mpsc::RecvTimeoutError::Disconnected) => {
                Some(Ok(InPlaceReconfigure::RuntimeExited))
            }
            Err(std_mpsc::RecvTimeoutError::Timeout) => Some(Err(DuplexRuntimeError::StartFailed)),
        }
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
        if let Some(result) = previous.runtime.reconfigure(snapshot.clone()) {
            match result {
                Ok(InPlaceReconfigure::Applied) => {
                    *state = Some(previous);
                    return Ok(());
                }
                Ok(InPlaceReconfigure::RuntimeExited) => {
                    let _ = previous.runtime.stop();
                    return Ok(());
                }
                Err(error) => {
                    let _ = previous.runtime.stop();
                    return Err(map_start_error(error));
                }
            }
        }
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

impl DirectionLaunch {
    fn same_session_config(&self, other: &Self) -> bool {
        self.runtime.direction == other.runtime.direction
            && self.runtime.target_language == other.runtime.target_language
            && self.runtime.echo_target_language == other.runtime.echo_target_language
            && self.runtime.model_id == other.runtime.model_id
            && self.runtime.voice_clone_enabled == other.runtime.voice_clone_enabled
            && self.runtime.voice_clone_tts_model == other.runtime.voice_clone_tts_model
            && self.capture_device == other.capture_device
            && self.playback_device == other.playback_device
            && self.capture_stream_name == other.capture_stream_name
            && self.playback_stream_name == other.playback_stream_name
    }
}

#[derive(Clone)]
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
            && !snapshot.is_voice_clone_model_available(&state.voice_clone_tts_model)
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
    RouteLost,
    RestartRequired,
    OpenFailed,
    Unavailable,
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

struct RunningDirection {
    session_id: uuid::Uuid,
    stop_sender: watch::Sender<bool>,
    task: tokio::task::JoinHandle<Result<DirectionExit, DuplexRuntimeError>>,
}

fn spawn_direction_slot(
    session_id: uuid::Uuid,
    opening: impl Future<Output = Result<PreparedDirection, DirectionExit>> + Send + 'static,
    mut stop: watch::Receiver<bool>,
    mut route: Option<watch::Receiver<bool>>,
    observer: Arc<dyn DuplexRuntimeObserver>,
    store: Option<RuntimeStore>,
    opened: mpsc::UnboundedSender<uuid::Uuid>,
) -> RunningDirection {
    let (stop_sender, mut generation_stop) = watch::channel(false);
    let route_stop = stop_sender.clone();
    let task = tokio::spawn(async move {
        if let Some(connected) = &mut route
            && !*connected.borrow_and_update()
        {
            // Armed, even if the microphone never opens. Do not poll the Live
            // opening future until the application has a usable route.
            if let Some(store) = &store {
                store.set_source_language(AudioDirection::Speaker, None);
            }
            tracing::info!(event = "speaker_waiting_for_source");
            let _ = opened.send(session_id);
            tokio::select! {
                biased;
                _ = wait_for_stop(&mut stop) => return Ok(DirectionExit::Stopped),
                _ = wait_for_stop(&mut generation_stop) => return Ok(DirectionExit::Stopped),
                ready = connected.wait_for(|active| *active) => {
                    if ready.is_err() {
                        return Ok(DirectionExit::Stopped);
                    }
                }
            }
        }
        let active = async move {
            let result = tokio::select! {
                biased;
                _ = wait_for_stop(&mut stop) => return Ok(DirectionExit::Stopped),
                _ = wait_for_stop(&mut generation_stop) => return Ok(DirectionExit::Stopped),
                result = opening => result,
            };
            let prepared = match result {
                Ok(prepared) => prepared,
                Err(exit) => return Ok(exit),
            };
            if let Some(store) = &store {
                let direction = prepared.launch.runtime.direction;
                store.set_source_language(direction, None);
                store.set_direction_error(direction, None);
            }
            let _ = opened.send(session_id);
            run_direction(prepared, stop, generation_stop, observer, store).await
        };
        let Some(mut connected) = route else {
            return active.await;
        };
        tokio::pin!(active);
        // Once connected, the next edge always means a loss, even if the
        // route has already returned. Do not wait for a microphone reconfigure.
        tokio::select! {
            biased;
            result = &mut active => result,
            _ = connected.changed() => {
                let _ = route_stop.send(true);
                match tokio::time::timeout(DIRECTION_STOP_TIMEOUT, active).await {
                    Ok(Ok(DirectionExit::Stopped | DirectionExit::RestartRequired)) => Ok(DirectionExit::RouteLost),
                    Ok(other) => other,
                    Err(_) => Err(DuplexRuntimeError::StopFailed),
                }
            }
        }
    });
    RunningDirection {
        session_id,
        stop_sender,
        task,
    }
}

async fn wait_slot(
    slot: &mut Option<RunningDirection>,
) -> Result<DirectionExit, DuplexRuntimeError> {
    match slot.as_mut() {
        Some(running) => match (&mut running.task).await {
            Ok(result) => result,
            Err(_) => Err(DuplexRuntimeError::StartFailed),
        },
        None => std::future::pending().await,
    }
}

async fn join_direction_task_bounded(
    mut task: tokio::task::JoinHandle<Result<DirectionExit, DuplexRuntimeError>>,
) -> Option<Result<DirectionExit, DuplexRuntimeError>> {
    match tokio::time::timeout(DIRECTION_STOP_TIMEOUT, &mut task).await {
        Ok(Ok(result)) => Some(result),
        Ok(Err(_)) => None,
        Err(_) => {
            tracing::warn!(event = "direction_stop_timed_out_aborting");
            task.abort();
            let _ = task.await;
            None
        }
    }
}

async fn stop_all_for_shutdown(
    mic_slot: &mut Option<RunningDirection>,
    speaker_slot: &mut Option<RunningDirection>,
) {
    let mic = mic_slot.take();
    let speaker = speaker_slot.take();
    if let Some(running) = mic.as_ref() {
        let _ = running.stop_sender.send(true);
    }
    if let Some(running) = speaker.as_ref() {
        let _ = running.stop_sender.send(true);
    }
    match (mic, speaker) {
        (Some(m), Some(s)) => {
            let _ = tokio::join!(
                join_direction_task_bounded(m.task),
                join_direction_task_bounded(s.task),
            );
        }
        (Some(m), None) => {
            let _ = join_direction_task_bounded(m.task).await;
        }
        (None, Some(s)) => {
            let _ = join_direction_task_bounded(s.task).await;
        }
        (None, None) => {}
    }
}

async fn stop_direction_slot(
    slot: &mut Option<RunningDirection>,
    supervisor: &mut SidecarSupervisor<ProcessSidecarRuntime>,
) -> bool {
    let Some(running) = slot.take() else {
        return true;
    };
    let _ = running.stop_sender.send(true);
    // A local fault may win the race with reconfiguration. An unacknowledged close
    // still requires replacing the generation.
    let exited_cleanly = matches!(
        join_direction_task_bounded(running.task).await,
        Some(
            Ok(DirectionExit::Stopped
                | DirectionExit::RouteLost
                | DirectionExit::RestartRequired
                | DirectionExit::OpenFailed
                | DirectionExit::Unavailable)
                | Err(DuplexRuntimeError::StartFailed)
        )
    );
    if !exited_cleanly {
        return false;
    }
    matches!(
        supervisor
            .close_session(running.session_id, std::future::ready(()))
            .await,
        Ok(CloseOutcome::Acknowledged)
    )
}

async fn sidecar_healthy(
    supervisor: &mut SidecarSupervisor<ProcessSidecarRuntime>,
    config: &ProcessDuplexConfig,
) -> bool {
    if !supervisor.is_ready() {
        return false;
    }
    let Some(launch) = supervisor.launch() else {
        return false;
    };
    wait_provider_ready(
        &config.socket_path,
        &launch.token,
        launch.generation_id,
        PROVIDER_HEALTHCHECK_TIMEOUT,
    )
    .await
    .is_ok()
}

fn suspend_direction(
    direction: AudioDirection,
    lifecycle: &RunLifecycle,
    observer: &dyn DuplexRuntimeObserver,
    already_reported: bool,
) {
    tracing::error!(event = "direction_unavailable", ?direction);
    lifecycle.suspend(direction);
    if !already_reported {
        observer.observe(DuplexRuntimeEvent::ProviderError {
            direction,
            utterance_id: None,
            code: SafeProviderErrorCode::ProviderUnavailable,
            retryable: false,
        });
    }
}

async fn restart_sidecar_generation(
    supervisor: &mut SidecarSupervisor<ProcessSidecarRuntime>,
    config: &ProcessDuplexConfig,
    stop: &mut watch::Receiver<bool>,
    store: Option<&RuntimeStore>,
    lifecycle: &RunLifecycle,
) -> Result<bool, DuplexRuntimeError> {
    let restart_res = tokio::select! {
        _ = wait_for_stop(stop) => return Ok(false),
        res = async {
            supervisor.shutdown().await?;
            supervisor.start().await
        } => res,
    };
    if restart_res.is_err() {
        shutdown_fatal(supervisor, store, true, lifecycle).await;
        return Err(DuplexRuntimeError::StartFailed);
    }
    let Some(sidecar_launch) = supervisor.launch().cloned() else {
        shutdown_fatal(supervisor, store, true, lifecycle).await;
        return Err(DuplexRuntimeError::StartFailed);
    };
    let restart_ready = tokio::select! {
        _ = wait_for_stop(stop) => return Ok(false),
        result = wait_provider_ready(
            &config.socket_path,
            &sidecar_launch.token,
            sidecar_launch.generation_id,
            PROVIDER_READY_TIMEOUT,
        ) => result,
    };
    if restart_ready.is_err() {
        shutdown_fatal(supervisor, store, true, lifecycle).await;
        return Err(DuplexRuntimeError::StartFailed);
    }
    Ok(true)
}

fn spawn_directions(
    need_mic: Option<DirectionLaunch>,
    need_speaker: Option<DirectionLaunch>,
    mic_slot: &mut Option<RunningDirection>,
    speaker_slot: &mut Option<RunningDirection>,
    supervisor: &mut SidecarSupervisor<ProcessSidecarRuntime>,
    config: &ProcessDuplexConfig,
    stop: &watch::Receiver<bool>,
    observer: &Arc<dyn DuplexRuntimeObserver>,
    store: &Option<RuntimeStore>,
    opened: &mpsc::UnboundedSender<uuid::Uuid>,
    incoming_route: &Option<watch::Receiver<bool>>,
) -> Result<(), DuplexRuntimeError> {
    if need_mic.is_none() && need_speaker.is_none() {
        return Ok(());
    }
    let Some(sidecar_launch) = supervisor.launch().cloned() else {
        return Err(DuplexRuntimeError::StartFailed);
    };
    for (need, slot) in [(need_mic, mic_slot), (need_speaker, speaker_slot)] {
        let Some(launch) = sync_direction_debug_text(need, store.as_ref()) else {
            continue;
        };
        let session = DirectionSession::new(launch.runtime.clone());
        let session_id = session.session_id();
        supervisor
            .register_session(session_id)
            .map_err(|_| DuplexRuntimeError::StartFailed)?;
        let socket_path = config.socket_path.clone();
        let token = sidecar_launch.token.clone();
        let route = incoming_route
            .as_ref()
            .filter(|_| launch.runtime.direction == AudioDirection::Speaker)
            .cloned();
        *slot = Some(spawn_direction_slot(
            session_id,
            async move { prepare_direction(launch, session, &socket_path, &token).await },
            stop.clone(),
            route,
            Arc::clone(observer),
            store.clone(),
            opened.clone(),
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn run_process_duplex(
    config: ProcessDuplexConfig,
    mut current_launch: DuplexLaunch,
    mut stop: watch::Receiver<bool>,
    mut reconfigure_rx: mpsc::UnboundedReceiver<ReconfigureRequest>,
    ack: std_mpsc::SyncSender<Result<(), DuplexRuntimeError>>,
    observer: Arc<dyn DuplexRuntimeObserver>,
    store: Option<RuntimeStore>,
    incoming_route: Option<watch::Receiver<bool>>,
    lifecycle: &RunLifecycle,
) -> Result<(), DuplexRuntimeError> {
    let runtime = ProcessSidecarRuntime::new(
        config.python.clone(),
        config.sidecar_root.clone(),
        config.socket_path.clone(),
        config.expected_uid,
    )
    .map_err(|_| DuplexRuntimeError::StartFailed)?
    .with_extra_env(config.sidecar_env.clone());
    let mut supervisor = SidecarSupervisor::new(runtime);
    let start_result = tokio::select! {
        biased;
        _ = wait_for_stop(&mut stop) => {
            let _ = supervisor.shutdown().await;
            return Ok(());
        }
        result = supervisor.start() => result,
    };
    if let Err(error) = start_result {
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

    let mut mic_slot: Option<RunningDirection> = None;
    let mut speaker_slot: Option<RunningDirection> = None;
    // Initial opens and later reconnects share the same per-direction retry budget.
    let (opened, mut openings) = mpsc::unbounded_channel();
    if let Err(error) = spawn_directions(
        current_launch.microphone.clone(),
        current_launch.speaker.clone(),
        &mut mic_slot,
        &mut speaker_slot,
        &mut supervisor,
        &config,
        &stop,
        &observer,
        &store,
        &opened,
        &incoming_route,
    ) {
        let _ = ack.send(Err(error));
        stop_all_for_shutdown(&mut mic_slot, &mut speaker_slot).await;
        shutdown_fatal(&mut supervisor, store.as_ref(), false, lifecycle).await;
        return Err(error);
    }

    let mut mic_restarts = 0;
    let mut speaker_restarts = 0;
    let mut generation_restarts = 0;
    loop {
        if *stop.borrow() {
            stop_all_for_shutdown(&mut mic_slot, &mut speaker_slot).await;
            let _ = supervisor.shutdown().await;
            return Ok(());
        }
        if !openings.is_closed() && mic_slot.is_none() && speaker_slot.is_none() {
            let _ = ack.send(Err(DuplexRuntimeError::StartFailed));
            shutdown_fatal(&mut supervisor, store.as_ref(), false, lifecycle).await;
            return Err(DuplexRuntimeError::StartFailed);
        }
        enum LoopEvent {
            Stop,
            Opened(uuid::Uuid),
            Reconfigure(Option<ReconfigureRequest>),
            MicExited(Result<DirectionExit, DuplexRuntimeError>),
            SpeakerExited(Result<DirectionExit, DuplexRuntimeError>),
        }
        let event = tokio::select! {
            _ = wait_for_stop(&mut stop) => LoopEvent::Stop,
            Some(id) = openings.recv(), if !openings.is_closed() => LoopEvent::Opened(id),
            req = reconfigure_rx.recv() => LoopEvent::Reconfigure(req),
            res = wait_slot(&mut mic_slot) => LoopEvent::MicExited(res),
            res = wait_slot(&mut speaker_slot) => LoopEvent::SpeakerExited(res),
        };
        match event {
            LoopEvent::Opened(id) => {
                // A late notification from a retired generation cannot start routing.
                if ![&mic_slot, &speaker_slot]
                    .into_iter()
                    .flatten()
                    .any(|slot| slot.session_id == id && !slot.task.is_finished())
                {
                    continue;
                }
                if ack.send(Ok(())).is_err() {
                    stop_all_for_shutdown(&mut mic_slot, &mut speaker_slot).await;
                    let _ = supervisor.shutdown().await;
                    return Ok(());
                }
                openings.close();
            }
            LoopEvent::Stop | LoopEvent::Reconfigure(None) => {
                stop_all_for_shutdown(&mut mic_slot, &mut speaker_slot).await;
                let _ = supervisor.shutdown().await;
                return Ok(());
            }
            LoopEvent::Reconfigure(Some(req)) => {
                // An enabled but suspended direction stays idle until its own config changes.
                let keep_mic = matches!(
                    (current_launch.microphone.as_ref(), req.launch.microphone.as_ref()),
                    (Some(current), Some(desired)) if current.same_session_config(desired)
                );
                let keep_speaker = matches!(
                    (current_launch.speaker.as_ref(), req.launch.speaker.as_ref()),
                    (Some(current), Some(desired)) if current.same_session_config(desired)
                );
                current_launch = req.launch;
                let mic_clean = if keep_mic {
                    true
                } else {
                    mic_restarts = 0;
                    stop_direction_slot(&mut mic_slot, &mut supervisor).await
                };
                let spk_clean = if keep_speaker {
                    true
                } else {
                    speaker_restarts = 0;
                    stop_direction_slot(&mut speaker_slot, &mut supervisor).await
                };
                if *stop.borrow() {
                    let _ = req.reply_tx.send(Err(DuplexRuntimeError::StartFailed));
                    stop_all_for_shutdown(&mut mic_slot, &mut speaker_slot).await;
                    let _ = supervisor.shutdown().await;
                    return Ok(());
                }
                let mut need_mic = if keep_mic {
                    None
                } else {
                    current_launch.microphone.clone()
                };
                let mut need_speaker = if keep_speaker {
                    None
                } else {
                    current_launch.speaker.clone()
                };
                if current_launch.bypass_only() {
                    if !mic_clean || !spk_clean {
                        let _ = supervisor.shutdown().await;
                    }
                    let _ = req.reply_tx.send(Ok(()));
                    continue;
                }
                if !mic_clean || !spk_clean || !supervisor.is_ready() {
                    if keep_mic && mic_slot.is_some() {
                        let _ = stop_direction_slot(&mut mic_slot, &mut supervisor).await;
                        need_mic = current_launch.microphone.clone();
                    }
                    if keep_speaker && speaker_slot.is_some() {
                        let _ = stop_direction_slot(&mut speaker_slot, &mut supervisor).await;
                        need_speaker = current_launch.speaker.clone();
                    }
                    match restart_sidecar_generation(
                        &mut supervisor,
                        &config,
                        &mut stop,
                        store.as_ref(),
                        lifecycle,
                    )
                    .await
                    {
                        Ok(true) => {}
                        Ok(false) => {
                            let _ = req.reply_tx.send(Err(DuplexRuntimeError::StartFailed));
                            let _ = supervisor.shutdown().await;
                            return Ok(());
                        }
                        Err(error) => {
                            let _ = req.reply_tx.send(Err(error));
                            return Err(error);
                        }
                    }
                }
                match spawn_directions(
                    need_mic,
                    need_speaker,
                    &mut mic_slot,
                    &mut speaker_slot,
                    &mut supervisor,
                    &config,
                    &stop,
                    &observer,
                    &store,
                    &opened,
                    &incoming_route,
                ) {
                    Ok(()) => {
                        let _ = req.reply_tx.send(Ok(()));
                    }
                    Err(error) => {
                        let _ = req.reply_tx.send(Err(error));
                        stop_all_for_shutdown(&mut mic_slot, &mut speaker_slot).await;
                        shutdown_fatal(&mut supervisor, store.as_ref(), false, lifecycle).await;
                        return Err(error);
                    }
                }
            }
            event @ (LoopEvent::MicExited(_) | LoopEvent::SpeakerExited(_)) => {
                let (failed_dir, joined, exited_slot, local_restarts) = match event {
                    LoopEvent::MicExited(joined) => (
                        AudioDirection::Microphone,
                        joined,
                        mic_slot.take(),
                        &mut mic_restarts,
                    ),
                    LoopEvent::SpeakerExited(joined) => (
                        AudioDirection::Speaker,
                        joined,
                        speaker_slot.take(),
                        &mut speaker_restarts,
                    ),
                    LoopEvent::Stop | LoopEvent::Opened(_) | LoopEvent::Reconfigure(_) => {
                        unreachable!()
                    }
                };
                let Some(failed_running) = exited_slot else {
                    continue;
                };
                if *stop.borrow() {
                    stop_all_for_shutdown(&mut mic_slot, &mut speaker_slot).await;
                    let _ = supervisor.shutdown().await;
                    return Ok(());
                }
                if matches!(joined, Ok(DirectionExit::Fatal)) {
                    stop_all_for_shutdown(&mut mic_slot, &mut speaker_slot).await;
                    shutdown_fatal(&mut supervisor, store.as_ref(), false, lifecycle).await;
                    return Err(DuplexRuntimeError::StartFailed);
                }
                let healthy = tokio::select! {
                    _ = wait_for_stop(&mut stop) => continue,
                    healthy = sidecar_healthy(&mut supervisor, &config) => healthy,
                };
                let can_isolate = healthy
                    && !matches!(joined, Err(DuplexRuntimeError::StopFailed))
                    && matches!(
                        supervisor
                            .close_session(failed_running.session_id, std::future::ready(()))
                            .await,
                        Ok(CloseOutcome::Acknowledged)
                    );
                let unavailable = matches!(joined, Ok(DirectionExit::Unavailable))
                    || (can_isolate && matches!(joined, Ok(DirectionExit::OpenFailed)));
                if unavailable {
                    suspend_direction(
                        failed_dir,
                        lifecycle,
                        observer.as_ref(),
                        matches!(joined, Ok(DirectionExit::Unavailable)),
                    );
                }
                if can_isolate {
                    if unavailable {
                        continue;
                    }
                    if matches!(joined, Ok(DirectionExit::RouteLost)) {
                        *local_restarts = 0;
                        tracing::info!(event = "speaker_source_disconnected");
                    } else {
                        let Some(attempt) = register_fault_restart(local_restarts) else {
                            suspend_direction(failed_dir, lifecycle, observer.as_ref(), false);
                            continue;
                        };
                        tracing::warn!(event = "direction_fault_restart", direction = ?failed_dir, %attempt);
                    }
                    let (need_mic, need_speaker) = match failed_dir {
                        AudioDirection::Microphone => (current_launch.microphone.clone(), None),
                        AudioDirection::Speaker => (None, current_launch.speaker.clone()),
                    };
                    if spawn_directions(
                        need_mic,
                        need_speaker,
                        &mut mic_slot,
                        &mut speaker_slot,
                        &mut supervisor,
                        &config,
                        &stop,
                        &observer,
                        &store,
                        &opened,
                        &incoming_route,
                    )
                    .is_ok()
                    {
                        continue;
                    }
                }
                // Only a shared failure can take down the peer. Keep suspended sessions parked.
                let need_mic = current_launch.microphone.clone().filter(|_| {
                    mic_slot.is_some() || (!unavailable && failed_dir == AudioDirection::Microphone)
                });
                let need_speaker = current_launch.speaker.clone().filter(|_| {
                    speaker_slot.is_some()
                        || (!unavailable && failed_dir == AudioDirection::Speaker)
                });
                stop_all_for_shutdown(&mut mic_slot, &mut speaker_slot).await;
                let Some(attempt) = register_fault_restart(&mut generation_restarts) else {
                    shutdown_fatal(&mut supervisor, store.as_ref(), true, lifecycle).await;
                    return Err(DuplexRuntimeError::StartFailed);
                };
                observer.observe(DuplexRuntimeEvent::GenerationRestart { attempt });
                tracing::warn!(event = "duplex_generation_restart", %attempt);
                if !restart_sidecar_generation(
                    &mut supervisor,
                    &config,
                    &mut stop,
                    store.as_ref(),
                    lifecycle,
                )
                .await?
                {
                    let _ = supervisor.shutdown().await;
                    return Ok(());
                }
                if let Err(error) = spawn_directions(
                    need_mic,
                    need_speaker,
                    &mut mic_slot,
                    &mut speaker_slot,
                    &mut supervisor,
                    &config,
                    &stop,
                    &observer,
                    &store,
                    &opened,
                    &incoming_route,
                ) {
                    stop_all_for_shutdown(&mut mic_slot, &mut speaker_slot).await;
                    shutdown_fatal(&mut supervisor, store.as_ref(), false, lifecycle).await;
                    return Err(error);
                }
            }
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

async fn prepare_direction(
    launch: DirectionLaunch,
    mut session: DirectionSession,
    socket_path: &std::path::Path,
    token: &str,
) -> Result<PreparedDirection, DirectionExit> {
    let direction = launch.runtime.direction;
    tracing::info!(event = "direction_prepare_started", direction = ?direction);
    let provider = tokio::time::timeout(DIRECTION_OPEN_TIMEOUT, async {
        let mut provider = ProviderStreamClient::open(socket_path, token, session.open_request())
            .await
            .map_err(|error| stream_start_error(direction, "provider_stream_open", error))?;
        let mut opened = false;
        let mut ready = false;
        while !opened || !ready {
            let event = provider
                .next_event()
                .await
                .map_err(|error| stream_start_error(direction, "provider_event_receive", error))?
                .ok_or_else(|| retry_open(direction, "provider_event_closed"))?;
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
            let effects = session
                .handle_provider_event(&event, monotonic_ns())
                .map_err(|_| {
                    tracing::error!(event = "direction_prepare_rejected", ?direction, stage = "provider_event_validation");
                    DirectionExit::Fatal
                })?;
            for effect in effects {
                if let DirectionEffect::ProviderError { code, retryable: false, .. } = effect {
                    return Err(if code == SafeProviderErrorCode::ProviderAuthFailed {
                        DirectionExit::Fatal
                    } else {
                        DirectionExit::OpenFailed
                    });
                }
            }
        }
        Ok::<_, DirectionExit>(provider)
    })
    .await
    .map_err(|_| retry_open(direction, "provider_open_timeout"))??;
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

fn stream_start_error(
    direction: AudioDirection,
    stage: &'static str,
    error: ProviderClientError,
) -> DirectionExit {
    // Unauthenticated gRPC statuses also map to EventStreamFailed. Fail closed
    // on that class and on malformed session contracts.
    match error {
        ProviderClientError::TransportUnavailable
        | ProviderClientError::EventStreamResourceExhausted
        | ProviderClientError::EventStreamInternal
        | ProviderClientError::EventStreamCancelled => retry_open(direction, stage),
        _ => {
            tracing::error!(
                event = "direction_prepare_rejected",
                ?direction,
                stage,
                ?error
            );
            DirectionExit::Fatal
        }
    }
}

fn retry_open(direction: AudioDirection, stage: &'static str) -> DirectionExit {
    tracing::warn!(event = "direction_open_interrupted", ?direction, stage);
    DirectionExit::RestartRequired
}

fn direction_start_error(direction: AudioDirection, stage: &'static str) -> DirectionExit {
    tracing::error!(
        event = "direction_prepare_stage_failed",
        direction = ?direction,
        stage
    );
    DirectionExit::OpenFailed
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
    closed_tx: watch::Sender<bool>,
}

enum PlaybackPop {
    Frame(PcmFrame, QueuedPlaybackMetadata),
    Empty,
    Closed,
}

impl PlaybackBuffer {
    fn new(capacity_ms: u32) -> Self {
        let (closed_tx, _) = watch::channel(false);
        Self {
            state: Arc::new(Mutex::new(PlaybackBufferState {
                queue: BoundedPcmQueue::with_capacity_ms(capacity_ms),
                metadata: VecDeque::new(),
                closed: false,
            })),
            notify: Arc::new(Notify::new()),
            closed_tx,
        }
    }

    fn push_frame(&self, frame: PcmFrame, metadata: QueuedPlaybackMetadata) {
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
        let _ = self.closed_tx.send(true);
        self.notify.notify_waiters();
    }

    async fn wait_closed(&self) {
        let mut rx = self.closed_tx.subscribe();
        wait_for_stop(&mut rx).await;
    }

    fn try_pop(&self) -> PlaybackPop {
        let mut state = self.state.lock().expect("playback buffer mutex poisoned");
        if state.closed {
            return PlaybackPop::Closed;
        }
        if let Some(frame) = state.queue.pop() {
            let metadata = state
                .metadata
                .pop_front()
                .expect("playback metadata synchronized with queue");
            PlaybackPop::Frame(frame, metadata)
        } else {
            PlaybackPop::Empty
        }
    }

    #[cfg(test)]
    async fn pop_next(&self) -> Option<(PcmFrame, QueuedPlaybackMetadata)> {
        loop {
            match self.try_pop() {
                PlaybackPop::Frame(frame, metadata) => return Some((frame, metadata)),
                PlaybackPop::Closed => return None,
                PlaybackPop::Empty => self.notify.notified().await,
            }
        }
    }

    async fn pop_next_timeout(&self, timeout: Duration) -> PlaybackPop {
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            match self.try_pop() {
                PlaybackPop::Empty => {}
                other => return other,
            }
            if tokio::time::timeout_at(deadline, self.notify.notified())
                .await
                .is_err()
            {
                return self.try_pop();
            }
        }
    }

    async fn wait_preroll(
        &self,
        min_frames: usize,
        max_wait: Duration,
    ) -> Option<(PcmFrame, QueuedPlaybackMetadata)> {
        let target_ms = u32::try_from(min_frames)
            .unwrap_or(u32::MAX)
            .saturating_mul(20);
        let mut deadline: Option<tokio::time::Instant> = None;
        loop {
            let buffered_ms = {
                let mut state = self.state.lock().expect("playback buffer mutex poisoned");
                if state.closed {
                    return None;
                }
                let buffered = state.queue.buffered_ms();
                if buffered >= target_ms
                    && let Some(frame) = state.queue.pop()
                {
                    let metadata = state
                        .metadata
                        .pop_front()
                        .expect("playback metadata synchronized with queue");
                    return Some((frame, metadata));
                }
                buffered
            };
            if buffered_ms == 0 {
                deadline = None;
                self.notify.notified().await;
                continue;
            }
            let limit = *deadline.get_or_insert_with(|| tokio::time::Instant::now() + max_wait);
            if tokio::time::timeout_at(limit, self.notify.notified())
                .await
                .is_err()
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
                deadline = None;
            }
        }
    }
}

fn is_silent_pcm_frame(frame: &PcmFrame) -> bool {
    pcm_rms_i16(frame.pcm()) < PLAYBACK_SILENCE_RMS
}

fn fade_sample_count(sample_rate_hz: u32) -> usize {
    ((sample_rate_hz as usize) * PLAYBACK_FADE_MS / 1_000).max(1)
}

fn apply_fade_in_pcm(pcm: &mut [u8], sample_rate_hz: u32) {
    let total_samples = pcm.len() / 2;
    let count = fade_sample_count(sample_rate_hz).min(total_samples);
    for (idx, chunk) in pcm.chunks_exact_mut(2).take(count).enumerate() {
        let sample = i32::from(i16::from_le_bytes([chunk[0], chunk[1]]));
        let scaled = (sample * idx as i32) / count as i32;
        chunk.copy_from_slice(&(scaled as i16).to_le_bytes());
    }
}

fn fade_in_frame(frame: PcmFrame) -> PcmFrame {
    let sequence = frame.sequence();
    let capture_monotonic_ns = frame.capture_monotonic_ns();
    let format = frame.format();
    let mut pcm = frame.into_pcm();
    apply_fade_in_pcm(&mut pcm, format.sample_rate_hz());
    PcmFrame::try_new(sequence, capture_monotonic_ns, format, pcm)
        .expect("fade-in preserves frame length")
}

fn last_pcm_sample(pcm: &[u8]) -> i16 {
    let len = pcm.len();
    if len < 2 {
        return 0;
    }
    i16::from_le_bytes([pcm[len - 2], pcm[len - 1]])
}

fn build_fade_out_frame(format: StreamPcmFormat, start_sample: i16) -> PcmFrame {
    let mut pcm = vec![0_u8; format.frame_bytes()];
    if start_sample != 0 {
        let total_samples = pcm.len() / 2;
        let count = fade_sample_count(format.sample_rate_hz()).min(total_samples);
        let start = i32::from(start_sample);
        for (idx, chunk) in pcm.chunks_exact_mut(2).take(count).enumerate() {
            let scaled = (start * (count - 1 - idx) as i32) / count as i32;
            chunk.copy_from_slice(&(scaled as i16).to_le_bytes());
        }
    }
    PcmFrame::try_new(0, 0, format, pcm).expect("fade-out frame matches format")
}

fn build_silence_frame(format: StreamPcmFormat) -> PcmFrame {
    PcmFrame::try_new(0, 0, format, vec![0_u8; format.frame_bytes()])
        .expect("silence frame matches format")
}

trait PlaybackSink: Send {
    async fn write_frame(&mut self, frame: &PcmFrame) -> Result<(), &'static str>;
}

struct LazyPulsePlayback {
    device: String,
    stream_name: &'static str,
    playback: Option<PulsePcmPlayback>,
}

impl PlaybackSink for LazyPulsePlayback {
    async fn write_frame(&mut self, frame: &PcmFrame) -> Result<(), &'static str> {
        if self.playback.is_none() {
            let spawned = PulsePcmPlayback::spawn(&PulsePcmCommand::playback_provider_output(
                &self.device,
                self.stream_name,
            ))
            .map_err(|_| "playback_respawn")?;
            self.playback = Some(spawned);
        }
        self.playback
            .as_mut()
            .expect("playback is present")
            .write_frame(frame)
            .await
            .map_err(|_| "playback_write")
    }
}

fn advance_playout_horizon(
    playout_until: tokio::time::Instant,
    format: StreamPcmFormat,
) -> tokio::time::Instant {
    let frame_dur = Duration::from_millis(u64::from(format.frame_duration_ms()));
    let now = tokio::time::Instant::now();
    playout_until.max(now) + frame_dur
}

struct PlaybackVideoTap {
    store: RuntimeStore,
    armed_onset_ns: Arc<AtomicU64>,
    playback_active: Arc<AtomicBool>,
}

fn record_playback_video_tap(
    tap: Option<&PlaybackVideoTap>,
    direction_id: AudioDirection,
    frame: &PcmFrame,
    playout_until: tokio::time::Instant,
    onset_pending: &mut bool,
) {
    let Some(tap) = tap else {
        return;
    };
    if is_silent_pcm_frame(frame) {
        return;
    }
    let now_ns = monotonic_ns();
    if *onset_pending {
        *onset_pending = false;
        let onset_ns = tap.armed_onset_ns.swap(0, Ordering::Relaxed);
        if onset_ns > 0 {
            tap.store
                .record_direction_delay_ms(direction_id, duration_ms(onset_ns, now_ns));
        }
    }
    if direction_id == AudioDirection::Microphone {
        let horizon_ns = u64::try_from(
            playout_until
                .saturating_duration_since(tokio::time::Instant::now())
                .as_nanos(),
        )
        .unwrap_or(0);
        tap.store.publish_outgoing_pcm(
            now_ns.saturating_add(horizon_ns),
            frame.format().sample_rate_hz(),
            frame.pcm(),
        );
    }
}

#[cfg(test)]
async fn drive_playback_smoothing<W: PlaybackSink>(
    direction_id: AudioDirection,
    buffer: &PlaybackBuffer,
    sink: &mut W,
    observer: &dyn DuplexRuntimeObserver,
) -> Result<(), &'static str> {
    drive_playback_smoothing_with_tap(direction_id, buffer, sink, observer, None).await
}

async fn drive_playback_smoothing_with_tap<W: PlaybackSink>(
    direction_id: AudioDirection,
    buffer: &PlaybackBuffer,
    sink: &mut W,
    observer: &dyn DuplexRuntimeObserver,
    video_tap: Option<PlaybackVideoTap>,
) -> Result<(), &'static str> {
    tokio::select! {
        biased;
        _ = buffer.wait_closed() => Ok(()),
        result = drive_playback_smoothing_inner(direction_id, buffer, sink, observer, video_tap) => result,
    }
}

async fn drive_playback_smoothing_inner<W: PlaybackSink>(
    direction_id: AudioDirection,
    buffer: &PlaybackBuffer,
    sink: &mut W,
    observer: &dyn DuplexRuntimeObserver,
    video_tap: Option<PlaybackVideoTap>,
) -> Result<(), &'static str> {
    let mut streaming = false;
    let mut onset_pending = false;
    let mut silent_frames: usize = 0;
    let mut last_sample = 0_i16;
    let mut last_format = StreamPcmFormat::provider_output_default();
    let mut playout_until = tokio::time::Instant::now();

    loop {
        if !streaming {
            let Some((frame, metadata)) = buffer
                .wait_preroll(PLAYBACK_PREROLL_FRAMES, PLAYBACK_PREROLL_MAX_WAIT)
                .await
            else {
                return Ok(());
            };
            let smoothed = fade_in_frame(frame);
            silent_frames = usize::from(is_silent_pcm_frame(&smoothed));
            last_format = smoothed.format();
            last_sample = last_pcm_sample(smoothed.pcm());
            sink.write_frame(&smoothed).await?;
            playout_until = advance_playout_horizon(playout_until, last_format);
            if let Some(tap) = video_tap.as_ref() {
                tap.playback_active.store(true, Ordering::Relaxed);
            }
            onset_pending = true;
            record_playback_video_tap(
                video_tap.as_ref(),
                direction_id,
                &smoothed,
                playout_until,
                &mut onset_pending,
            );
            let _ = observe_playback_write::<()>(
                Ok(()),
                direction_id,
                metadata,
                monotonic_ns(),
                observer,
            );
            streaming = true;
            continue;
        }

        let idle_wait = playout_until
            .saturating_duration_since(tokio::time::Instant::now())
            .saturating_add(PLAYBACK_IDLE_FADEOUT_DELAY);
        match buffer.pop_next_timeout(idle_wait).await {
            PlaybackPop::Closed => return Ok(()),
            PlaybackPop::Frame(frame, metadata) => {
                if is_silent_pcm_frame(&frame) {
                    silent_frames = silent_frames.saturating_add(1);
                    let buffered_ahead =
                        playout_until.saturating_duration_since(tokio::time::Instant::now());
                    if silent_frames > PLAYBACK_SILENCE_HANGOVER_FRAMES
                        && buffered_ahead >= PLAYBACK_SILENCE_KEEP_CUSHION
                    {
                        continue;
                    }
                } else {
                    silent_frames = 0;
                }
                last_format = frame.format();
                last_sample = last_pcm_sample(frame.pcm());
                sink.write_frame(&frame).await?;
                playout_until = advance_playout_horizon(playout_until, last_format);
                record_playback_video_tap(
                    video_tap.as_ref(),
                    direction_id,
                    &frame,
                    playout_until,
                    &mut onset_pending,
                );
                let _ = observe_playback_write::<()>(
                    Ok(()),
                    direction_id,
                    metadata,
                    monotonic_ns(),
                    observer,
                );
            }
            PlaybackPop::Empty => {
                let fade_out = build_fade_out_frame(last_format, last_sample);
                last_sample = 0;
                sink.write_frame(&fade_out).await?;
                let mut resumed = false;
                for _ in 0..PLAYBACK_TAIL_FLUSH_FRAMES {
                    match buffer.pop_next_timeout(PLAYBACK_TAIL_FLUSH_STEP).await {
                        PlaybackPop::Closed => return Ok(()),
                        PlaybackPop::Frame(frame, metadata) => {
                            let smoothed = fade_in_frame(frame);
                            silent_frames = usize::from(is_silent_pcm_frame(&smoothed));
                            last_format = smoothed.format();
                            last_sample = last_pcm_sample(smoothed.pcm());
                            sink.write_frame(&smoothed).await?;
                            playout_until = advance_playout_horizon(playout_until, last_format);
                            record_playback_video_tap(
                                video_tap.as_ref(),
                                direction_id,
                                &smoothed,
                                playout_until,
                                &mut onset_pending,
                            );
                            let _ = observe_playback_write::<()>(
                                Ok(()),
                                direction_id,
                                metadata,
                                monotonic_ns(),
                                observer,
                            );
                            resumed = true;
                            break;
                        }
                        PlaybackPop::Empty => {
                            let silence = build_silence_frame(last_format);
                            sink.write_frame(&silence).await?;
                        }
                    }
                }
                if !resumed {
                    streaming = false;
                    onset_pending = false;
                    silent_frames = 0;
                    if let Some(tap) = video_tap.as_ref() {
                        tap.playback_active.store(false, Ordering::Relaxed);
                    }
                }
            }
        }
    }
}

fn spawn_playback_worker(
    direction_id: AudioDirection,
    playback_device: String,
    playback_stream_name: &'static str,
    playback: Option<PulsePcmPlayback>,
    buffer: PlaybackBuffer,
    observer: Arc<dyn DuplexRuntimeObserver>,
    video_tap: Option<PlaybackVideoTap>,
) -> (
    tokio::task::JoinHandle<()>,
    oneshot::Receiver<DuplexRuntimeError>,
) {
    let (error_tx, error_rx) = oneshot::channel();
    let handle = tokio::spawn(async move {
        let mut sink = LazyPulsePlayback {
            device: playback_device,
            stream_name: playback_stream_name,
            playback,
        };
        if let Err(stage) = drive_playback_smoothing_with_tap(
            direction_id,
            &buffer,
            &mut sink,
            observer.as_ref(),
            video_tap,
        )
        .await
        {
            let _ = error_tx.send(direction_runtime_error(direction_id, stage));
        }
        if let Some(mut handle) = sink.playback.take() {
            let _ = handle.stop().await;
        }
    });
    (handle, error_rx)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SendOutcome {
    Sent,
    Stopped,
    GenerationStopped,
    Failed,
}

async fn race_stop_during_send<F, E>(
    send: F,
    stop: &mut watch::Receiver<bool>,
    generation_stop: &mut watch::Receiver<bool>,
) -> SendOutcome
where
    F: std::future::Future<Output = Result<(), E>>,
{
    tokio::select! {
        biased;
        _ = wait_for_stop(stop) => SendOutcome::Stopped,
        _ = wait_for_stop(generation_stop) => SendOutcome::GenerationStopped,
        res = send => {
            if res.is_ok() {
                SendOutcome::Sent
            } else {
                SendOutcome::Failed
            }
        }
    }
}

async fn stop_playback_worker(
    playback_buffer: &PlaybackBuffer,
    playback_task: &mut Option<tokio::task::JoinHandle<()>>,
) {
    playback_buffer.close();
    if let Some(mut task) = playback_task.take()
        && tokio::time::timeout(PLAYBACK_TASK_STOP_TIMEOUT, &mut task)
            .await
            .is_err()
    {
        tracing::warn!(event = "playback_worker_stop_timed_out_aborting");
        task.abort();
        let _ = task.await;
    }
}

async fn teardown_direction_stop(
    playback_buffer: &PlaybackBuffer,
    playback_task: &mut Option<tokio::task::JoinHandle<()>>,
    direction: &mut PreparedDirection,
    generation_only: bool,
) -> Result<DirectionExit, DuplexRuntimeError> {
    stop_playback_worker(playback_buffer, playback_task).await;
    if generation_only {
        close_direction(direction, CloseRequestReason::ProviderSwitch)
            .await
            .map_err(|_| DuplexRuntimeError::StopFailed)
            .map(|()| DirectionExit::RestartRequired)
    } else {
        let _ = close_direction(direction, CloseRequestReason::DaemonShutdown).await;
        Ok(DirectionExit::Stopped)
    }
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
    let playback_buffer = PlaybackBuffer::new(PLAYBACK_QUEUE_CAPACITY_MS);
    let initial_playback = direction.playback.take();
    let armed_onset_ns = Arc::new(AtomicU64::new(0));
    let playback_active = Arc::new(AtomicBool::new(false));
    let video_tap = store.as_ref().map(|store| PlaybackVideoTap {
        store: store.clone(),
        armed_onset_ns: Arc::clone(&armed_onset_ns),
        playback_active: Arc::clone(&playback_active),
    });
    let (playback_task, mut playback_error_rx) = spawn_playback_worker(
        direction.launch.runtime.direction,
        direction.launch.playback_device.clone(),
        direction.launch.playback_stream_name,
        initial_playback,
        playback_buffer.clone(),
        Arc::clone(&observer),
        video_tap,
    );
    let mut playback_task = Some(playback_task);

    let mut initial_exit: Option<Result<DirectionExit, DuplexRuntimeError>> = None;
    if let Some(enabled) = debug_text_rx.as_mut().map(|rx| *rx.borrow_and_update())
        && enabled != direction.session.debug_text_enabled()
    {
        let request = direction.session.update_debug_text_request(enabled);
        match race_stop_during_send(
            direction.provider.send(request),
            &mut stop,
            &mut generation_stop,
        )
        .await
        {
            SendOutcome::Sent => {}
            SendOutcome::Stopped => {
                initial_exit = Some(
                    teardown_direction_stop(
                        &playback_buffer,
                        &mut playback_task,
                        &mut direction,
                        false,
                    )
                    .await,
                );
            }
            SendOutcome::GenerationStopped => {
                initial_exit = Some(
                    teardown_direction_stop(
                        &playback_buffer,
                        &mut playback_task,
                        &mut direction,
                        true,
                    )
                    .await,
                );
            }
            SendOutcome::Failed => {
                initial_exit = Some(Err(direction_runtime_error(
                    direction.launch.runtime.direction,
                    "debug_text_initial_sync",
                )));
            }
        }
    }

    let exit_result: Result<DirectionExit, DuplexRuntimeError> = if let Some(result) = initial_exit
    {
        result
    } else {
        'run_loop: loop {
            tokio::select! {
                biased;
                _ = wait_for_stop(&mut stop) => {
                    break 'run_loop teardown_direction_stop(
                        &playback_buffer,
                        &mut playback_task,
                        &mut direction,
                        false,
                    )
                    .await;
                }
                _ = wait_for_stop(&mut generation_stop) => {
                    break 'run_loop teardown_direction_stop(
                        &playback_buffer,
                        &mut playback_task,
                        &mut direction,
                        true,
                    )
                    .await;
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
                        match race_stop_during_send(
                            direction.provider.send(request),
                            &mut stop,
                            &mut generation_stop,
                        )
                        .await
                        {
                            SendOutcome::Sent => {}
                            SendOutcome::Stopped => {
                                break 'run_loop teardown_direction_stop(
                                    &playback_buffer,
                                    &mut playback_task,
                                    &mut direction,
                                    false,
                                )
                                .await;
                            }
                            SendOutcome::GenerationStopped => {
                                break 'run_loop teardown_direction_stop(
                                    &playback_buffer,
                                    &mut playback_task,
                                    &mut direction,
                                    true,
                                )
                                .await;
                            }
                            SendOutcome::Failed => {
                                break 'run_loop Err(direction_runtime_error(
                                    direction.launch.runtime.direction,
                                    "debug_text_update_send",
                                ));
                            }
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
                            DirectionEffect::SourceLanguage(language) => {
                                if let Some(store) = &store {
                                    store.set_source_language(direction.launch.runtime.direction, language);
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
                                    break 'run_loop Ok(if code == SafeProviderErrorCode::ProviderAuthFailed {
                                        DirectionExit::Fatal
                                    } else {
                                        DirectionExit::Unavailable
                                    });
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
                        if !playback_active.load(Ordering::Relaxed) {
                            armed_onset_ns.store(frame.capture_monotonic_ns(), Ordering::Relaxed);
                        }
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
                    match race_stop_during_send(
                        direction.provider.send(request),
                        &mut stop,
                        &mut generation_stop,
                    )
                    .await
                    {
                        SendOutcome::Sent => {}
                        SendOutcome::Stopped => {
                            break 'run_loop teardown_direction_stop(
                                &playback_buffer,
                                &mut playback_task,
                                &mut direction,
                                false,
                            )
                            .await;
                        }
                        SendOutcome::GenerationStopped => {
                            break 'run_loop teardown_direction_stop(
                                &playback_buffer,
                                &mut playback_task,
                                &mut direction,
                                true,
                            )
                            .await;
                        }
                        SendOutcome::Failed => {
                            break 'run_loop Err(direction_runtime_error(
                                direction.launch.runtime.direction,
                                "capture_provider_send",
                            ));
                        }
                    }
                }
            }
        }
    };
    if let Some(store) = &store {
        store.set_source_language(direction.launch.runtime.direction, None);
    }
    stop_playback_worker(&playback_buffer, &mut playback_task).await;
    let _ = direction.capture.stop().await;
    if let Some(playback) = direction.playback.as_mut() {
        let _ = playback.stop().await;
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
    let close_request = direction.session.close_request(reason);
    tokio::time::timeout(CLOSE_ACK_TIMEOUT, async {
        direction
            .provider
            .send(close_request)
            .await
            .map_err(|_| DuplexRuntimeError::StartFailed)?;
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

fn register_fault_restart(fault_restarts: &mut u32) -> Option<NonZeroU32> {
    if *fault_restarts >= MAX_RUNTIME_RESTARTS {
        return None;
    }
    *fault_restarts += 1;
    NonZeroU32::new(*fault_restarts)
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
    use translator_audio::AudioGraphState;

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
        assert!(!speaker.runtime.echo_target_language);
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
    fn duplex_local_failures_leave_peer_playback_running() {
        use std::{env, os::unix::fs::PermissionsExt, process::Command};

        // Isolate the fake Pulse binaries from every other test and the user's audio server.
        let Ok(dir) = env::var("TRANSLATOR_FAKE_PULSE") else {
            let dir = tempfile::tempdir().unwrap();
            fs::set_permissions(dir.path(), PermissionsExt::from_mode(0o700)).unwrap();
            let script = |file: &str, body: &str| {
                let path = dir.path().join(file);
                fs::write(&path, format!("#!/bin/sh\nset -eu\n{body}\n")).unwrap();
                fs::set_permissions(path, PermissionsExt::from_mode(0o700)).unwrap();
            };
            script("mock", "exec .venv/bin/python tests/mock_sidecar_entry.py");
            script("pacat", "exec /bin/cat >/dev/null");
            script(
                "parec",
                r#"
cd "$TRANSLATOR_FAKE_PULSE"
name=${2#--device=}
printf x >> "$name.starts"
while true; do
    if [ -f "$name.fail" ]; then /bin/rm "$name.fail"; exit 1; fi
    if [ -f "$name.play" ]; then /bin/rm "$name.play"; /bin/cat input.pcm; fi
    /bin/sleep 0.01
done"#,
            );
            fs::write(dir.path().join("input.pcm"), [32; 4 * 640]).unwrap();
            let result = Command::new(env::current_exe().unwrap())
                .args([
                    "--exact",
                    "translation_runtime::tests::duplex_local_failures_leave_peer_playback_running",
                ])
                .env("TRANSLATOR_FAKE_PULSE", dir.path())
                .env("PATH", dir.path())
                .output()
                .unwrap();
            assert!(
                result.status.success(),
                "{}{}",
                String::from_utf8_lossy(&result.stdout),
                String::from_utf8_lossy(&result.stderr)
            );
            assert!(dir.path().join("speaker.starts").exists());
            return;
        };
        let dir = PathBuf::from(dir);
        let store = RuntimeStore::default();
        let observer = Arc::new(RecordingObserver::default());
        let config = ProcessDuplexConfig::from_runtime(
            dir.join("mock"),
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../sidecar"),
            dir.join("sidecar.sock"),
        )
        .unwrap();
        let runner = ProcessDuplexRunner {
            config,
            observer: observer.clone(),
            store: Some(store.clone()),
        };
        let mut snapshot = ready_snapshot();
        store
            .set_direction(crate::DirectionPatch {
                direction_id: AudioDirection::Microphone,
                enabled: Some(true),
                target_language: None,
                echo_target_language: None,
                voice_clone_enabled: None,
                voice_clone_tts_model: None,
            })
            .unwrap();
        let start = |snapshot| {
            runner.start_with_audio_targets(
                snapshot,
                DuplexAudioTargets {
                    microphone_capture: "mic".into(),
                    microphone_playback: "mic-out".into(),
                    speaker_capture: "speaker".into(),
                    speaker_playback: "speaker-out".into(),
                },
            )
        };
        let wait = |stage: &str, ready: &dyn Fn() -> bool| {
            let start = std::time::Instant::now();
            while !ready() {
                assert!(
                    store.snapshot().translation_running,
                    "lost peer during {stage}"
                );
                assert!(
                    start.elapsed() < Duration::from_secs(8),
                    "timeout during {stage}"
                );
                thread::sleep(Duration::from_millis(5));
            }
        };
        let starts = |name: &str| {
            fs::read(dir.join(format!("{name}.starts")))
                .unwrap_or_default()
                .len()
        };
        let signal = |name: &str| fs::write(dir.join(name), []).unwrap();
        let frames = |peer| {
            observer
                .events
                .lock()
                .unwrap()
                .iter()
                .filter_map(|event| match event {
                    DuplexRuntimeEvent::AudioFrame {
                        direction,
                        sequence,
                        ..
                    } if *direction == peer => Some(*sequence),
                    _ => None,
                })
                .collect::<Vec<_>>()
        };
        let play = |count| {
            signal("speaker.play");
            wait("speaker playback", &|| {
                frames(AudioDirection::Speaker).len() == count
            });
            assert_eq!(
                frames(AudioDirection::Speaker),
                (0..count as u64).collect::<Vec<_>>()
            );
            assert_eq!(starts("speaker"), 1);
        };
        signal("mic.hold");
        let mut runtime = start(snapshot.clone()).unwrap();
        wait("held microphone open", &|| dir.join("mic.waiting").exists());
        play(4);
        assert_eq!(starts("mic"), 0);
        fs::remove_file(dir.join("mic.hold")).unwrap();
        wait("asynchronous microphone open", &|| starts("mic") == 1);
        for attempt in 1..=3 {
            signal("mic.fail");
            wait("local restart", &|| starts("mic") == attempt + 1);
            play((attempt + 1) * 4);
        }
        signal("mic.fail");
        let failed = || {
            store.snapshot().directions[0].last_error_code.as_deref()
                == Some("direction_unavailable")
        };
        wait("microphone suspension", &failed);
        assert!(store.snapshot().provider_ready);
        assert_eq!(
            store
                .snapshot()
                .effective_audio_mix()
                .microphone_original_percent,
            0
        );
        play(20);
        assert_eq!(
            runtime.reconfigure(snapshot.clone()).unwrap(),
            Ok(InPlaceReconfigure::Applied)
        );
        play(24);
        assert_eq!(starts("mic"), 4);
        for enabled in [false, true] {
            snapshot.directions[0].enabled = enabled;
            assert_eq!(
                runtime.reconfigure(snapshot.clone()).unwrap(),
                Ok(InPlaceReconfigure::Applied)
            );
        }
        signal("mic.play");
        wait("microphone recovery", &|| {
            frames(AudioDirection::Microphone).len() == 4
        });
        assert!(!failed());
        play(28);
        signal("speaker.fail");
        wait("speaker restart", &|| starts("speaker") == 2);
        signal("mic.play");
        wait("microphone playback", &|| {
            frames(AudioDirection::Microphone).len() == 8
        });
        assert_eq!(
            frames(AudioDirection::Microphone),
            (0..8).collect::<Vec<_>>()
        );
        assert_eq!(starts("mic"), 5);
        assert!(
            !observer
                .events
                .lock()
                .unwrap()
                .iter()
                .any(|e| matches!(e, DuplexRuntimeEvent::GenerationRestart { .. }))
        );

        // Fail a local re-open without touching the running peer or the mock provider.
        fs::rename(dir.join("parec"), dir.join("parec.unavailable")).unwrap();
        signal("mic.fail");
        wait("local re-open failed", &failed);
        let failures = || {
            observer
                .events
                .lock()
                .unwrap()
                .iter()
                .filter(|event| {
                    matches!(
                        event,
                        DuplexRuntimeEvent::ProviderError {
                            direction: AudioDirection::Microphone,
                            retryable: false,
                            ..
                        }
                    )
                })
                .count()
        };
        wait("local failure reported", &|| failures() == 2);
        snapshot.directions[0].echo_target_language = true;
        assert_eq!(
            runtime.reconfigure(snapshot.clone()).unwrap(),
            Ok(InPlaceReconfigure::Applied)
        );
        wait("failed settings change", &|| failures() == 3);
        assert!(failed());
        signal("speaker.play");
        wait("new speaker playback", &|| {
            frames(AudioDirection::Speaker).len() == 32
        });
        assert_eq!(starts("speaker"), 2);
        fs::rename(dir.join("parec.unavailable"), dir.join("parec")).unwrap();
        // Loss of the shared control socket requires a generation restart, with mic still parked.
        fs::remove_file(dir.join("sidecar.sock")).unwrap();
        signal("speaker.fail");
        wait("shared restart", &|| starts("speaker") == 3);
        signal("speaker.play");
        wait("shared recovery", &|| {
            frames(AudioDirection::Speaker).len() == 36
        });
        assert_eq!(starts("mic"), 5);
        assert!(failed());
        let attempts = observer
            .events
            .lock()
            .unwrap()
            .iter()
            .filter_map(|event| match event {
                DuplexRuntimeEvent::GenerationRestart { attempt } => Some(attempt.get()),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(attempts, [1]);
        runtime.stop().unwrap();
        assert!(!store.snapshot().translation_running);
        assert!(!failed());
        assert!(!dir.join("sidecar.sock").exists());

        // Reject one network open on startup, then change both sessions together.
        observer.events.lock().unwrap().clear();
        signal("speaker.reject");
        let mut runtime = start(snapshot.clone()).unwrap();
        let speaker_failed = || store.snapshot().directions[1].last_error_code.is_some();
        wait("speaker open rejected", &speaker_failed);
        assert_eq!(
            fs::metadata(dir.join("speaker.reject")).unwrap().len(),
            u64::from(MAX_RUNTIME_RESTARTS + 1)
        );
        signal("mic.play");
        wait("microphone despite rejection", &|| {
            frames(AudioDirection::Microphone).len() == 4
        });
        assert_eq!(frames(AudioDirection::Microphone), [0, 1, 2, 3]);
        signal("speaker.hold");
        for direction in &mut snapshot.directions {
            direction.echo_target_language = !direction.echo_target_language;
        }
        assert_eq!(
            runtime.reconfigure(snapshot.clone()).unwrap(),
            Ok(InPlaceReconfigure::Applied)
        );
        wait("pending speaker reconfiguration", &|| {
            dir.join("speaker.waiting").exists()
        });
        signal("mic.play");
        wait("microphone during reconfiguration", &|| {
            frames(AudioDirection::Microphone).len() == 8
        });
        assert_eq!(frames(AudioDirection::Microphone), [0, 1, 2, 3, 0, 1, 2, 3]);
        fs::remove_file(dir.join("speaker.reject")).unwrap();
        fs::remove_file(dir.join("speaker.hold")).unwrap();
        wait("speaker joined", &|| !speaker_failed());
        signal("speaker.play");
        wait("speaker after reconfiguration", &|| {
            frames(AudioDirection::Speaker).len() == 4
        });
        assert_eq!(frames(AudioDirection::Speaker), [0, 1, 2, 3]);
        fs::remove_file(dir.join("speaker.waiting")).unwrap();
        signal("speaker.hold");
        let previous_starts = starts("speaker");
        snapshot.directions[1].echo_target_language = !snapshot.directions[1].echo_target_language;
        assert_eq!(
            runtime.reconfigure(snapshot.clone()).unwrap(),
            Ok(InPlaceReconfigure::Applied)
        );
        wait("held speaker before stop", &|| {
            dir.join("speaker.waiting").exists()
        });
        runtime.stop().unwrap();
        fs::remove_file(dir.join("speaker.hold")).unwrap();
        assert_eq!(starts("speaker"), previous_starts);
        assert!(!store.snapshot().translation_running);

        snapshot.directions[0].enabled = false;
        fs::remove_file(dir.join("speaker.waiting")).unwrap();
        let mut runtime = start(snapshot.clone()).unwrap();
        wait("only speaker", &|| starts("speaker") == previous_starts + 1);
        signal("speaker.busy");
        signal("speaker.fail");
        wait("retry a busy speaker", &|| {
            starts("speaker") == previous_starts + 2
        });
        assert!(!dir.join("speaker.busy").exists());
        assert!(!speaker_failed());

        // A pending reconnect must still accept controls when no peer is active.
        signal("speaker.hold");
        signal("speaker.fail");
        wait("single speaker reconnect", &|| {
            dir.join("speaker.waiting").exists()
        });
        snapshot.directions[1].enabled = false;
        let before = std::time::Instant::now();
        assert_eq!(
            runtime.reconfigure(snapshot.clone()).unwrap(),
            Ok(InPlaceReconfigure::Applied)
        );
        assert!(before.elapsed() < DIRECTION_STOP_TIMEOUT);
        fs::remove_file(dir.join("speaker.hold")).unwrap();
        runtime.stop().unwrap();
        assert_eq!(starts("speaker"), previous_starts + 2);

        snapshot.directions[1].enabled = true;
        signal("speaker.busy");
        let mut runtime = start(snapshot.clone()).unwrap();
        assert!(!dir.join("speaker.busy").exists());
        wait("cold retry", &|| starts("speaker") == previous_starts + 3);
        runtime.stop().unwrap();

        signal("speaker.reject");
        assert!(matches!(
            start(snapshot.clone()),
            Err(DuplexRuntimeError::StartFailed)
        ));
        assert_eq!(
            fs::metadata(dir.join("speaker.reject")).unwrap().len(),
            u64::from(MAX_RUNTIME_RESTARTS + 1)
        );
        snapshot.directions[0].enabled = true;
        signal("mic.reject");
        assert!(matches!(
            start(snapshot),
            Err(DuplexRuntimeError::StartFailed)
        ));
        assert!(!store.snapshot().translation_running);
        assert!(!dir.join("sidecar.sock").exists());
    }

    #[test]
    fn stream_open_retries_transient_errors_and_fails_closed_on_auth_or_protocol_errors() {
        use ProviderClientError::*;
        let classify = |error| stream_start_error(AudioDirection::Speaker, "open", error);
        for error in [
            TransportUnavailable,
            EventStreamResourceExhausted,
            EventStreamInternal,
            EventStreamCancelled,
        ] {
            assert_eq!(classify(error), DirectionExit::RestartRequired);
        }
        for error in [InvalidToken, EventStreamFailed, EventStreamProtocol] {
            assert_eq!(classify(error), DirectionExit::Fatal);
        }
    }

    #[test]
    fn fault_restart_budget_is_bounded_by_max_runtime_restarts() {
        let mut fault_restarts = 0;
        for expected in 1..=MAX_RUNTIME_RESTARTS {
            assert_eq!(
                register_fault_restart(&mut fault_restarts),
                NonZeroU32::new(expected)
            );
        }
        assert_eq!(register_fault_restart(&mut fault_restarts), None);
        assert_eq!(fault_restarts, MAX_RUNTIME_RESTARTS);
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
        let (reconfigure_tx, _reconfigure_rx) = mpsc::unbounded_channel();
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
            reconfigure_tx,
            explicit_targets: None,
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
        let (reconfigure_tx_a, _reconfigure_rx_a) = mpsc::unbounded_channel();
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
            reconfigure_tx: reconfigure_tx_a,
            explicit_targets: None,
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
        let (reconfigure_tx_b, _reconfigure_rx_b) = mpsc::unbounded_channel();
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
            reconfigure_tx: reconfigure_tx_b,
            explicit_targets: None,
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
    fn suspended_direction_survives_either_start_order_until_stop() {
        for id in [AudioDirection::Microphone, AudioDirection::Speaker] {
            for early in [true, false] {
                let store = RuntimeStore::default();
                store
                    .set_direction(crate::DirectionPatch {
                        direction_id: AudioDirection::Microphone,
                        enabled: Some(true),
                        target_language: None,
                        echo_target_language: None,
                        voice_clone_enabled: None,
                        voice_clone_tts_model: None,
                    })
                    .unwrap();
                let lifecycle = RunLifecycle::new(Some(store.clone()));
                let suspend =
                    || suspend_direction(id, &lifecycle, &NoopDuplexRuntimeObserver, true);
                let clear = || {
                    store
                        .snapshot()
                        .directions
                        .iter()
                        .all(|d| d.last_error_code.is_none())
                };
                if early {
                    suspend();
                    assert!(clear());
                }
                lifecycle.accept_start(Ok(()), false).unwrap();
                if !early {
                    suspend();
                }
                for d in store.snapshot().directions {
                    assert_eq!(
                        d.last_error_code.as_deref(),
                        (id == d.direction_id).then_some("direction_unavailable")
                    );
                }
                lifecycle.finish();
                assert!(clear());
            }
        }
    }

    #[test]
    fn run_lifecycle_rejects_late_ack_and_clears_once() {
        let store = RuntimeStore::default();
        let (sender, receiver) = std_mpsc::sync_channel(1);
        let aborted = RunLifecycle::new(Some(store.clone()));
        aborted.suspend(AudioDirection::Speaker);
        let timeout = receiver
            .recv_timeout(Duration::ZERO)
            .unwrap_or(Err(DuplexRuntimeError::StartFailed));
        sender.send(Ok(())).unwrap();
        assert!(aborted.accept_start(timeout, false).is_err());
        assert!(
            aborted
                .accept_start(receiver.recv().unwrap(), false)
                .is_err()
        );
        assert!(!store.snapshot().translation_running);

        let pre_stopped = RunLifecycle::new(Some(store.clone()));
        assert!(pre_stopped.accept_start(Ok(()), true).is_err());
        let finished = RunLifecycle::new(Some(store.clone()));
        finished.finish();
        assert!(finished.accept_start(Ok(()), false).is_err());
        assert!(!store.snapshot().translation_running);

        let running = RunLifecycle::new(Some(store.clone()));
        running.accept_start(Ok(()), false).unwrap();
        aborted.suspend(AudioDirection::Speaker);
        assert!(store.snapshot().directions[1].last_error_code.is_none());
        assert!(store.snapshot().translation_running);
        {
            let _drop_guard = RunLifecycleDrop(running.clone());
        }
        assert!(!store.snapshot().translation_running);
        running.finish();
        assert!(!store.snapshot().translation_running);
    }

    fn pcm_frame_with_sample(sequence: u64, sample: i16) -> PcmFrame {
        let format = StreamPcmFormat::provider_output_default();
        let samples = format.frame_bytes() / 2;
        let mut pcm = Vec::with_capacity(format.frame_bytes());
        for _ in 0..samples {
            pcm.extend_from_slice(&sample.to_le_bytes());
        }
        PcmFrame::try_new(sequence, sequence * 20_000_000, format, pcm).unwrap()
    }

    fn decode_samples(pcm: &[u8]) -> Vec<i16> {
        pcm.chunks_exact(2)
            .map(|pair| i16::from_le_bytes([pair[0], pair[1]]))
            .collect()
    }

    #[test]
    fn playback_fade_helpers_ramp_edges_smoothly_without_clicks() {
        let format = StreamPcmFormat::provider_output_default();
        let fade_len = fade_sample_count(format.sample_rate_hz());
        assert_eq!(fade_len, 240);

        let faded_in = fade_in_frame(pcm_frame_with_sample(0, 10_000));
        let in_samples = decode_samples(faded_in.pcm());
        assert_eq!(in_samples[0], 0);
        assert!(in_samples[fade_len / 2] > 4_000 && in_samples[fade_len / 2] < 6_000);
        assert_eq!(in_samples[fade_len], 10_000);

        let fade_out = build_fade_out_frame(format, 10_000);
        let out_samples = decode_samples(fade_out.pcm());
        assert!(out_samples[0] > 9_800);
        assert_eq!(out_samples[fade_len - 1], 0);
        assert_eq!(out_samples[fade_len], 0);
        assert_eq!(*out_samples.last().unwrap(), 0);
    }

    #[tokio::test(start_paused = true)]
    async fn playback_buffer_wait_preroll_flushes_bursts_immediately_and_times_out_short_turns() {
        let buffer = PlaybackBuffer::new(10_000);
        let uid = uuid::Uuid::new_v4();

        for seq in 0..12_u64 {
            buffer.push_frame(
                pcm_frame_with_sample(seq, 1_000),
                QueuedPlaybackMetadata {
                    utterance_id: uid,
                    sequence: seq,
                    provider_monotonic_ns: seq * 20_000_000,
                    enqueued_monotonic_ns: seq * 20_000_000,
                },
            );
        }
        let started = tokio::time::Instant::now();
        let (first, _) = buffer
            .wait_preroll(PLAYBACK_PREROLL_FRAMES, PLAYBACK_PREROLL_MAX_WAIT)
            .await
            .unwrap();
        assert_eq!(first.sequence(), 0);
        assert_eq!(started.elapsed(), Duration::ZERO);
        for _ in 0..11 {
            let _ = buffer.pop_next().await.unwrap();
        }

        // Single-frame short utterance waits at most PLAYBACK_PREROLL_MAX_WAIT then releases.
        buffer.push_frame(
            pcm_frame_with_sample(12, 2_000),
            QueuedPlaybackMetadata {
                utterance_id: uid,
                sequence: 12,
                provider_monotonic_ns: 240_000_000,
                enqueued_monotonic_ns: 240_000_000,
            },
        );
        let waited = tokio::time::Instant::now();
        let (short, _) = buffer
            .wait_preroll(PLAYBACK_PREROLL_FRAMES, PLAYBACK_PREROLL_MAX_WAIT)
            .await
            .unwrap();
        assert_eq!(short.sequence(), 12);
        assert_eq!(waited.elapsed(), PLAYBACK_PREROLL_MAX_WAIT);
    }

    #[tokio::test(start_paused = true)]
    async fn playback_preserves_five_seconds_of_quarter_second_provider_bursts() {
        #[derive(Default)]
        struct Sink(Vec<(tokio::time::Instant, PcmFrame)>);
        impl PlaybackSink for Sink {
            async fn write_frame(&mut self, frame: &PcmFrame) -> Result<(), &'static str> {
                self.0.push((tokio::time::Instant::now(), frame.clone()));
                Ok(())
            }
        }
        assert_eq!(PLAYBACK_PREROLL_FRAMES, 4);
        assert_eq!(PLAYBACK_PREROLL_MAX_WAIT, Duration::from_millis(100));
        assert_eq!(PLAYBACK_SILENCE_KEEP_CUSHION, Duration::from_millis(560));
        let buffer = PlaybackBuffer::new(PLAYBACK_QUEUE_CAPACITY_MS);
        let observer = RecordingObserver::default();
        let mut sink = Sink::default();
        let start = tokio::time::Instant::now();
        let send = async {
            let utterance_id = uuid::Uuid::new_v4();
            let mut sequence = 0;
            // 250 ms spans 12.5 frames. Round the first burst up to cover playout.
            for burst in 0..20 {
                for _ in 0..(13 - burst % 2) {
                    buffer.push_frame(
                        pcm_frame_with_sample(sequence, 8_000 + sequence as i16),
                        QueuedPlaybackMetadata {
                            utterance_id,
                            sequence,
                            provider_monotonic_ns: sequence * 20_000_000,
                            enqueued_monotonic_ns: monotonic_ns(),
                        },
                    );
                    sequence += 1;
                }
                tokio::time::sleep(Duration::from_millis(250)).await;
            }
            tokio::time::sleep(Duration::from_millis(500)).await;
            buffer.close();
        };
        let (result, ()) = tokio::join!(
            drive_playback_smoothing(AudioDirection::Speaker, &buffer, &mut sink, &observer),
            send,
        );
        result.unwrap();
        assert_eq!(sink.0.len(), 250 + 1 + 7);
        assert_eq!(observer.events.lock().unwrap().len(), 250);
        let mut samples = Vec::new();
        for (i, (at, frame)) in sink.0.iter().enumerate() {
            let pcm = decode_samples(frame.pcm());
            assert_eq!(pcm.len(), 480);
            if i < 250 {
                assert_eq!(frame.sequence(), i as u64);
                assert!(*at <= start + Duration::from_millis(i as u64 * 20));
                let unchanged = if i == 0 { &pcm[240..] } else { &pcm[..] };
                assert!(unchanged.iter().all(|&v| v == 8_000 + i as i16));
            } else {
                assert_eq!(
                    *at - start,
                    Duration::from_millis(5_260 + (i as u64 - 250) * 20)
                );
            }
            samples.extend(pcm);
        }
        assert_eq!(samples[..2], [0, 33]);
        assert_eq!(samples[120_238], 34);
        assert!(samples[120_239..].iter().all(|&v| v == 0));
        let max_step = samples
            .windows(2)
            .map(|s| s[0].abs_diff(s[1]))
            .max()
            .unwrap();
        assert_eq!(max_step, 35);
    }

    #[tokio::test(start_paused = true)]
    async fn playback_smoothing_applies_fade_in_fade_out_tail_flush_and_interruptible_resume() {
        struct RecordingSink {
            frames: Arc<Mutex<Vec<PcmFrame>>>,
        }
        impl PlaybackSink for RecordingSink {
            async fn write_frame(&mut self, frame: &PcmFrame) -> Result<(), &'static str> {
                self.frames.lock().unwrap().push(frame.clone());
                Ok(())
            }
        }

        let buffer = PlaybackBuffer::new(10_000);
        let observer = Arc::new(RecordingObserver::default());
        let written = Arc::new(Mutex::new(Vec::new()));
        let mut sink = RecordingSink {
            frames: Arc::clone(&written),
        };
        let worker_buffer = buffer.clone();
        let worker_observer = Arc::clone(&observer);
        let task = tokio::spawn(async move {
            drive_playback_smoothing(
                AudioDirection::Speaker,
                &worker_buffer,
                &mut sink,
                worker_observer.as_ref(),
            )
            .await
        });

        let uid = uuid::Uuid::new_v4();
        let push_burst = |start_seq: u64, count: u64, sample: i16| {
            for offset in 0..count {
                let seq = start_seq + offset;
                buffer.push_frame(
                    pcm_frame_with_sample(seq, sample),
                    QueuedPlaybackMetadata {
                        utterance_id: uid,
                        sequence: seq,
                        provider_monotonic_ns: seq * 20_000_000,
                        enqueued_monotonic_ns: seq * 20_000_000,
                    },
                );
            }
        };

        // 1. Burst of 12 frames (240ms) -> frame 0 fades in, frames 1..11 pass unmodified.
        push_burst(0, 12, 8_000);
        tokio::task::yield_now().await;
        assert_eq!(written.lock().unwrap().len(), 12);
        assert_eq!(observer.events.lock().unwrap().len(), 12);
        assert_eq!(decode_samples(written.lock().unwrap()[0].pcm())[0], 0);
        assert_eq!(decode_samples(written.lock().unwrap()[1].pcm())[0], 8_000);

        // 2. Idle pause past remaining playout horizon (240ms) + PLAYBACK_IDLE_FADEOUT_DELAY writes fade-out frame,
        // then 2 silence flush frames before a new frame interrupts mid-tail-flush and fades in smoothly.
        tokio::time::advance(
            Duration::from_millis(240) + PLAYBACK_IDLE_FADEOUT_DELAY + Duration::from_millis(1),
        )
        .await;
        tokio::task::yield_now().await;
        for _ in 0..2 {
            tokio::time::advance(PLAYBACK_TAIL_FLUSH_STEP + Duration::from_millis(1)).await;
            tokio::task::yield_now().await;
        }
        {
            let frames = written.lock().unwrap();
            assert_eq!(frames.len(), 15); // 12 real + 1 fade-out + 2 silence
            assert!(decode_samples(frames[12].pcm())[0] > 7_000);
            assert_eq!(decode_samples(frames[12].pcm())[240], 0);
            assert!(decode_samples(frames[13].pcm()).iter().all(|&s| s == 0));
            assert!(decode_samples(frames[14].pcm()).iter().all(|&s| s == 0));
        }
        assert_eq!(observer.events.lock().unwrap().len(), 12);

        push_burst(12, 1, 6_000);
        tokio::task::yield_now().await;
        {
            let frames = written.lock().unwrap();
            assert_eq!(frames.len(), 16);
            assert_eq!(decode_samples(frames[15].pcm())[0], 0);
            assert_eq!(decode_samples(frames[15].pcm())[240], 6_000);
        }
        assert_eq!(observer.events.lock().unwrap().len(), 13);

        buffer.close();
        task.await.unwrap().unwrap();
    }

    #[tokio::test(start_paused = true)]
    async fn playback_smoothing_does_not_fade_out_during_continuous_long_bursts() {
        struct RecordingSink {
            frames: Arc<Mutex<Vec<PcmFrame>>>,
        }
        impl PlaybackSink for RecordingSink {
            async fn write_frame(&mut self, frame: &PcmFrame) -> Result<(), &'static str> {
                self.frames.lock().unwrap().push(frame.clone());
                Ok(())
            }
        }

        let buffer = PlaybackBuffer::new(10_000);
        let observer = Arc::new(RecordingObserver::default());
        let written = Arc::new(Mutex::new(Vec::new()));
        let mut sink = RecordingSink {
            frames: Arc::clone(&written),
        };
        let worker_buffer = buffer.clone();
        let worker_observer = Arc::clone(&observer);
        let task = tokio::spawn(async move {
            drive_playback_smoothing(
                AudioDirection::Speaker,
                &worker_buffer,
                &mut sink,
                worker_observer.as_ref(),
            )
            .await
        });

        let uid = uuid::Uuid::new_v4();
        let push_burst = |start_seq: u64, count: u64, sample: i16| {
            for offset in 0..count {
                let seq = start_seq + offset;
                buffer.push_frame(
                    pcm_frame_with_sample(seq, sample),
                    QueuedPlaybackMetadata {
                        utterance_id: uid,
                        sequence: seq,
                        provider_monotonic_ns: seq * 20_000_000,
                        enqueued_monotonic_ns: seq * 20_000_000,
                    },
                );
            }
        };

        // (a) Three consecutive 12-frame (240ms) bursts at t=0, t=240ms, t=480ms.
        push_burst(0, 12, 8_000);
        tokio::task::yield_now().await;
        assert_eq!(written.lock().unwrap().len(), 12);

        tokio::time::advance(Duration::from_millis(239)).await;
        tokio::task::yield_now().await;
        assert_eq!(written.lock().unwrap().len(), 12);

        push_burst(12, 12, 7_000);
        tokio::task::yield_now().await;
        tokio::time::advance(Duration::from_millis(240)).await;
        tokio::task::yield_now().await;

        push_burst(24, 12, 6_000);
        tokio::task::yield_now().await;
        {
            let frames = written.lock().unwrap();
            assert_eq!(frames.len(), 36);
            assert_eq!(decode_samples(frames[12].pcm())[0], 7_000);
            assert_eq!(decode_samples(frames[24].pcm())[0], 6_000);
        }
        assert_eq!(observer.events.lock().unwrap().len(), 36);

        // (b) 20-frame (400ms) burst at t=720ms (queued playout ends at t=1120ms);
        // continuation of 10 frames arrives at t=1020ms (300ms later, still 100ms ahead of playout).
        tokio::time::advance(Duration::from_millis(241)).await;
        tokio::task::yield_now().await;
        push_burst(36, 20, 5_000);
        tokio::task::yield_now().await;
        tokio::time::advance(Duration::from_millis(300)).await;
        tokio::task::yield_now().await;
        assert_eq!(written.lock().unwrap().len(), 56);

        push_burst(56, 10, 4_000);
        tokio::task::yield_now().await;
        {
            let frames = written.lock().unwrap();
            assert_eq!(frames.len(), 66);
            assert_eq!(decode_samples(frames[56].pcm())[0], 4_000);
        }
        assert_eq!(observer.events.lock().unwrap().len(), 66);

        // Only after full remaining playout (300ms) + PLAYBACK_IDLE_FADEOUT_DELAY does fade-out emit.
        tokio::time::advance(
            Duration::from_millis(300) + PLAYBACK_IDLE_FADEOUT_DELAY + Duration::from_millis(1),
        )
        .await;
        tokio::task::yield_now().await;
        {
            let frames = written.lock().unwrap();
            assert_eq!(frames.len(), 67);
            assert!(decode_samples(frames[66].pcm())[0] > 3_500);
            assert_eq!(decode_samples(frames[66].pcm())[240], 0);
        }

        buffer.close();
        task.await.unwrap().unwrap();
    }

    #[test]
    fn direction_launch_same_session_config_ignores_debug_text_and_detects_audio_or_model_changes()
    {
        let base = DirectionLaunch {
            runtime: DirectionRuntimeConfig {
                direction: AudioDirection::Microphone,
                target_language: translator_core::TargetLanguageCode::try_new("en").unwrap(),
                echo_target_language: false,
                debug_text_enabled: false,
                model_id: translator_core::DEFAULT_GEMINI_MODEL_ID.to_owned(),
                voice_clone_enabled: true,
                voice_clone_tts_model: translator_core::VoiceCloneTtsModel::try_new(
                    "gemini-3.8-flash-lite-tts",
                )
                .unwrap(),
            },
            capture_device: "alsa_input.usb".to_owned(),
            playback_device: "translator_mic_out".to_owned(),
            capture_stream_name: "translator-outgoing-capture",
            playback_stream_name: "translator-outgoing-playback",
        };
        let mut debug_only = base.clone();
        debug_only.runtime.debug_text_enabled = true;
        assert!(base.same_session_config(&debug_only));

        let mut language_changed = base.clone();
        language_changed.runtime.target_language =
            translator_core::TargetLanguageCode::try_new("de").unwrap();
        assert!(!base.same_session_config(&language_changed));

        let mut echo_changed = base.clone();
        echo_changed.runtime.echo_target_language = true;
        assert!(!base.same_session_config(&echo_changed));

        let mut voice_clone_changed = base.clone();
        voice_clone_changed.runtime.voice_clone_enabled = false;
        assert!(!base.same_session_config(&voice_clone_changed));

        let mut tts_model_changed = base.clone();
        tts_model_changed.runtime.voice_clone_tts_model =
            translator_core::VoiceCloneTtsModel::try_new("gemini-3.8-flash-tts").unwrap();
        assert!(!base.same_session_config(&tts_model_changed));

        let mut device_changed = base.clone();
        device_changed.capture_device = "alsa_input.other".to_owned();
        assert!(!base.same_session_config(&device_changed));
    }

    #[tokio::test]
    async fn race_stop_during_send_unblocks_wedged_send_on_stop_and_generation_stop() {
        let (stop_tx, mut stop_rx) = watch::channel(false);
        let (_gen_tx, mut gen_rx) = watch::channel(false);
        let _ = stop_tx.send(true);
        let outcome = race_stop_during_send(
            std::future::pending::<Result<(), ()>>(),
            &mut stop_rx,
            &mut gen_rx,
        )
        .await;
        assert_eq!(outcome, SendOutcome::Stopped);

        let (_stop_tx2, mut stop_rx2) = watch::channel(false);
        let (gen_tx2, mut gen_rx2) = watch::channel(false);
        let _ = gen_tx2.send(true);
        let outcome = race_stop_during_send(
            std::future::pending::<Result<(), ()>>(),
            &mut stop_rx2,
            &mut gen_rx2,
        )
        .await;
        assert_eq!(outcome, SendOutcome::GenerationStopped);
    }

    #[tokio::test(start_paused = true)]
    async fn playback_smoothing_trims_excess_silence_above_jitter_cushion_without_starving_playback()
     {
        struct RecordingSink {
            frames: Arc<Mutex<Vec<PcmFrame>>>,
        }
        impl PlaybackSink for RecordingSink {
            async fn write_frame(&mut self, frame: &PcmFrame) -> Result<(), &'static str> {
                self.frames.lock().unwrap().push(frame.clone());
                Ok(())
            }
        }

        let buffer = PlaybackBuffer::new(10_000);
        let observer = Arc::new(RecordingObserver::default());
        let written = Arc::new(Mutex::new(Vec::new()));
        let mut sink = RecordingSink {
            frames: Arc::clone(&written),
        };
        let worker_buffer = buffer.clone();
        let worker_observer = Arc::clone(&observer);
        let task = tokio::spawn(async move {
            drive_playback_smoothing(
                AudioDirection::Speaker,
                &worker_buffer,
                &mut sink,
                worker_observer.as_ref(),
            )
            .await
        });

        let uid = uuid::Uuid::new_v4();
        let mut seq = 0_u64;
        let push_n = |seq: &mut u64, count: usize, sample: i16| {
            for _ in 0..count {
                let current = *seq;
                *seq += 1;
                buffer.push_frame(
                    pcm_frame_with_sample(current, sample),
                    QueuedPlaybackMetadata {
                        utterance_id: uid,
                        sequence: current,
                        provider_monotonic_ns: current * 20_000_000,
                        enqueued_monotonic_ns: current * 20_000_000,
                    },
                );
            }
        };

        // 1. 50 leading silent frames (1000ms startup burst) write the 28-frame (560ms)
        // jitter cushion and drop the 22 excess frames without leaving playback starved.
        push_n(&mut seq, 50, 0);
        tokio::task::yield_now().await;
        assert_eq!(written.lock().unwrap().len(), 28);

        // 2. Following speech passes continuously with no fade-out/fade-in cut.
        push_n(&mut seq, 12, 8_000);
        tokio::task::yield_now().await;
        {
            let frames = written.lock().unwrap();
            assert_eq!(frames.len(), 40);
            assert_eq!(decode_samples(frames[28].pcm())[0], 8_000);
        }

        // 3. Mid-stream silence burst (40 frames = 800ms) while cushion is full keeps
        // only the 4-frame hangover (80ms) and drops the 36 excess silent frames;
        // subsequent speech plays seamlessly with zero re-fade cut.
        push_n(&mut seq, 40, 0);
        push_n(&mut seq, 12, 6_000);
        tokio::task::yield_now().await;
        {
            let frames = written.lock().unwrap();
            assert_eq!(frames.len(), 56);
            assert_eq!(decode_samples(frames[44].pcm())[0], 6_000);
        }

        // 4. Real-time 1.0x paced silence keeps buffered_ahead < 560ms and drops 0 frames.
        tokio::time::advance(Duration::from_millis(1_000)).await;
        tokio::task::yield_now().await;
        push_n(&mut seq, 12, 0);
        tokio::task::yield_now().await;
        tokio::time::advance(Duration::from_millis(250)).await;
        tokio::task::yield_now().await;
        push_n(&mut seq, 12, 0);
        tokio::task::yield_now().await;
        assert_eq!(written.lock().unwrap().len(), 80);

        buffer.close();
        task.await.unwrap().unwrap();
    }

    #[tokio::test(start_paused = true)]
    async fn playback_smoothing_tail_flush_resumes_immediately_on_leading_silence_burst() {
        struct RecordingSink {
            frames: Arc<Mutex<Vec<PcmFrame>>>,
        }
        impl PlaybackSink for RecordingSink {
            async fn write_frame(&mut self, frame: &PcmFrame) -> Result<(), &'static str> {
                self.frames.lock().unwrap().push(frame.clone());
                Ok(())
            }
        }

        let buffer = PlaybackBuffer::new(10_000);
        let observer = Arc::new(RecordingObserver::default());
        let written = Arc::new(Mutex::new(Vec::new()));
        let mut sink = RecordingSink {
            frames: Arc::clone(&written),
        };
        let worker_buffer = buffer.clone();
        let worker_observer = Arc::clone(&observer);
        let task = tokio::spawn(async move {
            drive_playback_smoothing(
                AudioDirection::Speaker,
                &worker_buffer,
                &mut sink,
                worker_observer.as_ref(),
            )
            .await
        });

        let uid = uuid::Uuid::new_v4();
        let mut seq = 0_u64;
        let push_n = |seq: &mut u64, count: usize, sample: i16| {
            for _ in 0..count {
                let current = *seq;
                *seq += 1;
                buffer.push_frame(
                    pcm_frame_with_sample(current, sample),
                    QueuedPlaybackMetadata {
                        utterance_id: uid,
                        sequence: current,
                        provider_monotonic_ns: current * 20_000_000,
                        enqueued_monotonic_ns: current * 20_000_000,
                    },
                );
            }
        };

        // 1. Initial 4-frame burst + idle timeout into the tail-flush window.
        push_n(&mut seq, 4, 8_000);
        tokio::task::yield_now().await;
        tokio::time::advance(
            Duration::from_millis(80) + PLAYBACK_IDLE_FADEOUT_DELAY + Duration::from_millis(1),
        )
        .await;
        tokio::task::yield_now().await;
        assert_eq!(written.lock().unwrap().len(), 5); // 4 real + 1 fade-out

        // 2. While inside the 7-step tail flush, a burst starting with 7 silent frames + 2 audible
        // frames arrives: resumes immediately on frame 0 and emits all 9 frames without stalling.
        push_n(&mut seq, 7, 0);
        push_n(&mut seq, 2, 6_000);
        tokio::task::yield_now().await;

        {
            let frames = written.lock().unwrap();
            assert_eq!(frames.len(), 14);
            assert_eq!(decode_samples(frames[12].pcm())[0], 6_000);
            assert_eq!(decode_samples(frames[13].pcm())[0], 6_000);
        }
        assert_eq!(observer.events.lock().unwrap().len(), 13);

        buffer.close();
        task.await.unwrap().unwrap();
    }

    #[tokio::test(start_paused = true)]
    async fn playback_video_tap_ignores_overlapping_speech_onset_during_active_playout() {
        struct RecordingSink {
            frames: Arc<Mutex<Vec<PcmFrame>>>,
        }
        impl PlaybackSink for RecordingSink {
            async fn write_frame(&mut self, frame: &PcmFrame) -> Result<(), &'static str> {
                self.frames.lock().unwrap().push(frame.clone());
                Ok(())
            }
        }
        let store = RuntimeStore::default();
        let buffer = PlaybackBuffer::new(PLAYBACK_QUEUE_CAPACITY_MS);
        let observer = Arc::new(RecordingObserver::default());
        let written = Arc::new(Mutex::new(Vec::new()));
        let mut sink = RecordingSink {
            frames: Arc::clone(&written),
        };
        let armed_onset_ns = Arc::new(AtomicU64::new(0));
        let playback_active = Arc::new(AtomicBool::new(false));
        let tap = PlaybackVideoTap {
            store: store.clone(),
            armed_onset_ns: Arc::clone(&armed_onset_ns),
            playback_active: Arc::clone(&playback_active),
        };

        let worker_buffer = buffer.clone();
        let worker_observer = Arc::clone(&observer);
        let task = tokio::spawn(async move {
            drive_playback_smoothing_with_tap(
                AudioDirection::Microphone,
                &worker_buffer,
                &mut sink,
                worker_observer.as_ref(),
                Some(tap),
            )
            .await
        });

        let uid = uuid::Uuid::new_v4();
        // Arm initial onset 2 seconds in the past so the first idle->streaming transition records ~2000ms.
        let now_ns = monotonic_ns();
        armed_onset_ns.store(now_ns.saturating_sub(2_000_000_000), Ordering::Relaxed);
        for seq in 0..4_u64 {
            buffer.push_frame(
                pcm_frame_with_sample(seq, 7_000),
                QueuedPlaybackMetadata {
                    utterance_id: uid,
                    sequence: seq,
                    provider_monotonic_ns: seq * 20_000_000,
                    enqueued_monotonic_ns: seq * 20_000_000,
                },
            );
        }
        tokio::task::yield_now().await;
        assert!(playback_active.load(Ordering::Relaxed));
        let recorded_initial = store.snapshot().video.microphone_delay_ms;
        assert!(recorded_initial >= 1800, "got {recorded_initial}");

        // Simulate overlapping onset arriving mid-burst while streaming == true: must NOT overwrite delay.
        armed_onset_ns.store(monotonic_ns(), Ordering::Relaxed);
        buffer.push_frame(
            pcm_frame_with_sample(4, 7_000),
            QueuedPlaybackMetadata {
                utterance_id: uid,
                sequence: 4,
                provider_monotonic_ns: 80_000_000,
                enqueued_monotonic_ns: 80_000_000,
            },
        );
        tokio::task::yield_now().await;
        assert_eq!(store.snapshot().video.microphone_delay_ms, recorded_initial);
        assert_ne!(armed_onset_ns.load(Ordering::Relaxed), 0);

        buffer.close();
        task.await.unwrap().unwrap();
    }

    #[tokio::test]
    async fn playback_smoothing_unblocks_immediately_when_buffer_closes_during_stalled_write() {
        struct StalledSink {
            started: Arc<Notify>,
        }
        impl PlaybackSink for StalledSink {
            async fn write_frame(&mut self, _frame: &PcmFrame) -> Result<(), &'static str> {
                self.started.notify_one();
                std::future::pending::<Result<(), &'static str>>().await
            }
        }

        let buffer = PlaybackBuffer::new(PLAYBACK_QUEUE_CAPACITY_MS);
        let observer = Arc::new(RecordingObserver::default());
        let started = Arc::new(Notify::new());
        let mut sink = StalledSink {
            started: Arc::clone(&started),
        };
        let worker_buffer = buffer.clone();
        let worker_observer = Arc::clone(&observer);
        let task = tokio::spawn(async move {
            drive_playback_smoothing_with_tap(
                AudioDirection::Speaker,
                &worker_buffer,
                &mut sink,
                worker_observer.as_ref(),
                None,
            )
            .await
        });

        let uid = uuid::Uuid::new_v4();
        for seq in 0..PLAYBACK_PREROLL_FRAMES as u64 {
            buffer.push_frame(
                pcm_frame_with_sample(seq, 5_000),
                QueuedPlaybackMetadata {
                    utterance_id: uid,
                    sequence: seq,
                    provider_monotonic_ns: seq * 20_000_000,
                    enqueued_monotonic_ns: seq * 20_000_000,
                },
            );
        }
        tokio::time::timeout(Duration::from_secs(1), started.notified())
            .await
            .expect("stalled sink must be entered");

        buffer.close();
        let finished = tokio::time::timeout(Duration::from_millis(250), task)
            .await
            .expect("closing playback buffer must cancel an in-flight stalled write immediately");
        finished.unwrap().unwrap();
    }

    #[tokio::test(start_paused = true)]
    async fn stop_playback_worker_and_direction_join_abort_wedged_tasks_at_deadline() {
        let buffer = PlaybackBuffer::new(PLAYBACK_QUEUE_CAPACITY_MS);
        let mut wedged_playback = Some(tokio::spawn(async {
            std::future::pending::<()>().await;
        }));
        stop_playback_worker(&buffer, &mut wedged_playback).await;
        assert!(wedged_playback.is_none());

        let wedged_direction = tokio::spawn(async {
            std::future::pending::<Result<DirectionExit, DuplexRuntimeError>>().await
        });
        let joined = join_direction_task_bounded(wedged_direction).await;
        assert!(joined.is_none());
    }
}
