use std::{
    collections::VecDeque,
    fs,
    num::NonZeroU32,
    os::unix::fs::MetadataExt,
    path::PathBuf,
    sync::{Arc, Mutex, mpsc as std_mpsc},
    thread,
    time::Duration,
};

use axum::http::StatusCode;
use rustix::time::{ClockId, clock_gettime};
use thiserror::Error;
use tokio::sync::watch;
use translator_audio::{
    AEC_SINK, AEC_SOURCE, AecCapability, BoundedPcmQueue, GraphHealth, MIC_OUT_SINK, OutputMode,
    PulsePcmCapture, PulsePcmCommand, PulsePcmPlayback, REMOTE_IN_SINK,
};
use translator_core::{AudioDirection, ProviderId};
use translator_ipc::{
    ProviderStreamClient,
    provider::{CloseRequestReason, ProviderState, provider_event},
    wait_provider_ready,
};

use crate::{
    AudioOperationGate, AudioOperationLease, CLOSE_ACK_TIMEOUT, ControlFailure, DirectionEffect,
    DirectionRuntimeConfig, DirectionSession, DirectionWatchdogEffect, ProcessSidecarRuntime,
    RuntimeSnapshot, RuntimeStore, SafeProviderErrorCode, SidecarSupervisor, TerminalOutcome,
    TranslationController,
};

const PROVIDER_READY_TIMEOUT: Duration = Duration::from_secs(15);
const START_ACK_TIMEOUT: Duration = Duration::from_secs(25);
const STOP_TIMEOUT: Duration = Duration::from_secs(15);
const DIRECTION_OPEN_TIMEOUT: Duration = Duration::from_secs(15);
const WATCHDOG_INTERVAL: Duration = Duration::from_millis(25);
const PLAYBACK_QUEUE_CAPACITY_MS: u32 = 10_000;
const MAX_RUNTIME_RESTARTS: usize = 3;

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
}

pub trait DuplexRunner: Send + Sync {
    fn start(
        &self,
        snapshot: RuntimeSnapshot,
    ) -> Result<Box<dyn ActiveDuplexRuntime>, DuplexRuntimeError>;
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
        self.start_launch(launch)
    }

    fn start_launch(
        &self,
        launch: DuplexLaunch,
    ) -> Result<Box<dyn ActiveDuplexRuntime>, DuplexRuntimeError> {
        if launch.bypass_only() {
            return Ok(Box::new(BypassActiveDuplex));
        }
        let config = self.config.clone();
        let observer = self.observer.clone();
        let store = self.store.clone();
        let (stop_sender, stop_receiver) = watch::channel(false);
        let (ack_sender, ack_receiver) = std_mpsc::sync_channel(1);
        let (done_sender, done_receiver) = std_mpsc::sync_channel(1);
        let thread = thread::Builder::new()
            .name("translator-duplex-runtime".into())
            .spawn(move || {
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
                    )),
                    Err(_) => {
                        let _ = ack_sender.send(Err(DuplexRuntimeError::StartFailed));
                        Err(DuplexRuntimeError::StartFailed)
                    }
                };
                let _ = done_sender.send(result);
            })
            .map_err(|_| DuplexRuntimeError::StartFailed)?;
        match ack_receiver.recv_timeout(START_ACK_TIMEOUT) {
            Ok(Ok(())) => Ok(Box::new(ProcessActiveDuplex {
                stop_sender,
                done_receiver,
                thread: Some(thread),
            })),
            Ok(Err(error)) => {
                let _ = stop_sender.send(true);
                let _ = thread.join();
                Err(error)
            }
            Err(_) => {
                let _ = stop_sender.send(true);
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
        self.start_launch(launch)
    }
}

struct ProcessActiveDuplex {
    stop_sender: watch::Sender<bool>,
    done_receiver: std_mpsc::Receiver<Result<(), DuplexRuntimeError>>,
    thread: Option<thread::JoinHandle<()>>,
}

impl ActiveDuplexRuntime for ProcessActiveDuplex {
    fn stop(&mut self) -> Result<(), DuplexRuntimeError> {
        let _ = self.stop_sender.send(true);
        let result = self
            .done_receiver
            .recv_timeout(STOP_TIMEOUT)
            .map_err(|_| DuplexRuntimeError::StopFailed)?;
        if let Some(thread) = self.thread.take() {
            thread.join().map_err(|_| DuplexRuntimeError::StopFailed)?;
        }
        result
    }
}

struct BypassActiveDuplex;

impl ActiveDuplexRuntime for BypassActiveDuplex {
    fn stop(&mut self) -> Result<(), DuplexRuntimeError> {
        Ok(())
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
    _lease: AudioOperationLease,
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

    fn stop_active(&self) -> Result<(), DuplexRuntimeError> {
        let mut state = self.active.lock().expect("duplex runtime mutex poisoned");
        let mut active = state.take().ok_or(DuplexRuntimeError::StopFailed)?;
        active.runtime.stop()
    }
}

impl TranslationController for DuplexRuntimeHandle {
    fn start(&self, snapshot: RuntimeSnapshot) -> Result<(), ControlFailure> {
        let mut state = self.active.lock().expect("duplex runtime mutex poisoned");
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
        let active = self
            .runner
            .start(snapshot)
            .map_err(|error| ControlFailure {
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
            })?;
        *state = Some(ActiveProductionRuntime {
            runtime: active,
            _lease: lease,
        });
        Ok(())
    }

    fn stop(&self) -> Result<(), ControlFailure> {
        self.stop_active().map_err(|_| ControlFailure {
            status: StatusCode::CONFLICT,
            code: "translation_not_running",
        })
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
        || snapshot.model_id.trim().is_empty()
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
        let _ = states
            .next()
            .ok_or(DuplexRuntimeError::InvalidConfiguration)?;
        if states.next().is_some() {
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
    if let Err(error) = wait_provider_ready(
        &config.socket_path,
        &sidecar_launch.token,
        sidecar_launch.generation_id,
        PROVIDER_READY_TIMEOUT,
    )
    .await
    {
        let _ = ack.send(Err(DuplexRuntimeError::StartFailed));
        tracing::error!(event = "provider_unavailable", code = ?error);
        let _ = supervisor.shutdown().await;
        return Err(DuplexRuntimeError::StartFailed);
    }
    tracing::info!(event = "provider_ready");

    let mut restart_count = 0;
    let mut ack = Some(ack);
    loop {
        if *stop.borrow() {
            let _ = supervisor.shutdown().await;
            return Ok(());
        }
        let sidecar_launch = supervisor
            .launch()
            .cloned()
            .ok_or(DuplexRuntimeError::StartFailed)?;
        let microphone = prepare_optional_direction(
            sync_direction_debug_text(launch.microphone.clone(), store.as_ref()),
            &config.socket_path,
            &sidecar_launch.token,
        )
        .await;
        let speaker = prepare_optional_direction(
            sync_direction_debug_text(launch.speaker.clone(), store.as_ref()),
            &config.socket_path,
            &sidecar_launch.token,
        )
        .await;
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
                let _ = supervisor.shutdown().await;
                return Err(DuplexRuntimeError::StartFailed);
            }
        };
        if microphone.is_none() && speaker.is_none() {
            if let Some(ack) = ack.take() {
                let _ = ack.send(Err(DuplexRuntimeError::StartFailed));
            }
            let _ = supervisor.shutdown().await;
            return Err(DuplexRuntimeError::StartFailed);
        }
        let microphone_id = microphone
            .as_ref()
            .map(|direction| direction.session.session_id());
        let speaker_id = speaker
            .as_ref()
            .map(|direction| direction.session.session_id());
        for session_id in [microphone_id, speaker_id].into_iter().flatten() {
            supervisor
                .register_session(session_id)
                .map_err(|_| DuplexRuntimeError::StartFailed)?;
        }
        if let Some(ack) = ack.take() {
            let _ = ack.send(Ok(()));
        }

        let (generation_stop_sender, generation_stop) = watch::channel(false);
        let restart_session = match (microphone, speaker) {
            (Some(microphone), Some(speaker)) => {
                let microphone_id = microphone_id.ok_or(DuplexRuntimeError::StartFailed)?;
                let speaker_id = speaker_id.ok_or(DuplexRuntimeError::StartFailed)?;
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
                        microphone_id
                    }
                    Finished::Speaker(result) => {
                        let _ = generation_stop_sender.send(true);
                        let _ = microphone_future.await;
                        if matches!(result, Ok(DirectionExit::Stopped)) && *stop.borrow() {
                            let _ = supervisor.shutdown().await;
                            return Ok(());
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
                        session_id
                    }
                }
            }
            (None, None) => return Err(DuplexRuntimeError::StartFailed),
        };
        if *stop.borrow() {
            let _ = supervisor.shutdown().await;
            return Ok(());
        }

        register_fault_restart(&mut restart_count, observer.as_ref())?;
        tracing::warn!(event = "duplex_generation_restart", attempt = restart_count);
        supervisor
            .close_session(restart_session, std::future::pending())
            .await
            .map_err(|_| DuplexRuntimeError::StartFailed)?;
        let sidecar_launch = supervisor
            .launch()
            .cloned()
            .ok_or(DuplexRuntimeError::StartFailed)?;
        wait_provider_ready(
            &config.socket_path,
            &sidecar_launch.token,
            sidecar_launch.generation_id,
            PROVIDER_READY_TIMEOUT,
        )
        .await
        .map_err(|_| DuplexRuntimeError::StartFailed)?;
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

async fn run_direction(
    mut direction: PreparedDirection,
    mut stop: watch::Receiver<bool>,
    mut generation_stop: watch::Receiver<bool>,
    observer: Arc<dyn DuplexRuntimeObserver>,
    store: Option<RuntimeStore>,
) -> Result<DirectionExit, DuplexRuntimeError> {
    let mut capture_sequence = 0;
    let mut speech_started_emitted = false;
    let mut playback_queue = BoundedPcmQueue::with_capacity_ms(PLAYBACK_QUEUE_CAPACITY_MS);
    let mut playback_metadata = VecDeque::new();
    let mut debug_text_rx = store.as_ref().map(RuntimeStore::subscribe_debug_text);
    let mut watchdog = tokio::time::interval(WATCHDOG_INTERVAL);
    watchdog.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    loop {
        tokio::select! {
            biased;
            _ = wait_for_stop(&mut stop) => {
                let _ = close_direction(
                    &mut direction,
                    CloseRequestReason::DaemonShutdown,
                )
                .await;
                return Ok(DirectionExit::Stopped);
            }
            _ = wait_for_stop(&mut generation_stop) => {
                close_direction(
                    &mut direction,
                    CloseRequestReason::ProviderSwitch,
                )
                .await?;
                return Ok(DirectionExit::RestartRequired);
            }
            changed = wait_debug_text_change(&mut debug_text_rx) => {
                if changed && let Some(enabled) = debug_text_rx.as_ref().map(|rx| *rx.borrow()) {
                    let request = direction.session.update_debug_text_request(enabled);
                    direction.provider.send(request).await.map_err(|_| {
                        direction_runtime_error(
                            direction.launch.runtime.direction,
                            "debug_text_update_send",
                        )
                    })?;
                }
            }
            event = direction.provider.next_event() => {
                let event = event
                    .map_err(|error| {
                        tracing::error!(
                            event = "direction_runtime_stage_failed",
                            direction = ?direction.launch.runtime.direction,
                            stage = "provider_event_receive",
                            error = ?error
                        );
                        DuplexRuntimeError::StartFailed
                    })?
                    .ok_or_else(|| direction_runtime_error(
                        direction.launch.runtime.direction,
                        "provider_event_closed",
                    ))?;
                let effects = direction
                    .session
                    .handle_provider_event(&event, monotonic_ns())
                    .map_err(|error| {
                        tracing::error!(
                            event = "direction_runtime_stage_failed",
                            direction = ?direction.launch.runtime.direction,
                            stage = "provider_event_validation",
                            error = ?error
                        );
                        DuplexRuntimeError::StartFailed
                    })?;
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
                            push_playback_frame(&mut playback_queue, &mut playback_metadata, frame, metadata);
                        }
                        DirectionEffect::DebugTranscript { text, .. } => {
                            if let Some(store) = store.as_ref() {
                                store.record_live_debug_text(
                                    direction.launch.runtime.direction,
                                    Some(text),
                                    None,
                                );
                            }
                        }
                        DirectionEffect::DebugTranslation { text, .. } => {
                            if let Some(store) = store.as_ref() {
                                store.record_live_debug_text(
                                    direction.launch.runtime.direction,
                                    None,
                                    Some(text),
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
                                return Ok(DirectionExit::RestartRequired);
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
                        DirectionEffect::SessionClosed => return Ok(DirectionExit::RestartRequired),
                    }
                }
                while let Some(frame) = playback_queue.pop() {
                    let metadata = playback_metadata
                        .pop_front()
                        .ok_or(DuplexRuntimeError::StartFailed)?;
                    if direction.playback.is_none() {
                        direction.playback = Some(
                            PulsePcmPlayback::spawn(&PulsePcmCommand::playback_provider_output(
                                &direction.launch.playback_device,
                                direction.launch.playback_stream_name,
                            ))
                            .map_err(|_| direction_runtime_error(
                                direction.launch.runtime.direction,
                                "playback_respawn",
                            ))?,
                        );
                    }
                    let write_result = direction
                        .playback
                        .as_mut()
                        .expect("playback was restored")
                        .write_frame(&frame)
                        .await;
                    observe_playback_write(
                        write_result,
                        direction.launch.runtime.direction,
                        metadata,
                        monotonic_ns(),
                        observer.as_ref(),
                    )
                    .map_err(|_| direction_runtime_error(
                        direction.launch.runtime.direction,
                        "playback_write",
                    ))?;
                }
            }
            frame = direction.capture.read_frame(capture_sequence, monotonic_ns()) => {
                let frame = frame.map_err(|_| direction_runtime_error(
                    direction.launch.runtime.direction,
                    "capture_read",
                ))?;
                capture_sequence = capture_sequence.saturating_add(1);
                if !speech_started_emitted {
                    speech_started_emitted = true;
                    observer.observe(DuplexRuntimeEvent::SpeechStarted {
                        direction: direction.launch.runtime.direction,
                        utterance_id: direction.session.utterance_id(),
                        capture_monotonic_ns: frame.capture_monotonic_ns(),
                    });
                }
                let request = direction
                    .session
                    .handle_capture_frame(frame)
                    .map_err(|_| direction_runtime_error(
                        direction.launch.runtime.direction,
                        "capture_session",
                    ))?;
                direction
                    .provider
                    .send(request)
                    .await
                    .map_err(|_| direction_runtime_error(
                        direction.launch.runtime.direction,
                        "capture_provider_send",
                    ))?;
            }
            _ = watchdog.tick() => {
                let effects = direction
                    .session
                    .poll(monotonic_ns())
                    .map_err(|_| direction_runtime_error(
                        direction.launch.runtime.direction,
                        "watchdog_poll",
                    ))?;
                for effect in effects {
                    match effect {
                        DirectionWatchdogEffect::Send(request) => {
                            direction.provider.send(request).await
                                .map_err(|_| DuplexRuntimeError::StartFailed)?;
                        }
                        DirectionWatchdogEffect::PurgeAndSend(request) => {
                            playback_queue.clear();
                            playback_metadata.clear();
                            if let Some(playback) = direction.playback.as_mut() {
                                let _ = playback.stop().await;
                            }
                            direction.playback = None;
                            direction.provider.send(request).await
                                .map_err(|_| DuplexRuntimeError::StartFailed)?;
                        }
                        DirectionWatchdogEffect::RestartSidecar => {
                            return Ok(DirectionExit::RestartRequired);
                        }
                    }
                }
            }
        }
    }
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
    if *stop.borrow() {
        return;
    }
    let _ = stop.changed().await;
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
        RuntimeSnapshot {
            audio_graph: Some(AudioGraphState {
                health: GraphHealth::Ready,
                endpoints: Vec::new(),
                owned_module_ids: Vec::new(),
                safe_error: None,
            }),
            ..RuntimeSnapshot::default()
        }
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
        let bypass = DuplexLaunch::try_with_audio_targets(snapshot, targets).unwrap();
        assert!(bypass.bypass_only());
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
}
