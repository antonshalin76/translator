use std::collections::{HashMap, HashSet};
use std::net::SocketAddr;
use std::process::ExitCode;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};

use axum::http::StatusCode;
use clap::Parser;
use serde::Deserialize;
use translator_audio::{
    AecCapability, AecPhysicalPair, AudioGraph, AudioGraphState,
    AudioMixVolumes as PulseAudioMixVolumes, CommandResult, CommandRunner, DeviceOverride,
    DeviceWatcher, GraphHealth, MIC_OUT_SINK, OutputMode, PulseAecGraph, PulseAudioGraph,
    PulseAudioMix, PulseDeviceWatcher, PulseRoutingWatcher, REMOTE_IN_SINK, RoutingProfile,
    RoutingWatcher, SystemCommandRunner, default_journal_path, default_route_journal_path,
};
use translator_daemon::{
    ApiControllers, ApiLimits, AudioMixController, AudioMixState, AudioOperationGate,
    AudioOperationState, ControlToken, DebugCaptureLimits, DebugCaptureStore, DuplexRuntimeHandle,
    ManualRouteController, ProcessDuplexConfig, ProcessDuplexRunner, RoundTripController,
    RoundTripProcessRunner, RoundTripRuntimeHandle, RuntimeLease, RuntimeSnapshot, RuntimeStore,
    TranslationController, VOICE_CLONE_SUBDIR, VideoController, VideoFeedServer,
    VideoProcessSupervisor, VideoSupervisorConfig, VoiceCloneReferenceController,
    VoiceCloneReferenceManager, VoiceCloneReferenceStore, build_router_with_controllers,
    validate_listen_address,
};

const SPEAKER_ORIGINAL_LOOPBACK: &str = "loopback-speaker-original";
const MICROPHONE_ORIGINAL_LOOPBACK: &str = "loopback-microphone-original";

struct LifecycleProtected<T> {
    stopping: AtomicBool,
    inner: Mutex<T>,
}

impl<T> LifecycleProtected<T> {
    fn new(inner: T) -> Self {
        Self {
            stopping: AtomicBool::new(false),
            inner: Mutex::new(inner),
        }
    }

    fn with_active<R>(&self, operation: impl FnOnce(&mut T) -> R) -> Option<R> {
        if self.is_stopping() {
            return None;
        }
        let mut inner = self.inner.lock().expect("lifecycle mutex poisoned");
        if self.is_stopping() {
            return None;
        }
        Some(operation(&mut inner))
    }

    fn stop_with<R>(&self, operation: impl FnOnce(&mut T) -> R) -> R {
        self.stopping.store(true, Ordering::Release);
        let mut inner = self.inner.lock().expect("lifecycle mutex poisoned");
        operation(&mut inner)
    }

    fn with_exclusive<R>(&self, operation: impl FnOnce(&mut T) -> R) -> R {
        let mut inner = self.inner.lock().expect("lifecycle mutex poisoned");
        operation(&mut inner)
    }

    fn is_stopping(&self) -> bool {
        self.stopping.load(Ordering::Acquire)
    }
}

struct PulseResources {
    routing: PulseRoutingWatcher<SystemCommandRunner>,
    devices: PulseDeviceWatcher<SystemCommandRunner>,
    original_loopbacks: PulseOriginalLoopbacks<SystemCommandRunner>,
    graph: Option<PulseAudioGraph<SystemCommandRunner>>,
    aec_graph: Option<PulseAecGraph<SystemCommandRunner>>,
    speaker_translation_was_active: bool,
}

impl PulseResources {
    fn initialize(&mut self, store: &RuntimeStore) {
        if let Some(graph) = self.graph.as_mut() {
            match graph.ensure_endpoints() {
                Ok(state) => store.set_audio_graph(state),
                Err(error) => {
                    tracing::error!(
                        event = "audio_graph_initialization_failed",
                        code = ?error.code()
                    );
                    store.set_audio_graph(AudioGraphState::failed(&error));
                }
            }
        } else {
            store.clear_audio_graph("journal_path_unavailable");
        }
        self.refresh(store, false);
    }

    fn refresh(&mut self, store: &RuntimeStore, force_speaker_reset: bool) {
        self.refresh_graph(store);
        match self.routing.reconcile(None) {
            Ok(state) => store.set_routes(state),
            Err(error) => {
                tracing::warn!(event = "route_reconciliation_failed", code = ?error.code());
                store.clear_routes("route_reconciliation_failed");
            }
        }
        self.refresh_devices(store);
        self.reconcile_original_loopbacks(store, force_speaker_reset);
    }

    fn refresh_graph_and_devices(&mut self, store: &RuntimeStore, force_speaker_reset: bool) {
        self.refresh_graph(store);
        self.refresh_devices(store);
        self.reconcile_original_loopbacks(store, force_speaker_reset);
    }

    fn refresh_graph(&mut self, store: &RuntimeStore) {
        if let Some(graph) = self.graph.as_mut() {
            maintain_audio_graph(graph, store);
        }
    }

    fn refresh_devices(&mut self, store: &RuntimeStore) {
        match self.devices.reconcile(DeviceOverride::default()) {
            Ok(state) => store.set_devices(state),
            Err(error) => {
                tracing::warn!(event = "device_reconciliation_failed", code = ?error.code());
                store.clear_devices("device_reconciliation_failed");
            }
        }
    }

    fn reconcile_original_loopbacks(&mut self, store: &RuntimeStore, force_speaker_reset: bool) {
        let snapshot = store.snapshot();
        let attempted_recycle = (self.speaker_translation_was_active
            && !snapshot.speaker_translation_active())
            || force_speaker_reset;
        if let Err(error) = reconcile_original_loopbacks_for_runner(
            &self.original_loopbacks,
            &mut self.speaker_translation_was_active,
            &snapshot,
            force_speaker_reset,
        ) {
            let event = if attempted_recycle {
                "speaker_original_loopback_reset_failed"
            } else {
                "original_loopback_reconciliation_failed"
            };
            tracing::warn!(event, code = ?error.code());
        }
    }

    fn cleanup_graph(&mut self) {
        if let Err((_, error)) = self.original_loopbacks.cleanup_all() {
            tracing::warn!(event = "original_loopback_cleanup_failed", code = ?error.code());
        }
        if let Some(graph) = self.graph.as_mut()
            && let Err(error) = graph.cleanup_owned()
        {
            tracing::error!(event = "audio_graph_cleanup_failed", code = ?error.code());
        }
        if let Some(aec_graph) = self.aec_graph.as_mut()
            && let Err(error) = aec_graph.cleanup_owned()
        {
            tracing::error!(event = "aec_graph_cleanup_failed", code = ?error.code());
        }
    }
}

fn maintain_audio_graph(graph: &mut impl AudioGraph, store: &RuntimeStore) {
    match graph.inspect() {
        Ok(state) if state.health == GraphHealth::Ready => {
            store.set_audio_graph(state);
            return;
        }
        Ok(state) => {
            tracing::warn!(
                event = "audio_graph_self_heal_needed",
                health = ?state.health
            );
        }
        Err(error) => {
            tracing::warn!(
                event = "audio_graph_self_heal_inspection_failed",
                code = ?error.code()
            );
        }
    }

    match graph.ensure_endpoints() {
        Ok(state) => store.set_audio_graph(state),
        Err(error) => {
            tracing::warn!(
                event = "audio_graph_self_heal_failed",
                code = ?error.code()
            );
            store.set_audio_graph(AudioGraphState::failed(&error));
        }
    }
}

struct PulseManualRoutes {
    resources: LifecycleProtected<PulseResources>,
    operation_gate: AudioOperationGate,
}

struct PulseAudioMixController {
    mix: PulseAudioMix<SystemCommandRunner>,
}

impl PulseAudioMixController {
    const fn new() -> Self {
        Self {
            mix: PulseAudioMix::new(SystemCommandRunner),
        }
    }
}

impl AudioMixController for PulseAudioMixController {
    fn apply(&self, volumes: AudioMixState) -> Result<(), translator_daemon::ControlFailure> {
        match self.mix.apply(PulseAudioMixVolumes {
            microphone_original_percent: volumes.microphone_original_percent,
            microphone_translation_percent: volumes.microphone_translation_percent,
            speaker_original_percent: volumes.speaker_original_percent,
            speaker_translation_percent: volumes.speaker_translation_percent,
        }) {
            Ok(report) => {
                tracing::debug!(
                    event = "audio_mix_applied",
                    updated_target_count = report.updated_targets.len()
                );
                Ok(())
            }
            Err(error) => {
                tracing::warn!(event = "audio_mix_apply_failed", code = ?error.code());
                Err(translator_daemon::ControlFailure {
                    status: StatusCode::CONFLICT,
                    code: "audio_mix_apply_failed",
                })
            }
        }
    }
}

impl PulseManualRoutes {
    fn initialize(&self, store: &RuntimeStore) {
        let initialized = self
            .resources
            .with_active(|resources| resources.initialize(store));
        debug_assert!(initialized.is_some());
    }

    fn refresh(&self, store: &RuntimeStore) {
        self.refresh_with_speaker_reset(store, false);
    }

    fn refresh_with_speaker_reset(&self, store: &RuntimeStore, force_speaker_reset: bool) {
        let routing_allowed = matches!(
            self.operation_gate.state(),
            AudioOperationState::Idle | AudioOperationState::Production
        );
        self.resources.with_active(|resources| {
            if routing_allowed {
                resources.refresh(store, force_speaker_reset);
            } else {
                resources.refresh_graph_and_devices(store, force_speaker_reset);
            }
        });
    }

    fn cleanup_graph(&self) {
        self.resources.with_exclusive(PulseResources::cleanup_graph);
    }
}

impl ManualRouteController for PulseManualRoutes {
    fn refresh_audio_state(&self, store: &RuntimeStore) {
        self.refresh(store);
    }

    fn refresh_original_loopbacks(&self, store: &RuntimeStore) {
        self.resources
            .with_active(|resources| resources.reconcile_original_loopbacks(store, false));
    }

    fn reset_speaker_original_loopback(&self, store: &RuntimeStore) {
        self.resources
            .with_active(|resources| resources.reconcile_original_loopbacks(store, true));
    }

    fn refresh_audio_state_and_reset_speaker_loopback(&self, store: &RuntimeStore) {
        self.refresh_with_speaker_reset(store, true);
    }

    fn reconcile(
        &self,
        stream_id: u32,
    ) -> Result<translator_audio::RoutingState, translator_audio::RoutingSafeError> {
        let _lease = match manual_route_admission(self.operation_gate.state())? {
            ManualRouteAdmission::AcquireExclusive => Some(
                self.operation_gate
                    .acquire_manual()
                    .map_err(|_| invalid_manual_route("Audio operation is busy"))?,
            ),
            ManualRouteAdmission::ShareProduction => None,
        };
        self.resources
            .with_active(|resources| {
                resources
                    .routing
                    .reconcile(Some(stream_id))
                    .map_err(|error| error.safe_status().clone())
            })
            .unwrap_or_else(|| {
                Err(translator_audio::RoutingSafeError {
                    code: translator_audio::RoutingErrorCode::DiscoveryFailed,
                    safe_message: "Routing controller is stopping".to_owned(),
                    retryable: true,
                })
            })
    }

    fn restore(&self) -> Result<(), translator_audio::RoutingSafeError> {
        self.resources.stop_with(|resources| {
            resources
                .routing
                .restore_active()
                .map(|_| ())
                .map_err(|error| error.safe_status().clone())
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ManualRouteAdmission {
    AcquireExclusive,
    ShareProduction,
}

fn manual_route_admission(
    state: AudioOperationState,
) -> Result<ManualRouteAdmission, translator_audio::RoutingSafeError> {
    match state {
        AudioOperationState::Idle => Ok(ManualRouteAdmission::AcquireExclusive),
        AudioOperationState::Production => Ok(ManualRouteAdmission::ShareProduction),
        AudioOperationState::HumanRoundTrip { .. } | AudioOperationState::VoiceCloneReference => {
            Err(invalid_manual_route("Audio operation is busy"))
        }
        AudioOperationState::Stopping => {
            Err(invalid_manual_route("Routing controller is stopping"))
        }
    }
}

fn invalid_manual_route(message: &str) -> translator_audio::RoutingSafeError {
    translator_audio::RoutingSafeError {
        code: translator_audio::RoutingErrorCode::InvalidManualOverride,
        safe_message: message.to_owned(),
        retryable: true,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OriginalLoopbackErrorCode {
    Discovery,
    Load,
    Cleanup,
}

impl OriginalLoopbackErrorCode {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Discovery => "original_loopback_discovery_failed",
            Self::Load => "original_loopback_load_failed",
            Self::Cleanup => "original_loopback_cleanup_failed",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct OriginalLoopbackError {
    code: OriginalLoopbackErrorCode,
}

impl OriginalLoopbackError {
    const fn new(code: OriginalLoopbackErrorCode) -> Self {
        Self { code }
    }

    const fn code(&self) -> OriginalLoopbackErrorCode {
        self.code
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct OriginalLoopbackRequest {
    media_name: &'static str,
    source: String,
    source_target_object: String,
    sink: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct DiscoveredOriginalLoopback {
    media_name: &'static str,
    source_target_object: Option<String>,
    sink_target_object: Option<String>,
}

#[derive(Debug, Deserialize)]
struct RawPulseStream {
    #[serde(default)]
    properties: HashMap<String, String>,
}

struct PulseOriginalLoopbacks<R = SystemCommandRunner> {
    runner: R,
}

impl<R> PulseOriginalLoopbacks<R>
where
    R: CommandRunner,
{
    const fn new(runner: R) -> Self {
        Self { runner }
    }

    fn discover_all(
        &self,
    ) -> Result<HashMap<String, DiscoveredOriginalLoopback>, OriginalLoopbackError> {
        let sink_inputs: Vec<RawPulseStream> =
            self.run_json(&["--format=json", "list", "sink-inputs"])?;
        let source_outputs: Vec<RawPulseStream> =
            self.run_json(&["--format=json", "list", "source-outputs"])?;
        let modules_output = self.run_pactl(
            &["list", "short", "modules"],
            OriginalLoopbackErrorCode::Discovery,
        )?;
        let modules_text = std::str::from_utf8(modules_output.stdout())
            .map_err(|_| OriginalLoopbackError::new(OriginalLoopbackErrorCode::Discovery))?;
        Ok(discover_original_loopbacks_with_modules(
            &sink_inputs,
            &source_outputs,
            modules_text,
        ))
    }

    fn ensure(&self, snapshot: &RuntimeSnapshot) -> Result<(), OriginalLoopbackError> {
        let discovered = self.discover_all()?;
        self.ensure_with_discovered(snapshot, discovered)
    }

    fn ensure_with_discovered(
        &self,
        snapshot: &RuntimeSnapshot,
        discovered: HashMap<String, DiscoveredOriginalLoopback>,
    ) -> Result<(), OriginalLoopbackError> {
        let requests = original_loopback_requests(snapshot);
        let mut keep_module_ids = HashSet::new();
        let mut missing_requests = Vec::new();

        for request in &requests {
            let mut matching_module_ids = matching_original_loopbacks(&discovered, request);
            matching_module_ids.sort();
            if let Some(module_id) = matching_module_ids.first() {
                keep_module_ids.insert(module_id.clone());
            } else {
                missing_requests.push(request.clone());
            }
        }

        let mut stale_module_ids: Vec<_> = discovered
            .keys()
            .filter(|module_id| !keep_module_ids.contains(*module_id))
            .cloned()
            .collect();
        stale_module_ids.sort();
        let (_, unload_error) = self.unload_modules_best_effort(&stale_module_ids);
        if let Some(error) = unload_error {
            return Err(error);
        }

        for request in missing_requests {
            self.load_module(&request)?;
        }

        Ok(())
    }

    fn recycle_speaker(&self, snapshot: &RuntimeSnapshot) -> Result<(), OriginalLoopbackError> {
        let mut discovered = self.discover_all()?;
        let mut speaker_module_ids: Vec<_> = discovered
            .iter()
            .filter_map(|(module_id, loopback)| {
                (loopback.media_name == SPEAKER_ORIGINAL_LOOPBACK).then_some(module_id.clone())
            })
            .collect();
        speaker_module_ids.sort();
        let (unloaded_ids, unload_error) = self.unload_modules_best_effort(&speaker_module_ids);
        for module_id in unloaded_ids {
            discovered.remove(&module_id);
        }
        if let Some(error) = unload_error {
            return Err(error);
        }
        self.ensure_with_discovered(snapshot, discovered)
    }

    fn cleanup_all(&self) -> Result<Vec<String>, (Vec<String>, OriginalLoopbackError)> {
        let discovered = self.discover_all().map_err(|error| (Vec::new(), error))?;
        let mut module_ids: Vec<_> = discovered.keys().cloned().collect();
        module_ids.sort();
        let (unloaded, first_error) = self.unload_modules_best_effort(&module_ids);
        if let Some(error) = first_error {
            Err((unloaded, error))
        } else {
            Ok(unloaded)
        }
    }

    fn unload_modules_best_effort(
        &self,
        module_ids: &[String],
    ) -> (Vec<String>, Option<OriginalLoopbackError>) {
        let mut unloaded = Vec::new();
        let mut first_error = None;
        for module_id in module_ids {
            match self.unload_module(module_id) {
                Ok(()) => unloaded.push(module_id.clone()),
                Err(error) => {
                    if first_error.is_none() {
                        first_error = Some(error);
                    }
                }
            }
        }
        (unloaded, first_error)
    }

    fn load_module(&self, request: &OriginalLoopbackRequest) -> Result<(), OriginalLoopbackError> {
        let args = original_loopback_load_args(request);
        self.run_pactl_owned(&args, OriginalLoopbackErrorCode::Load)?;
        Ok(())
    }

    fn unload_module(&self, module_id: &str) -> Result<(), OriginalLoopbackError> {
        self.run_pactl_owned(
            &["unload-module".to_owned(), module_id.to_owned()],
            OriginalLoopbackErrorCode::Cleanup,
        )?;
        Ok(())
    }

    fn run_json<T>(&self, args: &[&str]) -> Result<T, OriginalLoopbackError>
    where
        T: for<'de> Deserialize<'de>,
    {
        let result = self.run_pactl(args, OriginalLoopbackErrorCode::Discovery)?;
        serde_json::from_slice(result.stdout())
            .map_err(|_| OriginalLoopbackError::new(OriginalLoopbackErrorCode::Discovery))
    }

    fn run_pactl(
        &self,
        args: &[&str],
        failure_code: OriginalLoopbackErrorCode,
    ) -> Result<CommandResult, OriginalLoopbackError> {
        let owned: Vec<String> = args.iter().map(|value| (*value).to_owned()).collect();
        self.run_pactl_owned(&owned, failure_code)
    }

    fn run_pactl_owned(
        &self,
        args: &[String],
        failure_code: OriginalLoopbackErrorCode,
    ) -> Result<CommandResult, OriginalLoopbackError> {
        let result = self
            .runner
            .run("pactl", args)
            .map_err(|_| OriginalLoopbackError::new(failure_code))?;
        if result.is_success() {
            Ok(result)
        } else {
            Err(OriginalLoopbackError::new(failure_code))
        }
    }
}

fn reconcile_original_loopbacks_for_runner<R: CommandRunner>(
    original_loopbacks: &PulseOriginalLoopbacks<R>,
    speaker_translation_was_active: &mut bool,
    snapshot: &RuntimeSnapshot,
    force_speaker_reset: bool,
) -> Result<bool, OriginalLoopbackError> {
    let is_active = snapshot.speaker_translation_active();
    let should_recycle = (*speaker_translation_was_active && !is_active) || force_speaker_reset;
    if should_recycle {
        original_loopbacks.recycle_speaker(snapshot)?;
        *speaker_translation_was_active = is_active;
        Ok(true)
    } else {
        *speaker_translation_was_active = is_active;
        original_loopbacks.ensure(snapshot)?;
        Ok(false)
    }
}

fn speaker_original_route_active(snapshot: &RuntimeSnapshot) -> bool {
    snapshot.routes.as_ref().is_some_and(|routes| {
        routes.active_route.is_some() || !routes.conflicting_stream_ids.is_empty()
    })
}

fn original_loopback_requests(snapshot: &RuntimeSnapshot) -> Vec<OriginalLoopbackRequest> {
    let Some(devices) = snapshot.devices.as_ref() else {
        return Vec::new();
    };
    let effective_mix = snapshot.effective_audio_mix();

    let mut requests = Vec::new();
    if effective_mix.speaker_original_percent > 0
        && speaker_original_route_active(snapshot)
        && let Some(sink) = devices.sink.selected.as_ref()
    {
        requests.push(OriginalLoopbackRequest {
            media_name: SPEAKER_ORIGINAL_LOOPBACK,
            source: format!("{REMOTE_IN_SINK}.monitor"),
            source_target_object: REMOTE_IN_SINK.to_owned(),
            sink: sink.name.clone(),
        });
    }

    if effective_mix.microphone_original_percent > 0
        && let Some(source) = devices.source.selected.as_ref()
    {
        requests.push(OriginalLoopbackRequest {
            media_name: MICROPHONE_ORIGINAL_LOOPBACK,
            source: source.name.clone(),
            source_target_object: source.name.clone(),
            sink: MIC_OUT_SINK.to_owned(),
        });
    }

    requests
}

fn original_loopback_load_args(request: &OriginalLoopbackRequest) -> Vec<String> {
    // Keep the quantum PipeWire requested for 64 ms, without its extra delay
    // buffer, which can produce a full-scale transient when bypass resumes.
    let properties = format!(
        "'media.name={} translator.owner=true node.latency=1024/48000'",
        request.media_name
    );
    vec![
        "load-module".to_owned(),
        "module-loopback".to_owned(),
        format!("source={}", request.source),
        format!("sink={}", request.sink),
        "source_dont_move=true".to_owned(),
        "sink_dont_move=true".to_owned(),
        format!("source_output_properties={properties}"),
        format!("sink_input_properties={properties}"),
    ]
}

#[cfg(test)]
fn discover_original_loopbacks(
    sink_inputs: &[RawPulseStream],
    source_outputs: &[RawPulseStream],
) -> HashMap<String, DiscoveredOriginalLoopback> {
    discover_original_loopbacks_with_modules(sink_inputs, source_outputs, "")
}

fn discover_original_loopbacks_with_modules(
    sink_inputs: &[RawPulseStream],
    source_outputs: &[RawPulseStream],
    short_modules: &str,
) -> HashMap<String, DiscoveredOriginalLoopback> {
    let mut modules = HashMap::new();
    for input in sink_inputs {
        let Some(media_name) = original_media_name(&input.properties) else {
            continue;
        };
        let Some(module_id) = property(&input.properties, "pulse.module.id") else {
            continue;
        };
        let module = discovered_loopback_entry(&mut modules, module_id, media_name);
        module.sink_target_object = property(&input.properties, "target.object").map(str::to_owned);
    }

    for output in source_outputs {
        let Some(media_name) = original_media_name(&output.properties) else {
            continue;
        };
        let Some(module_id) = property(&output.properties, "pulse.module.id") else {
            continue;
        };
        let module = discovered_loopback_entry(&mut modules, module_id, media_name);
        module.source_target_object =
            property(&output.properties, "target.object").map(str::to_owned);
    }

    for line in short_modules.lines() {
        let mut fields = line.splitn(4, '\t');
        let Some(module_id) = fields.next().map(str::trim).filter(|id| !id.is_empty()) else {
            continue;
        };
        let Some(module_name) = fields.next() else {
            continue;
        };
        if module_name != "module-loopback" {
            continue;
        }
        let argument = fields.next().unwrap_or_default();
        if !argument.contains("translator.owner=true") {
            continue;
        }
        let media_name = if argument.contains(&format!("media.name={SPEAKER_ORIGINAL_LOOPBACK}")) {
            SPEAKER_ORIGINAL_LOOPBACK
        } else if argument.contains(&format!("media.name={MICROPHONE_ORIGINAL_LOOPBACK}")) {
            MICROPHONE_ORIGINAL_LOOPBACK
        } else {
            continue;
        };
        let _ = discovered_loopback_entry(&mut modules, module_id, media_name);
    }
    modules
}

fn discovered_loopback_entry<'a>(
    modules: &'a mut HashMap<String, DiscoveredOriginalLoopback>,
    module_id: &str,
    media_name: &'static str,
) -> &'a mut DiscoveredOriginalLoopback {
    modules
        .entry(module_id.to_owned())
        .or_insert_with(|| DiscoveredOriginalLoopback {
            media_name,
            source_target_object: None,
            sink_target_object: None,
        })
}

fn matching_original_loopbacks(
    discovered: &HashMap<String, DiscoveredOriginalLoopback>,
    request: &OriginalLoopbackRequest,
) -> Vec<String> {
    discovered
        .iter()
        .filter_map(|(module_id, loopback)| {
            (loopback.media_name == request.media_name
                && loopback.source_target_object.as_deref()
                    == Some(request.source_target_object.as_str())
                && loopback.sink_target_object.as_deref() == Some(request.sink.as_str()))
            .then_some(module_id.clone())
        })
        .collect()
}

fn original_media_name(properties: &HashMap<String, String>) -> Option<&'static str> {
    match property(properties, "media.name") {
        Some(SPEAKER_ORIGINAL_LOOPBACK) => Some(SPEAKER_ORIGINAL_LOOPBACK),
        Some(MICROPHONE_ORIGINAL_LOOPBACK) => Some(MICROPHONE_ORIGINAL_LOOPBACK),
        _ => None,
    }
}

fn property<'a>(properties: &'a HashMap<String, String>, key: &str) -> Option<&'a str> {
    properties.get(key).map(String::as_str)
}

#[derive(Debug, Parser)]
#[command(version, about = "Local full-duplex translation daemon")]
struct Arguments {
    #[arg(
        long,
        conflicts_with_all = ["audio_graph_cleanup", "watcher_state_smoke"]
    )]
    audio_graph_smoke: bool,

    #[arg(
        long,
        conflicts_with_all = ["audio_graph_smoke", "watcher_state_smoke"]
    )]
    audio_graph_cleanup: bool,

    #[arg(
        long,
        conflicts_with_all = ["audio_graph_smoke", "audio_graph_cleanup"]
    )]
    watcher_state_smoke: bool,

    #[arg(long, default_value = "127.0.0.1:47681")]
    listen: SocketAddr,
}

#[tokio::main]
async fn main() -> ExitCode {
    let arguments = Arguments::parse();
    if arguments.audio_graph_smoke {
        return run_audio_graph_smoke();
    }
    if arguments.audio_graph_cleanup {
        return run_audio_graph_cleanup();
    }
    if arguments.watcher_state_smoke {
        return run_watcher_state_smoke();
    }

    tracing_subscriber::fmt()
        .with_target(false)
        .without_time()
        .compact()
        .init();

    if validate_listen_address(arguments.listen).is_err() {
        tracing::error!(
            event = "daemon_start_failed",
            code = "non_loopback_listener"
        );
        return ExitCode::FAILURE;
    }
    let Some(runtime_parent) = std::env::var_os("XDG_RUNTIME_DIR") else {
        tracing::error!(
            event = "daemon_start_failed",
            code = "runtime_directory_unavailable"
        );
        return ExitCode::FAILURE;
    };
    let lease = match RuntimeLease::acquire(std::path::Path::new(&runtime_parent)) {
        Ok(lease) => lease,
        Err(error) => {
            tracing::error!(event = "daemon_start_failed", code = error.code().as_str());
            return ExitCode::FAILURE;
        }
    };
    let token_value = match std::fs::read_to_string(lease.token_path()) {
        Ok(value) => value,
        Err(_) => {
            tracing::error!(
                event = "daemon_start_failed",
                code = "control_token_unavailable"
            );
            return ExitCode::FAILURE;
        }
    };
    let token = match ControlToken::parse(&token_value) {
        Ok(token) => token,
        Err(error) => {
            tracing::error!(event = "daemon_start_failed", code = error.code().as_str());
            return ExitCode::FAILURE;
        }
    };
    let listener = match tokio::net::TcpListener::bind(arguments.listen).await {
        Ok(listener) => listener,
        Err(_) => {
            tracing::error!(event = "daemon_start_failed", code = "listen_failed");
            return ExitCode::FAILURE;
        }
    };
    let store = RuntimeStore::default();
    store.set_provider_ready(
        std::env::var("GEMINI_API_KEY").is_ok_and(|value| !value.trim().is_empty()),
    );
    store.set_voice_clone_available(
        std::env::var("VOICE_ID").is_ok_and(|value| !value.trim().is_empty()),
    );
    if let Some(state_parent) = user_state_parent() {
        match DebugCaptureStore::open(&state_parent, DebugCaptureLimits::default()) {
            Ok(capture_store) => store.configure_debug_capture(capture_store),
            Err(error) => tracing::error!(
                event = "debug_capture_initialization_failed",
                code = error.code().as_str()
            ),
        }
    } else {
        tracing::error!(
            event = "debug_capture_initialization_failed",
            code = "state_directory_unavailable"
        );
    }
    let local_tts_paths = resolve_local_tts_paths();
    let voice_clone_ref_store = local_tts_paths
        .voice_clone_dir
        .clone()
        .map(VoiceCloneReferenceStore::new);
    let local_ref_status = voice_clone_ref_store
        .as_ref()
        .map(VoiceCloneReferenceStore::inspect_status);
    let local_ref_info = local_ref_status.map(|(info, _)| info);
    let local_ref_error = local_ref_status.and_then(|(_, err)| err);
    store.set_local_voice_clone_runtimes_state(
        local_tts_paths.local_runtime_available(),
        local_tts_paths.local_pocket_runtime_available().await,
        local_ref_info.is_some_and(|info| info.present),
        local_ref_info.is_some_and(|info| info.deletable),
        local_ref_info.and_then(|info| info.duration_ms),
        local_ref_error.map(str::to_owned),
    );
    let audio_graph = default_journal_path()
        .ok()
        .map(|journal| PulseAudioGraph::new(SystemCommandRunner, journal));
    let (aec_capability, aec_graph) = initialize_headphone_aec();
    let device_watcher = build_device_watcher(aec_capability);
    let operation_gate = AudioOperationGate::new();
    let manual_routes = Arc::new(PulseManualRoutes {
        resources: LifecycleProtected::new(PulseResources {
            routing: build_routing_watcher(),
            devices: device_watcher,
            original_loopbacks: PulseOriginalLoopbacks::new(SystemCommandRunner),
            graph: audio_graph,
            aec_graph,
            speaker_translation_was_active: false,
        }),
        operation_gate: operation_gate.clone(),
    });
    manual_routes.initialize(&store);
    let audio_mix: Arc<dyn AudioMixController> = Arc::new(PulseAudioMixController::new());
    if let Err(error) = audio_mix.apply(store.snapshot().effective_audio_mix()) {
        tracing::warn!(event = "audio_mix_initial_apply_failed", code = error.code);
    }
    let duplex_config = build_duplex_config(lease.token_path(), &local_tts_paths);
    let voice_clone_controller = voice_clone_ref_store.map(|ref_store| {
        Arc::new(VoiceCloneReferenceManager::new(
            store.clone(),
            ref_store,
            operation_gate.clone(),
        )) as Arc<dyn VoiceCloneReferenceController>
    });
    let translation = duplex_config.clone().map(|config| {
        Arc::new(DuplexRuntimeHandle::with_runner_and_gate(
            Arc::new(ProcessDuplexRunner::with_store(config, store.clone())),
            operation_gate.clone(),
        ))
    });
    let round_trip = duplex_config.map(|config| {
        Arc::new(RoundTripRuntimeHandle::new(
            store.clone(),
            Arc::new(RoundTripProcessRunner::new(config)),
            operation_gate.clone(),
        ))
    });
    let mut video_server = None;
    let video_supervisor =
        VideoSupervisorConfig::from_runtime(lease.token_path()).and_then(|cfg| {
            match VideoFeedServer::bind(cfg.socket_path.clone(), token.clone(), store.clone()) {
                Ok(server) => {
                    video_server = Some(server);
                    Some(Arc::new(VideoProcessSupervisor::new(cfg, store.clone())))
                }
                Err(error) => {
                    tracing::warn!(event = "video_ipc_bind_failed", code = ?error.kind());
                    None
                }
            }
        });
    let router = build_router_with_controllers(
        store.clone(),
        token,
        ApiLimits::default(),
        ApiControllers {
            manual_routes: Some(manual_routes.clone()),
            audio_mix: Some(audio_mix.clone()),
            translation: translation
                .as_ref()
                .map(|controller| controller.clone() as Arc<dyn TranslationController>),
            round_trip: round_trip
                .as_ref()
                .map(|controller| controller.clone() as Arc<dyn RoundTripController>),
            video: video_supervisor
                .as_ref()
                .map(|controller| controller.clone() as Arc<dyn VideoController>),
            voice_clone: voice_clone_controller,
        },
    );
    tracing::info!(
        event = "daemon_started",
        listen_address = %arguments.listen,
        graph_available = matches!(
            store.snapshot().audio_graph.map(|state| state.health),
            Some(GraphHealth::Ready)
        ),
        device_state_available = store.snapshot().devices.is_some(),
        translation_controller_available = translation.is_some(),
        round_trip_controller_available = round_trip.is_some(),
        provider_schema_bytes = translator_ipc::PROVIDER_PROTO.len(),
        "translator daemon control plane is ready"
    );
    let watcher_task = tokio::spawn(watcher_loop(
        manual_routes.clone(),
        audio_mix.clone(),
        store.clone(),
    ));
    let debug_capture_watchdog = tokio::spawn(store.clone().run_debug_capture_watchdog());
    let (shutdown_sender, shutdown_receiver) = tokio::sync::oneshot::channel::<()>();
    let mut server_task = tokio::spawn(async move {
        axum::serve(listener, router)
            .with_graceful_shutdown(async {
                let _ = shutdown_receiver.await;
            })
            .await
    });

    shutdown_signal().await;
    operation_gate.begin_stopping();
    watcher_task.abort();
    let _ = watcher_task.await;
    debug_capture_watchdog.abort();
    let _ = debug_capture_watchdog.await;
    if matches!(
        store.snapshot().self_test.status.checkpoint,
        Some(
            translator_daemon::RoundTripCheckpoint::WaitingForSpeech
                | translator_daemon::RoundTripCheckpoint::EnglishFirstAudio
                | translator_daemon::RoundTripCheckpoint::VirtualPeerReinjecting
                | translator_daemon::RoundTripCheckpoint::RussianFirstAudio
        )
    ) && let Some(controller) = round_trip.as_ref()
        && let Err(error) = controller.stop()
    {
        tracing::error!(event = "round_trip_shutdown_failed", code = error.code);
    }
    if let Some(controller) = translation.as_ref()
        && controller.is_running()
        && let Err(error) = controller.stop()
    {
        tracing::error!(event = "translation_shutdown_failed", code = error.code);
    }
    store.set_translation_running(false);
    let _ = store.set_debug_capture_enabled(false);
    if let Some(supervisor) = video_supervisor.as_ref() {
        supervisor.stop_all();
    }
    if let Some(server) = video_server.take() {
        server.shutdown().await;
    }
    if let Err(error) = manual_routes.restore() {
        tracing::error!(event = "route_restore_failed", code = ?error.code);
    }
    store.shutdown_events();
    let _ = shutdown_sender.send(());
    let result =
        match tokio::time::timeout(std::time::Duration::from_secs(5), &mut server_task).await {
            Ok(Ok(result)) => result,
            Ok(Err(_)) => Err(std::io::Error::other("server task failed")),
            Err(_) => {
                server_task.abort();
                let _ = server_task.await;
                Err(std::io::Error::new(
                    std::io::ErrorKind::TimedOut,
                    "server drain timed out",
                ))
            }
        };
    manual_routes.cleanup_graph();
    drop(lease);
    if result.is_err() {
        tracing::error!(event = "daemon_stopped", code = "server_error");
        ExitCode::FAILURE
    } else {
        tracing::info!(event = "daemon_stopped", code = "graceful_shutdown");
        ExitCode::SUCCESS
    }
}

const POCKET_TTS_MODEL_CACHE_REL_PATH: &str = "hub/models--kyutai--pocket-tts/snapshots/db04f0e653473e5c7333c69686ac92b7460b0c1d/languages/english/model.safetensors";
const POCKET_TTS_TOKENIZER_CACHE_REL_PATH: &str = "hub/models--kyutai--pocket-tts-without-voice-cloning/snapshots/00eac05ed3d16bdc3f6b5d598874019c34a89214/languages/english/tokenizer.json";

struct LocalTtsPaths {
    tts_root: std::path::PathBuf,
    tts_python: std::path::PathBuf,
    voice_clone_dir: Option<std::path::PathBuf>,
    tts_cache_dir: Option<std::path::PathBuf>,
    pocket_tts_cache_dir: Option<std::path::PathBuf>,
}

impl LocalTtsPaths {
    fn local_runtime_available(&self) -> bool {
        self.voice_clone_dir.is_some()
            && self.tts_python.is_file()
            && self.tts_root.join("local_tts_worker.py").is_file()
    }

    async fn local_pocket_runtime_available(&self) -> bool {
        let Some(cache) = &self.pocket_tts_cache_dir else {
            return false;
        };
        if !self.local_runtime_available()
            || !cache.join(POCKET_TTS_MODEL_CACHE_REL_PATH).is_file()
            || !cache.join(POCKET_TTS_TOKENIZER_CACHE_REL_PATH).is_file()
        {
            return false;
        }
        // An older Qwen environment can share this cache but lack the Pocket worker dependencies.
        let mut probe = tokio::process::Command::new(&self.tts_python);
        probe.kill_on_drop(true).args(["-I", "-c",
            "from importlib.util import find_spec; import sys; sys.exit(not all(find_spec(m) for m in ('pocket_tts', 'num2words', 'torch')))"])
            .stdin(std::process::Stdio::null()).stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null());
        matches!(tokio::time::timeout(std::time::Duration::from_secs(3), probe.status()).await,
            Ok(Ok(status)) if status.success())
    }

    fn sidecar_env(&self) -> Vec<(std::ffi::OsString, std::ffi::OsString)> {
        let mut env = vec![
            (
                std::ffi::OsString::from("TRANSLATOR_TTS_ROOT"),
                self.tts_root.as_os_str().to_os_string(),
            ),
            (
                std::ffi::OsString::from("TRANSLATOR_TTS_PYTHON"),
                self.tts_python.as_os_str().to_os_string(),
            ),
        ];
        if let Some(dir) = &self.voice_clone_dir {
            env.push((
                std::ffi::OsString::from("TRANSLATOR_VOICE_CLONE_DIR"),
                dir.as_os_str().to_os_string(),
            ));
        }
        if let Some(dir) = &self.tts_cache_dir {
            env.push((
                std::ffi::OsString::from("TRANSLATOR_TTS_CACHE_DIR"),
                dir.as_os_str().to_os_string(),
            ));
        }
        if let Some(dir) = &self.pocket_tts_cache_dir {
            env.push((
                std::ffi::OsString::from("TRANSLATOR_POCKET_TTS_CACHE_DIR"),
                dir.as_os_str().to_os_string(),
            ));
        }
        env
    }
}

fn normalize_lexical_path(path: &std::path::Path) -> std::path::PathBuf {
    use std::path::Component;
    let mut out = std::path::PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn resolve_env_path_value(
    value: Option<std::ffi::OsString>,
    cwd: Option<&std::path::Path>,
) -> Option<std::path::PathBuf> {
    let path = value
        .filter(|raw| !raw.is_empty())
        .map(std::path::PathBuf::from)?;
    let joined = if path.is_absolute() {
        path
    } else {
        cwd.map(|base| base.join(&path)).unwrap_or(path)
    };
    Some(normalize_lexical_path(&joined))
}

fn non_empty_env_path(name: &str) -> Option<std::path::PathBuf> {
    let cwd = std::env::current_dir().ok();
    resolve_env_path_value(std::env::var_os(name), cwd.as_deref())
}

fn resolve_pocket_tts_cache_dir(
    env_override: Option<std::ffi::OsString>,
    cwd: Option<&std::path::Path>,
    state_parent: Option<&std::path::Path>,
) -> Option<std::path::PathBuf> {
    resolve_env_path_value(env_override, cwd)
        .or_else(|| state_parent.map(|parent| parent.join("translator").join("pocket-tts")))
}

fn resolve_local_tts_paths() -> LocalTtsPaths {
    let cwd = std::env::current_dir().ok();
    let tts_root = non_empty_env_path("TRANSLATOR_TTS_ROOT")
        .unwrap_or_else(|| std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tts"));
    let tts_python = non_empty_env_path("TRANSLATOR_TTS_PYTHON")
        .unwrap_or_else(|| tts_root.join(".venv/bin/python"));
    let state_parent = user_state_parent();
    let state_base = state_parent
        .as_ref()
        .map(|parent| parent.join("translator"));
    let voice_clone_dir = non_empty_env_path("TRANSLATOR_VOICE_CLONE_DIR").or_else(|| {
        state_base
            .as_ref()
            .map(|base| base.join(VOICE_CLONE_SUBDIR))
    });
    let tts_cache_dir = non_empty_env_path("TRANSLATOR_TTS_CACHE_DIR").or_else(|| {
        state_base
            .as_ref()
            .map(|base| base.join("qwen3-tts").join("hf_cache"))
    });
    let pocket_tts_cache_dir = resolve_pocket_tts_cache_dir(
        std::env::var_os("TRANSLATOR_POCKET_TTS_CACHE_DIR"),
        cwd.as_deref(),
        state_parent.as_deref(),
    );
    LocalTtsPaths {
        tts_root,
        tts_python,
        voice_clone_dir,
        tts_cache_dir,
        pocket_tts_cache_dir,
    }
}

fn build_duplex_config(
    token_path: &std::path::Path,
    local_tts_paths: &LocalTtsPaths,
) -> Option<ProcessDuplexConfig> {
    let sidecar_root = std::env::var_os("TRANSLATOR_SIDECAR_ROOT")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../sidecar"));
    let python = std::env::var_os("TRANSLATOR_PYTHON")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| sidecar_root.join(".venv/bin/python"));
    let socket_path = token_path
        .parent()?
        .join(translator_ipc::SIDECAR_SOCKET_NAME);
    match ProcessDuplexConfig::from_runtime(python, sidecar_root, socket_path) {
        Ok(config) => Some(config.with_sidecar_env(local_tts_paths.sidecar_env())),
        Err(error) => {
            tracing::error!(
                event = "duplex_controller_initialization_failed",
                code = ?error
            );
            None
        }
    }
}

fn build_device_watcher(aec_capability: AecCapability) -> PulseDeviceWatcher<SystemCommandRunner> {
    let mut device_watcher = PulseDeviceWatcher::new(SystemCommandRunner, aec_capability);
    if let Some(sink_name) = std::env::var_os("TRANSLATOR_HEADPHONE_SINK") {
        device_watcher = device_watcher.with_explicit_headphone_sink(sink_name.to_string_lossy());
    }
    device_watcher
}

fn build_routing_watcher() -> PulseRoutingWatcher<SystemCommandRunner> {
    match default_route_journal_path() {
        Ok(path) => PulseRoutingWatcher::new_with_route_journal(
            SystemCommandRunner,
            RoutingProfile::Production,
            path,
        ),
        Err(error) => {
            tracing::warn!(event = "route_journal_unavailable", code = ?error.code());
            PulseRoutingWatcher::new(SystemCommandRunner, RoutingProfile::Production)
        }
    }
}

fn initialize_headphone_aec() -> (AecCapability, Option<PulseAecGraph<SystemCommandRunner>>) {
    if std::env::var_os("TRANSLATOR_ENABLE_HEADPHONE_AEC").is_none() {
        tracing::info!(event = "headphone_aec_disabled", reason = "not_enabled");
        return (AecCapability::Unavailable, None);
    }
    if std::env::var_os("TRANSLATOR_DISABLE_HEADPHONE_AEC").is_some() {
        tracing::info!(event = "headphone_aec_disabled", reason = "disabled");
        return (AecCapability::Unavailable, None);
    }
    let mut probe = build_device_watcher(AecCapability::Unavailable);
    let state = match probe.reconcile(DeviceOverride::default()) {
        Ok(state) => state,
        Err(error) => {
            tracing::warn!(
                event = "headphone_aec_probe_failed",
                code = ?error.code()
            );
            return (AecCapability::Unavailable, None);
        }
    };
    if state.acoustic.mode != OutputMode::Headphones {
        return (AecCapability::Unavailable, None);
    }
    let Some(source) = state
        .source
        .selected
        .as_ref()
        .map(|source| source.name.clone())
    else {
        return (AecCapability::Unavailable, None);
    };
    let Some(sink) = state.sink.selected.as_ref().map(|sink| sink.name.clone()) else {
        return (AecCapability::Unavailable, None);
    };
    let generation = format!("translator-headphone-aec-{}", uuid::Uuid::new_v4());
    let mut graph = match PulseAecGraph::new(
        SystemCommandRunner,
        AecPhysicalPair::new(source.clone(), sink.clone()),
        generation,
    ) {
        Ok(graph) => graph,
        Err(error) => {
            tracing::warn!(event = "headphone_aec_configuration_failed", code = ?error.code());
            return (AecCapability::Unavailable, None);
        }
    };
    match graph.load_owned() {
        Ok(_) => {
            tracing::info!(
                event = "headphone_aec_ready",
                source_name = %source,
                sink_name = %sink
            );
            (
                AecCapability::ValidatedFor {
                    source_name: source,
                    sink_name: sink,
                },
                Some(graph),
            )
        }
        Err(error) => {
            tracing::warn!(event = "headphone_aec_load_failed", code = ?error.code());
            (AecCapability::Unavailable, None)
        }
    }
}

async fn shutdown_signal() {
    let mut terminate = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        .expect("SIGTERM handler installation failed");
    tokio::select! {
        _ = tokio::signal::ctrl_c() => {}
        _ = terminate.recv() => {}
    }
}

async fn watcher_loop(
    controller: Arc<PulseManualRoutes>,
    audio_mix: Arc<dyn AudioMixController>,
    store: RuntimeStore,
) {
    let mut interval = tokio::time::interval(std::time::Duration::from_secs(2));
    interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    loop {
        interval.tick().await;
        let controller = controller.clone();
        let audio_mix = audio_mix.clone();
        let refresh_store = store.clone();
        if tokio::task::spawn_blocking(move || {
            controller.refresh(&refresh_store);
            let volumes = refresh_store.snapshot().effective_audio_mix();
            if let Err(error) = audio_mix.apply(volumes) {
                tracing::warn!(event = "audio_mix_watchdog_apply_failed", code = error.code);
            }
        })
        .await
        .is_err()
        {
            tracing::error!(event = "watcher_task_failed", code = "join_failed");
        }
    }
}

fn resolve_user_state_parent(
    xdg_state_home: Option<std::ffi::OsString>,
    home: Option<std::ffi::OsString>,
) -> Option<std::path::PathBuf> {
    xdg_state_home
        .filter(|raw| !raw.is_empty())
        .map(std::path::PathBuf::from)
        .or_else(|| {
            home.filter(|raw| !raw.is_empty())
                .map(std::path::PathBuf::from)
                .map(|home| home.join(".local/state"))
        })
}

fn user_state_parent() -> Option<std::path::PathBuf> {
    resolve_user_state_parent(std::env::var_os("XDG_STATE_HOME"), std::env::var_os("HOME"))
}

fn run_audio_graph_smoke() -> ExitCode {
    let journal_path = match default_journal_path() {
        Ok(path) => path,
        Err(error) => return print_graph_error(&error),
    };
    let mut graph = PulseAudioGraph::new(SystemCommandRunner, journal_path);
    match graph.ensure_endpoints() {
        Ok(state) => print_json(&state),
        Err(error) => print_graph_error(&error),
    }
}

#[derive(Debug)]
enum AudioGraphCleanupError {
    Graph(translator_audio::AudioGraphError),
    Loopbacks {
        code: OriginalLoopbackErrorCode,
        unloaded_module_ids: Vec<u32>,
    },
}

fn cleanup_audio_graph_and_loopbacks<R: CommandRunner>(
    loopbacks: &PulseOriginalLoopbacks<R>,
    graph: &mut impl AudioGraph,
) -> Result<Vec<u32>, AudioGraphCleanupError> {
    let loopback_result = loopbacks.cleanup_all();
    let graph_result = graph.cleanup_owned();
    let mut module_ids = graph_result.map_err(AudioGraphCleanupError::Graph)?;
    match loopback_result {
        Ok(loopback_ids) => {
            module_ids.extend(
                loopback_ids
                    .into_iter()
                    .filter_map(|id| id.parse::<u32>().ok()),
            );
            Ok(module_ids)
        }
        Err((loopback_ids, error)) => {
            module_ids.extend(
                loopback_ids
                    .into_iter()
                    .filter_map(|id| id.parse::<u32>().ok()),
            );
            Err(AudioGraphCleanupError::Loopbacks {
                code: error.code(),
                unloaded_module_ids: module_ids,
            })
        }
    }
}

fn run_audio_graph_cleanup() -> ExitCode {
    let journal_path = match default_journal_path() {
        Ok(path) => path,
        Err(error) => return print_graph_error(&error),
    };
    let loopbacks = PulseOriginalLoopbacks::new(SystemCommandRunner);
    let mut graph = PulseAudioGraph::new(SystemCommandRunner, journal_path);
    match cleanup_audio_graph_and_loopbacks(&loopbacks, &mut graph) {
        Ok(module_ids) => print_json(&serde_json::json!({
            "unloaded_module_ids": module_ids
        })),
        Err(AudioGraphCleanupError::Graph(error)) => print_graph_error(&error),
        Err(AudioGraphCleanupError::Loopbacks {
            code,
            unloaded_module_ids,
        }) => print_json_failure(&serde_json::json!({
            "code": code.as_str(),
            "unloaded_module_ids": unloaded_module_ids,
        })),
    }
}

fn run_watcher_state_smoke() -> ExitCode {
    let routing =
        match PulseRoutingWatcher::new(SystemCommandRunner, RoutingProfile::Production).inspect() {
            Ok(state) => state,
            Err(error) => return print_json_failure(error.safe_status()),
        };
    let mut devices = PulseDeviceWatcher::new(SystemCommandRunner, AecCapability::Unavailable);
    let devices = match devices.reconcile(DeviceOverride::default()) {
        Ok(state) => state,
        Err(error) => return print_json_failure(error.safe_status()),
    };
    print_json(&serde_json::json!({
        "routing": routing,
        "devices": devices,
    }))
}

fn print_graph_error(error: &translator_audio::AudioGraphError) -> ExitCode {
    let state = AudioGraphState::failed(error);
    let _ = serde_json::to_writer(std::io::stdout().lock(), &state);
    println!();
    ExitCode::FAILURE
}

fn print_json_failure<T: serde::Serialize>(value: &T) -> ExitCode {
    let _ = print_json(value);
    ExitCode::FAILURE
}

fn print_json<T: serde::Serialize>(value: &T) -> ExitCode {
    if serde_json::to_writer(std::io::stdout().lock(), value).is_err() {
        return ExitCode::FAILURE;
    }
    println!();
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::collections::HashMap;
    use std::sync::{Arc, mpsc};
    use std::time::{Duration, Instant};

    use super::{
        AudioGraphCleanupError, DiscoveredOriginalLoopback, LifecycleProtected,
        MICROPHONE_ORIGINAL_LOOPBACK, ManualRouteAdmission, OriginalLoopbackErrorCode,
        OriginalLoopbackRequest, PulseOriginalLoopbacks, RawPulseStream, SPEAKER_ORIGINAL_LOOPBACK,
        cleanup_audio_graph_and_loopbacks, discover_original_loopbacks,
        discover_original_loopbacks_with_modules, maintain_audio_graph, manual_route_admission,
        matching_original_loopbacks, original_loopback_load_args, original_loopback_requests,
        reconcile_original_loopbacks_for_runner,
    };
    use translator_audio::{
        AcousticSafety, AecCapability, AllowedApplication, AudioEndpointState, AudioGraph,
        AudioGraphError, AudioGraphState, CommandResult, CommandRunError, CommandRunner,
        DeviceHealth, DeviceSelectionState, DeviceState, EndpointRole, GraphHealth, IncomingRoute,
        MIC_OUT_SINK, OutputMode, PhysicalDevice, REMOTE_IN_SINK, RouteMethod, RouteResolution,
        RoutingState,
    };
    use translator_daemon::{AudioMixState, AudioOperationState, RuntimeSnapshot};
    use uuid::Uuid;

    #[test]
    fn shutdown_waits_for_active_refresh_and_rejects_late_refresh() {
        let resources = Arc::new(LifecycleProtected::new(Vec::new()));
        let (refresh_started_tx, refresh_started_rx) = mpsc::channel();
        let (release_refresh_tx, release_refresh_rx) = mpsc::channel();

        let refresh_resources = Arc::clone(&resources);
        let refresh = std::thread::spawn(move || {
            refresh_resources.with_active(|operations| {
                refresh_started_tx.send(()).unwrap();
                release_refresh_rx.recv().unwrap();
                operations.push("refresh");
            })
        });
        refresh_started_rx
            .recv_timeout(Duration::from_secs(1))
            .unwrap();

        let shutdown_resources = Arc::clone(&resources);
        let shutdown = std::thread::spawn(move || {
            shutdown_resources.stop_with(|operations| {
                operations.push("restore");
                operations.clone()
            })
        });
        let deadline = Instant::now() + Duration::from_secs(1);
        while !resources.is_stopping() && Instant::now() < deadline {
            std::thread::yield_now();
        }
        assert!(resources.is_stopping(), "shutdown did not mark stopping");

        assert!(
            resources
                .with_active(|operations| operations.push("late_refresh"))
                .is_none()
        );
        release_refresh_tx.send(()).unwrap();

        assert!(refresh.join().unwrap().is_some());
        assert_eq!(shutdown.join().unwrap(), ["refresh", "restore"]);
    }

    #[test]
    fn manual_route_admission_shares_production_but_rejects_self_test_and_stopping() {
        assert_eq!(
            manual_route_admission(AudioOperationState::Idle)
                .map_err(|error| error.code)
                .unwrap(),
            ManualRouteAdmission::AcquireExclusive
        );
        assert_eq!(
            manual_route_admission(AudioOperationState::Production)
                .map_err(|error| error.code)
                .unwrap(),
            ManualRouteAdmission::ShareProduction
        );
        assert!(
            manual_route_admission(AudioOperationState::HumanRoundTrip {
                session_id: Uuid::new_v4()
            })
            .is_err()
        );
        assert!(manual_route_admission(AudioOperationState::Stopping).is_err());
    }

    fn active_routing_state() -> RoutingState {
        RoutingState {
            candidates: Vec::new(),
            source_outputs: Vec::new(),
            conflicting_stream_ids: Vec::new(),
            active_route: Some(IncomingRoute {
                stream_id: 77,
                application: AllowedApplication::Chrome,
                stable_app_key: "chrome:google-chrome".to_owned(),
                original_sink_id: 2,
                original_sink_name: "alsa_output.headphones".to_owned(),
                target_sink_name: REMOTE_IN_SINK.to_owned(),
                route_method: RouteMethod::PulseMove,
                pipewire_node_name: None,
            }),
            resolution: RouteResolution::Routed,
        }
    }

    #[test]
    fn original_loopback_requests_follow_original_mix_and_devices() {
        let mut snapshot = RuntimeSnapshot {
            translation_running: true,
            audio_mix: AudioMixState {
                microphone_original_percent: 74,
                microphone_translation_percent: 100,
                speaker_original_percent: 76,
                speaker_translation_percent: 100,
            },
            devices: Some(selected_devices()),
            routes: Some(active_routing_state()),
            ..RuntimeSnapshot::default()
        };
        snapshot.directions[0].enabled = true;
        snapshot.directions[1].enabled = true;

        assert_eq!(
            original_loopback_requests(&snapshot),
            [
                OriginalLoopbackRequest {
                    media_name: SPEAKER_ORIGINAL_LOOPBACK,
                    source: format!("{REMOTE_IN_SINK}.monitor"),
                    source_target_object: REMOTE_IN_SINK.to_owned(),
                    sink: "alsa_output.headphones".to_owned(),
                },
                OriginalLoopbackRequest {
                    media_name: MICROPHONE_ORIGINAL_LOOPBACK,
                    source: "alsa_input.microphone".to_owned(),
                    source_target_object: "alsa_input.microphone".to_owned(),
                    sink: MIC_OUT_SINK.to_owned(),
                },
            ]
        );

        let stopped = RuntimeSnapshot {
            translation_running: false,
            ..snapshot.clone()
        };
        assert_eq!(
            original_loopback_requests(&stopped),
            original_loopback_requests(&snapshot)
        );

        let muted_originals = RuntimeSnapshot {
            audio_mix: AudioMixState {
                microphone_original_percent: 0,
                speaker_original_percent: 0,
                ..snapshot.audio_mix
            },
            ..snapshot.clone()
        };
        assert!(original_loopback_requests(&muted_originals).is_empty());

        let mut mic_disabled_speaker_muted = muted_originals.clone();
        mic_disabled_speaker_muted.directions[0].enabled = false;
        assert_eq!(
            original_loopback_requests(&mic_disabled_speaker_muted),
            [OriginalLoopbackRequest {
                media_name: MICROPHONE_ORIGINAL_LOOPBACK,
                source: "alsa_input.microphone".to_owned(),
                source_target_object: "alsa_input.microphone".to_owned(),
                sink: MIC_OUT_SINK.to_owned(),
            }]
        );

        let stopped_muted = RuntimeSnapshot {
            translation_running: false,
            ..muted_originals
        };
        assert_eq!(
            original_loopback_requests(&stopped_muted),
            [
                OriginalLoopbackRequest {
                    media_name: SPEAKER_ORIGINAL_LOOPBACK,
                    source: format!("{REMOTE_IN_SINK}.monitor"),
                    source_target_object: REMOTE_IN_SINK.to_owned(),
                    sink: "alsa_output.headphones".to_owned(),
                },
                OriginalLoopbackRequest {
                    media_name: MICROPHONE_ORIGINAL_LOOPBACK,
                    source: "alsa_input.microphone".to_owned(),
                    source_target_object: "alsa_input.microphone".to_owned(),
                    sink: MIC_OUT_SINK.to_owned(),
                },
            ]
        );
    }

    #[test]
    fn speaker_original_loopback_is_omitted_when_no_incoming_route_is_active() {
        let snapshot = RuntimeSnapshot {
            translation_running: false,
            devices: Some(selected_devices()),
            routes: Some(translator_audio::RoutingState {
                candidates: Vec::new(),
                source_outputs: Vec::new(),
                conflicting_stream_ids: Vec::new(),
                active_route: None,
                resolution: translator_audio::RouteResolution::NoCandidate,
            }),
            ..RuntimeSnapshot::default()
        };

        let requests = original_loopback_requests(&snapshot);
        assert!(
            !requests
                .iter()
                .any(|request| request.media_name == SPEAKER_ORIGINAL_LOOPBACK),
            "idle daemon without an active incoming route must not keep speaker loopback attached to headphones"
        );
        assert!(
            !original_loopback_requests(&RuntimeSnapshot {
                routes: None,
                ..snapshot
            })
            .iter()
            .any(|request| request.media_name == SPEAKER_ORIGINAL_LOOPBACK),
            "unknown route state must not attach speaker loopback to headphones"
        );
    }

    #[test]
    fn orphaned_streamless_loopback_modules_are_discovered_and_recycled_cleanly() {
        let modules = "\
536870917\tmodule-loopback\tsource=translator_remote_in.monitor sink=alsa_output.headphones source_output_properties=media.name=loopback-speaker-original translator.owner=true sink_input_properties=media.name=loopback-speaker-original translator.owner=true\t
536870999\tmodule-loopback\tsource=other sink=other\t
";
        let discovered = discover_original_loopbacks_with_modules(&[], &[], modules);
        assert_eq!(
            discovered.get("536870917"),
            Some(&DiscoveredOriginalLoopback {
                media_name: SPEAKER_ORIGINAL_LOOPBACK,
                source_target_object: None,
                sink_target_object: None,
            })
        );
        assert!(!discovered.contains_key("536870999"));

        struct RecordingRunner {
            calls: std::sync::Mutex<Vec<Vec<String>>>,
            unloaded: std::sync::Mutex<bool>,
        }
        impl CommandRunner for RecordingRunner {
            fn run(
                &self,
                _program: &str,
                args: &[String],
            ) -> Result<CommandResult, CommandRunError> {
                self.calls.lock().unwrap().push(args.to_vec());
                let is_unloaded = *self.unloaded.lock().unwrap();
                match args
                    .iter()
                    .map(String::as_str)
                    .collect::<Vec<_>>()
                    .as_slice()
                {
                    ["--format=json", "list", "sink-inputs"] => {
                        let body = if is_unloaded {
                            "[]".to_owned()
                        } else {
                            serde_json::json!([{
                                "properties": {
                                    "media.name": SPEAKER_ORIGINAL_LOOPBACK,
                                    "pulse.module.id": "536870917",
                                    "target.object": "alsa_output.headphones"
                                }
                            }])
                            .to_string()
                        };
                        Ok(CommandResult::success(body.into_bytes()))
                    }
                    ["--format=json", "list", "source-outputs"] => {
                        let body = if is_unloaded {
                            "[]".to_owned()
                        } else {
                            serde_json::json!([{
                                "properties": {
                                    "media.name": SPEAKER_ORIGINAL_LOOPBACK,
                                    "pulse.module.id": "536870917",
                                    "target.object": REMOTE_IN_SINK
                                }
                            }])
                            .to_string()
                        };
                        Ok(CommandResult::success(body.into_bytes()))
                    }
                    ["list", "short", "modules"] => {
                        let text = if is_unloaded {
                            ""
                        } else {
                            "536870917\tmodule-loopback\tmedia.name=loopback-speaker-original translator.owner=true\n"
                        };
                        Ok(CommandResult::success(text.as_bytes().to_vec()))
                    }
                    ["unload-module", "536870917"] => {
                        *self.unloaded.lock().unwrap() = true;
                        Ok(CommandResult::success(Vec::new()))
                    }
                    ["load-module", "module-loopback", ..] => {
                        Ok(CommandResult::success(b"536870918\n".to_vec()))
                    }
                    _ => Err(CommandRunError::SpawnFailed),
                }
            }
        }

        // 1. Recycle while routed: unloads stale speaker loopback and reloads a fresh one.
        let routed_runner = RecordingRunner {
            calls: std::sync::Mutex::new(Vec::new()),
            unloaded: std::sync::Mutex::new(false),
        };
        let loopbacks = PulseOriginalLoopbacks::new(routed_runner);
        let routed_snapshot = RuntimeSnapshot {
            translation_running: false,
            devices: Some(selected_devices()),
            routes: Some(active_routing_state()),
            ..RuntimeSnapshot::default()
        };
        loopbacks.recycle_speaker(&routed_snapshot).unwrap();
        let calls = loopbacks.runner.calls.lock().unwrap();
        assert!(
            calls
                .iter()
                .any(|args| args == &["unload-module", "536870917"])
        );
        assert!(calls.iter().any(|args| {
            args.first().map(String::as_str) == Some("load-module")
                && args
                    .iter()
                    .any(|arg| arg.contains(SPEAKER_ORIGINAL_LOOPBACK))
        }));
        drop(calls);

        // 2. Recycle while idle (no active route): unloads speaker loopback and does NOT reload it.
        let idle_runner = RecordingRunner {
            calls: std::sync::Mutex::new(Vec::new()),
            unloaded: std::sync::Mutex::new(false),
        };
        let idle_loopbacks = PulseOriginalLoopbacks::new(idle_runner);
        let idle_snapshot = RuntimeSnapshot {
            translation_running: false,
            devices: Some(selected_devices()),
            routes: Some(RoutingState {
                candidates: Vec::new(),
                source_outputs: Vec::new(),
                conflicting_stream_ids: Vec::new(),
                active_route: None,
                resolution: RouteResolution::NoCandidate,
            }),
            ..RuntimeSnapshot::default()
        };
        idle_loopbacks.recycle_speaker(&idle_snapshot).unwrap();
        let idle_calls = idle_loopbacks.runner.calls.lock().unwrap();
        assert!(
            idle_calls
                .iter()
                .any(|args| args == &["unload-module", "536870917"])
        );
        assert!(
            !idle_calls.iter().any(|args| {
                args.first().map(String::as_str) == Some("load-module")
                    && args
                        .iter()
                        .any(|arg| arg.contains(SPEAKER_ORIGINAL_LOOPBACK))
            }),
            "recycling when idle must never reload speaker loopback"
        );
    }

    #[test]
    fn speaker_loopback_recycle_deduplicates_after_stop_and_retries_on_transient_failure() {
        struct ToggleRunner {
            calls: std::sync::Mutex<Vec<Vec<String>>>,
            fail_unload_once: std::sync::Mutex<bool>,
        }

        impl CommandRunner for ToggleRunner {
            fn run(
                &self,
                _program: &str,
                args: &[String],
            ) -> Result<CommandResult, CommandRunError> {
                self.calls.lock().unwrap().push(args.to_vec());
                match args.iter().map(String::as_str).collect::<Vec<_>>().as_slice() {
                    ["--format=json", "list", "sink-inputs"] => Ok(CommandResult::success(
                        serde_json::json!([{
                            "properties": {
                                "media.name": SPEAKER_ORIGINAL_LOOPBACK,
                                "pulse.module.id": "536870917",
                                "target.object": "alsa_output.headphones"
                            }
                        }])
                        .to_string()
                        .into_bytes(),
                    )),
                    ["--format=json", "list", "source-outputs"] => Ok(CommandResult::success(
                        serde_json::json!([{
                            "properties": {
                                "media.name": SPEAKER_ORIGINAL_LOOPBACK,
                                "pulse.module.id": "536870917",
                                "target.object": REMOTE_IN_SINK
                            }
                        }])
                        .to_string()
                        .into_bytes(),
                    )),
                    ["list", "short", "modules"] => Ok(CommandResult::success(
                        b"536870917\tmodule-loopback\tmedia.name=loopback-speaker-original translator.owner=true\n"
                            .to_vec(),
                    )),
                    ["unload-module", "536870917"] => {
                        let mut fail_once = self.fail_unload_once.lock().unwrap();
                        if *fail_once {
                            *fail_once = false;
                            return Ok(CommandResult::failure(Vec::new(), b"busy".to_vec()));
                        }
                        Ok(CommandResult::success(Vec::new()))
                    }
                    ["load-module", "module-loopback", ..] => {
                        Ok(CommandResult::success(b"536870918\n".to_vec()))
                    }
                    _ => Err(CommandRunError::SpawnFailed),
                }
            }
        }

        let runner = ToggleRunner {
            calls: std::sync::Mutex::new(Vec::new()),
            fail_unload_once: std::sync::Mutex::new(false),
        };
        let loopbacks = PulseOriginalLoopbacks::new(runner);
        let active_snapshot = RuntimeSnapshot {
            translation_running: true,
            devices: Some(selected_devices()),
            routes: Some(active_routing_state()),
            ..RuntimeSnapshot::default()
        };
        let stopped_snapshot = RuntimeSnapshot {
            translation_running: false,
            ..active_snapshot.clone()
        };

        let mut was_active = false;
        // 1. Active speaker arms tracker without recycling.
        assert!(
            !reconcile_original_loopbacks_for_runner(
                &loopbacks,
                &mut was_active,
                &active_snapshot,
                false,
            )
            .unwrap()
        );
        assert!(was_active);

        // 2. Explicit stop recycles once and disarms tracker.
        loopbacks.runner.calls.lock().unwrap().clear();
        assert!(
            reconcile_original_loopbacks_for_runner(
                &loopbacks,
                &mut was_active,
                &stopped_snapshot,
                true,
            )
            .unwrap()
        );
        assert!(!was_active);
        assert_eq!(
            loopbacks
                .runner
                .calls
                .lock()
                .unwrap()
                .iter()
                .filter(|args| args.first().map(String::as_str) == Some("unload-module"))
                .count(),
            1
        );

        // 3. Subsequent watcher tick must NOT recycle a second time.
        loopbacks.runner.calls.lock().unwrap().clear();
        assert!(
            !reconcile_original_loopbacks_for_runner(
                &loopbacks,
                &mut was_active,
                &stopped_snapshot,
                false,
            )
            .unwrap()
        );
        assert_eq!(
            loopbacks
                .runner
                .calls
                .lock()
                .unwrap()
                .iter()
                .filter(|args| args.first().map(String::as_str) == Some("unload-module"))
                .count(),
            0,
            "watcher tick after explicit stop must not recycle speaker loopback twice"
        );

        // 4. Re-arm and simulate background stop with transient unload failure:
        //    must keep was_active=true so the next tick retries and succeeds.
        assert!(
            !reconcile_original_loopbacks_for_runner(
                &loopbacks,
                &mut was_active,
                &active_snapshot,
                false,
            )
            .unwrap()
        );
        assert!(was_active);
        *loopbacks.runner.fail_unload_once.lock().unwrap() = true;
        let err = reconcile_original_loopbacks_for_runner(
            &loopbacks,
            &mut was_active,
            &stopped_snapshot,
            false,
        )
        .unwrap_err();
        assert_eq!(err.code(), OriginalLoopbackErrorCode::Cleanup);
        assert!(
            was_active,
            "failed recycle must stay armed so watcher retries on next tick"
        );
        assert!(
            reconcile_original_loopbacks_for_runner(
                &loopbacks,
                &mut was_active,
                &stopped_snapshot,
                false,
            )
            .unwrap()
        );
        assert!(!was_active);
    }

    #[test]
    fn cleanup_audio_graph_and_loopbacks_unloads_all_best_effort_and_surfaces_loopback_error() {
        struct PartialCleanupRunner {
            fail_discovery: bool,
            attempted_unloads: std::sync::Mutex<Vec<String>>,
        }

        impl CommandRunner for PartialCleanupRunner {
            fn run(
                &self,
                _program: &str,
                args: &[String],
            ) -> Result<CommandResult, CommandRunError> {
                if self.fail_discovery {
                    return Ok(CommandResult::failure(Vec::new(), b"denied".to_vec()));
                }
                match args.iter().map(String::as_str).collect::<Vec<_>>().as_slice() {
                    ["--format=json", "list", "sink-inputs"]
                    | ["--format=json", "list", "source-outputs"] => {
                        Ok(CommandResult::success(b"[]".to_vec()))
                    }
                    ["list", "short", "modules"] => Ok(CommandResult::success(
                        b"10\tmodule-loopback\tmedia.name=loopback-speaker-original translator.owner=true\n11\tmodule-loopback\tmedia.name=loopback-microphone-original translator.owner=true\n"
                            .to_vec(),
                    )),
                    ["unload-module", module_id] => {
                        self.attempted_unloads
                            .lock()
                            .unwrap()
                            .push((*module_id).to_owned());
                        if *module_id == "10" {
                            Ok(CommandResult::failure(
                                Vec::new(),
                                b"no such module".to_vec(),
                            ))
                        } else {
                            Ok(CommandResult::success(Vec::new()))
                        }
                    }
                    _ => Err(CommandRunError::SpawnFailed),
                }
            }
        }

        struct CleanupGraph {
            cleaned: Vec<u32>,
            cleanup_calls: usize,
        }

        impl AudioGraph for CleanupGraph {
            fn ensure_endpoints(&mut self) -> Result<AudioGraphState, AudioGraphError> {
                unreachable!()
            }

            fn inspect(&self) -> Result<AudioGraphState, AudioGraphError> {
                unreachable!()
            }

            fn cleanup_owned(&mut self) -> Result<Vec<u32>, AudioGraphError> {
                self.cleanup_calls += 1;
                Ok(self.cleaned.clone())
            }
        }

        // 1. Failing unload on module 10 still attempts and unloads module 11 AND runs graph cleanup.
        let loopbacks = PulseOriginalLoopbacks::new(PartialCleanupRunner {
            fail_discovery: false,
            attempted_unloads: std::sync::Mutex::new(Vec::new()),
        });
        let mut graph = CleanupGraph {
            cleaned: vec![101],
            cleanup_calls: 0,
        };
        let err = cleanup_audio_graph_and_loopbacks(&loopbacks, &mut graph).unwrap_err();
        assert_eq!(graph.cleanup_calls, 1);
        assert_eq!(
            *loopbacks.runner.attempted_unloads.lock().unwrap(),
            vec!["10".to_owned(), "11".to_owned()]
        );
        match err {
            AudioGraphCleanupError::Loopbacks {
                code,
                unloaded_module_ids,
            } => {
                assert_eq!(code, OriginalLoopbackErrorCode::Cleanup);
                assert_eq!(unloaded_module_ids, vec![101, 11]);
            }
            other => panic!("expected loopback cleanup error, got {other:?}"),
        }

        // 2. Failing loopback discovery still runs graph cleanup and does NOT silently succeed.
        let failing_loopbacks = PulseOriginalLoopbacks::new(PartialCleanupRunner {
            fail_discovery: true,
            attempted_unloads: std::sync::Mutex::new(Vec::new()),
        });
        let mut empty_graph = CleanupGraph {
            cleaned: Vec::new(),
            cleanup_calls: 0,
        };
        let err =
            cleanup_audio_graph_and_loopbacks(&failing_loopbacks, &mut empty_graph).unwrap_err();
        assert_eq!(empty_graph.cleanup_calls, 1);
        match err {
            AudioGraphCleanupError::Loopbacks {
                code,
                unloaded_module_ids,
            } => {
                assert_eq!(code, OriginalLoopbackErrorCode::Discovery);
                assert!(unloaded_module_ids.is_empty());
            }
            other => panic!("expected loopback discovery error, got {other:?}"),
        }
    }

    #[test]
    fn stopped_or_disabled_channel_uses_full_original_bypass_without_mutating_snapshot() {
        let mut snapshot = RuntimeSnapshot {
            translation_running: false,
            audio_mix: AudioMixState {
                microphone_original_percent: 0,
                microphone_translation_percent: 100,
                speaker_original_percent: 70,
                speaker_translation_percent: 90,
            },
            ..RuntimeSnapshot::default()
        };

        assert_eq!(
            snapshot.effective_audio_mix(),
            AudioMixState {
                microphone_original_percent: 100,
                microphone_translation_percent: 0,
                speaker_original_percent: 100,
                speaker_translation_percent: 0,
            }
        );
        assert_eq!(snapshot.audio_mix.microphone_original_percent, 0);
        assert_eq!(snapshot.audio_mix.speaker_original_percent, 70);

        snapshot.translation_running = true;
        // Default: mic disabled (forced 100/0), speaker enabled (uses sliders 70/90)
        assert_eq!(
            snapshot.effective_audio_mix(),
            AudioMixState {
                microphone_original_percent: 100,
                microphone_translation_percent: 0,
                speaker_original_percent: 70,
                speaker_translation_percent: 90,
            }
        );

        snapshot.directions[0].enabled = true;
        snapshot.directions[1].enabled = false;
        assert_eq!(
            snapshot.effective_audio_mix(),
            AudioMixState {
                microphone_original_percent: 0,
                microphone_translation_percent: 100,
                speaker_original_percent: 100,
                speaker_translation_percent: 0,
            }
        );

        snapshot.directions[1].enabled = true;
        assert_eq!(snapshot.effective_audio_mix(), snapshot.audio_mix);
        assert_eq!(snapshot.audio_mix.microphone_original_percent, 0);
        assert_eq!(snapshot.audio_mix.speaker_original_percent, 70);
    }

    #[test]
    fn original_loopback_load_args_are_discoverable_by_audio_mix() {
        let request = OriginalLoopbackRequest {
            media_name: SPEAKER_ORIGINAL_LOOPBACK,
            source: format!("{REMOTE_IN_SINK}.monitor"),
            source_target_object: REMOTE_IN_SINK.to_owned(),
            sink: "alsa_output.headphones".to_owned(),
        };

        let args = original_loopback_load_args(&request);

        assert_eq!(args[0], "load-module");
        assert_eq!(args[1], "module-loopback");
        assert!(args.contains(&format!("source={REMOTE_IN_SINK}.monitor")));
        assert!(args.contains(&"sink=alsa_output.headphones".to_owned()));
        for media_name in [SPEAKER_ORIGINAL_LOOPBACK, MICROPHONE_ORIGINAL_LOOPBACK] {
            let args = original_loopback_load_args(&OriginalLoopbackRequest {
                media_name,
                ..request.clone()
            });
            assert!(!args.iter().any(|arg| arg.starts_with("latency_msec=")));
            for key in ["source_output_properties", "sink_input_properties"] {
                assert!(args.contains(&format!(
                    "{key}='media.name={media_name} translator.owner=true node.latency=1024/48000'"
                )));
            }
        }
    }

    #[test]
    fn original_loopback_discovery_matches_sink_and_source_targets_by_module() {
        let sink_inputs = [raw_stream(
            SPEAKER_ORIGINAL_LOOPBACK,
            "42",
            "alsa_output.headphones",
        )];
        let source_outputs = [raw_stream(SPEAKER_ORIGINAL_LOOPBACK, "42", REMOTE_IN_SINK)];
        let request = OriginalLoopbackRequest {
            media_name: SPEAKER_ORIGINAL_LOOPBACK,
            source: format!("{REMOTE_IN_SINK}.monitor"),
            source_target_object: REMOTE_IN_SINK.to_owned(),
            sink: "alsa_output.headphones".to_owned(),
        };

        let discovered = discover_original_loopbacks(&sink_inputs, &source_outputs);

        assert_eq!(
            discovered.get("42"),
            Some(&DiscoveredOriginalLoopback {
                media_name: SPEAKER_ORIGINAL_LOOPBACK,
                source_target_object: Some(REMOTE_IN_SINK.to_owned()),
                sink_target_object: Some("alsa_output.headphones".to_owned()),
            })
        );
        assert_eq!(matching_original_loopbacks(&discovered, &request), ["42"]);
    }

    #[test]
    fn graph_maintenance_recreates_virtual_endpoints_after_degraded_inspection() {
        let store = translator_daemon::RuntimeStore::default();
        let mut graph = FakeGraph {
            inspect_health: GraphHealth::Degraded,
            inspect_calls: Cell::new(0),
            ensure_calls: 0,
        };

        maintain_audio_graph(&mut graph, &store);

        assert_eq!(graph.inspect_calls.get(), 1);
        assert_eq!(graph.ensure_calls, 1);
        assert_eq!(
            store.snapshot().audio_graph.map(|state| state.health),
            Some(GraphHealth::Ready)
        );
    }

    struct FakeGraph {
        inspect_health: GraphHealth,
        inspect_calls: Cell<usize>,
        ensure_calls: usize,
    }

    impl AudioGraph for FakeGraph {
        fn ensure_endpoints(&mut self) -> Result<AudioGraphState, AudioGraphError> {
            self.ensure_calls += 1;
            Ok(graph_state(GraphHealth::Ready))
        }

        fn inspect(&self) -> Result<AudioGraphState, AudioGraphError> {
            self.inspect_calls.set(self.inspect_calls.get() + 1);
            Ok(graph_state(self.inspect_health))
        }

        fn cleanup_owned(&mut self) -> Result<Vec<u32>, AudioGraphError> {
            unreachable!("graph maintenance does not cleanup endpoints")
        }
    }

    fn graph_state(health: GraphHealth) -> AudioGraphState {
        AudioGraphState {
            health,
            endpoints: [
                EndpointRole::MicOutSink,
                EndpointRole::VirtualMicSource,
                EndpointRole::RemoteInSink,
            ]
            .into_iter()
            .map(|role| AudioEndpointState {
                role,
                kind: role.kind(),
                name: role.name().to_owned(),
                endpoint_id: None,
                owner_module_id: None,
                available: health == GraphHealth::Ready,
                daemon_owned: health == GraphHealth::Ready,
            })
            .collect(),
            owned_module_ids: if health == GraphHealth::Ready {
                vec![101, 102, 103]
            } else {
                Vec::new()
            },
            safe_error: None,
        }
    }

    fn selected_devices() -> DeviceState {
        DeviceState {
            source: DeviceSelectionState {
                health: DeviceHealth::Available,
                selected: Some(physical_device(1, "alsa_input.microphone")),
                pinned_name: None,
                current_default: Some("alsa_input.microphone".to_owned()),
                pending_default: None,
            },
            sink: DeviceSelectionState {
                health: DeviceHealth::Available,
                selected: Some(physical_device(2, "alsa_output.headphones")),
                pinned_name: None,
                current_default: Some("alsa_output.headphones".to_owned()),
                pending_default: None,
            },
            acoustic: AcousticSafety {
                mode: OutputMode::Headphones,
                aec_capability: AecCapability::Unavailable,
                full_duplex_allowed: true,
                warning: None,
            },
        }
    }

    fn physical_device(id: u32, name: &str) -> PhysicalDevice {
        PhysicalDevice {
            id,
            name: name.to_owned(),
            description: name.to_owned(),
            active_port: None,
            active_port_type: None,
            available: true,
        }
    }

    fn raw_stream(media_name: &str, module_id: &str, target: &str) -> RawPulseStream {
        RawPulseStream {
            properties: HashMap::from([
                ("media.name".to_owned(), media_name.to_owned()),
                ("pulse.module.id".to_owned(), module_id.to_owned()),
                ("target.object".to_owned(), target.to_owned()),
            ]),
        }
    }

    #[test]
    fn local_tts_paths_sidecar_env_preserves_non_utf8_os_strings() {
        use std::ffi::OsStr;
        use std::os::unix::ffi::OsStrExt;
        use std::path::PathBuf;

        let raw_vc_dir = PathBuf::from(OsStr::from_bytes(b"/tmp/vc-\xff/voice-clone"));
        let raw_cache_dir = PathBuf::from(OsStr::from_bytes(b"/tmp/cache-\xfe"));
        let raw_pocket_cache_dir = PathBuf::from(OsStr::from_bytes(b"/tmp/pocket-\xfd"));
        let paths = super::LocalTtsPaths {
            tts_root: PathBuf::from("/tmp/tts"),
            tts_python: PathBuf::from("/tmp/tts/.venv/bin/python"),
            voice_clone_dir: Some(raw_vc_dir.clone()),
            tts_cache_dir: Some(raw_cache_dir.clone()),
            pocket_tts_cache_dir: Some(raw_pocket_cache_dir.clone()),
        };
        let env = paths.sidecar_env();
        let vc_val = env
            .iter()
            .find(|(k, _)| k == OsStr::new("TRANSLATOR_VOICE_CLONE_DIR"))
            .map(|(_, v)| v.as_bytes());
        let cache_val = env
            .iter()
            .find(|(k, _)| k == OsStr::new("TRANSLATOR_TTS_CACHE_DIR"))
            .map(|(_, v)| v.as_bytes());
        let pocket_cache_val = env
            .iter()
            .find(|(k, _)| k == OsStr::new("TRANSLATOR_POCKET_TTS_CACHE_DIR"))
            .map(|(_, v)| v.as_bytes());
        assert_eq!(vc_val, Some(b"/tmp/vc-\xff/voice-clone".as_slice()));
        assert_eq!(cache_val, Some(b"/tmp/cache-\xfe".as_slice()));
        assert_eq!(pocket_cache_val, Some(b"/tmp/pocket-\xfd".as_slice()));

        // Empty env values fall back to None; relative paths resolve against daemon CWD without canonicalize.
        assert_eq!(
            super::resolve_env_path_value(
                Some(std::ffi::OsString::from("")),
                Some(std::path::Path::new("/work/daemon")),
            ),
            None
        );
        assert_eq!(
            super::resolve_env_path_value(
                Some(std::ffi::OsString::from("relative/vc")),
                Some(std::path::Path::new("/work/daemon")),
            ),
            Some(PathBuf::from("/work/daemon/relative/vc"))
        );
        assert_eq!(
            super::resolve_env_path_value(
                Some(std::ffi::OsString::from("../state/vc")),
                Some(std::path::Path::new("/work/daemon")),
            ),
            Some(PathBuf::from("/work/state/vc"))
        );
        assert_eq!(
            super::resolve_env_path_value(
                Some(std::ffi::OsString::from("/abs/vc")),
                Some(std::path::Path::new("/work/daemon")),
            ),
            Some(PathBuf::from("/abs/vc"))
        );
    }

    #[tokio::test]
    async fn pocket_tts_readiness_requires_worker_and_both_cache_files_without_affecting_qwen() {
        use std::ffi::OsString;
        use std::path::{Path, PathBuf};

        let xdg_parent = super::resolve_user_state_parent(
            Some(OsString::from("/xdg-state")),
            Some(OsString::from("/home/user")),
        );
        assert_eq!(xdg_parent, Some(PathBuf::from("/xdg-state")));
        let home_parent = super::resolve_user_state_parent(
            Some(OsString::from("")),
            Some(OsString::from("/home/user")),
        );
        assert_eq!(home_parent, Some(PathBuf::from("/home/user/.local/state")));

        assert_eq!(
            super::resolve_pocket_tts_cache_dir(
                Some(OsString::from("custom/pocket")),
                Some(Path::new("/work")),
                xdg_parent.as_deref(),
            ),
            Some(PathBuf::from("/work/custom/pocket"))
        );
        assert_eq!(
            super::resolve_pocket_tts_cache_dir(
                None,
                Some(Path::new("/work")),
                xdg_parent.as_deref(),
            ),
            Some(PathBuf::from("/xdg-state/translator/pocket-tts"))
        );
        assert_eq!(
            super::resolve_pocket_tts_cache_dir(
                Some(OsString::from("")),
                Some(Path::new("/work")),
                home_parent.as_deref(),
            ),
            Some(PathBuf::from(
                "/home/user/.local/state/translator/pocket-tts"
            ))
        );

        let temp = tempfile::tempdir().unwrap();
        let tts_root = temp.path().join("tts");
        let tts_python = tts_root.join(".venv/bin/python");
        let worker = tts_root.join("local_tts_worker.py");
        let vc_dir = temp.path().join("voice-clone");
        let pocket_cache = temp.path().join("pocket-tts");
        std::fs::create_dir_all(tts_python.parent().unwrap()).unwrap();
        std::fs::write(&tts_python, b"").unwrap();
        std::fs::write(&worker, b"").unwrap();

        let paths = super::LocalTtsPaths {
            tts_root: tts_root.clone(),
            tts_python: tts_python.clone(),
            voice_clone_dir: Some(vc_dir),
            tts_cache_dir: None,
            pocket_tts_cache_dir: Some(pocket_cache.clone()),
        };

        // Worker exists, no Pocket cache yet -> Qwen ready, Pocket NOT ready.
        assert!(paths.local_runtime_available());
        assert!(!paths.local_pocket_runtime_available().await);

        // Only model.safetensors present (tokenizer missing) -> Pocket STILL not ready.
        let model_file = pocket_cache.join(super::POCKET_TTS_MODEL_CACHE_REL_PATH);
        std::fs::create_dir_all(model_file.parent().unwrap()).unwrap();
        std::fs::write(&model_file, b"weights").unwrap();
        assert!(paths.local_runtime_available());
        assert!(!paths.local_pocket_runtime_available().await);

        // Cached weights cannot compensate for a missing interpreter or package.
        let tokenizer_file = pocket_cache.join(super::POCKET_TTS_TOKENIZER_CACHE_REL_PATH);
        std::fs::create_dir_all(tokenizer_file.parent().unwrap()).unwrap();
        std::fs::write(&tokenizer_file, b"{}").unwrap();
        assert!(paths.local_runtime_available());
        assert!(!paths.local_pocket_runtime_available().await);
        use std::os::unix::fs::PermissionsExt;
        std::fs::write(
            &tts_python,
            b"#!/bin/sh\ncase \"$3\" in *pocket_tts*num2words*) exit 0;; *) exit 1;; esac\n",
        )
        .unwrap();
        std::fs::set_permissions(&tts_python, std::fs::Permissions::from_mode(0o700)).unwrap();
        assert!(paths.local_pocket_runtime_available().await);

        // Worker script removed -> neither Qwen nor Pocket is ready.
        std::fs::remove_file(&worker).unwrap();
        assert!(!paths.local_runtime_available());
        assert!(!paths.local_pocket_runtime_available().await);
    }
}
