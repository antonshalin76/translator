use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use tokio::sync::{broadcast, watch};
use translator_audio::{
    AudioGraphState, DeviceState, RouteCandidate, RouteResolution, RoutingState,
};
use translator_core::{
    AudioDirection, DEFAULT_GEMINI_MODEL_ID, ProviderId, TargetLanguageCode, VoiceCloneTtsModel,
};

use crate::{
    DebugCaptureSession, DebugCaptureStopReason, DebugCaptureStore, DebugTextBuffer,
    DebugTextEvent, DebugTextStatus, RoundTripPreconditions, RoundTripStatus,
};

const DEFAULT_EVENT_CAPACITY: usize = 64;
const DEFAULT_VIDEO_PCM_CAPACITY: usize = 128;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VideoWorkerStatus {
    #[default]
    Stopped,
    Starting,
    Running,
    Error,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VideoState {
    pub camera_enabled: bool,
    pub lipsync_enabled: bool,
    pub camera_device: String,
    pub virtual_camera_device: String,
    pub monitor_enabled: bool,
    pub monitor_source: Option<String>,
    pub microphone_delay_ms: u32,
    pub speaker_delay_ms: u32,
    pub camera_worker_state: VideoWorkerStatus,
    pub monitor_worker_state: VideoWorkerStatus,
    pub active_fps: u8,
    pub active_resolution: Option<String>,
    pub last_error_code: Option<String>,
}

impl Default for VideoState {
    fn default() -> Self {
        Self {
            camera_enabled: false,
            lipsync_enabled: false,
            camera_device: "/dev/video0".to_owned(),
            virtual_camera_device: "/dev/video42".to_owned(),
            monitor_enabled: false,
            monitor_source: None,
            microphone_delay_ms: 0,
            speaker_delay_ms: 0,
            camera_worker_state: VideoWorkerStatus::Stopped,
            monitor_worker_state: VideoWorkerStatus::Stopped,
            active_fps: 0,
            active_resolution: None,
            last_error_code: None,
        }
    }
}

fn deserialize_double_option<'de, T, D>(deserializer: D) -> Result<Option<Option<T>>, D::Error>
where
    T: Deserialize<'de>,
    D: serde::Deserializer<'de>,
{
    Deserialize::deserialize(deserializer).map(Some)
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VideoPatch {
    pub camera_enabled: Option<bool>,
    pub lipsync_enabled: Option<bool>,
    pub camera_device: Option<String>,
    pub monitor_enabled: Option<bool>,
    #[serde(default, deserialize_with = "deserialize_double_option")]
    pub monitor_source: Option<Option<String>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutgoingPcmChunk {
    pub playout_end_ns: u64,
    pub sample_rate_hz: u32,
    pub mic_delay_ms: u32,
    pub pcm: Arc<[u8]>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoiceCloneState {
    pub cloud_available: bool,
    pub local_runtime_available: bool,
    #[serde(default)]
    pub local_pocket_runtime_available: bool,
    pub local_reference_present: bool,
    #[serde(default)]
    pub local_reference_deletable: bool,
    pub local_reference_duration_ms: Option<u32>,
    pub recording_active: bool,
    pub last_error_code: Option<String>,
}

impl VoiceCloneState {
    pub const fn local_qwen_ready(&self) -> bool {
        self.local_runtime_available && self.local_reference_present
    }

    pub const fn local_pocket_ready(&self) -> bool {
        self.local_pocket_runtime_available && self.local_reference_present
    }

    pub const fn local_ready(&self) -> bool {
        self.local_qwen_ready() || self.local_pocket_ready()
    }

    pub const fn any_available(&self) -> bool {
        self.cloud_available || self.local_ready()
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct RuntimeSnapshot {
    pub translation_running: bool,
    pub debug_text_enabled: bool,
    pub debug_capture_enabled: bool,
    pub directions: Vec<DirectionState>,
    pub audio_mix: AudioMixState,
    pub provider_id: ProviderId,
    pub provider_ready: bool,
    pub voice_clone_available: bool,
    #[serde(default)]
    pub voice_clone: VoiceCloneState,
    pub model_id: String,
    pub audio_leaves_machine: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio_graph: Option<AudioGraphState>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub routes: Option<RoutingState>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub devices: Option<DeviceState>,
    #[serde(default)]
    pub video: VideoState,
    pub self_test: RoundTripSelfTestState,
}

impl RuntimeSnapshot {
    pub fn direction_enabled(&self, direction_id: AudioDirection) -> bool {
        self.directions
            .iter()
            .find(|direction| direction.direction_id == direction_id)
            .is_some_and(|direction| direction.enabled)
    }

    pub fn speaker_translation_active(&self) -> bool {
        self.translation_running && self.direction_enabled(AudioDirection::Speaker)
    }

    fn is_voice_clone_model_ready(&self, model: &VoiceCloneTtsModel) -> bool {
        if model.is_local_pocket() {
            self.voice_clone.local_pocket_ready()
        } else if model.is_local() {
            self.voice_clone.local_qwen_ready()
        } else {
            self.voice_clone.cloud_available
                || (self.voice_clone_available && !self.voice_clone.local_ready())
        }
    }

    fn is_voice_clone_model_available_for_target(
        &self,
        model: &VoiceCloneTtsModel,
        target_language: &TargetLanguageCode,
    ) -> bool {
        self.is_voice_clone_model_ready(model) && model.supports_target_language(target_language)
    }

    pub fn is_voice_clone_model_available(&self, model: &VoiceCloneTtsModel) -> bool {
        match self
            .directions
            .iter()
            .find(|direction| direction.direction_id == AudioDirection::Microphone)
        {
            Some(mic) => {
                self.is_voice_clone_model_available_for_target(model, &mic.target_language)
            }
            None => self.is_voice_clone_model_ready(model),
        }
    }

    pub fn effective_audio_mix(&self) -> AudioMixState {
        let (microphone_original_percent, microphone_translation_percent) =
            if self.translation_running && self.direction_enabled(AudioDirection::Microphone) {
                (
                    self.audio_mix.microphone_original_percent,
                    self.audio_mix.microphone_translation_percent,
                )
            } else {
                (100, 0)
            };
        let (speaker_original_percent, speaker_translation_percent) =
            if self.speaker_translation_active() {
                (
                    self.audio_mix.speaker_original_percent,
                    self.audio_mix.speaker_translation_percent,
                )
            } else {
                (100, 0)
            };

        AudioMixState {
            microphone_original_percent,
            microphone_translation_percent,
            speaker_original_percent,
            speaker_translation_percent,
        }
    }

    pub(crate) fn for_round_trip_self_test(mut self) -> Self {
        for direction in &mut self.directions {
            direction.enabled = true;
        }
        self
    }
}

impl Default for RuntimeSnapshot {
    fn default() -> Self {
        Self {
            translation_running: false,
            debug_text_enabled: false,
            debug_capture_enabled: false,
            directions: vec![
                DirectionState::new(
                    AudioDirection::Microphone,
                    TargetLanguageCode::try_new("en").expect("static code valid"),
                ),
                DirectionState::new(
                    AudioDirection::Speaker,
                    TargetLanguageCode::try_new("ru").expect("static code valid"),
                ),
            ],
            audio_mix: AudioMixState::default(),
            provider_id: ProviderId::Gemini,
            provider_ready: false,
            voice_clone_available: false,
            voice_clone: VoiceCloneState::default(),
            model_id: DEFAULT_GEMINI_MODEL_ID.to_owned(),
            audio_leaves_machine: true,
            audio_graph: None,
            routes: None,
            devices: None,
            video: VideoState::default(),
            self_test: RoundTripSelfTestState::default(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct AudioMixState {
    pub microphone_original_percent: u8,
    pub microphone_translation_percent: u8,
    pub speaker_original_percent: u8,
    pub speaker_translation_percent: u8,
}

impl Default for AudioMixState {
    fn default() -> Self {
        Self {
            microphone_original_percent: 0,
            microphone_translation_percent: 100,
            speaker_original_percent: 70,
            speaker_translation_percent: 90,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DirectionState {
    pub direction_id: AudioDirection,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_language: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_error_code: Option<String>,
    pub target_language: TargetLanguageCode,
    pub echo_target_language: bool,
    pub enabled: bool,
    pub voice_clone_enabled: bool,
    pub voice_clone_tts_model: VoiceCloneTtsModel,
}

impl DirectionState {
    fn new(direction_id: AudioDirection, target_language: TargetLanguageCode) -> Self {
        let is_speaker = direction_id == AudioDirection::Speaker;
        Self {
            direction_id,
            source_language: None,
            last_error_code: None,
            target_language,
            echo_target_language: false,
            enabled: is_speaker,
            voice_clone_enabled: false,
            voice_clone_tts_model: VoiceCloneTtsModel::default(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RuntimeMutationError {
    InvalidTargetLanguage,
    InvalidVoiceCloneTtsModel,
    InvalidVoiceCloneDirection,
    VoiceCloneUnavailable,
    DebugCaptureUnavailable,
    DebugCaptureStopped(DebugCaptureStopReason),
    InvalidAudioMixVolume,
    InvalidVideoDevice,
    InvalidVideoCoupling,
    InvalidMonitorSource,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DirectionPatch {
    pub direction_id: AudioDirection,
    pub target_language: Option<String>,
    pub echo_target_language: Option<bool>,
    pub enabled: Option<bool>,
    pub voice_clone_enabled: Option<bool>,
    pub voice_clone_tts_model: Option<String>,
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AudioMixPatch {
    pub microphone_original_percent: Option<u8>,
    pub microphone_translation_percent: Option<u8>,
    pub speaker_original_percent: Option<u8>,
    pub speaker_translation_percent: Option<u8>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RoundTripSelfTestState {
    pub availability: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preconditions: Option<RoundTripPreconditions>,
    pub status: RoundTripStatus,
}

impl Default for RoundTripSelfTestState {
    fn default() -> Self {
        Self {
            availability: "unavailable",
            preconditions: None,
            status: RoundTripStatus::default(),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum RuntimeEvent {
    SnapshotChanged,
}

#[derive(Debug)]
struct EventBus {
    sender: Mutex<Option<broadcast::Sender<RuntimeEvent>>>,
}

impl EventBus {
    fn new(capacity: usize) -> Self {
        let (sender, _) = broadcast::channel(capacity.max(1));
        Self {
            sender: Mutex::new(Some(sender)),
        }
    }

    fn subscribe(&self) -> Option<broadcast::Receiver<RuntimeEvent>> {
        self.sender
            .lock()
            .expect("event bus mutex poisoned")
            .as_ref()
            .map(broadcast::Sender::subscribe)
    }

    fn publish(&self, event: RuntimeEvent) {
        if let Some(sender) = self
            .sender
            .lock()
            .expect("event bus mutex poisoned")
            .as_ref()
        {
            let _ = sender.send(event);
        }
    }

    fn shutdown(&self) {
        self.sender.lock().expect("event bus mutex poisoned").take();
    }
}

#[derive(Debug, Default)]
struct LiveDebugPartial {
    transcript: String,
    transcript_final: bool,
    translation: String,
    translation_final: bool,
    active_in_buffer: bool,
}

#[derive(Debug, Clone)]
pub struct RuntimeStore {
    snapshot: Arc<RwLock<RuntimeSnapshot>>,
    events: Arc<EventBus>,
    debug_text: Arc<Mutex<DebugTextBuffer>>,
    live_debug_partials: Arc<Mutex<[LiveDebugPartial; 2]>>,
    debug_text_watch: watch::Sender<bool>,
    incoming_route: watch::Sender<bool>,
    debug_capture: Arc<Mutex<DebugCaptureRuntime>>,
    debug_capture_deadline: watch::Sender<Option<u64>>,
    video_pcm_tx: broadcast::Sender<OutgoingPcmChunk>,
    video_watch: watch::Sender<VideoState>,
    video_worker_errors: Arc<Mutex<(Option<String>, Option<String>)>>,
    monotonic_origin: Instant,
}

#[derive(Debug, Default)]
struct DebugCaptureRuntime {
    store: Option<DebugCaptureStore>,
    session: Option<DebugCaptureSession>,
}

impl Default for RuntimeStore {
    fn default() -> Self {
        Self::with_event_capacity(DEFAULT_EVENT_CAPACITY)
    }
}

impl RuntimeStore {
    pub fn with_event_capacity(capacity: usize) -> Self {
        let (debug_capture_deadline, _) = watch::channel(None);
        let (debug_text_watch, _) = watch::channel(false);
        let (video_pcm_tx, _) = broadcast::channel(DEFAULT_VIDEO_PCM_CAPACITY);
        let snapshot = RuntimeSnapshot::default();
        let (video_watch, _) = watch::channel(snapshot.video.clone());
        Self {
            snapshot: Arc::new(RwLock::new(snapshot)),
            events: Arc::new(EventBus::new(capacity)),
            debug_text: Arc::new(Mutex::new(DebugTextBuffer::default())),
            live_debug_partials: Arc::new(Mutex::new([
                LiveDebugPartial::default(),
                LiveDebugPartial::default(),
            ])),
            debug_text_watch,
            incoming_route: watch::Sender::new(false),
            debug_capture: Arc::new(Mutex::new(DebugCaptureRuntime::default())),
            debug_capture_deadline,
            video_pcm_tx,
            video_watch,
            video_worker_errors: Arc::new(Mutex::new((None, None))),
            monotonic_origin: Instant::now(),
        }
    }

    pub fn subscribe_video_state(&self) -> watch::Receiver<VideoState> {
        self.video_watch.subscribe()
    }

    pub fn subscribe_outgoing_pcm(&self) -> broadcast::Receiver<OutgoingPcmChunk> {
        self.video_pcm_tx.subscribe()
    }

    pub fn publish_outgoing_pcm(&self, playout_end_ns: u64, sample_rate_hz: u32, pcm: &[u8]) {
        if self.video_pcm_tx.receiver_count() == 0 || pcm.is_empty() {
            return;
        }
        let mic_delay_ms = self
            .snapshot
            .read()
            .expect("runtime state lock poisoned")
            .video
            .microphone_delay_ms;
        let _ = self.video_pcm_tx.send(OutgoingPcmChunk {
            playout_end_ns,
            sample_rate_hz,
            mic_delay_ms,
            pcm: Arc::from(pcm),
        });
    }

    pub fn patch_video(&self, patch: VideoPatch) -> Result<RuntimeSnapshot, RuntimeMutationError> {
        let virtual_camera = self
            .snapshot
            .read()
            .expect("runtime state lock poisoned")
            .video
            .virtual_camera_device
            .clone();
        if let Some(device) = patch.camera_device.as_deref()
            && (!is_valid_video_device(device) || device == virtual_camera)
        {
            return Err(RuntimeMutationError::InvalidVideoDevice);
        }
        if let Some(Some(source)) = patch.monitor_source.as_ref()
            && !is_valid_monitor_source(source, &virtual_camera)
        {
            return Err(RuntimeMutationError::InvalidMonitorSource);
        }
        if patch.camera_enabled == Some(false) && patch.lipsync_enabled == Some(true) {
            return Err(RuntimeMutationError::InvalidVideoCoupling);
        }

        let mut errors = self
            .video_worker_errors
            .lock()
            .expect("video worker error mutex poisoned");
        let mut snapshot = self.snapshot.write().expect("runtime state lock poisoned");
        let previous = snapshot.video.clone();
        let explicit_cam_disable = patch.camera_enabled == Some(false);
        let explicit_mon_disable = patch.monitor_enabled == Some(false);
        let recov_cam = patch.camera_enabled == Some(true)
            || patch.lipsync_enabled == Some(true)
            || (!explicit_cam_disable
                && snapshot.video.camera_enabled
                && (patch.camera_device.is_some() || patch.lipsync_enabled == Some(false)));
        let recov_mon = patch.monitor_enabled == Some(true)
            || (!explicit_mon_disable
                && snapshot.video.monitor_enabled
                && patch.monitor_source.is_some());

        if let Some(camera_device) = patch.camera_device {
            snapshot.video.camera_device = camera_device;
        }
        if let Some(monitor_enabled) = patch.monitor_enabled {
            snapshot.video.monitor_enabled = monitor_enabled;
        }
        if let Some(monitor_source) = patch.monitor_source {
            snapshot.video.monitor_source = monitor_source;
        }
        match (patch.camera_enabled, patch.lipsync_enabled) {
            (Some(false), _) => {
                snapshot.video.camera_enabled = false;
                snapshot.video.lipsync_enabled = false;
            }
            (Some(true), Some(lipsync)) => {
                snapshot.video.camera_enabled = true;
                snapshot.video.lipsync_enabled = lipsync;
            }
            (Some(true), None) => {
                snapshot.video.camera_enabled = true;
            }
            (None, Some(true)) => {
                snapshot.video.camera_enabled = true;
                snapshot.video.lipsync_enabled = true;
            }
            (None, Some(false)) => {
                snapshot.video.lipsync_enabled = false;
            }
            (None, None) => {}
        }
        if explicit_cam_disable || recov_cam {
            errors.0 = None;
            if snapshot.video.camera_worker_state == VideoWorkerStatus::Error
                || explicit_cam_disable
            {
                snapshot.video.camera_worker_state = VideoWorkerStatus::Stopped;
            }
        }
        if !snapshot.video.camera_enabled {
            if snapshot.video.camera_worker_state != VideoWorkerStatus::Error {
                snapshot.video.camera_worker_state = VideoWorkerStatus::Stopped;
            }
            snapshot.video.active_fps = 0;
            snapshot.video.active_resolution = None;
        }
        if explicit_mon_disable || recov_mon {
            errors.1 = None;
            if snapshot.video.monitor_worker_state == VideoWorkerStatus::Error
                || explicit_mon_disable
            {
                snapshot.video.monitor_worker_state = VideoWorkerStatus::Stopped;
            }
        }
        if !snapshot.video.monitor_enabled
            && snapshot.video.monitor_worker_state != VideoWorkerStatus::Error
        {
            snapshot.video.monitor_worker_state = VideoWorkerStatus::Stopped;
        }
        snapshot.video.last_error_code = errors.0.clone().or_else(|| errors.1.clone());
        let changed = snapshot.video != previous;
        let next_video = snapshot.video.clone();
        let out = snapshot.clone();
        drop(snapshot);
        if changed {
            self.video_watch.send_replace(next_video);
            self.publish_snapshot_changed();
        }
        Ok(out)
    }

    pub fn record_direction_delay_ms(&self, direction: AudioDirection, delay_ms: u32) {
        let clamped = delay_ms.clamp(400, 6000);
        let mut snapshot = self.snapshot.write().expect("runtime state lock poisoned");
        let target = match direction {
            AudioDirection::Microphone => &mut snapshot.video.microphone_delay_ms,
            AudioDirection::Speaker => &mut snapshot.video.speaker_delay_ms,
        };
        let prev = *target;
        let next = if prev == 0 {
            clamped
        } else {
            (prev * 3 + clamped) / 4
        };
        *target = next;
        let next_video = snapshot.video.clone();
        let publish = prev == 0 || prev.abs_diff(next) >= 25;
        drop(snapshot);
        if next != prev {
            self.video_watch.send_replace(next_video);
        }
        if publish {
            self.publish_snapshot_changed();
        }
    }

    pub fn record_video_worker_failure(&self, worker: &str, error_code: &str) {
        let mut errors = self
            .video_worker_errors
            .lock()
            .expect("video worker error mutex poisoned");
        let mut snapshot = self.snapshot.write().expect("runtime state lock poisoned");
        let previous = snapshot.video.clone();
        match worker {
            "camera" => {
                snapshot.video.camera_enabled = false;
                snapshot.video.lipsync_enabled = false;
                snapshot.video.camera_worker_state = VideoWorkerStatus::Error;
                snapshot.video.active_fps = 0;
                snapshot.video.active_resolution = None;
                errors.0 = Some(error_code.to_owned());
                snapshot.video.last_error_code = Some(error_code.to_owned());
            }
            "monitor" => {
                snapshot.video.monitor_enabled = false;
                snapshot.video.monitor_worker_state = VideoWorkerStatus::Error;
                errors.1 = Some(error_code.to_owned());
                snapshot.video.last_error_code = Some(error_code.to_owned());
            }
            _ => return,
        }
        let changed = snapshot.video != previous;
        let next_video = snapshot.video.clone();
        drop(snapshot);
        drop(errors);
        if changed {
            self.video_watch.send_replace(next_video);
            self.publish_snapshot_changed();
        }
    }

    pub fn disable_errored_video_slot(&self, worker: &str) {
        let mut snapshot = self.snapshot.write().expect("runtime state lock poisoned");
        let previous = snapshot.video.clone();
        match worker {
            "camera" => {
                snapshot.video.camera_enabled = false;
                snapshot.video.lipsync_enabled = false;
            }
            "monitor" => {
                snapshot.video.monitor_enabled = false;
            }
            _ => return,
        }
        let changed = snapshot.video != previous;
        let next_video = snapshot.video.clone();
        drop(snapshot);
        if changed {
            self.video_watch.send_replace(next_video);
            self.publish_snapshot_changed();
        }
    }

    pub fn update_video_worker_telemetry(
        &self,
        worker: &str,
        status: VideoWorkerStatus,
        active_fps: Option<u8>,
        active_resolution: Option<String>,
        error_code: Option<String>,
    ) {
        let mut errors = self
            .video_worker_errors
            .lock()
            .expect("video worker error mutex poisoned");
        let mut snapshot = self.snapshot.write().expect("runtime state lock poisoned");
        let previous = snapshot.video.clone();
        match worker {
            "camera" => {
                if !snapshot.video.camera_enabled {
                    return;
                }
                snapshot.video.camera_worker_state = status;
                if let Some(fps) = active_fps {
                    snapshot.video.active_fps = fps;
                } else if status == VideoWorkerStatus::Error {
                    snapshot.video.active_fps = 0;
                }
                if active_resolution.is_some()
                    || matches!(
                        status,
                        VideoWorkerStatus::Stopped | VideoWorkerStatus::Error
                    )
                {
                    snapshot.video.active_resolution = active_resolution;
                }
                errors.0 = error_code.clone();
                snapshot.video.last_error_code = error_code.or_else(|| errors.1.clone());
            }
            "monitor" => {
                if !snapshot.video.monitor_enabled {
                    return;
                }
                snapshot.video.monitor_worker_state = status;
                if status == VideoWorkerStatus::Stopped && error_code.is_none() {
                    snapshot.video.monitor_enabled = false;
                }
                errors.1 = error_code.clone();
                snapshot.video.last_error_code = error_code.or_else(|| errors.0.clone());
            }
            _ => return,
        }
        let changed = snapshot.video != previous;
        let next_video = snapshot.video.clone();
        drop(snapshot);
        drop(errors);
        if changed {
            self.video_watch.send_replace(next_video);
            self.publish_snapshot_changed();
        }
    }

    pub fn snapshot(&self) -> RuntimeSnapshot {
        let mut snapshot = self
            .snapshot
            .read()
            .expect("runtime state lock poisoned")
            .clone();
        if !snapshot.debug_text_enabled {
            snapshot.self_test.status.debug_text = None;
        }
        snapshot
    }

    pub fn set_provider_ready(&self, ready: bool) {
        let mut snapshot = self.snapshot.write().expect("runtime state lock poisoned");
        if snapshot.provider_ready == ready {
            return;
        }
        snapshot.provider_ready = ready;
        drop(snapshot);
        self.publish_snapshot_changed();
    }

    pub fn set_voice_clone_available(&self, available: bool) {
        let mut snapshot = self.snapshot.write().expect("runtime state lock poisoned");
        if snapshot.voice_clone.cloud_available == available {
            return;
        }
        snapshot.voice_clone.cloud_available = available;
        snapshot.voice_clone_available = snapshot.voice_clone.any_available();
        if available {
            let mic = direction_mut(&mut snapshot, AudioDirection::Microphone);
            if !mic.voice_clone_tts_model.is_local() {
                mic.voice_clone_enabled = true;
            }
        } else {
            for direction in &mut snapshot.directions {
                if !direction.voice_clone_tts_model.is_local() {
                    direction.voice_clone_enabled = false;
                }
            }
        }
        drop(snapshot);
        self.publish_snapshot_changed();
    }

    pub fn set_local_voice_clone_state(
        &self,
        local_runtime_available: bool,
        local_reference_present: bool,
        local_reference_duration_ms: Option<u32>,
        last_error_code: Option<String>,
    ) {
        self.set_local_voice_clone_state_with_deletable(
            local_runtime_available,
            local_reference_present,
            local_reference_present,
            local_reference_duration_ms,
            last_error_code,
        );
    }

    pub fn set_local_voice_clone_state_with_deletable(
        &self,
        local_runtime_available: bool,
        local_reference_present: bool,
        local_reference_deletable: bool,
        local_reference_duration_ms: Option<u32>,
        last_error_code: Option<String>,
    ) {
        let pocket_available = self
            .snapshot
            .read()
            .expect("runtime state lock poisoned")
            .voice_clone
            .local_pocket_runtime_available;
        self.set_local_voice_clone_runtimes_state(
            local_runtime_available,
            pocket_available,
            local_reference_present,
            local_reference_deletable,
            local_reference_duration_ms,
            last_error_code,
        );
    }

    pub fn set_local_voice_clone_runtimes_state(
        &self,
        local_runtime_available: bool,
        local_pocket_runtime_available: bool,
        local_reference_present: bool,
        local_reference_deletable: bool,
        local_reference_duration_ms: Option<u32>,
        last_error_code: Option<String>,
    ) {
        let mut snapshot = self.snapshot.write().expect("runtime state lock poisoned");
        snapshot.voice_clone.local_runtime_available = local_runtime_available;
        snapshot.voice_clone.local_pocket_runtime_available = local_pocket_runtime_available;
        snapshot.voice_clone.local_reference_present = local_reference_present;
        snapshot.voice_clone.local_reference_deletable =
            local_reference_present || local_reference_deletable;
        snapshot.voice_clone.local_reference_duration_ms = local_reference_duration_ms;
        snapshot.voice_clone.last_error_code = last_error_code;
        snapshot.voice_clone_available = snapshot.voice_clone.any_available();
        reconcile_mic_local_voice_clone(&mut snapshot);
        drop(snapshot);
        self.publish_snapshot_changed();
    }

    pub fn set_local_reference_state(
        &self,
        local_reference_present: bool,
        local_reference_deletable: bool,
        local_reference_duration_ms: Option<u32>,
        last_error_code: Option<String>,
    ) {
        let mut snapshot = self.snapshot.write().expect("runtime state lock poisoned");
        snapshot.voice_clone.local_reference_present = local_reference_present;
        snapshot.voice_clone.local_reference_deletable =
            local_reference_present || local_reference_deletable;
        snapshot.voice_clone.local_reference_duration_ms = local_reference_duration_ms;
        snapshot.voice_clone.last_error_code = last_error_code;
        snapshot.voice_clone_available = snapshot.voice_clone.any_available();
        reconcile_mic_local_voice_clone(&mut snapshot);
        drop(snapshot);
        self.publish_snapshot_changed();
    }

    pub fn set_voice_clone_recording_active(&self, recording_active: bool) {
        let mut snapshot = self.snapshot.write().expect("runtime state lock poisoned");
        if snapshot.voice_clone.recording_active == recording_active {
            return;
        }
        snapshot.voice_clone.recording_active = recording_active;
        drop(snapshot);
        self.publish_snapshot_changed();
    }

    pub fn set_voice_clone_error(&self, last_error_code: Option<String>) {
        let mut snapshot = self.snapshot.write().expect("runtime state lock poisoned");
        if snapshot.voice_clone.last_error_code == last_error_code {
            return;
        }
        snapshot.voice_clone.last_error_code = last_error_code;
        drop(snapshot);
        self.publish_snapshot_changed();
    }

    pub fn subscribe_debug_text(&self) -> watch::Receiver<bool> {
        self.debug_text_watch.subscribe()
    }

    pub fn set_audio_graph(&self, state: AudioGraphState) {
        let mut snapshot = self.snapshot.write().expect("runtime state lock poisoned");
        if snapshot.audio_graph.as_ref() == Some(&state) {
            return;
        }
        snapshot.audio_graph = Some(state);
        drop(snapshot);
        self.publish_snapshot_changed();
    }

    pub fn clear_audio_graph(&self, code: &'static str) {
        let mut snapshot = self.snapshot.write().expect("runtime state lock poisoned");
        if snapshot.audio_graph.take().is_none() {
            return;
        }
        drop(snapshot);
        tracing::warn!(event = "audio_graph_unavailable", code);
        self.publish_snapshot_changed();
    }

    pub(crate) fn subscribe_incoming_route(&self) -> watch::Receiver<bool> {
        self.incoming_route.subscribe()
    }

    pub fn set_routes(&self, state: RoutingState) {
        let mut snapshot = self.snapshot.write().expect("runtime state lock poisoned");
        if snapshot.routes.as_ref() == Some(&state) {
            return;
        }
        tracing::info!(
            event = "route_state_changed",
            resolution = ?state.resolution,
            candidate_count = state.candidates.len(),
            conflict_count = state.conflicting_stream_ids.len(),
            active = state.active_route.is_some()
        );
        // A conflict may retain the previous route for restoration.
        let connected = state.resolution == RouteResolution::Routed
            && state.active_route.is_some()
            && state.conflicting_stream_ids.is_empty();
        snapshot.routes = Some(state);
        self.incoming_route
            .send_if_modified(|current| std::mem::replace(current, connected) != connected);
        drop(snapshot);
        self.publish_snapshot_changed();
    }

    pub fn clear_routes(&self, code: &'static str) {
        let mut snapshot = self.snapshot.write().expect("runtime state lock poisoned");
        if snapshot.routes.take().is_none() {
            return;
        }
        self.incoming_route.send_replace(false);
        drop(snapshot);
        tracing::warn!(event = "route_state_unavailable", code);
        self.publish_snapshot_changed();
    }

    pub fn set_devices(&self, state: DeviceState) {
        let mut snapshot = self.snapshot.write().expect("runtime state lock poisoned");
        if snapshot.devices.as_ref() == Some(&state) {
            return;
        }
        snapshot.devices = Some(state);
        drop(snapshot);
        self.publish_snapshot_changed();
    }

    pub fn clear_devices(&self, code: &'static str) {
        let mut snapshot = self.snapshot.write().expect("runtime state lock poisoned");
        if snapshot.devices.take().is_none() {
            return;
        }
        drop(snapshot);
        tracing::warn!(event = "device_state_unavailable", code);
        self.publish_snapshot_changed();
    }

    pub fn set_self_test(&self, mut state: RoundTripSelfTestState) {
        let mut snapshot = self.snapshot.write().expect("runtime state lock poisoned");
        if !snapshot.debug_text_enabled {
            state.status.debug_text = None;
        }
        snapshot.self_test = state;
        drop(snapshot);
        self.publish_snapshot_changed();
    }

    pub fn set_direction(&self, patch: DirectionPatch) -> Result<(), RuntimeMutationError> {
        let target_language = patch
            .target_language
            .map(TargetLanguageCode::try_new)
            .transpose()
            .map_err(|_| RuntimeMutationError::InvalidTargetLanguage)?;
        let voice_clone_tts_model = patch
            .voice_clone_tts_model
            .map(VoiceCloneTtsModel::try_new)
            .transpose()
            .map_err(|_| RuntimeMutationError::InvalidVoiceCloneTtsModel)?;
        if patch.direction_id != AudioDirection::Microphone
            && (patch.voice_clone_enabled == Some(true) || voice_clone_tts_model.is_some())
        {
            return Err(RuntimeMutationError::InvalidVoiceCloneDirection);
        }
        let mut snapshot = self.snapshot.write().expect("runtime state lock poisoned");
        if patch.direction_id == AudioDirection::Microphone {
            let current = snapshot
                .directions
                .iter()
                .find(|direction| direction.direction_id == AudioDirection::Microphone)
                .expect("microphone direction present");
            let effective_target_language =
                target_language.as_ref().unwrap_or(&current.target_language);
            let effective_model = voice_clone_tts_model
                .as_ref()
                .unwrap_or(&current.voice_clone_tts_model);
            if patch
                .voice_clone_enabled
                .unwrap_or(current.voice_clone_enabled)
                && !snapshot.is_voice_clone_model_available_for_target(
                    effective_model,
                    effective_target_language,
                )
            {
                return Err(RuntimeMutationError::VoiceCloneUnavailable);
            }
        }
        let direction = direction_mut(&mut snapshot, patch.direction_id);
        if let Some(target_language) = target_language {
            direction.target_language = target_language;
        }
        if let Some(echo_target_language) = patch.echo_target_language {
            direction.echo_target_language = echo_target_language;
        }
        if let Some(enabled) = patch.enabled {
            direction.enabled = enabled;
            if !enabled {
                direction.source_language = None;
                direction.last_error_code = None;
            }
        }
        if let Some(voice_clone_enabled) = patch.voice_clone_enabled {
            direction.voice_clone_enabled =
                patch.direction_id == AudioDirection::Microphone && voice_clone_enabled;
        }
        if let Some(voice_clone_tts_model) = voice_clone_tts_model {
            direction.voice_clone_tts_model = voice_clone_tts_model;
        }
        drop(snapshot);
        self.publish_snapshot_changed();
        Ok(())
    }

    pub fn set_audio_mix(
        &self,
        patch: AudioMixPatch,
    ) -> Result<AudioMixState, RuntimeMutationError> {
        if [
            patch.microphone_original_percent,
            patch.microphone_translation_percent,
            patch.speaker_original_percent,
            patch.speaker_translation_percent,
        ]
        .into_iter()
        .flatten()
        .any(|value| value > 100)
        {
            return Err(RuntimeMutationError::InvalidAudioMixVolume);
        }

        let mut snapshot = self.snapshot.write().expect("runtime state lock poisoned");
        if let Some(value) = patch.microphone_original_percent {
            snapshot.audio_mix.microphone_original_percent = value;
        }
        if let Some(value) = patch.microphone_translation_percent {
            snapshot.audio_mix.microphone_translation_percent = value;
        }
        if let Some(value) = patch.speaker_original_percent {
            snapshot.audio_mix.speaker_original_percent = value;
        }
        if let Some(value) = patch.speaker_translation_percent {
            snapshot.audio_mix.speaker_translation_percent = value;
        }
        let state = snapshot.audio_mix;
        drop(snapshot);
        self.publish_snapshot_changed();
        Ok(state)
    }

    pub fn audio_graph(&self) -> Option<AudioGraphState> {
        self.snapshot().audio_graph
    }

    pub fn routes(&self) -> Option<RoutingState> {
        self.snapshot().routes
    }

    pub fn route_candidates(&self) -> Vec<RouteCandidate> {
        self.snapshot()
            .routes
            .map(|routes| routes.candidates)
            .unwrap_or_default()
    }

    pub fn publish_snapshot_changed(&self) {
        self.events.publish(RuntimeEvent::SnapshotChanged);
    }

    pub fn shutdown_events(&self) {
        self.events.shutdown();
    }

    pub(crate) fn subscribe(&self) -> Option<broadcast::Receiver<RuntimeEvent>> {
        self.events.subscribe()
    }

    pub(crate) fn set_source_language(&self, id: AudioDirection, language: Option<String>) {
        if let Some(code) = &language
            && (!(2..=3).contains(&code.len())
                || !code.bytes().all(|c| c.is_ascii_lowercase())
                || matches!(code.as_str(), "und" | "zxx" | "mul"))
        {
            return;
        }
        let mut snapshot = self.snapshot.write().expect("runtime state lock poisoned");
        if !snapshot.translation_running {
            return;
        }
        let direction = direction_mut(&mut snapshot, id);
        if !direction.enabled || direction.source_language == language {
            return;
        }
        direction.source_language = language;
        drop(snapshot);
        self.publish_snapshot_changed();
    }

    pub(crate) fn set_direction_error(&self, id: AudioDirection, code: Option<&'static str>) {
        let mut snapshot = self.snapshot.write().expect("runtime state lock poisoned");
        if !snapshot.translation_running {
            return;
        }
        let direction = direction_mut(&mut snapshot, id);
        if !direction.enabled || direction.last_error_code.as_deref() == code {
            return;
        }
        direction.last_error_code = code.map(str::to_owned);
        drop(snapshot);
        self.publish_snapshot_changed();
    }

    pub fn set_translation_running(&self, running: bool) {
        self.update_translation_running(running, &[]);
    }

    pub(crate) fn update_translation_running(&self, running: bool, suspended: &[AudioDirection]) {
        let mut snapshot = self.snapshot.write().expect("runtime state lock poisoned");
        snapshot.translation_running = running;
        if running {
            for direction in &mut snapshot.directions {
                if direction.enabled && suspended.contains(&direction.direction_id) {
                    direction.last_error_code = Some("direction_unavailable".to_owned());
                }
            }
        } else {
            for direction in &mut snapshot.directions {
                direction.source_language = None;
                direction.last_error_code = None;
            }
            snapshot.self_test.status.debug_text = None;
            self.clear_live_debug_partials();
            self.debug_text
                .lock()
                .expect("debug text mutex poisoned")
                .clear_for_session_stop();
        }
        drop(snapshot);
        self.publish_snapshot_changed();
        tracing::info!(event = "translation_state_changed", running);
    }

    pub fn set_debug_text_enabled(&self, enabled: bool) {
        let mut snapshot = self.snapshot.write().expect("runtime state lock poisoned");
        snapshot.debug_text_enabled = enabled;
        if !enabled {
            snapshot.self_test.status.debug_text = None;
            self.clear_live_debug_partials();
        }
        self.debug_text
            .lock()
            .expect("debug text mutex poisoned")
            .set_enabled(enabled);
        drop(snapshot);
        let _ = self.debug_text_watch.send(enabled);
        self.publish_snapshot_changed();
        tracing::info!(event = "debug_text_state_changed", enabled);
    }

    fn clear_live_debug_partials(&self) {
        let mut partials = self
            .live_debug_partials
            .lock()
            .expect("live debug partials mutex poisoned");
        for partial in partials.iter_mut() {
            *partial = LiveDebugPartial::default();
        }
    }

    pub fn record_live_debug_text(
        &self,
        direction_id: AudioDirection,
        transcript: Option<(String, bool)>,
        translation: Option<(String, bool)>,
    ) -> bool {
        let snapshot = self.snapshot.read().expect("runtime state lock poisoned");
        if !snapshot.debug_text_enabled {
            return false;
        }
        let slot = usize::from(direction_id == AudioDirection::Speaker);
        let mut partials = self
            .live_debug_partials
            .lock()
            .expect("live debug partials mutex poisoned");
        let partial = &mut partials[slot];
        let max_bytes = crate::debug::MAX_DEBUG_TEXT_BYTES;
        let mut updated = false;

        if let Some((chunk, is_final)) = transcript
            && !(partial.transcript_final && chunk.is_empty() && is_final)
        {
            updated = true;
            if partial.transcript_final {
                // New speech turn must open a fresh row instead of overwriting an earlier turn.
                *partial = LiveDebugPartial::default();
            }
            if !chunk.is_empty() {
                if partial.transcript.len() + partial.translation.len() + chunk.len() > max_bytes {
                    *partial = LiveDebugPartial::default();
                }
                let remaining = max_bytes.saturating_sub(partial.translation.len());
                partial
                    .transcript
                    .push_str(truncate_utf8(&chunk, remaining));
            }
            partial.transcript_final = is_final;
        }

        if let Some((chunk, is_final)) = translation
            && !(partial.translation_final && chunk.is_empty() && is_final)
        {
            updated = true;
            if partial.translation_final {
                *partial = LiveDebugPartial::default();
            }
            if !chunk.is_empty() {
                if partial.transcript.len() + partial.translation.len() + chunk.len() > max_bytes {
                    *partial = LiveDebugPartial::default();
                }
                let remaining = max_bytes.saturating_sub(partial.transcript.len());
                partial
                    .translation
                    .push_str(truncate_utf8(&chunk, remaining));
            }
            partial.translation_final = is_final;
        }

        if !updated || (partial.transcript.is_empty() && partial.translation.is_empty()) {
            return false;
        }
        let event = DebugTextEvent::for_direction(
            direction_id,
            partial.transcript.clone(),
            partial.translation.clone(),
        );
        let pushed = self
            .debug_text
            .lock()
            .expect("debug text mutex poisoned")
            .upsert_for_direction(direction_id, event, partial.active_in_buffer);
        if pushed {
            partial.active_in_buffer = !(partial.transcript_final && partial.translation_final);
        }
        pushed
    }

    pub fn debug_text_snapshot(&self) -> (bool, Vec<DebugTextEvent>) {
        let snapshot = self.snapshot.read().expect("runtime state lock poisoned");
        if !snapshot.debug_text_enabled {
            return (false, Vec::new());
        }
        self.debug_text
            .lock()
            .expect("debug text mutex poisoned")
            .snapshot()
    }

    pub fn configure_debug_capture(&self, store: DebugCaptureStore) {
        self.debug_capture
            .lock()
            .expect("debug capture mutex poisoned")
            .store = Some(store);
    }

    pub fn set_debug_capture_enabled(&self, enabled: bool) -> Result<(), RuntimeMutationError> {
        let mut capture = self
            .debug_capture
            .lock()
            .expect("debug capture mutex poisoned");
        if enabled && capture.session.is_none() {
            let Some(store) = capture.store.as_ref() else {
                return Err(RuntimeMutationError::DebugCaptureUnavailable);
            };
            let name = format!("capture-{}", uuid::Uuid::new_v4());
            let session = store
                .start(
                    &name,
                    u64::try_from(self.monotonic_origin.elapsed().as_millis()).unwrap_or(u64::MAX),
                )
                .map_err(|_| RuntimeMutationError::DebugCaptureUnavailable)?;
            self.debug_capture_deadline
                .send_replace(Some(session.deadline_ms()));
            capture.session = Some(session);
        } else if !enabled {
            capture.session.take();
            self.debug_capture_deadline.send_replace(None);
        }
        self.snapshot
            .write()
            .expect("runtime state lock poisoned")
            .debug_capture_enabled = enabled;
        self.publish_snapshot_changed();
        tracing::info!(event = "debug_capture_state_changed", enabled);
        Ok(())
    }

    pub fn append_debug_capture(
        &self,
        bytes: &[u8],
        at_ms: u64,
    ) -> Result<(), RuntimeMutationError> {
        let mut capture = self
            .debug_capture
            .lock()
            .expect("debug capture mutex poisoned");
        let Some(session) = capture.session.as_mut() else {
            return Err(RuntimeMutationError::DebugCaptureUnavailable);
        };
        if let Err(reason) = session.append(bytes, at_ms) {
            capture.session.take();
            drop(capture);
            self.finish_debug_capture(reason);
            return Err(RuntimeMutationError::DebugCaptureStopped(reason));
        }
        Ok(())
    }

    pub async fn run_debug_capture_watchdog(self) {
        let mut deadlines = self.debug_capture_deadline.subscribe();
        loop {
            let deadline = *deadlines.borrow_and_update();
            let Some(deadline) = deadline else {
                if deadlines.changed().await.is_err() {
                    return;
                }
                continue;
            };
            let remaining = deadline.saturating_sub(self.monotonic_ms());
            tokio::select! {
                _ = tokio::time::sleep(Duration::from_millis(remaining)) => {
                    self.expire_debug_capture(deadline);
                }
                changed = deadlines.changed() => {
                    if changed.is_err() {
                        return;
                    }
                }
            }
        }
    }

    fn expire_debug_capture(&self, at_ms: u64) {
        let mut capture = self
            .debug_capture
            .lock()
            .expect("debug capture mutex poisoned");
        let Some(session) = capture.session.as_mut() else {
            return;
        };
        let Err(reason) = session.expire(at_ms) else {
            return;
        };
        capture.session.take();
        drop(capture);
        self.finish_debug_capture(reason);
    }

    fn finish_debug_capture(&self, reason: DebugCaptureStopReason) {
        self.debug_capture_deadline.send_replace(None);
        self.snapshot
            .write()
            .expect("runtime state lock poisoned")
            .debug_capture_enabled = false;
        self.publish_snapshot_changed();
        tracing::warn!(
            event = "debug_capture_stopped",
            reason = ?reason
        );
    }

    pub fn record_debug_text(&self, event: DebugTextEvent) -> bool {
        self.debug_text
            .lock()
            .expect("debug text mutex poisoned")
            .push(event)
    }

    pub fn debug_text_status(&self) -> DebugTextStatus {
        self.debug_text
            .lock()
            .expect("debug text mutex poisoned")
            .safe_status()
    }

    pub fn monotonic_ms(&self) -> u64 {
        u64::try_from(self.monotonic_origin.elapsed().as_millis()).unwrap_or(u64::MAX)
    }
}

fn is_valid_video_device(device: &str) -> bool {
    device.len() <= 64
        && device.strip_prefix("/dev/video").is_some_and(|suffix| {
            !suffix.is_empty()
                && suffix
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-')
        })
}

fn is_valid_monitor_source(source: &str, virtual_camera_device: &str) -> bool {
    if source.is_empty() || source.len() > 256 || source.chars().any(char::is_control) {
        return false;
    }
    if let Some(spec) = source.strip_prefix("x11:") {
        let (wid, crop) = match spec.split_once('@') {
            Some((w, c)) => (w, Some(c)),
            None => (spec, None),
        };
        let wid_ok = wid.strip_prefix("0x").is_some_and(|hex| {
            !hex.is_empty() && hex.len() <= 16 && hex.bytes().all(|b| b.is_ascii_hexdigit())
        });
        if !wid_ok {
            return false;
        }
        if let Some(coords) = crop {
            let mut parts = coords.split(',');
            let (Some(x), Some(y), Some(w), Some(h), None) = (
                parts.next(),
                parts.next(),
                parts.next(),
                parts.next(),
                parts.next(),
            ) else {
                return false;
            };
            return x.trim().parse::<u32>().is_ok()
                && y.trim().parse::<u32>().is_ok()
                && w.trim().parse::<u32>().is_ok_and(|val| val > 0)
                && h.trim().parse::<u32>().is_ok_and(|val| val > 0);
        }
        return true;
    }
    if let Some(coords) = source.strip_prefix("region:") {
        let mut parts = coords.split(',');
        let (Some(x), Some(y), Some(w), Some(h), None) = (
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
        ) else {
            return false;
        };
        return x.trim().parse::<i32>().is_ok()
            && y.trim().parse::<i32>().is_ok()
            && w.trim().parse::<u32>().is_ok_and(|val| val > 0)
            && h.trim().parse::<u32>().is_ok_and(|val| val > 0);
    }
    if let Some(dev) = source.strip_prefix("v4l2:") {
        return is_valid_video_device(dev) && dev != virtual_camera_device;
    }
    false
}

fn direction_mut(
    snapshot: &mut RuntimeSnapshot,
    direction_id: AudioDirection,
) -> &mut DirectionState {
    snapshot
        .directions
        .iter_mut()
        .find(|direction| direction.direction_id == direction_id)
        .expect("both runtime directions always exist")
}

fn reconcile_mic_local_voice_clone(snapshot: &mut RuntimeSnapshot) {
    let should_disable = snapshot
        .directions
        .iter()
        .find(|direction| direction.direction_id == AudioDirection::Microphone)
        .is_some_and(|mic| {
            mic.voice_clone_enabled
                && mic.voice_clone_tts_model.is_local()
                && !snapshot.is_voice_clone_model_available(&mic.voice_clone_tts_model)
        });
    if should_disable {
        direction_mut(snapshot, AudioDirection::Microphone).voice_clone_enabled = false;
    }
}

fn truncate_utf8(value: &str, max_bytes: usize) -> &str {
    if value.len() <= max_bytes {
        return value;
    }
    let mut end = max_bytes;
    while end > 0 && !value.is_char_boundary(end) {
        end -= 1;
    }
    &value[..end]
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use tokio::sync::broadcast::error::TryRecvError;
    use translator_audio::{
        AcousticSafety, AecCapability, AudioGraphState, DeviceHealth, DeviceSelectionState,
        DeviceState, GraphHealth, OutputMode, RouteResolution, RoutingState,
    };

    use crate::{DebugCaptureLimits, DebugCaptureStore, RuntimeMutationError};

    use super::{RuntimeEvent, RuntimeStore};

    #[test]
    fn direction_failure_is_visible_only_while_enabled_and_running() {
        use translator_core::AudioDirection::Speaker;
        let store = RuntimeStore::default();
        let report = || store.set_direction_error(Speaker, Some("direction_unavailable"));
        let state = || serde_json::to_value(store.snapshot().directions).unwrap();
        report();
        assert!(state()[1].get("last_error_code").is_none());
        store.set_translation_running(true);
        let mut events = store.subscribe().unwrap();
        assert_single_change_then_no_duplicate(&mut events, report, report);
        assert_eq!(state()[1]["last_error_code"], "direction_unavailable");
        assert!(state()[0].get("last_error_code").is_none());
        assert!(store.snapshot().speaker_translation_active());
        store
            .set_direction(super::DirectionPatch {
                direction_id: Speaker,
                enabled: Some(false),
                target_language: None,
                echo_target_language: None,
                voice_clone_enabled: None,
                voice_clone_tts_model: None,
            })
            .unwrap();
        report();
        assert!(state()[1].get("last_error_code").is_none());
    }

    #[test]
    fn detected_language_belongs_to_one_running_direction() {
        use translator_core::AudioDirection::{Microphone, Speaker};
        for (first, second) in [(Microphone, Speaker), (Speaker, Microphone)] {
            let store = RuntimeStore::default();
            let enable = |direction_id, enabled| super::DirectionPatch {
                direction_id,
                enabled: Some(enabled),
                target_language: None,
                echo_target_language: None,
                voice_clone_enabled: None,
                voice_clone_tts_model: None,
            };
            store.set_direction(enable(Microphone, true)).unwrap();
            store.set_translation_running(true);
            let code = |id| {
                super::direction_mut(&mut store.snapshot(), id)
                    .source_language
                    .clone()
            };
            let mut events = store.subscribe().unwrap();
            let detect = || store.set_source_language(first, Some("fr".into()));
            assert_single_change_then_no_duplicate(&mut events, detect, detect);
            for language in ["es", "yue", "de"] {
                store.set_source_language(second, Some(language.into()));
                assert_eq!(code(second).as_deref(), Some(language));
                assert_eq!(code(first).as_deref(), Some("fr"));
            }
            for invalid in ["", "und", "zxx", "mul", "x1", "words"] {
                store.set_source_language(first, Some(invalid.into()));
                assert_eq!(code(first).as_deref(), Some("fr"));
            }
            store.set_source_language(second, None);
            assert_eq!(code(second), None);
            store.set_direction(enable(first, false)).unwrap();
            detect();
            assert_eq!(code(first), None);
            store.set_source_language(second, Some("it".into()));
            store.set_translation_running(false);
            store.set_source_language(second, Some("fr".into()));
            assert_eq!(code(second), None);
        }
    }

    #[test]
    fn graph_route_and_device_watch_updates_publish_only_on_change() {
        let store = RuntimeStore::default();
        let mut receiver = store.subscribe().expect("event bus should be active");

        let graph = AudioGraphState {
            health: GraphHealth::Ready,
            endpoints: Vec::new(),
            owned_module_ids: Vec::new(),
            safe_error: None,
        };
        assert_single_change_then_no_duplicate(
            &mut receiver,
            || store.set_audio_graph(graph.clone()),
            || store.set_audio_graph(graph.clone()),
        );
        let mut changed_graph = graph;
        changed_graph.health = GraphHealth::Degraded;
        assert_change(&mut receiver, || store.set_audio_graph(changed_graph));

        let routes = RoutingState {
            candidates: Vec::new(),
            source_outputs: Vec::new(),
            conflicting_stream_ids: Vec::new(),
            active_route: None,
            resolution: RouteResolution::NoCandidate,
        };
        assert_single_change_then_no_duplicate(
            &mut receiver,
            || store.set_routes(routes.clone()),
            || store.set_routes(routes.clone()),
        );
        let mut changed_routes = routes;
        changed_routes.resolution = RouteResolution::AwaitingSelection;
        assert_change(&mut receiver, || store.set_routes(changed_routes));

        let unavailable = DeviceSelectionState {
            health: DeviceHealth::DeviceUnavailable,
            selected: None,
            pinned_name: None,
            current_default: None,
            pending_default: None,
        };
        let devices = DeviceState {
            source: unavailable.clone(),
            sink: unavailable,
            acoustic: AcousticSafety {
                mode: OutputMode::UnknownUnsafe,
                aec_capability: AecCapability::Unavailable,
                full_duplex_allowed: false,
                warning: None,
            },
        };
        assert_single_change_then_no_duplicate(
            &mut receiver,
            || store.set_devices(devices.clone()),
            || store.set_devices(devices.clone()),
        );
        let mut changed_devices = devices;
        changed_devices.acoustic.mode = OutputMode::Headphones;
        assert_change(&mut receiver, || store.set_devices(changed_devices));
    }

    #[test]
    fn graph_route_and_device_clear_publish_only_when_state_was_present() {
        let store = RuntimeStore::default();
        let mut receiver = store.subscribe().expect("event bus should be active");

        assert_change(&mut receiver, || {
            store.set_audio_graph(AudioGraphState {
                health: GraphHealth::Ready,
                endpoints: Vec::new(),
                owned_module_ids: Vec::new(),
                safe_error: None,
            });
        });
        assert_change(&mut receiver, || store.clear_audio_graph("unavailable"));
        store.clear_audio_graph("still_unavailable");
        assert!(matches!(receiver.try_recv(), Err(TryRecvError::Empty)));

        assert_change(&mut receiver, || {
            store.set_routes(RoutingState {
                candidates: Vec::new(),
                source_outputs: Vec::new(),
                conflicting_stream_ids: Vec::new(),
                active_route: None,
                resolution: RouteResolution::NoCandidate,
            });
        });
        assert_change(&mut receiver, || store.clear_routes("unavailable"));
        store.clear_routes("still_unavailable");
        assert!(matches!(receiver.try_recv(), Err(TryRecvError::Empty)));

        let unavailable = DeviceSelectionState {
            health: DeviceHealth::DeviceUnavailable,
            selected: None,
            pinned_name: None,
            current_default: None,
            pending_default: None,
        };
        assert_change(&mut receiver, || {
            store.set_devices(DeviceState {
                source: unavailable.clone(),
                sink: unavailable,
                acoustic: AcousticSafety {
                    mode: OutputMode::UnknownUnsafe,
                    aec_capability: AecCapability::Unavailable,
                    full_duplex_allowed: false,
                    warning: None,
                },
            });
        });
        assert_change(&mut receiver, || store.clear_devices("unavailable"));
        store.clear_devices("still_unavailable");
        assert!(matches!(receiver.try_recv(), Err(TryRecvError::Empty)));
    }

    #[tokio::test(start_paused = true)]
    async fn capture_watchdog_stops_silent_session_at_its_deadline_and_publishes_once() {
        let temp = tempfile::tempdir().unwrap();
        let store = RuntimeStore::default();
        store.configure_debug_capture(
            DebugCaptureStore::open(temp.path(), DebugCaptureLimits::new(1_000, 1024, 0)).unwrap(),
        );
        let mut receiver = store.subscribe().expect("event bus should be active");
        let watchdog = tokio::spawn(store.clone().run_debug_capture_watchdog());
        tokio::task::yield_now().await;

        tokio::time::advance(Duration::from_millis(100)).await;
        store.set_debug_capture_enabled(true).unwrap();
        assert!(matches!(
            receiver.try_recv(),
            Ok(RuntimeEvent::SnapshotChanged)
        ));
        tokio::task::yield_now().await;

        tokio::time::advance(Duration::from_millis(999)).await;
        tokio::task::yield_now().await;
        assert!(store.snapshot().debug_capture_enabled);
        assert!(matches!(receiver.try_recv(), Err(TryRecvError::Empty)));

        tokio::time::advance(Duration::from_millis(1)).await;
        tokio::task::yield_now().await;
        assert!(!store.snapshot().debug_capture_enabled);
        assert_eq!(
            store.append_debug_capture(&[0], 1_001),
            Err(RuntimeMutationError::DebugCaptureUnavailable)
        );
        assert!(matches!(
            receiver.try_recv(),
            Ok(RuntimeEvent::SnapshotChanged)
        ));
        assert!(matches!(receiver.try_recv(), Err(TryRecvError::Empty)));

        watchdog.abort();
        assert!(watchdog.await.unwrap_err().is_cancelled());
    }

    #[test]
    fn patch_video_enforces_device_validation_and_coupling_rules() {
        let store = RuntimeStore::default();
        assert_eq!(
            store
                .patch_video(super::VideoPatch {
                    camera_device: Some("/tmp/bad".to_owned()),
                    ..Default::default()
                })
                .unwrap_err(),
            RuntimeMutationError::InvalidVideoDevice
        );
        assert_eq!(
            store
                .patch_video(super::VideoPatch {
                    camera_enabled: Some(false),
                    lipsync_enabled: Some(true),
                    ..Default::default()
                })
                .unwrap_err(),
            RuntimeMutationError::InvalidVideoCoupling
        );

        let snap = store
            .patch_video(super::VideoPatch {
                lipsync_enabled: Some(true),
                ..Default::default()
            })
            .expect("enabling lipsync should auto-enable camera");
        assert!(snap.video.camera_enabled);
        assert!(snap.video.lipsync_enabled);

        let snap = store
            .patch_video(super::VideoPatch {
                camera_enabled: Some(false),
                ..Default::default()
            })
            .expect("disabling camera should force lipsync off");
        assert!(!snap.video.camera_enabled);
        assert!(!snap.video.lipsync_enabled);

        assert_eq!(
            store
                .patch_video(super::VideoPatch {
                    camera_device: Some("/dev/video42".to_owned()),
                    ..Default::default()
                })
                .unwrap_err(),
            RuntimeMutationError::InvalidVideoDevice
        );
        for bad_source in [
            "",
            "invalid:foo",
            "x11:not-hex",
            "x11:0x2c00004@10,20,0,360",
            "x11:0x2c00004@1,2,3",
            "x11:0x2c00004@-1,0,10,10",
            "region:1,2,0,4",
            "v4l2:/dev/video42",
        ] {
            assert_eq!(
                store
                    .patch_video(super::VideoPatch {
                        monitor_source: Some(Some(bad_source.to_owned())),
                        ..Default::default()
                    })
                    .unwrap_err(),
                RuntimeMutationError::InvalidMonitorSource,
                "expected invalid monitor source for {bad_source}"
            );
        }
        for good_source in ["region:-1920,0,1280,720", "x11:0x2c00004@10,20,640,360"] {
            assert!(
                store
                    .patch_video(super::VideoPatch {
                        monitor_source: Some(Some(good_source.to_owned())),
                        ..Default::default()
                    })
                    .is_ok(),
                "expected valid monitor source for {good_source}"
            );
        }
    }

    #[test]
    fn video_worker_telemetry_preserves_sibling_errors_and_syncs_monitor_stop() {
        let store = RuntimeStore::default();
        store
            .patch_video(super::VideoPatch {
                camera_enabled: Some(true),
                monitor_enabled: Some(true),
                ..Default::default()
            })
            .unwrap();

        // Monitor error must survive camera healthy heartbeat.
        store.update_video_worker_telemetry(
            "monitor",
            super::VideoWorkerStatus::Error,
            None,
            None,
            Some("monitor_window_failed".to_owned()),
        );
        store.update_video_worker_telemetry(
            "camera",
            super::VideoWorkerStatus::Running,
            Some(30),
            Some("1280x720".to_owned()),
            None,
        );
        assert_eq!(
            store.snapshot().video.last_error_code.as_deref(),
            Some("monitor_window_failed")
        );

        // Monitor clean Running clears its own error, and clean Stopped turns monitor_enabled off.
        store.update_video_worker_telemetry(
            "monitor",
            super::VideoWorkerStatus::Running,
            None,
            None,
            None,
        );
        assert_eq!(store.snapshot().video.last_error_code, None);
        store.update_video_worker_telemetry(
            "monitor",
            super::VideoWorkerStatus::Stopped,
            None,
            None,
            None,
        );
        assert!(!store.snapshot().video.monitor_enabled);

        // Stale non-Stopped telemetry after worker was disabled is ignored; explicit failure reverts enabled.
        store
            .patch_video(super::VideoPatch {
                camera_enabled: Some(false),
                ..Default::default()
            })
            .unwrap();
        store.update_video_worker_telemetry(
            "camera",
            super::VideoWorkerStatus::Running,
            Some(30),
            Some("1280x720".to_owned()),
            None,
        );
        assert_eq!(
            store.snapshot().video.camera_worker_state,
            super::VideoWorkerStatus::Stopped
        );
        store.update_video_worker_telemetry(
            "camera",
            super::VideoWorkerStatus::Error,
            Some(0),
            None,
            Some("stale_err".to_owned()),
        );
        assert_eq!(store.snapshot().video.last_error_code, None);

        store
            .patch_video(super::VideoPatch {
                lipsync_enabled: Some(true),
                ..Default::default()
            })
            .unwrap();
        store.record_video_worker_failure("camera", "video_worker_unavailable");
        let after_fail = store.snapshot().video;
        assert!(!after_fail.camera_enabled);
        assert!(!after_fail.lipsync_enabled);
        assert_eq!(
            after_fail.camera_worker_state,
            super::VideoWorkerStatus::Error
        );
        assert_eq!(
            after_fail.last_error_code.as_deref(),
            Some("video_worker_unavailable")
        );

        // Late Stopped telemetry for disabled slot must not wipe Error.
        store.update_video_worker_telemetry(
            "camera",
            super::VideoWorkerStatus::Stopped,
            Some(0),
            None,
            None,
        );
        assert_eq!(
            store.snapshot().video.camera_worker_state,
            super::VideoWorkerStatus::Error
        );
        assert_eq!(
            store.snapshot().video.last_error_code.as_deref(),
            Some("video_worker_unavailable")
        );

        // Patching sibling monitor slot must preserve spawn-failed camera Error.
        store
            .patch_video(super::VideoPatch {
                monitor_enabled: Some(true),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(
            store.snapshot().video.camera_worker_state,
            super::VideoWorkerStatus::Error
        );
        assert_eq!(
            store.snapshot().video.last_error_code.as_deref(),
            Some("video_worker_unavailable")
        );

        // Runtime Error clears stale active_resolution; patching camera_device on enabled slot resets Error -> Stopped.
        store
            .patch_video(super::VideoPatch {
                monitor_enabled: Some(false),
                camera_enabled: Some(true),
                ..Default::default()
            })
            .unwrap();
        store.update_video_worker_telemetry(
            "camera",
            super::VideoWorkerStatus::Running,
            Some(30),
            Some("1280x720".to_owned()),
            None,
        );
        store.update_video_worker_telemetry(
            "camera",
            super::VideoWorkerStatus::Error,
            None,
            None,
            Some("camera_open_failed".to_owned()),
        );
        let runtime_err = store.snapshot().video;
        assert_eq!(runtime_err.active_fps, 0);
        assert_eq!(runtime_err.active_resolution, None);
        store
            .patch_video(super::VideoPatch {
                camera_device: Some("/dev/video2".to_owned()),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(
            store.snapshot().video.camera_worker_state,
            super::VideoWorkerStatus::Stopped
        );
        assert_eq!(store.snapshot().video.last_error_code, None);
    }

    #[test]
    fn video_delay_smoothing_clamps_and_outgoing_pcm_taps_subscribers() {
        let store = RuntimeStore::default();
        store.publish_outgoing_pcm(100, 24000, &[1, 2]);

        let mut rx = store.subscribe_outgoing_pcm();
        store.record_direction_delay_ms(translator_core::AudioDirection::Microphone, 2000);
        store.publish_outgoing_pcm(123_456, 24000, &[10, 20, 30, 40]);

        let chunk = rx
            .try_recv()
            .expect("subscriber should receive outgoing PCM");
        assert_eq!(chunk.playout_end_ns, 123_456);
        assert_eq!(chunk.sample_rate_hz, 24000);
        assert_eq!(chunk.mic_delay_ms, 2000);
        assert_eq!(&*chunk.pcm, &[10, 20, 30, 40]);
    }

    #[test]
    fn repeated_set_voice_clone_available_does_not_override_user_disable() {
        let store = RuntimeStore::default();
        let mut rx = store.subscribe().expect("event subscriber available");
        store.set_voice_clone_available(true);
        assert!(matches!(rx.try_recv(), Ok(RuntimeEvent::SnapshotChanged)));
        assert!(store.snapshot().directions[0].voice_clone_enabled);

        store
            .set_direction(super::DirectionPatch {
                direction_id: translator_core::AudioDirection::Microphone,
                target_language: None,
                echo_target_language: None,
                enabled: None,
                voice_clone_enabled: Some(false),
                voice_clone_tts_model: None,
            })
            .unwrap();
        assert!(matches!(rx.try_recv(), Ok(RuntimeEvent::SnapshotChanged)));
        assert!(!store.snapshot().directions[0].voice_clone_enabled);

        // Repeating unchanged availability must neither re-enable voice clone nor publish.
        store.set_voice_clone_available(true);
        assert!(!store.snapshot().directions[0].voice_clone_enabled);
        assert!(matches!(rx.try_recv(), Err(TryRecvError::Empty)));
    }

    #[test]
    fn pocket_tts_readiness_is_separate_from_qwen_and_guards_non_english_without_cloud_fallback() {
        use translator_core::{
            AudioDirection::Microphone, DEFAULT_VOICE_CLONE_TTS_MODEL, LOCAL_POCKET_TTS_MODEL,
            LOCAL_QWEN3_TTS_1_7B_MODEL, VoiceCloneTtsModel,
        };

        // Additive default-false snapshot field preserves backwards-compatible deserialization.
        let legacy: super::VoiceCloneState = serde_json::from_value(serde_json::json!({
            "cloud_available": false,
            "local_runtime_available": true,
            "local_reference_present": true,
            "local_reference_duration_ms": 6000,
            "recording_active": false,
            "last_error_code": null
        }))
        .unwrap();
        assert!(!legacy.local_pocket_runtime_available);
        assert!(legacy.local_qwen_ready());
        assert!(!legacy.local_pocket_ready());

        let pocket = VoiceCloneTtsModel::try_new(LOCAL_POCKET_TTS_MODEL).unwrap();
        let qwen = VoiceCloneTtsModel::try_new(LOCAL_QWEN3_TTS_1_7B_MODEL).unwrap();
        let cloud = VoiceCloneTtsModel::try_new(DEFAULT_VOICE_CLONE_TTS_MODEL).unwrap();

        let store = RuntimeStore::default();
        // Qwen worker + reference ready, but Pocket cache missing -> Qwen ready, Pocket unavailable.
        store.set_local_voice_clone_runtimes_state(true, false, true, true, Some(6000), None);
        let snap = store.snapshot();
        assert!(snap.is_voice_clone_model_available(&qwen));
        assert!(!snap.is_voice_clone_model_available(&pocket));
        assert!(!snap.is_voice_clone_model_available(&cloud));
        assert_eq!(
            store.set_direction(super::DirectionPatch {
                direction_id: Microphone,
                target_language: None,
                echo_target_language: None,
                enabled: None,
                voice_clone_enabled: Some(true),
                voice_clone_tts_model: Some(LOCAL_POCKET_TTS_MODEL.to_owned()),
            }),
            Err(RuntimeMutationError::VoiceCloneUnavailable)
        );

        // Pocket cache ready, but shared reference missing -> Pocket unavailable until ref present.
        store.set_local_voice_clone_runtimes_state(false, true, false, false, None, None);
        assert!(!store.snapshot().is_voice_clone_model_available(&pocket));
        assert!(!store.snapshot().voice_clone_available);
        assert_eq!(
            store.set_direction(super::DirectionPatch {
                direction_id: Microphone,
                target_language: None,
                echo_target_language: None,
                enabled: None,
                voice_clone_enabled: Some(true),
                voice_clone_tts_model: Some(LOCAL_POCKET_TTS_MODEL.to_owned()),
            }),
            Err(RuntimeMutationError::VoiceCloneUnavailable)
        );

        // With shared reference present (and no cloud VOICE_ID): Pocket ready on English only.
        store.set_local_reference_state(true, true, Some(5000), None);
        let snap = store.snapshot();
        assert!(snap.voice_clone_available);
        assert!(snap.is_voice_clone_model_available(&pocket));
        assert!(!snap.is_voice_clone_model_available(&qwen));
        assert!(!snap.is_voice_clone_model_available(&cloud));

        store
            .set_direction(super::DirectionPatch {
                direction_id: Microphone,
                target_language: None,
                echo_target_language: None,
                enabled: None,
                voice_clone_enabled: Some(true),
                voice_clone_tts_model: Some(LOCAL_POCKET_TTS_MODEL.to_owned()),
            })
            .unwrap();
        assert!(store.snapshot().directions[0].voice_clone_enabled);

        // Changing language must not implicitly replace the selected clone with native audio.
        store.set_voice_clone_available(true);
        let switch_language = |voice_clone_enabled| super::DirectionPatch {
            direction_id: Microphone,
            target_language: Some("ru".to_owned()),
            echo_target_language: None,
            enabled: None,
            voice_clone_enabled,
            voice_clone_tts_model: None,
        };
        assert_eq!(
            store.set_direction(switch_language(None)),
            Err(RuntimeMutationError::VoiceCloneUnavailable)
        );
        assert!(store.snapshot().directions[0].voice_clone_enabled);
        store.set_direction(switch_language(Some(false))).unwrap();
        let after_ru = store.snapshot();
        assert_eq!(after_ru.directions[0].target_language.as_str(), "ru");
        assert!(!after_ru.directions[0].voice_clone_enabled);
        assert_eq!(
            after_ru.directions[0].voice_clone_tts_model.as_str(),
            LOCAL_POCKET_TTS_MODEL
        );
        assert!(!after_ru.is_voice_clone_model_available(&pocket));

        // Explicitly enabling Pocket on non-English is rejected.
        assert_eq!(
            store.set_direction(super::DirectionPatch {
                direction_id: Microphone,
                target_language: None,
                echo_target_language: None,
                enabled: None,
                voice_clone_enabled: Some(true),
                voice_clone_tts_model: None,
            }),
            Err(RuntimeMutationError::VoiceCloneUnavailable)
        );

        // Switching back to English + enabling in one patch succeeds.
        store
            .set_direction(super::DirectionPatch {
                direction_id: Microphone,
                target_language: Some("en".to_owned()),
                echo_target_language: None,
                enabled: None,
                voice_clone_enabled: Some(true),
                voice_clone_tts_model: None,
            })
            .unwrap();
        assert!(store.snapshot().directions[0].voice_clone_enabled);

        // Losing Pocket readiness while Qwen is still ready disables active Pocket clone.
        store.set_local_voice_clone_runtimes_state(true, false, true, true, Some(5000), None);
        let after_pocket_lost = store.snapshot();
        assert!(!after_pocket_lost.directions[0].voice_clone_enabled);
        assert_eq!(
            after_pocket_lost.directions[0]
                .voice_clone_tts_model
                .as_str(),
            LOCAL_POCKET_TTS_MODEL
        );
    }

    fn assert_single_change_then_no_duplicate(
        receiver: &mut tokio::sync::broadcast::Receiver<RuntimeEvent>,
        change: impl FnOnce(),
        duplicate: impl FnOnce(),
    ) {
        assert_change(receiver, change);
        duplicate();
        assert!(matches!(receiver.try_recv(), Err(TryRecvError::Empty)));
    }

    fn assert_change(
        receiver: &mut tokio::sync::broadcast::Receiver<RuntimeEvent>,
        change: impl FnOnce(),
    ) {
        change();
        assert!(matches!(
            receiver.try_recv(),
            Ok(RuntimeEvent::SnapshotChanged)
        ));
    }
}
