export type AudioDirection = "microphone" | "speaker";
export type DebugControl = "debug_text" | "debug_capture";
export type DebugLifecycleEvent =
  | "session_stop"
  | "daemon_restart"
  | "ui_close";
export type ProviderId = "gemini";
export type AudioMixField = keyof AudioMixVolumes;

export const DEFAULT_GEMINI_MODEL_ID = "gemini-4-live-translate";
export const DEFAULT_VOICE_CLONE_TTS_MODEL = "gemini-3.8-flash-lite-tts";

export const SUPPORTED_VOICE_CLONE_TTS_MODELS = [
  ["gemini-3.8-flash-lite-tts", "Flash Lite TTS · быстрее"],
  ["gemini-3.8-flash-tts", "Flash TTS · выше качество"],
] as const;

export type VoiceCloneTtsModel =
  (typeof SUPPORTED_VOICE_CLONE_TTS_MODELS)[number][0];

export const SUPPORTED_TARGET_LANGUAGES = [
  ["en", "English"],
  ["ru", "Русский"],
  ["de", "Deutsch"],
  ["es", "Español"],
  ["fr", "Français"],
  ["it", "Italiano"],
  ["pt-BR", "Português (Brasil)"],
  ["pl", "Polski"],
  ["uk", "Українська"],
  ["tr", "Türkçe"],
  ["zh-Hans", "中文 (简体)"],
  ["ja", "日本語"],
  ["ko", "한국어"],
  ["ar", "العربية"],
  ["hi", "हिन्दी"],
  ["nl", "Nederlands"],
  ["sv", "Svenska"],
  ["cs", "Čeština"],
  ["he", "עברית"],
  ["vi", "Tiếng Việt"],
] as const;

export type TargetLanguageCode = (typeof SUPPORTED_TARGET_LANGUAGES)[number][0];

export interface DebugTextEvent {
  direction_id?: AudioDirection;
  transcript: string;
  translation: string;
}

export interface DebugTextSnapshot {
  enabled: boolean;
  events: DebugTextEvent[];
}

export interface DirectionState {
  direction_id: AudioDirection;
  target_language: TargetLanguageCode;
  echo_target_language: boolean;
  enabled: boolean;
  voice_clone_enabled?: boolean;
  voice_clone_tts_model?: VoiceCloneTtsModel;
}

export interface AudioMixVolumes {
  microphone_original_percent: number;
  microphone_translation_percent: number;
  speaker_original_percent: number;
  speaker_translation_percent: number;
}

export interface AudioEndpointState {
  role: string;
  kind: string;
  name: string;
  endpoint_id?: number | null;
  owner_module_id?: number | null;
  available: boolean;
  daemon_owned: boolean;
}

export interface AudioGraphState {
  health: string;
  endpoints: AudioEndpointState[];
  owned_module_ids: number[];
  safe_error?: {
    code: string;
    safe_message: string;
    retryable: boolean;
  } | null;
}

export interface RouteCandidate {
  stream_id: number;
  application: string;
  stable_app_key: string;
  application_name: string;
  process_binary: string;
  pipewire_node_name?: string | null;
  media_role?: string | null;
  description?: string | null;
  current_sink_id: number;
  current_sink_name: string;
  call_like: boolean;
}

export interface IncomingRoute {
  stream_id: number;
  application: string;
  stable_app_key: string;
  original_sink_id: number;
  original_sink_name: string;
  target_sink_name: string;
  route_method?: "pulse_move" | "pipe_wire_links";
  pipewire_node_name?: string | null;
}

export interface RoutingState {
  candidates: RouteCandidate[];
  source_outputs: Array<Record<string, unknown>>;
  conflicting_stream_ids: number[];
  active_route?: IncomingRoute | null;
  resolution: string;
}

export interface DeviceState {
  source: DeviceSelectionState;
  sink: DeviceSelectionState;
  acoustic: {
    mode: string;
    aec_capability: Record<string, unknown> | string;
    full_duplex_allowed: boolean;
    warning?: string | null;
  };
}

export interface DeviceSelectionState {
  health: string;
  selected?: PhysicalDevice | null;
  pinned_name?: string | null;
  current_default?: string | null;
  pending_default?: string | null;
}

export interface PhysicalDevice {
  id: number;
  name: string;
  description: string;
  active_port?: string | null;
  active_port_type?: string | null;
  available: boolean;
}

export interface RoundTripLatency {
  outgoing_first_audio_ms?: number | null;
  english_monitor_complete_ms?: number | null;
  incoming_first_audio_ms?: number | null;
  physical_mic_onset_to_returned_ru_first_audible_ms?: number | null;
}

export interface RoundTripStatus {
  session_id?: string | null;
  checkpoint?: string | null;
  recursion_count: number;
  latency: RoundTripLatency;
  exact_pcm?: Record<string, unknown> | null;
  safe_error?: string | null;
  debug_text?: DebugTextEvent | null;
}

export interface RoundTripSelfTestState {
  availability: string;
  preconditions?: Record<string, unknown> | null;
  status: RoundTripStatus;
}

export type VideoWorkerStatus = "stopped" | "starting" | "running" | "error";

export interface VideoState {
  camera_enabled: boolean;
  lipsync_enabled: boolean;
  camera_device: string;
  virtual_camera_device: string;
  monitor_enabled: boolean;
  monitor_source: string | null;
  microphone_delay_ms: number;
  speaker_delay_ms: number;
  camera_worker_state: VideoWorkerStatus;
  monitor_worker_state: VideoWorkerStatus;
  active_fps: number;
  active_resolution?: string | null;
  last_error_code?: string | null;
}

export interface VideoCameraOption {
  device: string;
  label: string;
}

export interface MonitorSourceOption {
  id: string;
  kind: string;
  label: string;
  width?: number | null;
  height?: number | null;
}

export interface VideoSourcesSnapshot {
  cameras: VideoCameraOption[];
  monitor_sources: MonitorSourceOption[];
}

export const DEFAULT_VIDEO_STATE: VideoState = {
  camera_enabled: false,
  lipsync_enabled: false,
  camera_device: "/dev/video0",
  virtual_camera_device: "/dev/video42",
  monitor_enabled: false,
  monitor_source: null,
  microphone_delay_ms: 0,
  speaker_delay_ms: 0,
  camera_worker_state: "stopped",
  monitor_worker_state: "stopped",
  active_fps: 0,
  active_resolution: null,
  last_error_code: null,
};

export interface RuntimeSnapshot {
  translation_running: boolean;
  debug_text_enabled: boolean;
  debug_capture_enabled: boolean;
  directions?: DirectionState[];
  audio_mix?: AudioMixVolumes;
  provider_id: ProviderId;
  provider_ready: boolean;
  voice_clone_available?: boolean;
  model_id?: string;
  audio_leaves_machine?: boolean;
  audio_graph?: AudioGraphState | null;
  routes?: RoutingState | null;
  devices?: DeviceState | null;
  video?: VideoState;
  self_test?: RoundTripSelfTestState;
}

export interface UiModel {
  debugTextWarning: boolean;
  debugCaptureWarning: boolean;
  audioLeavesMachine: boolean;
  modelId: string;
  acousticFeedbackWarning: boolean;
  diagnostics: ReturnType<typeof roundTripControlState>;
  audioMix: AudioMixVolumes;
}

export const DEFAULT_AUDIO_MIX: AudioMixVolumes = {
  microphone_original_percent: 0,
  microphone_translation_percent: 100,
  speaker_original_percent: 70,
  speaker_translation_percent: 90,
};

export interface SnapshotToken {
  readonly generation: number;
}

export class SnapshotGuard {
  #generation = 0;
  #latestMutation = 0;
  #inFlightMutations = 0;

  beginPoll(): SnapshotToken {
    return { generation: this.#generation };
  }

  acceptPoll(token: SnapshotToken): boolean {
    return this.#inFlightMutations === 0 && token.generation === this.#generation;
  }

  beginMutation(): SnapshotToken {
    this.#generation += 1;
    this.#latestMutation = this.#generation;
    this.#inFlightMutations += 1;
    return { generation: this.#generation };
  }

  finishMutation(token: SnapshotToken): boolean {
    this.#inFlightMutations = Math.max(0, this.#inFlightMutations - 1);
    return token.generation === this.#latestMutation;
  }
}

export class BusyTracker {
  #nextToken = 0;
  #activeToken: number | null = null;
  #current: string | null = null;

  get current(): string | null {
    return this.#current;
  }

  begin(key: string): number {
    this.#nextToken += 1;
    this.#activeToken = this.#nextToken;
    this.#current = key;
    return this.#activeToken;
  }

  finish(token: number): boolean {
    if (this.#activeToken !== token) {
      return false;
    }
    this.#activeToken = null;
    this.#current = null;
    return true;
  }
}

export function formatProviderHealth(
  connected: boolean,
  snapshot: RuntimeSnapshot,
): string {
  if (!connected) {
    return "offline";
  }
  return snapshot.provider_ready ? "ready" : "unavailable";
}

export function buildUiModel(snapshot: RuntimeSnapshot): UiModel {
  const status = snapshot.self_test?.status;
  return {
    debugTextWarning: snapshot.debug_text_enabled,
    debugCaptureWarning: snapshot.debug_capture_enabled,
    audioLeavesMachine: snapshot.audio_leaves_machine ?? true,
    modelId: snapshot.model_id?.trim() || DEFAULT_GEMINI_MODEL_ID,
    acousticFeedbackWarning:
      snapshot.devices?.acoustic.full_duplex_allowed === false ||
      snapshot.audio_graph?.health === "degraded",
    diagnostics: roundTripControlState(status),
    audioMix: normalizeAudioMix(snapshot.audio_mix),
  };
}

function normalizeAudioMix(volumes: AudioMixVolumes | undefined): AudioMixVolumes {
  if (!volumes) {
    return { ...DEFAULT_AUDIO_MIX };
  }
  return {
    microphone_original_percent: clampVolume(volumes.microphone_original_percent),
    microphone_translation_percent: clampVolume(volumes.microphone_translation_percent),
    speaker_original_percent: clampVolume(volumes.speaker_original_percent),
    speaker_translation_percent: clampVolume(volumes.speaker_translation_percent),
  };
}

function clampVolume(value: number): number {
  if (!Number.isFinite(value)) {
    return 0;
  }
  return Math.max(0, Math.min(100, Math.round(value)));
}

export function debugToggleIntent(control: DebugControl, enabled: boolean) {
  return {
    command:
      control === "debug_text"
        ? "translator_set_debug_text"
        : "translator_set_debug_capture",
    args: { enabled },
  };
}

export function audioMixPatchIntent(field: AudioMixField, value: number) {
  return {
    command: "translator_set_audio_mix",
    args: { [audioMixArgument(field)]: clampVolume(value) },
  };
}

export function currentAudioMixPatchIntent(
  field: AudioMixField,
  value: number,
  snapshot: RuntimeSnapshot,
): ReturnType<typeof audioMixPatchIntent> | null {
  const current = normalizeAudioMix(snapshot.audio_mix)[field];
  const next = clampVolume(value);
  if (current !== next) {
    return null;
  }
  return audioMixPatchIntent(field, next);
}

export function directionToggleIntent(
  directionId: AudioDirection,
  enabled: boolean,
) {
  return {
    command: "translator_set_direction",
    args: { directionId, enabled },
  };
}

export function directionTargetIntent(
  directionId: AudioDirection,
  targetLanguage: TargetLanguageCode,
) {
  return {
    command: "translator_set_direction",
    args: { directionId, targetLanguage },
  };
}

export function directionEchoIntent(
  directionId: AudioDirection,
  echoTargetLanguage: boolean,
) {
  return {
    command: "translator_set_direction",
    args: { directionId, echoTargetLanguage },
  };
}

export function directionVoiceCloneIntent(
  directionId: AudioDirection,
  voiceCloneEnabled: boolean,
) {
  return {
    command: "translator_set_direction",
    args: { directionId, voiceCloneEnabled },
  };
}

export function directionVoiceCloneModelIntent(
  directionId: AudioDirection,
  voiceCloneTtsModel: VoiceCloneTtsModel,
) {
  return {
    command: "translator_set_direction",
    args: { directionId, voiceCloneTtsModel },
  };
}

export function videoCameraToggleIntent(cameraEnabled: boolean) {
  return {
    command: "translator_set_video",
    args: cameraEnabled ? { cameraEnabled: true } : { cameraEnabled: false, lipsyncEnabled: false },
  };
}

export function videoLipsyncToggleIntent(lipsyncEnabled: boolean) {
  return {
    command: "translator_set_video",
    args: lipsyncEnabled ? { cameraEnabled: true, lipsyncEnabled: true } : { lipsyncEnabled: false },
  };
}

export function videoCameraDeviceIntent(cameraDevice: string) {
  return {
    command: "translator_set_video",
    args: { cameraDevice },
  };
}

export function videoMonitorToggleIntent(monitorEnabled: boolean) {
  return {
    command: "translator_set_video",
    args: { monitorEnabled },
  };
}

export function videoMonitorSourceIntent(monitorSource: string) {
  return {
    command: "translator_set_video",
    args: monitorSource === "" ? { clearMonitorSource: true } : { monitorSource },
  };
}

export function videoPickRegionIntent() {
  return {
    command: "translator_pick_monitor_region",
    args: {},
  };
}

export function videoClearMonitorRegionIntent(monitorSource: string | null | undefined) {
  if (!monitorSource) {
    return null;
  }
  if (monitorSource.startsWith("x11:") && monitorSource.includes("@")) {
    return videoMonitorSourceIntent(monitorSource.slice(0, monitorSource.indexOf("@")));
  }
  if (monitorSource.startsWith("region:")) {
    return videoMonitorSourceIntent("");
  }
  return null;
}

export function formatOutgoingVideoHint(video: VideoState | undefined): string {
  const v = video ?? DEFAULT_VIDEO_STATE;
  if (v.camera_worker_state === "error" && v.last_error_code) {
    return `Ошибка камеры: ${v.last_error_code}`;
  }
  if (!v.camera_enabled) {
    return "Translator_Camera (/dev/video42) выкл";
  }
  const mode =
    v.last_error_code === "lipsync_failed"
      ? "Passthrough (ошибка Lip-Sync: lipsync_failed)"
      : v.lipsync_enabled
        ? `Lip-Sync ~${v.microphone_delay_ms > 0 ? v.microphone_delay_ms : 1800} ms`
        : "Passthrough (0 ms)";
  const profile = v.active_fps > 0
    ? `${v.active_resolution ?? "1280x720"} @ ${v.active_fps} FPS`
    : v.camera_worker_state === "starting"
      ? "запуск..."
      : v.virtual_camera_device;
  return `${profile} · ${mode}`;
}

export function formatIncomingMonitorHint(video: VideoState | undefined): string {
  const v = video ?? DEFAULT_VIDEO_STATE;
  if (v.monitor_worker_state === "error" && v.last_error_code) {
    return `Ошибка монитора: ${v.last_error_code}`;
  }
  if (!v.monitor_enabled) {
    return "Выкл — смотрите оригинал";
  }
  const delay = v.speaker_delay_ms > 0 ? v.speaker_delay_ms : 1800;
  return `Окно Translator Monitor · задержка ~${delay} ms`;
}

function audioMixArgument(field: AudioMixField): string {
  const parts = field.split("_");
  return parts
    .map((part, index) =>
      index === 0 ? part : part.charAt(0).toUpperCase() + part.slice(1),
    )
    .join("");
}

export function roundTripControlState(status: RoundTripStatus | undefined) {
  const checkpoint = status?.checkpoint ?? null;
  const active =
    checkpoint !== null &&
    !["completed", "failed", "stopped"].includes(checkpoint);

  return {
    primaryAction: active ? "stop" : "start",
    stopVisible: active,
    checkpoint,
    teardownComplete: checkpoint === "stopped" || checkpoint === "completed",
    safeError: status?.safe_error ?? null,
  };
}

export function lifecycleEventClearsDebugText(
  event: DebugLifecycleEvent,
): boolean {
  return ["session_stop", "daemon_restart", "ui_close"].includes(event);
}

export function labelLanguage(language: string | undefined): string {
  if (!language) {
    return "—";
  }
  const match = SUPPORTED_TARGET_LANGUAGES.find(([code]) => code === language);
  return match ? match[1] : language;
}

export function formatMs(value: number | null | undefined): string {
  return typeof value === "number" && value > 0 ? `${value} ms` : "Нет данных";
}
