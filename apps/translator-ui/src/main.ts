import { invoke } from "@tauri-apps/api/core";

import {
  BusyTracker,
  DEFAULT_AUDIO_MIX,
  DEFAULT_GEMINI_MODEL_ID,
  DEFAULT_VIDEO_STATE,
  DEFAULT_VOICE_CLONE_STATE,
  DEFAULT_VOICE_CLONE_TTS_MODEL,
  SUPPORTED_TARGET_LANGUAGES,
  SUPPORTED_VOICE_CLONE_TTS_MODELS,
  SnapshotGuard,
  buildUiModel,
  currentAudioMixPatchIntent,
  debugToggleIntent,
  directionEchoIntent,
  directionTargetIntent,
  directionToggleIntent,
  directionVoiceCloneIntent,
  directionVoiceCloneModelIntent,
  formatIncomingMonitorHint,
  formatMs,
  formatOutgoingVideoHint,
  formatProviderHealth,
  formatVoiceCloneHint,
  isLocalVoiceCloneModel,
  isLocalVoiceCloneRuntimeAvailable,
  isVoiceCloneModelAvailable,
  labelLanguage,
  labelSourceLanguage,
  lifecycleEventClearsDebugText,
  roundTripControlState,
  supportsVoiceCloneTarget,
  voiceCloneDeleteIntent,
  voiceCloneRecordIntent,
  voiceCloneUploadIntent,
  videoCameraDeviceIntent,
  videoCameraToggleIntent,
  videoClearMonitorRegionIntent,
  videoLipsyncToggleIntent,
  videoMonitorSourceIntent,
  videoMonitorToggleIntent,
  videoPickRegionIntent,
  type AudioDirection,
  type AudioMixField,
  type AudioMixVolumes,
  type DebugControl,
  type DebugLifecycleEvent,
  type DebugTextEvent,
  type DebugTextSnapshot,
  type DirectionState,
  type RouteCandidate,
  type RuntimeSnapshot,
  type SnapshotToken,
  type TargetLanguageCode,
  type VideoSourcesSnapshot,
  type VoiceCloneTtsModel,
} from "./uiModel";

type UiSection = "status" | "routes" | "diagnostics";

interface AppState {
  snapshot: RuntimeSnapshot;
  debugTextEvents: DebugTextEvent[];
  videoSources: VideoSourcesSnapshot;
  connected: boolean;
  busy: string | null;
  error: string | null;
  lastUpdated: Date | null;
  activeSection: UiSection;
}

interface MountedSlot {
  node: HTMLElement;
  key: string;
}

interface MountedDirectionPanel {
  root: HTMLElement;
  headingTarget: HTMLElement;
  stateBadge: HTMLElement;
  quickEn: HTMLButtonElement;
  quickRu: HTMLButtonElement;
  enabledLabel: HTMLElement;
  enabledInput: HTMLInputElement;
  targetSelect: HTMLSelectElement;
  echoInput: HTMLInputElement;
  voiceCloneInput: HTMLInputElement | null;
  voiceCloneModelSelect: HTMLSelectElement | null;
  voiceCloneRefControls: HTMLElement | null;
  voiceCloneRecordButton: HTMLButtonElement | null;
  voiceCloneUploadButton: HTMLButtonElement | null;
  voiceCloneUploadInput: HTMLInputElement | null;
  voiceCloneDeleteButton: HTMLButtonElement | null;
  voiceCloneHint: HTMLElement | null;
  videoCameraInput: HTMLInputElement | null;
  videoLipsyncInput: HTMLInputElement | null;
  videoCameraSelect: HTMLSelectElement | null;
  videoCameraSelectKey: string;
  videoCameraHint: HTMLElement | null;
  videoMonitorInput: HTMLInputElement | null;
  videoMonitorSelect: HTMLSelectElement | null;
  videoMonitorSelectKey: string;
  videoPickRegionButton: HTMLButtonElement | null;
  videoClearRegionButton: HTMLButtonElement | null;
  videoRefreshSourcesButton: HTMLButtonElement | null;
  videoMonitorHint: HTMLElement | null;
}

interface MountedAudioMixBand {
  root: HTMLElement;
  summary: HTMLElement;
  sliders: Record<
    AudioMixField,
    { valueNode: HTMLElement; input: HTMLInputElement }
  >;
}

interface MountedShell {
  shell: HTMLElement;
  slots: {
    sidebar: MountedSlot;
    topbar: MountedSlot;
    warningBand: MountedSlot;
    runtimeBand: MountedSlot;
    controlsBand: MountedSlot;
    routeSection: MountedSlot;
    graphSection: MountedSlot;
    diagnosticsSection: MountedSlot;
    debugTextSection: MountedSlot;
  };
  audioMix: MountedAudioMixBand;
  directions: Record<AudioDirection, MountedDirectionPanel>;
}

let snapshotGuard = new SnapshotGuard();
let busyTracker = new BusyTracker();
const audioMixTimers: Partial<Record<AudioMixField, number>> = {};
let wasDisconnected = true;
let appRoot: HTMLElement | null = null;
let mountedShell: MountedShell | null = null;
let lastRenderKey: string | null = null;
let pollTimerId: number | null = null;
let pageHideHandler: (() => void) | null = null;

const state: AppState = {
  snapshot: defaultSnapshot(),
  debugTextEvents: [],
  videoSources: {
    cameras: [{ device: "/dev/video0", label: "/dev/video0" }],
    monitor_sources: [],
  },
  connected: false,
  busy: null,
  error: null,
  lastUpdated: null,
  activeSection: "status",
};

export async function startApp(root: HTMLElement): Promise<() => void> {
  clearPendingAudioMixTimers();
  if (pollTimerId !== null) {
    window.clearInterval(pollTimerId);
    pollTimerId = null;
  }
  if (pageHideHandler !== null) {
    window.removeEventListener("pagehide", pageHideHandler);
    pageHideHandler = null;
  }

  snapshotGuard = new SnapshotGuard();
  busyTracker = new BusyTracker();
  wasDisconnected = true;
  state.snapshot = defaultSnapshot();
  state.debugTextEvents = [];
  state.videoSources = {
    cameras: [{ device: "/dev/video0", label: "/dev/video0" }],
    monitor_sources: [],
  };
  state.connected = false;
  state.busy = null;
  state.error = null;
  state.lastUpdated = null;
  state.activeSection = "status";
  appRoot = root;
  mountedShell = null;
  lastRenderKey = null;

  render();
  await refreshStatus();
  pollTimerId = window.setInterval(() => {
    void refreshStatus();
  }, 2000);
  pageHideHandler = () => {
    clearDebugText("ui_close");
  };
  window.addEventListener("pagehide", pageHideHandler);

  return () => {
    clearPendingAudioMixTimers();
    if (pollTimerId !== null) {
      window.clearInterval(pollTimerId);
      pollTimerId = null;
    }
    if (pageHideHandler !== null) {
      window.removeEventListener("pagehide", pageHideHandler);
      pageHideHandler = null;
    }
    appRoot = null;
    mountedShell = null;
    lastRenderKey = null;
  };
}

const initialRoot =
  typeof document !== "undefined" ? document.querySelector<HTMLDivElement>("#app") : null;
if (initialRoot) {
  void startApp(initialRoot);
}

function renderStateKey(): string {
  return JSON.stringify({
    connected: state.connected,
    busy: state.busy,
    error: state.error,
    activeSection: state.activeSection,
    snapshot: state.snapshot,
    debugTextEvents: state.debugTextEvents,
    videoSources: state.videoSources,
  });
}

function createSlot(build: () => HTMLElement, key: string): MountedSlot {
  return { node: build(), key };
}

function replaceSlotIfChanged(
  slot: MountedSlot,
  nextKey: string,
  build: () => HTMLElement,
): void {
  if (slot.key === nextKey) {
    return;
  }
  const nextNode = build();
  slot.node.replaceWith(nextNode);
  slot.node = nextNode;
  slot.key = nextKey;
}

function render(): void {
  if (!appRoot) {
    return;
  }
  const hasPendingAudioMix = Object.keys(audioMixTimers).length > 0;
  const nextKey = renderStateKey();
  if (mountedShell !== null && !hasPendingAudioMix && nextKey === lastRenderKey) {
    return;
  }
  const model = buildUiModel(state.snapshot);
  if (mountedShell === null) {
    mountedShell = mountAppShell(model);
    appRoot.replaceChildren(mountedShell.shell);
  } else {
    updateAppShell(mountedShell, model);
  }
  lastRenderKey = hasPendingAudioMix ? null : nextKey;
}

function sidebarKey(): string {
  return state.activeSection;
}

function topbarKey(): string {
  return state.connected ? "1" : "0";
}

function warningBandKey(model: ReturnType<typeof buildUiModel>): string {
  return JSON.stringify([
    model.audioLeavesMachine,
    model.debugTextWarning,
    model.debugCaptureWarning,
    model.acousticFeedbackWarning,
    state.error,
  ]);
}

function runtimeBandKey(model: ReturnType<typeof buildUiModel>): string {
  const mic = directionState("microphone");
  return JSON.stringify([
    state.connected,
    state.snapshot.translation_running,
    state.snapshot.provider_ready,
    Boolean(mic.voice_clone_enabled),
    mic.voice_clone_tts_model ?? DEFAULT_VOICE_CLONE_TTS_MODEL,
    model.modelId,
    model.diagnostics.checkpoint,
  ]);
}

function controlsBandKey(model: ReturnType<typeof buildUiModel>): string {
  return JSON.stringify([
    state.connected,
    state.busy,
    state.snapshot.translation_running,
    state.snapshot.debug_text_enabled,
    state.snapshot.debug_capture_enabled,
    model.modelId,
  ]);
}

function routeSectionKey(): string {
  return JSON.stringify([
    state.connected,
    state.busy,
    state.snapshot.routes ?? null,
  ]);
}

function graphSectionKey(): string {
  return JSON.stringify([
    state.snapshot.audio_graph ?? null,
    state.snapshot.devices ?? null,
  ]);
}

function diagnosticsSectionKey(model: ReturnType<typeof buildUiModel>): string {
  return JSON.stringify([
    state.connected,
    state.busy,
    state.snapshot.self_test ?? null,
    model.diagnostics.teardownComplete,
  ]);
}

function debugTextSectionKey(model: ReturnType<typeof buildUiModel>): string {
  return JSON.stringify([
    model.debugTextWarning,
    state.debugTextEvents,
    state.snapshot.self_test?.status.debug_text ?? null,
  ]);
}

function mountAppShell(model: ReturnType<typeof buildUiModel>): MountedShell {
  const shell = element("div", "app-shell");
  const sidebarSlot = createSlot(() => sidebar(), sidebarKey());
  shell.append(sidebarSlot.node);

  const slots = {
    sidebar: sidebarSlot,
    topbar: createSlot(() => topbar(), topbarKey()),
    warningBand: createSlot(() => warningBand(model), warningBandKey(model)),
    runtimeBand: createSlot(() => runtimeBand(model), runtimeBandKey(model)),
    controlsBand: createSlot(() => controlsBand(model), controlsBandKey(model)),
    routeSection: createSlot(() => routeSection(), routeSectionKey()),
    graphSection: createSlot(() => graphSection(), graphSectionKey()),
    diagnosticsSection: createSlot(
      () => diagnosticsSection(model),
      diagnosticsSectionKey(model),
    ),
    debugTextSection: createSlot(
      () => debugTextSection(model),
      debugTextSectionKey(model),
    ),
  };

  const audioMix = createAudioMixBand(model);
  const micPanel = createDirectionPanel("microphone");
  const speakerPanel = createDirectionPanel("speaker");
  const directionsGrid = element("section", "direction-grid");
  directionsGrid.setAttribute("aria-label", "Направления перевода");
  directionsGrid.append(micPanel.root, speakerPanel.root);

  const main = element("main");
  main.append(
    slots.topbar.node,
    slots.warningBand.node,
    slots.runtimeBand.node,
    slots.controlsBand.node,
    audioMix.root,
    directionsGrid,
    slots.routeSection.node,
    slots.graphSection.node,
    slots.diagnosticsSection.node,
    slots.debugTextSection.node,
  );
  shell.append(main);

  return {
    shell,
    slots,
    audioMix,
    directions: {
      microphone: micPanel,
      speaker: speakerPanel,
    },
  };
}

function updateAppShell(
  mounted: MountedShell,
  model: ReturnType<typeof buildUiModel>,
): void {
  replaceSlotIfChanged(mounted.slots.sidebar, sidebarKey(), () => sidebar());
  replaceSlotIfChanged(mounted.slots.topbar, topbarKey(), () => topbar());
  replaceSlotIfChanged(mounted.slots.warningBand, warningBandKey(model), () =>
    warningBand(model),
  );
  replaceSlotIfChanged(mounted.slots.runtimeBand, runtimeBandKey(model), () =>
    runtimeBand(model),
  );
  replaceSlotIfChanged(mounted.slots.controlsBand, controlsBandKey(model), () =>
    controlsBand(model),
  );
  updateAudioMixBand(mounted.audioMix, model);
  updateDirectionPanel(mounted.directions.microphone, "microphone");
  updateDirectionPanel(mounted.directions.speaker, "speaker");
  replaceSlotIfChanged(mounted.slots.routeSection, routeSectionKey(), () =>
    routeSection(),
  );
  replaceSlotIfChanged(mounted.slots.graphSection, graphSectionKey(), () =>
    graphSection(),
  );
  replaceSlotIfChanged(
    mounted.slots.diagnosticsSection,
    diagnosticsSectionKey(model),
    () => diagnosticsSection(model),
  );
  replaceSlotIfChanged(
    mounted.slots.debugTextSection,
    debugTextSectionKey(model),
    () => debugTextSection(model),
  );
}

function sidebar(): HTMLElement {
  const aside = element("aside", "sidebar");
  aside.setAttribute("aria-label", "Разделы");

  const brand = element("div", "brand");
  brand.append(element("span", "brand-mark", "T"), element("span", "", "Translator"));

  const nav = element("nav");
  nav.append(
    navItem("Состояние", "status"),
    navItem("Маршруты", "routes"),
    navItem("Диагностика", "diagnostics"),
  );

  const privacy = element("div", "privacy-state");
  privacy.append(
    element("span", "status-dot warn"),
    element("span", "", "Google Cloud · Gemini Live"),
  );

  aside.append(brand, nav, privacy);
  return aside;
}

function navItem(text: string, section: UiSection): HTMLElement {
  const active = state.activeSection === section;
  const item = element("a", `nav-item ${active ? "active" : ""}`, text);
  item.setAttribute("href", `#${section}`);
  if (active) {
    item.setAttribute("aria-current", "page");
  }
  item.addEventListener("click", (event) => {
    event.preventDefault();
    state.activeSection = section;
    render();
    window.requestAnimationFrame(() => {
      document.getElementById(section)?.scrollIntoView({ block: "start" });
    });
  });
  return item;
}

function topbar(): HTMLElement {
  const header = element("header", "topbar");
  const title = element("div");
  title.append(
    element("p", "eyebrow", "Google Cloud · Gemini Live Translate"),
    element("h1", "", "Состояние переводчика"),
  );
  const status = element(
    "span",
    `build-state ${state.connected ? "ready" : "offline"}`,
    state.connected ? "Daemon connected" : "Daemon offline",
  );
  header.append(title, status);
  return header;
}

function warningBand(model: ReturnType<typeof buildUiModel>): HTMLElement {
  const band = element("section", "warning-stack");
  const warnings: HTMLElement[] = [];
  if (model.audioLeavesMachine) {
    warnings.push(
      warning("cloud", "Google Cloud: аудио передаётся в Gemini Live API."),
    );
  }
  if (model.debugTextWarning) {
    warnings.push(
      warning("debug", "Debug text включен: transcript/translation видны только в этом окне."),
    );
  }
  if (model.debugCaptureWarning) {
    warnings.push(
      warning("capture", "Debug capture пишет аудио-артефакты в отладочное хранилище daemon."),
    );
  }
  if (model.acousticFeedbackWarning) {
    warnings.push(
      warning(
        "acoustic",
        "Acoustic fallback активен: сервис продолжает аудио, но возможна обратная связь без AEC/наушников.",
      ),
    );
  }
  if (state.error) {
    warnings.push(warning("error", state.error));
  }
  band.replaceChildren(...warnings);
  return band;
}

function warning(kind: string, text: string): HTMLElement {
  const item = element("div", `warning warning-${kind}`);
  item.append(element("span", "status-dot warn"), element("span", "", text));
  return item;
}

function runtimeBand(model: ReturnType<typeof buildUiModel>): HTMLElement {
  const section = element("section", "status-band");
  section.id = "status";
  const mic = directionState("microphone");
  const modelSummary = mic.voice_clone_enabled
    ? `Gemini Live (${model.modelId}) + Voice Clone (${mic.voice_clone_tts_model ?? DEFAULT_VOICE_CLONE_TTS_MODEL})`
    : `Gemini Live (${model.modelId})`;
  const text = element("div");
  text.append(
    element("h2", "", "Runtime"),
    element(
      "p",
      "",
      [
        state.snapshot.translation_running ? "Перевод запущен" : "Перевод остановлен",
        modelSummary,
        `Provider health: ${providerHealthText()}`,
        `Diagnostics: ${model.diagnostics.checkpoint ?? "idle"}`,
      ].join(" · "),
    ),
  );
  const pill = element(
    "span",
    `status-pill ${state.snapshot.translation_running ? "running" : "idle"}`,
  );
  pill.append(
    element("span", "status-dot"),
    textNode(state.snapshot.translation_running ? "Запущен" : "Остановлен"),
  );
  section.append(text, pill);
  return section;
}

function controlsBand(model: ReturnType<typeof buildUiModel>): HTMLElement {
  const section = element("section", "control-band");
  const badge = element("div", "control-item");
  badge.append(
    element("span", "", "Cloud egress"),
    element("span", "", `Gemini Live · ${model.modelId}`),
  );
  section.append(
    commandButton(
      state.snapshot.translation_running ? "Stop" : "Start",
      state.snapshot.translation_running ? "translator_stop" : "translator_start",
      undefined,
      "translation",
    ),
    badge,
    debugControl("debug_text"),
    debugControl("debug_capture"),
  );
  return section;
}

function debugControl(control: DebugControl): HTMLElement {
  const isDebugText = control === "debug_text";
  const intent = debugToggleIntent(
    control,
    isDebugText
      ? !state.snapshot.debug_text_enabled
      : !state.snapshot.debug_capture_enabled,
  );
  const enabled =
    isDebugText
      ? state.snapshot.debug_text_enabled
      : state.snapshot.debug_capture_enabled;
  const button = element("button", `control-button ${enabled ? "active" : ""}`);
  button.type = "button";
  button.disabled = state.busy !== null;
  const controlState = enabled ? "On" : "Off";
  button.textContent = isDebugText
    ? `Debug text ${controlState}`
    : `Capture ${controlState}`;
  button.addEventListener("click", () => {
    if (isDebugText && enabled) {
      clearDebugText();
    }
    void invokeAction(intent.command, intent.args, control);
  });
  return button;
}

function createAudioMixBand(
  model: ReturnType<typeof buildUiModel>,
): MountedAudioMixBand {
  const section = element("section", "section-band audio-mix-band");
  const mix = model.audioMix;
  const heading = sectionHeading("Громкость", audioMixSummaryText(mix));
  const summary = heading.children[1] as HTMLElement;
  section.append(heading);

  const micOriginal = audioMixSlider(
    "Микрофон original",
    "microphone_original_percent",
    mix.microphone_original_percent,
  );
  const micTranslation = audioMixSlider(
    "Микрофон translation",
    "microphone_translation_percent",
    mix.microphone_translation_percent,
  );
  const speakerOriginal = audioMixSlider(
    "Динамики original",
    "speaker_original_percent",
    mix.speaker_original_percent,
  );
  const speakerTranslation = audioMixSlider(
    "Динамики translation",
    "speaker_translation_percent",
    mix.speaker_translation_percent,
  );

  const grid = element("div", "audio-mix-grid");
  grid.append(
    micOriginal.label,
    micTranslation.label,
    speakerOriginal.label,
    speakerTranslation.label,
  );
  section.append(grid);
  return {
    root: section,
    summary,
    sliders: {
      microphone_original_percent: {
        valueNode: micOriginal.valueNode,
        input: micOriginal.input,
      },
      microphone_translation_percent: {
        valueNode: micTranslation.valueNode,
        input: micTranslation.input,
      },
      speaker_original_percent: {
        valueNode: speakerOriginal.valueNode,
        input: speakerOriginal.input,
      },
      speaker_translation_percent: {
        valueNode: speakerTranslation.valueNode,
        input: speakerTranslation.input,
      },
    },
  };
}

function updateAudioMixBand(
  band: MountedAudioMixBand,
  model: ReturnType<typeof buildUiModel>,
): void {
  const mix = model.audioMix;
  setTextIfChanged(band.summary, audioMixSummaryText(mix));
  const disabled = state.busy !== null || !state.connected;
  for (const field of Object.keys(band.sliders) as AudioMixField[]) {
    const slider = band.sliders[field];
    const nextValue = String(mix[field]);
    if (audioMixTimers[field] === undefined) {
      setTextIfChanged(slider.valueNode, `${mix[field]}%`);
      if (slider.input.value !== nextValue) {
        slider.input.value = nextValue;
      }
    }
    if (slider.input.disabled !== disabled) {
      slider.input.disabled = disabled;
    }
  }
}

function audioMixSummaryText(mix: AudioMixVolumes): string {
  return `Mic ${mix.microphone_original_percent}/${mix.microphone_translation_percent} · Speaker ${mix.speaker_original_percent}/${mix.speaker_translation_percent}`;
}

function audioMixSlider(
  labelText: string,
  field: AudioMixField,
  value: number,
): { label: HTMLElement; valueNode: HTMLElement; input: HTMLInputElement } {
  const label = element("label", "mix-slider");
  const caption = element("div", "mix-caption");
  const valueNode = element("strong", "", `${value}%`);
  caption.append(element("span", "", labelText), valueNode);

  const input = element("input") as HTMLInputElement;
  input.type = "range";
  input.min = "0";
  input.max = "100";
  input.step = "1";
  input.value = String(value);
  input.disabled = state.busy !== null || !state.connected;
  input.addEventListener("input", () => {
    valueNode.textContent = `${input.value}%`;
    queueAudioMixChange(field, Number(input.value));
  });
  input.addEventListener("change", () => {
    flushAudioMixChange(field, Number(input.value));
  });

  label.append(caption, input);
  return { label, valueNode, input };
}

function createDirectionPanel(directionId: AudioDirection): MountedDirectionPanel {
  const direction = directionState(directionId);
  const panel = element("article", "direction-panel");

  const heading = element("div", "direction-heading");
  const copy = element("div");
  const headingTarget = element("h2", "", "");
  copy.append(
    element("p", "eyebrow", directionId === "microphone" ? "Микрофон" : "Динамики"),
    headingTarget,
  );
  const stateBadge = element("span", "state-text", "");
  heading.append(copy, stateBadge);

  const quickEn = quickTargetButton(directionId, "en");
  const quickRu = quickTargetButton(directionId, "ru");
  const quickTargets = element("div", "segmented");
  quickTargets.append(quickEn, quickRu);

  const targetSelect = selectControl<TargetLanguageCode>(
    direction.target_language,
    SUPPORTED_TARGET_LANGUAGES.map(([code, label]) => [code, `${code.toUpperCase()} · ${label}`]),
    (targetLanguage) => {
      if (!changeTarget(directionId, targetLanguage, `${directionId}-target`)) {
        targetSelect.value = directionState(directionId).target_language;
      }
    },
  );
  targetSelect.setAttribute("data-control", "target-language");

  const enabledToggle = directionToggle(directionId);
  const echoCheck = echoToggle(directionId);

  const controls = element("div", "inline-controls");
  controls.append(
    enabledToggle.label,
    labeledControl("Target", targetSelect),
    echoCheck.label,
  );

  let voiceCloneInput: HTMLInputElement | null = null;
  let voiceCloneModelSelect: HTMLSelectElement | null = null;
  let voiceCloneRefControls: HTMLElement | null = null;
  let voiceCloneRecordButton: HTMLButtonElement | null = null;
  let voiceCloneUploadButton: HTMLButtonElement | null = null;
  let voiceCloneUploadInput: HTMLInputElement | null = null;
  let voiceCloneDeleteButton: HTMLButtonElement | null = null;
  let voiceCloneHint: HTMLElement | null = null;
  let videoCameraInput: HTMLInputElement | null = null;
  let videoLipsyncInput: HTMLInputElement | null = null;
  let videoCameraSelect: HTMLSelectElement | null = null;
  let videoCameraHint: HTMLElement | null = null;
  let videoMonitorInput: HTMLInputElement | null = null;
  let videoMonitorSelect: HTMLSelectElement | null = null;
  let videoPickRegionButton: HTMLButtonElement | null = null;
  let videoClearRegionButton: HTMLButtonElement | null = null;
  let videoRefreshSourcesButton: HTMLButtonElement | null = null;
  let videoMonitorHint: HTMLElement | null = null;

  panel.append(heading, quickTargets, controls);

  if (directionId === "microphone") {
    const voiceCloneCheck = voiceCloneToggle();
    voiceCloneInput = voiceCloneCheck.input;
    voiceCloneModelSelect = selectControl<VoiceCloneTtsModel>(
      direction.voice_clone_tts_model ?? DEFAULT_VOICE_CLONE_TTS_MODEL,
      SUPPORTED_VOICE_CLONE_TTS_MODELS.map(([modelId, label]) => [modelId, label]),
      (voiceCloneTtsModel) => {
        const targetAvailable = isVoiceCloneModelAvailable(
          state.snapshot,
          voiceCloneTtsModel,
          directionState("microphone").target_language,
        );
        const intent = directionVoiceCloneModelIntent(
          "microphone",
          voiceCloneTtsModel,
          targetAvailable ? undefined : false,
        );
        void invokeAction(intent.command, intent.args, "microphone-voice-clone-model");
      },
    );
    voiceCloneModelSelect.setAttribute("data-control", "voice-clone-tts-model");
    voiceCloneHint = element("span", "voice-clone-hint", "");

    voiceCloneRecordButton = element(
      "button",
      "control-button",
      "Записать образец (6 с)",
    ) as HTMLButtonElement;
    voiceCloneRecordButton.type = "button";
    voiceCloneRecordButton.setAttribute("data-control", "voice-clone-record");
    voiceCloneRecordButton.addEventListener("click", () => {
      const intent = voiceCloneRecordIntent();
      void invokeAction(intent.command, intent.args, "voice-clone-record");
    });

    voiceCloneUploadInput = document.createElement("input");
    voiceCloneUploadInput.type = "file";
    voiceCloneUploadInput.accept = ".wav,audio/wav,audio/x-wav";
    voiceCloneUploadInput.hidden = true;
    voiceCloneUploadInput.setAttribute("data-control", "voice-clone-upload-input");
    voiceCloneUploadInput.addEventListener("change", () => {
      const file = voiceCloneUploadInput?.files?.[0];
      if (!file) {
        return;
      }
      void uploadReferenceWavFile(file);
      if (voiceCloneUploadInput) {
        voiceCloneUploadInput.value = "";
      }
    });

    voiceCloneUploadButton = element(
      "button",
      "control-button",
      "Загрузить WAV",
    ) as HTMLButtonElement;
    voiceCloneUploadButton.type = "button";
    voiceCloneUploadButton.setAttribute("data-control", "voice-clone-upload");
    voiceCloneUploadButton.addEventListener("click", () => {
      voiceCloneUploadInput?.click();
    });

    voiceCloneDeleteButton = element("button", "control-button", "×") as HTMLButtonElement;
    voiceCloneDeleteButton.type = "button";
    voiceCloneDeleteButton.title = "Удалить образец голоса";
    voiceCloneDeleteButton.setAttribute("aria-label", "Удалить образец голоса");
    voiceCloneDeleteButton.setAttribute("data-control", "voice-clone-delete");
    voiceCloneDeleteButton.hidden = true;
    voiceCloneDeleteButton.addEventListener("click", () => {
      const intent = voiceCloneDeleteIntent();
      void invokeAction(intent.command, intent.args, "voice-clone-delete");
    });

    voiceCloneRefControls = element("div", "voice-clone-ref-controls");
    voiceCloneRefControls.hidden = true;
    voiceCloneRefControls.append(
      voiceCloneRecordButton,
      voiceCloneUploadButton,
      voiceCloneUploadInput,
      voiceCloneDeleteButton,
    );

    const voiceCloneRow = element("div", "voice-clone-controls");
    voiceCloneRow.append(
      voiceCloneCheck.label,
      labeledControl("Модель TTS", voiceCloneModelSelect),
      voiceCloneRefControls,
      voiceCloneHint,
    );

    const videoCameraCheck = videoCheckbox("video-camera-toggle", "Видеоканал", (checked) => {
      const intent = videoCameraToggleIntent(checked);
      void invokeAction(intent.command, intent.args, "video-camera");
    });
    const videoLipsyncCheck = videoCheckbox("video-lipsync-toggle", "Липсинк", (checked) => {
      const intent = videoLipsyncToggleIntent(checked);
      void invokeAction(intent.command, intent.args, "video-lipsync");
    });
    videoCameraInput = videoCameraCheck.input;
    videoLipsyncInput = videoLipsyncCheck.input;
    videoCameraSelect = selectControl<string>(
      state.snapshot.video?.camera_device ?? "/dev/video0",
      [["/dev/video0", "/dev/video0"]],
      (cameraDevice) => {
        const intent = videoCameraDeviceIntent(cameraDevice);
        void invokeAction(intent.command, intent.args, "video-camera-device");
      },
    );
    videoCameraSelect.setAttribute("data-control", "video-camera-device");
    videoCameraHint = element("span", "video-hint", "");

    const videoRow = element("div", "video-controls");
    videoRow.append(
      videoCameraCheck.label,
      videoLipsyncCheck.label,
      labeledControl("Камера", videoCameraSelect),
      videoCameraHint,
    );
    panel.append(voiceCloneRow, videoRow);
  } else {
    const monitorCheck = videoCheckbox("video-monitor-toggle", "Синхронный монитор", (checked) => {
      const intent = videoMonitorToggleIntent(checked);
      void invokeAction(intent.command, intent.args, "video-monitor");
    });
    videoMonitorInput = monitorCheck.input;
    videoMonitorSelect = selectControl<string>(
      state.snapshot.video?.monitor_source ?? "",
      [["", "Авто (окно звонка)"]],
      (monitorSource) => {
        const intent = videoMonitorSourceIntent(monitorSource);
        void invokeAction(intent.command, intent.args, "video-monitor-source");
      },
    );
    videoMonitorSelect.setAttribute("data-control", "video-monitor-source");

    videoPickRegionButton = element("button", "control-button", "Область мышью") as HTMLButtonElement;
    videoPickRegionButton.type = "button";
    videoPickRegionButton.setAttribute("data-control", "video-pick-region");
    videoPickRegionButton.addEventListener("click", async () => {
      const intent = videoPickRegionIntent();
      await invokeAction(intent.command, intent.args, "video-pick-region");
      void refreshVideoSources();
    });

    videoClearRegionButton = element("button", "control-button", "Сбросить область") as HTMLButtonElement;
    videoClearRegionButton.type = "button";
    videoClearRegionButton.setAttribute("data-control", "video-clear-region");
    videoClearRegionButton.hidden = true;
    videoClearRegionButton.addEventListener("click", () => {
      const intent = videoClearMonitorRegionIntent(state.snapshot.video?.monitor_source);
      if (intent) {
        void invokeAction(intent.command, intent.args, "video-clear-region");
      }
    });

    videoRefreshSourcesButton = element("button", "control-button", "Обновить") as HTMLButtonElement;
    videoRefreshSourcesButton.type = "button";
    videoRefreshSourcesButton.setAttribute("data-control", "video-sources-refresh");
    videoRefreshSourcesButton.addEventListener("click", () => {
      void refreshVideoSources();
    });

    videoMonitorHint = element("span", "video-hint", "");
    const monitorRow = element("div", "video-controls");
    monitorRow.append(
      monitorCheck.label,
      labeledControl("Источник видео", videoMonitorSelect),
      videoPickRegionButton,
      videoClearRegionButton,
      videoRefreshSourcesButton,
      videoMonitorHint,
    );
    panel.append(monitorRow);
  }

  const mounted: MountedDirectionPanel = {
    root: panel,
    headingTarget,
    stateBadge,
    quickEn,
    quickRu,
    enabledLabel: enabledToggle.label,
    enabledInput: enabledToggle.input,
    targetSelect,
    echoInput: echoCheck.input,
    voiceCloneInput,
    voiceCloneModelSelect,
    voiceCloneRefControls,
    voiceCloneRecordButton,
    voiceCloneUploadButton,
    voiceCloneUploadInput,
    voiceCloneDeleteButton,
    voiceCloneHint,
    videoCameraInput,
    videoLipsyncInput,
    videoCameraSelect,
    videoCameraSelectKey: "",
    videoCameraHint,
    videoMonitorInput,
    videoMonitorSelect,
    videoMonitorSelectKey: "",
    videoPickRegionButton,
    videoClearRegionButton,
    videoRefreshSourcesButton,
    videoMonitorHint,
  };
  updateDirectionPanel(mounted, directionId);
  return mounted;
}

function updateDirectionPanel(
  panel: MountedDirectionPanel,
  directionId: AudioDirection,
): void {
  const direction = directionState(directionId);
  const enabled = directionEnabled(direction);
  const source = state.connected && state.snapshot.translation_running && enabled
    ? direction.source_language : undefined;

  setClassIfChanged(
    panel.root,
    `direction-panel ${enabled ? "active" : "inactive"}`,
  );
  setTextIfChanged(
    panel.headingTarget,
    `${labelSourceLanguage(source)} → ${labelLanguage(direction.target_language)}`,
  );

  const unavailable = state.connected && state.snapshot.translation_running &&
    direction.last_error_code === "direction_unavailable";
  const directionStateText = unavailable ? "Сбой канала · переподключите" : state.connected
    ? directionEnabledText(enabled)
    : "Ожидание";
  setClassIfChanged(
    panel.stateBadge,
    `state-text ${enabled && !unavailable ? "enabled" : "disabled"}`,
  );
  setTextIfChanged(panel.stateBadge, directionStateText);

  const controlsLocked = state.busy !== null || !state.connected;
  updateQuickTargetButton(panel.quickEn, direction, "en", controlsLocked);
  updateQuickTargetButton(panel.quickRu, direction, "ru", controlsLocked);

  if (panel.targetSelect.disabled !== controlsLocked) {
    panel.targetSelect.disabled = controlsLocked;
  }
  if (panel.targetSelect.value !== direction.target_language) {
    panel.targetSelect.value = direction.target_language;
  }

  setClassIfChanged(
    panel.enabledLabel,
    `direction-toggle ${enabled ? "enabled" : ""}`,
  );
  if (panel.enabledInput.checked !== enabled) {
    panel.enabledInput.checked = enabled;
  }
  if (panel.enabledInput.disabled !== controlsLocked) {
    panel.enabledInput.disabled = controlsLocked;
  }

  if (panel.echoInput.checked !== direction.echo_target_language) {
    panel.echoInput.checked = direction.echo_target_language;
  }
  if (panel.echoInput.disabled !== controlsLocked) {
    panel.echoInput.disabled = controlsLocked;
  }

  if (
    panel.voiceCloneInput &&
    panel.voiceCloneModelSelect &&
    panel.voiceCloneHint
  ) {
    const vc = state.snapshot.voice_clone;
    const voiceCloneModel =
      direction.voice_clone_tts_model ?? DEFAULT_VOICE_CLONE_TTS_MODEL;
    const selectedModelAvailable = isVoiceCloneModelAvailable(
      state.snapshot,
      voiceCloneModel,
      direction.target_language,
    );
    const localSelected = isLocalVoiceCloneModel(voiceCloneModel);
    const anyLocalRuntimeAvailable = Boolean(
      vc?.local_runtime_available || vc?.local_pocket_runtime_available,
    );
    const localRefPresent = Boolean(vc?.local_reference_present);
    const recordingActive = Boolean(vc?.recording_active);
    const voiceCloneEnabled =
      selectedModelAvailable && Boolean(direction.voice_clone_enabled);

    if (panel.voiceCloneInput.checked !== voiceCloneEnabled) {
      panel.voiceCloneInput.checked = voiceCloneEnabled;
    }
    const toggleDisabled =
      controlsLocked || !selectedModelAvailable || recordingActive;
    if (panel.voiceCloneInput.disabled !== toggleDisabled) {
      panel.voiceCloneInput.disabled = toggleDisabled;
    }

    if (panel.voiceCloneModelSelect.value !== voiceCloneModel) {
      panel.voiceCloneModelSelect.value = voiceCloneModel;
    }
    const running = state.snapshot.translation_running;
    let hasSelectableOption = false;
    // Selecting a model for setup disables the previous clone. Only offer ready voices live.
    for (const child of Array.from(panel.voiceCloneModelSelect.children)) {
      const option = child as HTMLOptionElement;
      const model = option.value as VoiceCloneTtsModel;
      const unavailable = running
        ? !isVoiceCloneModelAvailable(state.snapshot, model, direction.target_language)
        : !supportsVoiceCloneTarget(model, direction.target_language);
      if (option.disabled !== unavailable) option.disabled = unavailable;
      hasSelectableOption ||= !unavailable;
    }
    const cloudAvailable = Boolean(
      vc ? vc.cloud_available : state.snapshot.voice_clone_available,
    );
    const canChooseModel = running ? hasSelectableOption : cloudAvailable || anyLocalRuntimeAvailable;
    const modelDisabled = controlsLocked || recordingActive || !canChooseModel;
    if (panel.voiceCloneModelSelect.disabled !== modelDisabled) {
      panel.voiceCloneModelSelect.disabled = modelDisabled;
    }

    if (
      panel.voiceCloneRefControls &&
      panel.voiceCloneRecordButton &&
      panel.voiceCloneUploadButton &&
      panel.voiceCloneDeleteButton
    ) {
      const localRefDeletable =
        localRefPresent || Boolean(vc?.local_reference_deletable);
      const showRecordAndUpload = isLocalVoiceCloneRuntimeAvailable(vc, voiceCloneModel);
      const showDelete =
        localRefDeletable && (localSelected || !anyLocalRuntimeAvailable);
      const showRefControls = showRecordAndUpload || showDelete;
      panel.voiceCloneRefControls.hidden = !showRefControls;
      // Changing reference files requires an exclusive audio operation in the daemon.
      const refButtonsDisabled = controlsLocked || recordingActive || running;
      panel.voiceCloneRecordButton.hidden = !showRecordAndUpload;
      panel.voiceCloneRecordButton.disabled = refButtonsDisabled;
      setTextIfChanged(
        panel.voiceCloneRecordButton,
        recordingActive || state.busy === "voice-clone-record"
          ? "Запись (6 с)..."
          : "Записать образец (6 с)",
      );
      panel.voiceCloneUploadButton.hidden = !showRecordAndUpload;
      panel.voiceCloneUploadButton.disabled = refButtonsDisabled;
      panel.voiceCloneDeleteButton.hidden = !showDelete;
      panel.voiceCloneDeleteButton.disabled = refButtonsDisabled;
      setTextIfChanged(
        panel.voiceCloneDeleteButton,
        showRecordAndUpload ? "×" : "Удалить локальный образец ×",
      );
      const deleteLabel = showRecordAndUpload
        ? "Удалить образец голоса"
        : "Удалить локальный образец";
      panel.voiceCloneDeleteButton.title = deleteLabel;
      panel.voiceCloneDeleteButton.setAttribute("aria-label", deleteLabel);
    }

    setTextIfChanged(
      panel.voiceCloneHint,
      formatVoiceCloneHint(
        state.snapshot,
        direction,
        state.busy === "voice-clone-record",
      ),
    );
  }

  const videoState = state.snapshot.video ?? DEFAULT_VIDEO_STATE;
  const videoDisabled = controlsLocked;

  if (
    panel.videoCameraInput &&
    panel.videoLipsyncInput &&
    panel.videoCameraSelect &&
    panel.videoCameraHint
  ) {
    if (panel.videoCameraInput.checked !== videoState.camera_enabled) {
      panel.videoCameraInput.checked = videoState.camera_enabled;
    }
    if (panel.videoCameraInput.disabled !== videoDisabled) {
      panel.videoCameraInput.disabled = videoDisabled;
    }
    if (panel.videoLipsyncInput.checked !== videoState.lipsync_enabled) {
      panel.videoLipsyncInput.checked = videoState.lipsync_enabled;
    }
    if (panel.videoLipsyncInput.disabled !== videoDisabled) {
      panel.videoLipsyncInput.disabled = videoDisabled;
    }

    const camOptions: Array<[string, string]> = state.videoSources.cameras.map((cam) => [
      cam.device,
      cam.label,
    ]);
    if (!camOptions.some(([dev]) => dev === videoState.camera_device)) {
      camOptions.push([videoState.camera_device, videoState.camera_device]);
    }
    panel.videoCameraSelectKey = syncSelectOptions(
      panel.videoCameraSelect,
      panel.videoCameraSelectKey,
      camOptions,
      videoState.camera_device,
    );
    if (panel.videoCameraSelect.disabled !== videoDisabled) {
      panel.videoCameraSelect.disabled = videoDisabled;
    }
    setTextIfChanged(panel.videoCameraHint, formatOutgoingVideoHint(videoState));
  }

  if (
    panel.videoMonitorInput &&
    panel.videoMonitorSelect &&
    panel.videoPickRegionButton &&
    panel.videoClearRegionButton &&
    panel.videoRefreshSourcesButton &&
    panel.videoMonitorHint
  ) {
    if (panel.videoMonitorInput.checked !== videoState.monitor_enabled) {
      panel.videoMonitorInput.checked = videoState.monitor_enabled;
    }
    if (panel.videoMonitorInput.disabled !== videoDisabled) {
      panel.videoMonitorInput.disabled = videoDisabled;
    }
    const monitorOptions: Array<[string, string]> = [["", "Авто (окно звонка)"]];
    for (const src of state.videoSources.monitor_sources) {
      const dims = src.width && src.height ? ` · ${src.width}x${src.height}` : "";
      monitorOptions.push([src.id, `${src.label}${dims}`]);
    }
    const selectedSrc = videoState.monitor_source ?? "";
    if (selectedSrc && !monitorOptions.some(([id]) => id === selectedSrc)) {
      let fallbackLabel = selectedSrc;
      if (selectedSrc.includes("@")) {
        const [baseId, cropCoords = ""] = selectedSrc.split("@", 2);
        const baseLabel = monitorOptions.find(([id]) => id === baseId)?.[1] ?? "Окно";
        const cropParts = cropCoords.split(",");
        const dims = cropParts.length === 4 ? `${cropParts[2]}x${cropParts[3]}` : cropCoords;
        fallbackLabel = `Область ${dims} · ${baseLabel}`;
      } else if (selectedSrc.startsWith("region:")) {
        const regionParts = selectedSrc.slice(7).split(",");
        fallbackLabel =
          regionParts.length === 4
            ? `Область экрана ${regionParts[2]}x${regionParts[3]}`
            : `Область (${selectedSrc.slice(7)})`;
      }
      monitorOptions.push([selectedSrc, fallbackLabel]);
    }
    panel.videoMonitorSelectKey = syncSelectOptions(
      panel.videoMonitorSelect,
      panel.videoMonitorSelectKey,
      monitorOptions,
      selectedSrc,
    );
    if (panel.videoMonitorSelect.disabled !== videoDisabled) {
      panel.videoMonitorSelect.disabled = videoDisabled;
    }
    if (panel.videoPickRegionButton.disabled !== videoDisabled) {
      panel.videoPickRegionButton.disabled = videoDisabled;
    }
    const clearIntent = videoClearMonitorRegionIntent(videoState.monitor_source);
    panel.videoClearRegionButton.hidden = clearIntent === null;
    panel.videoClearRegionButton.disabled = videoDisabled || clearIntent === null;
    if (panel.videoRefreshSourcesButton.disabled !== videoDisabled) {
      panel.videoRefreshSourcesButton.disabled = videoDisabled;
    }
    setTextIfChanged(panel.videoMonitorHint, formatIncomingMonitorHint(videoState));
  }
}

function directionToggle(
  directionId: AudioDirection,
): { label: HTMLElement; input: HTMLInputElement } {
  const label = element("label", "direction-toggle");
  const input = element("input") as HTMLInputElement;
  input.type = "checkbox";
  input.addEventListener("change", () => {
    const intent = directionToggleIntent(directionId, input.checked);
    void invokeAction(intent.command, intent.args, `${directionId}-enabled`);
  });
  label.append(input, element("span", "toggle-track"), element("span", "", "Канал"));
  return { label, input };
}

function echoToggle(
  directionId: AudioDirection,
): { label: HTMLElement; input: HTMLInputElement } {
  const label = element("label", "inline-check");
  const input = element("input") as HTMLInputElement;
  input.type = "checkbox";
  input.addEventListener("change", () => {
    const intent = directionEchoIntent(directionId, input.checked);
    void invokeAction(intent.command, intent.args, `${directionId}-echo`);
  });
  label.append(input, element("span", "", "Echo target"));
  return { label, input };
}

function voiceCloneToggle(): { label: HTMLElement; input: HTMLInputElement } {
  const label = element("label", "inline-check");
  const input = element("input") as HTMLInputElement;
  input.type = "checkbox";
  input.setAttribute("data-control", "voice-clone-enabled");
  input.addEventListener("change", () => {
    if (input.disabled) return;
    const intent = directionVoiceCloneIntent("microphone", input.checked);
    void invokeAction(intent.command, intent.args, "microphone-voice-clone");
  });
  label.title = "Без сохранённого клона Gemini Live передаёт интонацию сразу, без повторной озвучки";
  label.append(input, element("span", "", "Сохранённый клон"));
  return { label, input };
}

async function uploadReferenceWavFile(file: File): Promise<void> {
  if (
    !state.connected ||
    state.busy !== null ||
    state.snapshot.translation_running ||
    Boolean(state.snapshot.voice_clone?.recording_active)
  ) {
    return;
  }
  if (file.size > 5 * 1024 * 1024) {
    state.error = "WAV-файл слишком большой (максимум 5 МБ)";
    render();
    return;
  }
  const readBusyToken = busyTracker.begin("voice-clone-upload");
  state.busy = busyTracker.current;
  state.error = null;
  render();
  let wavBase64: string;
  try {
    const bytes = new Uint8Array(await file.arrayBuffer());
    let binary = "";
    const chunkSize = 0x8000;
    for (let i = 0; i < bytes.length; i += chunkSize) {
      binary += String.fromCharCode(...bytes.subarray(i, i + chunkSize));
    }
    wavBase64 = btoa(binary);
  } catch {
    state.error = "Не удалось прочитать WAV-файл";
    if (busyTracker.finish(readBusyToken)) {
      state.busy = busyTracker.current;
    }
    render();
    return;
  }
  try {
    const intent = voiceCloneUploadIntent(wavBase64);
    await invokeAction(intent.command, intent.args, "voice-clone-upload");
  } finally {
    if (busyTracker.finish(readBusyToken)) {
      state.busy = busyTracker.current;
      render();
    }
  }
}

function videoCheckbox(
  dataControl: string,
  text: string,
  onChange: (checked: boolean) => void,
): { label: HTMLElement; input: HTMLInputElement } {
  const label = element("label", "inline-check");
  const input = element("input") as HTMLInputElement;
  input.type = "checkbox";
  input.setAttribute("data-control", dataControl);
  input.addEventListener("change", () => onChange(input.checked));
  label.append(input, element("span", "", text));
  return { label, input };
}

function syncSelectOptions(
  select: HTMLSelectElement,
  previousKey: string,
  options: Array<[string, string]>,
  selectedValue: string,
): string {
  const nextKey = JSON.stringify(options);
  if (nextKey !== previousKey) {
    const nodes = options.map(([optVal, optLabel]) => {
      const option = element("option") as HTMLOptionElement;
      option.value = optVal;
      option.textContent = optLabel;
      return option;
    });
    select.replaceChildren(...nodes);
  }
  if (select.value !== selectedValue) {
    select.value = selectedValue;
  }
  return nextKey;
}

function changeTarget(id: AudioDirection, target: TargetLanguageCode, action: string): boolean {
  const current = directionState(id);
  const disableClone = id === "microphone" && current.voice_clone_enabled &&
    !supportsVoiceCloneTarget(current.voice_clone_tts_model ?? DEFAULT_VOICE_CLONE_TTS_MODEL, target);
  if (disableClone && !window.confirm(
    "Pocket TTS поддерживает только английский язык. Сменить язык и продолжить голосом Gemini Live без клона?",
  )) return false;
  const intent = directionTargetIntent(id, target);
  void invokeAction(intent.command, disableClone ? { ...intent.args, voiceCloneEnabled: false } : intent.args, action);
  return true;
}

function quickTargetButton(
  directionId: AudioDirection,
  targetLanguage: TargetLanguageCode,
): HTMLButtonElement {
  const button = element("button", "segment") as HTMLButtonElement;
  button.type = "button";
  button.textContent = `→ ${targetLanguage.toUpperCase()}`;
  button.addEventListener("click", () => {
    changeTarget(directionId, targetLanguage, `${directionId}-direction`);
  });
  return button;
}

function updateQuickTargetButton(
  button: HTMLButtonElement,
  direction: DirectionState,
  targetLanguage: TargetLanguageCode,
  controlsLocked: boolean,
): void {
  const active = direction.target_language === targetLanguage;
  setClassIfChanged(button, `segment ${active ? "active" : ""}`);
  const disabled = controlsLocked || active;
  if (button.disabled !== disabled) {
    button.disabled = disabled;
  }
}

function setTextIfChanged(node: HTMLElement, text: string): void {
  if (node.textContent !== text) {
    node.textContent = text;
  }
}

function setClassIfChanged(node: HTMLElement, className: string): void {
  if (node.className !== className) {
    node.className = className;
  }
}

function routeSection(): HTMLElement {
  const section = element("section", "section-band");
  section.id = "routes";
  section.append(sectionHeading("Маршруты", selectedRouteText()));
  const list = element("div", "route-list");
  const candidates = state.snapshot.routes?.candidates ?? [];
  if (candidates.length === 0) {
    list.append(element("p", "empty", "Нет входящих route candidates."));
  } else {
    for (const candidate of candidates) {
      list.append(routeCandidate(candidate));
    }
  }
  section.append(list);
  return section;
}

function routeCandidate(candidate: RouteCandidate): HTMLElement {
  const row = element("div", "route-row");
  const details = element("div");
  details.append(
    element("strong", "", candidate.application_name),
    element(
      "span",
      "",
      `${candidate.process_binary} · stream ${candidate.stream_id} · ${candidate.current_sink_name}`,
    ),
  );
  const button = commandButton(
    "Select",
    "translator_select_route",
    { streamId: candidate.stream_id },
    `route-${candidate.stream_id}`,
  );
  row.append(details, button);
  return row;
}

function graphSection(): HTMLElement {
  const section = element("section", "section-band");
  section.append(sectionHeading("Audio graph", graphSummary()));
  const endpoints = element("div", "endpoint-grid");
  for (const endpoint of state.snapshot.audio_graph?.endpoints ?? []) {
    const item = element("div", "endpoint-item");
    item.append(
      element("span", "endpoint-name", endpoint.name),
      element(
        "span",
        `endpoint-state ${endpoint.available ? "ready" : "missing"}`,
        endpoint.available ? "ready" : "missing",
      ),
    );
    endpoints.append(item);
  }
  if (!endpoints.childElementCount) {
    endpoints.append(element("p", "empty", "Audio graph не опубликован daemon."));
  }
  section.append(endpoints, deviceStrip());
  return section;
}

function deviceStrip(): HTMLElement {
  const strip = element("div", "device-strip");
  const source = state.snapshot.devices?.source.selected;
  const sink = state.snapshot.devices?.sink.selected;
  strip.append(
    detailBlock("Physical mic", source?.description ?? source?.name ?? "Нет данных"),
    detailBlock("Physical sink", sink?.description ?? sink?.name ?? "Нет данных"),
    detailBlock("Acoustic mode", state.snapshot.devices?.acoustic.mode ?? "unknown"),
  );
  return strip;
}

function diagnosticsSection(model: ReturnType<typeof buildUiModel>): HTMLElement {
  const section = element("section", "section-band");
  section.id = "diagnostics";
  const status = state.snapshot.self_test?.status;
  section.append(sectionHeading("Diagnostics", `Checkpoint: ${status?.checkpoint ?? "idle"}`));

  const control = roundTripControlState(status);
  const button = commandButton(
    control.primaryAction === "stop" ? "Stop self-test" : "Start self-test",
    control.primaryAction === "stop"
      ? "translator_stop_round_trip"
      : "translator_start_round_trip",
    undefined,
    "round-trip",
  );

  const metrics = element("dl", "metrics");
  metrics.append(
    detail("Outgoing", formatMs(status?.latency.outgoing_first_audio_ms)),
    detail("English monitor", formatMs(status?.latency.english_monitor_complete_ms)),
    detail("Incoming", formatMs(status?.latency.incoming_first_audio_ms)),
    detail(
      "Total",
      formatMs(status?.latency.physical_mic_onset_to_returned_ru_first_audible_ms),
    ),
    detail("Recursion", String(status?.recursion_count ?? 0)),
    detail("Teardown", model.diagnostics.teardownComplete ? "complete" : "pending"),
    detail("Safe error", status?.safe_error ?? "Нет"),
  );

  const preconditions = preconditionsList(state.snapshot.self_test?.preconditions ?? null);
  section.append(button, metrics, preconditions);
  return section;
}

function debugTextSection(model: ReturnType<typeof buildUiModel>): HTMLElement {
  const section = element("section", "section-band");
  section.append(sectionHeading("Debug text", model.debugTextWarning ? "Visible" : "Hidden"));
  if (!model.debugTextWarning) {
    clearDebugText();
    section.append(element("p", "empty", "Transcript/translation скрыты."));
    return section;
  }
  const events: DebugTextEvent[] = [...state.debugTextEvents];
  const selfTestDebug = state.snapshot.self_test?.status.debug_text;
  if (selfTestDebug) {
    events.push(selfTestDebug);
  }
  for (const event of events) {
    const row = element("div", "debug-row");
    const directionLabel =
      event.direction_id === "microphone"
        ? "Микрофон"
        : event.direction_id === "speaker"
          ? "Динамики"
          : null;
    if (directionLabel) {
      row.append(detailBlock("Direction", directionLabel));
    }
    row.append(
      detailBlock("Transcript", event.transcript),
      detailBlock("Translation", event.translation),
    );
    section.append(row);
  }
  if (events.length === 0) {
    section.append(element("p", "empty", "Debug text включен, событий пока нет."));
  }
  return section;
}

function commandButton(
  label: string,
  command: string | null,
  args: Record<string, unknown> | null | undefined,
  busyKey: string,
): HTMLButtonElement {
  const button = element("button", "control-button") as HTMLButtonElement;
  button.type = "button";
  button.textContent = state.busy === busyKey ? "..." : label;
  button.disabled = state.busy !== null || !state.connected || command === null;
  button.addEventListener("click", () => {
    if (command) {
      void invokeAction(command, args ?? undefined, busyKey);
    }
  });
  return button;
}

function clearPendingAudioMixTimers(): void {
  for (const field of Object.keys(audioMixTimers) as AudioMixField[]) {
    const timer = audioMixTimers[field];
    if (timer !== undefined) {
      window.clearTimeout(timer);
      delete audioMixTimers[field];
    }
  }
}

async function invokeAction(
  command: string | null,
  args: Record<string, unknown> | null | undefined,
  busyKey: string,
): Promise<void> {
  if (!command) {
    return;
  }
  clearPendingAudioMixTimers();
  const token = snapshotGuard.beginMutation();
  const busyToken = busyTracker.begin(busyKey);
  state.busy = busyTracker.current;
  state.error = null;
  if (
    command === "translator_stop" ||
    (command === "translator_set_debug_text" && args?.enabled === false)
  ) {
    clearDebugText(command === "translator_stop" ? "session_stop" : undefined);
  }
  render();
  try {
    const snapshot = await invokeDaemon<RuntimeSnapshot>(command, args ?? undefined);
    if (!snapshotGuard.finishMutation(token)) {
      return;
    }
    if (command === "translator_stop") {
      clearDebugText("session_stop");
    }
    applySnapshot(snapshot);
    if (snapshot.debug_text_enabled) {
      void refreshDebugText();
    }
  } catch (error) {
    if (!snapshotGuard.finishMutation(token)) {
      return;
    }
    state.error = safeErrorMessage(error);
    render();
  } finally {
    if (busyTracker.finish(busyToken)) {
      state.busy = busyTracker.current;
      render();
    }
  }
}

function queueAudioMixChange(field: AudioMixField, value: number): void {
  updateLocalAudioMix(field, value);
  if (audioMixTimers[field] !== undefined) {
    window.clearTimeout(audioMixTimers[field]);
  }
  audioMixTimers[field] = window.setTimeout(() => {
    delete audioMixTimers[field];
    void invokeAudioMixChange(field, value);
  }, 150);
}

function flushAudioMixChange(field: AudioMixField, value: number): void {
  updateLocalAudioMix(field, value);
  if (audioMixTimers[field] !== undefined) {
    window.clearTimeout(audioMixTimers[field]);
    delete audioMixTimers[field];
  }
  void invokeAudioMixChange(field, value);
}

async function invokeAudioMixChange(field: AudioMixField, value: number): Promise<void> {
  if (!state.connected || state.busy !== null) {
    render();
    return;
  }
  const intent = currentAudioMixPatchIntent(field, value, state.snapshot);
  if (!intent) {
    render();
    return;
  }
  const token = snapshotGuard.beginMutation();
  try {
    const snapshot = await invokeDaemon<RuntimeSnapshot>(intent.command, intent.args);
    if (!snapshotGuard.finishMutation(token)) {
      return;
    }
    applySnapshot(snapshot);
  } catch (error) {
    if (!snapshotGuard.finishMutation(token)) {
      return;
    }
    state.error = safeErrorMessage(error);
    state.lastUpdated = new Date();
    render();
  }
}

function updateLocalAudioMix(field: AudioMixField, value: number): void {
  lastRenderKey = null;
  const current: AudioMixVolumes = buildUiModel(state.snapshot).audioMix;
  state.snapshot.audio_mix = { ...current, [field]: value };
}

async function refreshStatus(): Promise<void> {
  if (!tauriRuntimeAvailable()) {
    state.connected = false;
    state.error = "Tauri runtime недоступен: открыт browser preview.";
    state.lastUpdated = new Date();
    render();
    return;
  }

  const token = snapshotGuard.beginPoll();
  try {
    const snapshot = await invokeDaemon<RuntimeSnapshot>("translator_status");
    if (!snapshotGuard.acceptPoll(token)) {
      return;
    }
    const reconnected = wasDisconnected;
    if (reconnected) {
      clearDebugText("daemon_restart");
    }
    wasDisconnected = false;
    state.connected = true;
    state.error = null;
    applySnapshot(snapshot);
    if (reconnected) {
      void refreshVideoSources();
    }
    if (snapshot.debug_text_enabled) {
      void refreshDebugText(token);
    }
  } catch (error) {
    if (!snapshotGuard.acceptPoll(token)) {
      return;
    }
    if (!wasDisconnected) {
      clearDebugText("daemon_restart");
    }
    wasDisconnected = true;
    state.connected = false;
    state.error = safeErrorMessage(error);
    state.lastUpdated = new Date();
    render();
  }
}

async function refreshDebugText(expectedToken?: SnapshotToken): Promise<void> {
  if (!state.connected || !state.snapshot.debug_text_enabled) {
    clearDebugText();
    return;
  }
  const token = expectedToken ?? snapshotGuard.beginPoll();
  try {
    const payload = await invokeDaemon<DebugTextSnapshot>("translator_debug_text");
    if (!snapshotGuard.acceptPoll(token) || !state.snapshot.debug_text_enabled || !payload.enabled) {
      if (!state.snapshot.debug_text_enabled) {
        clearDebugText();
        render();
      }
      return;
    }
    state.debugTextEvents = payload.events;
    render();
  } catch {
    if (!state.snapshot.debug_text_enabled) {
      clearDebugText();
      render();
    }
  }
}

async function refreshVideoSources(): Promise<void> {
  if (!state.connected) {
    return;
  }
  try {
    const sources = await invokeDaemon<VideoSourcesSnapshot>("translator_video_sources");
    if (sources && Array.isArray(sources.cameras) && Array.isArray(sources.monitor_sources)) {
      state.videoSources = sources;
      render();
    }
  } catch {
    // Video source discovery is best-effort and must not block status polling.
  }
}

async function invokeDaemon<T>(
  command: string,
  args?: Record<string, unknown>,
): Promise<T> {
  if (!tauriRuntimeAvailable()) {
    throw new Error("tauri_runtime_unavailable");
  }
  return invoke<T>(command, args);
}

function applySnapshot(snapshot: RuntimeSnapshot): void {
  const previousSessionId = state.snapshot.self_test?.status.session_id ?? null;
  const nextSessionId = snapshot.self_test?.status.session_id ?? null;
  if (state.snapshot.translation_running && !snapshot.translation_running) {
    clearDebugText("session_stop");
  }
  if (previousSessionId && previousSessionId !== nextSessionId) {
    clearDebugText("daemon_restart");
  }
  if (!snapshot.debug_text_enabled) {
    clearDebugText();
  }

  state.snapshot = snapshot;
  state.lastUpdated = new Date();
  render();
}

function clearDebugText(event?: DebugLifecycleEvent): void {
  if (!event || lifecycleEventClearsDebugText(event)) {
    state.debugTextEvents = [];
  }
}

function tauriRuntimeAvailable(): boolean {
  return "__TAURI_INTERNALS__" in window || "__TAURI__" in window;
}

function defaultSnapshot(): RuntimeSnapshot {
  return {
    translation_running: false,
    debug_text_enabled: false,
    debug_capture_enabled: false,
    provider_id: "gemini",
    provider_ready: false,
    voice_clone_available: false,
    voice_clone: { ...DEFAULT_VOICE_CLONE_STATE },
    model_id: DEFAULT_GEMINI_MODEL_ID,
    audio_leaves_machine: true,
    audio_mix: { ...DEFAULT_AUDIO_MIX },
    directions: [
      defaultDirection("microphone", "en"),
      defaultDirection("speaker", "ru"),
    ],
    self_test: {
      availability: "unavailable",
      preconditions: null,
      status: {
        checkpoint: null,
        recursion_count: 0,
        latency: {},
      },
    },
  };
}

function defaultDirection(
  directionId: AudioDirection,
  targetLanguage: TargetLanguageCode,
): DirectionState {
  const isSpeaker = directionId === "speaker";
  return {
    direction_id: directionId,
    target_language: targetLanguage,
    echo_target_language: false,
    enabled: isSpeaker,
    voice_clone_enabled: false,
    voice_clone_tts_model: DEFAULT_VOICE_CLONE_TTS_MODEL,
  };
}

function directionState(directionId: AudioDirection): DirectionState {
  const targetLanguage: TargetLanguageCode = directionId === "microphone" ? "en" : "ru";
  return (
    state.snapshot.directions?.find((direction) => direction.direction_id === directionId) ??
    defaultDirection(directionId, targetLanguage)
  );
}

function directionEnabled(direction: DirectionState): boolean {
  return direction.enabled !== false;
}

function directionEnabledText(enabled: boolean): string {
  return enabled ? "Включен" : "Отключен";
}

function selectControl<T extends string>(
  value: T,
  options: Array<[T, string]>,
  onChange: (value: T) => void,
): HTMLSelectElement {
  const select = element("select") as HTMLSelectElement;
  select.disabled = state.busy !== null || !state.connected;
  for (const [optionValue, label] of options) {
    const option = element("option") as HTMLOptionElement;
    option.value = optionValue;
    option.textContent = label;
    select.append(option);
  }
  select.value = value;
  select.addEventListener("change", () => onChange(select.value as T));
  return select;
}

function sectionHeading(title: string, summary: string): HTMLElement {
  const heading = element("div", "section-heading");
  heading.append(element("h2", "", title), element("p", "", summary));
  return heading;
}

function labeledControl(label: string, control: HTMLElement): HTMLElement {
  const wrap = element("label", "control-item compact");
  wrap.append(element("span", "", label), control);
  return wrap;
}

function detail(label: string, value: string): HTMLElement {
  const row = element("div");
  row.append(element("dt", "", label), element("dd", "", value));
  return row;
}

function detailBlock(label: string, value: string): HTMLElement {
  const block = element("div", "detail-block");
  block.append(element("span", "", label), element("strong", "", value));
  return block;
}

function selectedRouteText(): string {
  const route = state.snapshot.routes?.active_route;
  if (!route) {
    return `Resolution: ${state.snapshot.routes?.resolution ?? "unknown"}`;
  }
  return `${route.application} stream ${route.stream_id} → ${route.target_sink_name}`;
}

function providerHealthText(): string {
  return formatProviderHealth(state.connected, state.snapshot);
}

function graphSummary(): string {
  return `Health: ${state.snapshot.audio_graph?.health ?? "unknown"}`;
}

function preconditionsList(preconditions: Record<string, unknown> | null): HTMLElement {
  const list = element("div", "preconditions");
  if (!preconditions) {
    list.append(element("p", "empty", "Preconditions пока не опубликованы."));
    return list;
  }
  for (const [key, value] of Object.entries(preconditions)) {
    list.append(detailBlock(key, String(value)));
  }
  return list;
}

function safeErrorMessage(error: unknown): string {
  if (typeof error === "object" && error !== null && "code" in error) {
    return String((error as { code: unknown }).code);
  }
  if (error instanceof Error) {
    return error.message;
  }
  return "unknown_error";
}

function element<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  className = "",
  text = "",
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  if (className) {
    node.className = className;
  }
  if (text) {
    node.textContent = text;
  }
  return node;
}

function textNode(text: string): Text {
  return document.createTextNode(text);
}
