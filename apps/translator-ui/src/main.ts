import { invoke } from "@tauri-apps/api/core";

import {
  BusyTracker,
  DEFAULT_AUDIO_MIX,
  DEFAULT_GEMINI_MODEL_ID,
  SUPPORTED_TARGET_LANGUAGES,
  SnapshotGuard,
  buildUiModel,
  currentAudioMixPatchIntent,
  debugToggleIntent,
  directionEchoIntent,
  directionTargetIntent,
  directionToggleIntent,
  formatMs,
  formatProviderHealth,
  labelLanguage,
  lifecycleEventClearsDebugText,
  roundTripControlState,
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
} from "./uiModel";

type UiSection = "status" | "routes" | "diagnostics";

interface AppState {
  snapshot: RuntimeSnapshot;
  debugTextEvents: DebugTextEvent[];
  connected: boolean;
  busy: string | null;
  error: string | null;
  lastUpdated: Date | null;
  activeSection: UiSection;
}

const root = document.querySelector<HTMLDivElement>("#app");
const snapshotGuard = new SnapshotGuard();
const busyTracker = new BusyTracker();
const audioMixTimers: Partial<Record<AudioMixField, number>> = {};
let wasDisconnected = true;

const state: AppState = {
  snapshot: defaultSnapshot(),
  debugTextEvents: [],
  connected: false,
  busy: null,
  error: null,
  lastUpdated: null,
  activeSection: "status",
};

if (!root) {
  throw new Error("app root is missing");
}
const appRoot = root;

render();
await refreshStatus();
window.setInterval(() => {
  void refreshStatus();
}, 2000);
window.addEventListener("pagehide", () => {
  clearDebugText("ui_close");
});

function render(): void {
  const model = buildUiModel(state.snapshot);
  appRoot.replaceChildren(appShell(model));
}

function appShell(model: ReturnType<typeof buildUiModel>): HTMLElement {
  const shell = element("div", "app-shell");
  shell.append(sidebar());

  const main = element("main");
  main.append(
    topbar(),
    warningBand(model),
    runtimeBand(model),
    controlsBand(model),
    audioMixBand(model),
    directionGrid(),
    routeSection(),
    graphSection(),
    diagnosticsSection(model),
    debugTextSection(model),
  );
  shell.append(main);
  return shell;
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
  const text = element("div");
  text.append(
    element("h2", "", "Runtime"),
    element(
      "p",
      "",
      [
        state.snapshot.translation_running ? "Перевод запущен" : "Перевод остановлен",
        `Gemini Live (${model.modelId})`,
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

function audioMixBand(model: ReturnType<typeof buildUiModel>): HTMLElement {
  const section = element("section", "section-band audio-mix-band");
  const mix = model.audioMix;
  section.append(
    sectionHeading(
      "Громкость",
      `Mic ${mix.microphone_original_percent}/${mix.microphone_translation_percent} · Speaker ${mix.speaker_original_percent}/${mix.speaker_translation_percent}`,
    ),
  );
  const grid = element("div", "audio-mix-grid");
  grid.append(
    audioMixSlider(
      "Микрофон original",
      "microphone_original_percent",
      mix.microphone_original_percent,
    ),
    audioMixSlider(
      "Микрофон translation",
      "microphone_translation_percent",
      mix.microphone_translation_percent,
    ),
    audioMixSlider(
      "Динамики original",
      "speaker_original_percent",
      mix.speaker_original_percent,
    ),
    audioMixSlider(
      "Динамики translation",
      "speaker_translation_percent",
      mix.speaker_translation_percent,
    ),
  );
  section.append(grid);
  return section;
}

function audioMixSlider(
  labelText: string,
  field: AudioMixField,
  value: number,
): HTMLElement {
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
  return label;
}

function directionGrid(): HTMLElement {
  const section = element("section", "direction-grid");
  section.setAttribute("aria-label", "Направления перевода");
  section.append(directionPanel("microphone"), directionPanel("speaker"));
  return section;
}

function directionPanel(directionId: AudioDirection): HTMLElement {
  const direction = directionState(directionId);
  const enabled = directionEnabled(direction);
  const panel = element("article", `direction-panel ${enabled ? "active" : "inactive"}`);

  const heading = element("div", "direction-heading");
  const copy = element("div");
  copy.append(
    element("p", "eyebrow", directionId === "microphone" ? "Микрофон" : "Динамики"),
    element("h2", "", `Авто → ${labelLanguage(direction.target_language)}`),
  );
  const directionStateText = state.connected
    ? directionEnabledText(enabled)
    : "Ожидание";
  heading.append(
    copy,
    element("span", `state-text ${enabled ? "enabled" : "disabled"}`, directionStateText),
  );

  const quickTargets = element("div", "segmented");
  quickTargets.append(
    quickTargetButton(direction, "en"),
    quickTargetButton(direction, "ru"),
  );

  const targetSelect = selectControl<TargetLanguageCode>(
    direction.target_language,
    SUPPORTED_TARGET_LANGUAGES.map(([code, label]) => [code, `${code.toUpperCase()} · ${label}`]),
    (targetLanguage) => {
      const intent = directionTargetIntent(directionId, targetLanguage);
      void invokeAction(intent.command, intent.args, `${directionId}-target`);
    },
  );
  targetSelect.disabled = state.busy !== null || !state.connected || state.snapshot.translation_running;

  const controls = element("div", "inline-controls");
  controls.append(
    directionToggle(direction),
    labeledControl("Target", targetSelect),
    echoToggle(direction),
  );

  panel.append(heading, quickTargets, controls);
  return panel;
}

function directionToggle(direction: DirectionState): HTMLElement {
  const enabled = directionEnabled(direction);
  const intent = directionToggleIntent(direction.direction_id, !enabled);
  const label = element("label", `direction-toggle ${enabled ? "enabled" : ""}`);
  const input = element("input") as HTMLInputElement;
  input.type = "checkbox";
  input.checked = enabled;
  input.disabled = state.busy !== null || !state.connected;
  input.addEventListener("change", () => {
    void invokeAction(intent.command, intent.args, `${direction.direction_id}-enabled`);
  });
  label.append(input, element("span", "toggle-track"), element("span", "", "Канал"));
  return label;
}

function echoToggle(direction: DirectionState): HTMLElement {
  const checked = direction.echo_target_language;
  const intent = directionEchoIntent(direction.direction_id, !checked);
  const label = element("label", "inline-check");
  const input = element("input") as HTMLInputElement;
  input.type = "checkbox";
  input.checked = checked;
  input.disabled =
    state.busy !== null || !state.connected || state.snapshot.translation_running;
  input.addEventListener("change", () => {
    void invokeAction(intent.command, intent.args, `${direction.direction_id}-echo`);
  });
  label.append(input, element("span", "", "Echo target"));
  return label;
}

function quickTargetButton(
  direction: DirectionState,
  targetLanguage: TargetLanguageCode,
): HTMLElement {
  const active = direction.target_language === targetLanguage;
  const button = element("button", `segment ${active ? "active" : ""}`);
  button.type = "button";
  button.textContent = `→ ${targetLanguage.toUpperCase()}`;
  button.disabled =
    state.busy !== null ||
    !state.connected ||
    state.snapshot.translation_running ||
    active;
  button.addEventListener("click", () => {
    const intent = directionTargetIntent(direction.direction_id, targetLanguage);
    void invokeAction(intent.command, intent.args, `${direction.direction_id}-direction`);
  });
  return button;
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
    return;
  }
  const intent = currentAudioMixPatchIntent(field, value, state.snapshot);
  if (!intent) {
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
    if (wasDisconnected) {
      clearDebugText("daemon_restart");
    }
    wasDisconnected = false;
    state.connected = true;
    state.error = null;
    applySnapshot(snapshot);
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
  return {
    direction_id: directionId,
    target_language: targetLanguage,
    echo_target_language: false,
    enabled: true,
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
