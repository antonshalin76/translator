import { afterEach, beforeEach, describe, expect, mock, test } from "bun:test";

import {
  DEFAULT_AUDIO_MIX,
  DEFAULT_GEMINI_MODEL_ID,
  DEFAULT_VIDEO_STATE,
  DEFAULT_VOICE_CLONE_TTS_MODEL,
  LOCAL_POCKET_TTS_MODEL,
  type DebugTextSnapshot,
  type RuntimeSnapshot,
} from "./uiModel";

class FakeTextNode {
  parentNode: FakeElement | null = null;
  #text: string;

  constructor(text: string) {
    this.#text = text;
  }

  get textContent(): string {
    return this.#text;
  }

  set textContent(value: string) {
    this.#text = value;
  }
}

class FakeElement {
  readonly tagName: string;
  parentNode: FakeElement | null = null;
  children: Array<FakeElement | FakeTextNode> = [];
  attributes = new Map<string, string>();
  listeners = new Map<string, Array<(event: { preventDefault: () => void; target: FakeElement }) => void>>();
  className = "";
  id = "";
  type = "";
  disabled = false;
  checked = false;
  hidden = false;
  min = "";
  max = "";
  step = "";
  detachCount = 0;
  #value = "";
  #text = "";
  #attachedToRoot = false;

  constructor(tagName: string, attachedToRoot = false) {
    this.tagName = tagName.toLowerCase();
    this.#attachedToRoot = attachedToRoot;
  }

  get isConnected(): boolean {
    if (this.#attachedToRoot) {
      return true;
    }
    return this.parentNode ? this.parentNode.isConnected : false;
  }

  get childElementCount(): number {
    return this.children.filter((child): child is FakeElement => child instanceof FakeElement).length;
  }

  get textContent(): string {
    if (this.children.length === 0) {
      return this.#text;
    }
    return this.children.map((child) => child.textContent).join("");
  }

  set textContent(value: string) {
    for (const child of this.children) {
      this.#detachChild(child);
    }
    this.children = [];
    this.#text = value;
  }

  get value(): string {
    if (this.tagName === "select") {
      if (this.#value) {
        return this.#value;
      }
      const firstOption = this.children.find(
        (child): child is FakeElement => child instanceof FakeElement && child.tagName === "option",
      );
      return firstOption ? firstOption.value : "";
    }
    return this.#value;
  }

  set value(next: string) {
    this.#value = String(next);
  }

  setAttribute(name: string, value: string): void {
    this.attributes.set(name, value);
  }

  getAttribute(name: string): string | null {
    return this.attributes.get(name) ?? null;
  }

  append(...nodes: Array<FakeElement | FakeTextNode>): void {
    for (const node of nodes) {
      if (node.parentNode && node.parentNode !== this) {
        node.parentNode.removeChildNode(node);
      } else if (node.parentNode === this) {
        this.children = this.children.filter((child) => child !== node);
        this.#detachChild(node);
      }
      node.parentNode = this;
      this.children.push(node);
    }
  }

  replaceChildren(...nodes: Array<FakeElement | FakeTextNode>): void {
    for (const child of this.children) {
      if (!nodes.includes(child)) {
        this.#detachChild(child);
      } else {
        child.parentNode = null;
      }
    }
    this.children = [];
    this.#text = "";
    this.append(...nodes);
  }

  replaceWith(node: FakeElement): void {
    const parent = this.parentNode;
    if (!parent) {
      return;
    }
    const index = parent.children.indexOf(this);
    if (index === -1) {
      return;
    }
    if (node.parentNode) {
      node.parentNode.removeChildNode(node);
    }
    this.#detachChild(this);
    node.parentNode = parent;
    parent.children.splice(index, 1, node);
  }

  removeChildNode(node: FakeElement | FakeTextNode): void {
    const index = this.children.indexOf(node);
    if (index !== -1) {
      this.children.splice(index, 1);
      this.#detachChild(node);
    }
  }

  #detachChild(node: FakeElement | FakeTextNode): void {
    const wasConnected = node instanceof FakeElement && node.isConnected;
    node.parentNode = null;
    if (node instanceof FakeElement && wasConnected) {
      markSubtreeDetached(node);
    }
  }

  addEventListener(
    type: string,
    handler: (event: { preventDefault: () => void; target: FakeElement }) => void,
  ): void {
    const existing = this.listeners.get(type) ?? [];
    existing.push(handler);
    this.listeners.set(type, existing);
  }

  dispatchEvent(type: string): void {
    const handlers = this.listeners.get(type) ?? [];
    for (const handler of handlers) {
      handler({
        preventDefault: () => {},
        target: this,
      });
    }
  }

  findAll(predicate: (el: FakeElement) => boolean): FakeElement[] {
    const matches: FakeElement[] = [];
    const visit = (node: FakeElement): void => {
      if (predicate(node)) {
        matches.push(node);
      }
      for (const child of node.children) {
        if (child instanceof FakeElement) {
          visit(child);
        }
      }
    };
    visit(this);
    return matches;
  }

  findOne(predicate: (el: FakeElement) => boolean): FakeElement {
    const matches = this.findAll(predicate);
    if (matches.length !== 1) {
      throw new Error(`expected 1 matching element, found ${matches.length}`);
    }
    return matches[0]!;
  }

  scrollIntoView(): void {}
}

function markSubtreeDetached(node: FakeElement): void {
  node.detachCount += 1;
  for (const child of node.children) {
    if (child instanceof FakeElement) {
      markSubtreeDetached(child);
    }
  }
}

function makeSnapshot(overrides: Partial<RuntimeSnapshot> = {}): RuntimeSnapshot {
  return {
    translation_running: false,
    debug_text_enabled: false,
    debug_capture_enabled: false,
    provider_id: "gemini",
    provider_ready: true,
    voice_clone_available: true,
    model_id: DEFAULT_GEMINI_MODEL_ID,
    audio_leaves_machine: true,
    audio_mix: { ...DEFAULT_AUDIO_MIX },
    video: { ...DEFAULT_VIDEO_STATE },
    directions: [
      {
        direction_id: "microphone",
        target_language: "en",
        echo_target_language: false,
        enabled: true,
        voice_clone_enabled: false,
        voice_clone_tts_model: DEFAULT_VOICE_CLONE_TTS_MODEL,
      },
      {
        direction_id: "speaker",
        target_language: "ru",
        echo_target_language: false,
        enabled: true,
        voice_clone_enabled: false,
        voice_clone_tts_model: DEFAULT_VOICE_CLONE_TTS_MODEL,
      },
    ],
    routes: {
      candidates: [],
      source_outputs: [],
      conflicting_stream_ids: [],
      active_route: null,
      resolution: "no_candidate",
    },
    self_test: {
      availability: "ready",
      preconditions: null,
      status: {
        checkpoint: null,
        recursion_count: 0,
        latency: {},
      },
    },
    ...overrides,
  };
}

let currentSnapshot = makeSnapshot();
let currentDebugText: DebugTextSnapshot = { enabled: false, events: [] };
const invokeCalls: Array<{ command: string; args: Record<string, unknown> | undefined }> = [];

mock.module("@tauri-apps/api/core", () => ({
  invoke: async (command: string, args?: Record<string, unknown>) => {
    invokeCalls.push({ command, args });
    if (command === "translator_status") {
      return structuredClone(currentSnapshot);
    }
    if (command === "translator_debug_text") {
      return structuredClone(currentDebugText);
    }
    if (command === "translator_video_sources") {
      return {
        cameras: [
          { device: "/dev/video0", label: "Integrated Camera (/dev/video0)" },
          { device: "/dev/video2", label: "USB Webcam (/dev/video2)" },
        ],
        monitor_sources: [
          { id: "x11:0x2000003", kind: "window", label: "Zoom Meeting", width: 1280, height: 720 },
        ],
      };
    }
    if (command === "translator_set_video") {
      const v = (currentSnapshot.video ??= { ...DEFAULT_VIDEO_STATE });
      if (args?.cameraEnabled === false) {
        v.camera_enabled = false;
        v.lipsync_enabled = false;
      } else if (typeof args?.cameraEnabled === "boolean") {
        v.camera_enabled = args.cameraEnabled;
      }
      if (typeof args?.lipsyncEnabled === "boolean") {
        v.lipsync_enabled = args.lipsyncEnabled;
        if (args.lipsyncEnabled) {
          v.camera_enabled = true;
        }
      }
      if (typeof args?.cameraDevice === "string") {
        v.camera_device = args.cameraDevice;
      }
      if (typeof args?.monitorEnabled === "boolean") {
        v.monitor_enabled = args.monitorEnabled;
      }
      if (args?.clearMonitorSource === true) {
        v.monitor_source = null;
      } else if (typeof args?.monitorSource === "string") {
        v.monitor_source = args.monitorSource;
      }
      return structuredClone(currentSnapshot);
    }
    if (command === "translator_pick_monitor_region") {
      const v = (currentSnapshot.video ??= { ...DEFAULT_VIDEO_STATE });
      v.monitor_source = "region:50,60,800,450";
      return structuredClone(currentSnapshot);
    }
    if (command === "translator_set_direction") {
      const directionId = args?.directionId;
      const target = currentSnapshot.directions?.find((d) => d.direction_id === directionId);
      if (target) {
        if (typeof args?.targetLanguage === "string") {
          target.target_language = args.targetLanguage as typeof target.target_language;
        }
        if (typeof args?.echoTargetLanguage === "boolean") {
          target.echo_target_language = args.echoTargetLanguage;
        }
        if (typeof args?.enabled === "boolean") {
          target.enabled = args.enabled;
        }
        if (typeof args?.voiceCloneEnabled === "boolean") {
          target.voice_clone_enabled = args.voiceCloneEnabled;
        }
        if (typeof args?.voiceCloneTtsModel === "string") {
          target.voice_clone_tts_model = args.voiceCloneTtsModel as typeof target.voice_clone_tts_model;
        }
      }
      return structuredClone(currentSnapshot);
    }
    return structuredClone(currentSnapshot);
  },
}));

const { startApp } = await import("./main");

let intervalCallback: (() => void) | null = null;
const pendingTimeouts = new Map<number, () => void>();
let nextTimerId = 1;
const originalWindow = globalThis.window;
const originalDocument = globalThis.document;
let stopApp: (() => void) | null = null;
let rootEl: FakeElement;

async function flushAsync(): Promise<void> {
  for (let i = 0; i < 10; i += 1) {
    await Promise.resolve();
  }
}

beforeEach(() => {
  currentSnapshot = makeSnapshot();
  currentDebugText = { enabled: false, events: [] };
  invokeCalls.length = 0;
  intervalCallback = null;
  pendingTimeouts.clear();
  stopApp = null;
  rootEl = new FakeElement("div", true);
  rootEl.id = "app";

  const fakeDoc = {
    querySelector: () => null,
    createElement: (tag: string) => new FakeElement(tag),
    createTextNode: (text: string) => new FakeTextNode(text),
    getElementById: (id: string) =>
      rootEl.findAll((el) => el.id === id)[0] ?? null,
  };
  const fakeWin = {
    __TAURI_INTERNALS__: {},
    setInterval: (cb: () => void) => {
      intervalCallback = cb;
      return nextTimerId++;
    },
    clearInterval: () => {},
    setTimeout: (cb: () => void) => {
      const id = nextTimerId++;
      pendingTimeouts.set(id, cb);
      return id;
    },
    clearTimeout: (id: number) => {
      pendingTimeouts.delete(id);
    },
    addEventListener: () => {},
    removeEventListener: () => {},
    requestAnimationFrame: (cb: () => void) => {
      cb();
      return 1;
    },
  };

  Object.assign(globalThis, { document: fakeDoc, window: fakeWin });
});

afterEach(() => {
  stopApp?.();
  Object.assign(globalThis, { document: originalDocument, window: originalWindow });
});

function getDirectionSelects(root: FakeElement): [FakeElement, FakeElement] {
  const selects = root.findAll(
    (el) => el.tagName === "select" && el.getAttribute("data-control") === "target-language",
  );
  expect(selects.length).toBe(2);
  return [selects[0]!, selects[1]!];
}

function getDirectionPanel(root: FakeElement, index: 0 | 1): FakeElement {
  const panels = root.findAll((el) => el.tagName === "article" && el.className.includes("direction-panel"));
  expect(panels.length).toBe(2);
  return panels[index]!;
}

describe("DOM control stability across status polls", () => {
  test("startup default rendering matches configured mix, channels, echo and voice clone defaults", async () => {
    currentSnapshot = makeSnapshot({
      voice_clone_available: true,
      audio_mix: { ...DEFAULT_AUDIO_MIX },
      directions: undefined,
    });
    stopApp = await startApp(rootEl as unknown as HTMLElement);
    await flushAsync();

    expect(rootEl.textContent).toContain("Mic 0/100 · Speaker 70/90");
    const sliders = rootEl.findAll((el) => el.tagName === "input" && el.type === "range");
    expect(sliders.map((slider) => slider.value)).toEqual(["0", "100", "70", "90"]);

    const micPanel = getDirectionPanel(rootEl, 0);
    const speakerPanel = getDirectionPanel(rootEl, 1);
    expect(micPanel.className).toContain("inactive");
    expect(speakerPanel.className).toContain("active");

    const micCheckboxes = micPanel.findAll((el) => el.tagName === "input" && el.type === "checkbox");
    const speakerCheckboxes = speakerPanel.findAll((el) => el.tagName === "input" && el.type === "checkbox");
    expect(micCheckboxes[0]!.checked).toBe(false);
    expect(micCheckboxes[1]!.checked).toBe(false);
    expect(speakerCheckboxes[0]!.checked).toBe(true);
    expect(speakerCheckboxes[1]!.checked).toBe(false);

    const [micSelect, speakerSelect] = getDirectionSelects(rootEl);
    expect(micSelect.value).toBe("en");
    expect(speakerSelect.value).toBe("ru");

    const stopOffline = stopApp;
    stopApp = null;
    stopOffline();

    currentSnapshot = makeSnapshot({
      voice_clone_available: true,
      audio_mix: {
        microphone_original_percent: 0,
        microphone_translation_percent: 100,
        speaker_original_percent: 70,
        speaker_translation_percent: 90,
      },
      directions: [
        {
          direction_id: "microphone",
          target_language: "en",
          echo_target_language: false,
          enabled: false,
          voice_clone_enabled: true,
          voice_clone_tts_model: DEFAULT_VOICE_CLONE_TTS_MODEL,
        },
        {
          direction_id: "speaker",
          target_language: "ru",
          echo_target_language: false,
          enabled: true,
          voice_clone_enabled: false,
          voice_clone_tts_model: DEFAULT_VOICE_CLONE_TTS_MODEL,
        },
      ],
    });
    stopApp = await startApp(rootEl as unknown as HTMLElement);
    await flushAsync();

    const daemonMicPanel = getDirectionPanel(rootEl, 0);
    const voiceCloneCheckbox = daemonMicPanel.findOne(
      (el) => el.tagName === "input" && el.getAttribute("data-control") === "voice-clone-enabled",
    );
    const voiceCloneModelSelect = daemonMicPanel.findOne(
      (el) => el.tagName === "select" && el.getAttribute("data-control") === "voice-clone-tts-model",
    );
    expect(voiceCloneCheckbox.checked).toBe(true);
    expect(voiceCloneModelSelect.value).toBe("gemini-3.8-flash-lite-tts");
    expect(daemonMicPanel.textContent).toContain("Отключен");
    expect(daemonMicPanel.textContent).toContain("Каскад TTS активен");
    expect(getDirectionPanel(rootEl, 1).textContent).toContain("Включен");
  });

  test("detected languages follow the active sources independently and leave targets intact", async () => {
    currentSnapshot = makeSnapshot({ translation_running: true });
    stopApp = await startApp(rootEl as unknown as HTMLElement);
    const heading = (index: number) =>
      getDirectionPanel(rootEl, index).findOne((el) => el.tagName === "h2").textContent;
    const [mic, speaker] = getDirectionSelects(rootEl);
    expect(heading(0)).toBe("Авто → English");
    currentSnapshot.directions![0]!.source_language = "ru";
    currentSnapshot.directions![1]!.source_language = "en";
    intervalCallback?.();
    await flushAsync();
    expect(heading(0)).toBe("Русский → English");
    expect(heading(1)).toBe("Английский → Русский");
    currentSnapshot.directions![1]!.source_language = "fi";
    intervalCallback?.();
    await flushAsync();
    expect(heading(0)).toBe("Русский → English");
    expect(heading(1)).toBe("Финский → Русский");
    currentSnapshot.translation_running = false;
    intervalCallback?.();
    await flushAsync();
    expect(heading(0)).toBe("Авто → English");
    expect(heading(1)).toBe("Авто → Русский");
    expect([mic.value, speaker.value]).toEqual(["en", "ru"]);
  });

  test("a suspended direction is visible independently and recovers in place", async () => {
    currentSnapshot = makeSnapshot({ translation_running: true });
    currentSnapshot.directions![0]!.last_error_code = "direction_unavailable";
    stopApp = await startApp(rootEl as unknown as HTMLElement);
    expect(getDirectionPanel(rootEl, 0).textContent).toContain("Сбой канала");
    expect(getDirectionPanel(rootEl, 1).textContent).not.toContain("Сбой канала");
    delete currentSnapshot.directions![0]!.last_error_code;
    intervalCallback?.();
    await flushAsync();
    expect(getDirectionPanel(rootEl, 0).textContent).not.toContain("Сбой канала");
  });

  test("2s polls with identical snapshot keep language dropdowns and sliders attached", async () => {
    stopApp = await startApp(rootEl as unknown as HTMLElement);
    await flushAsync();

    const [micSelect, speakerSelect] = getDirectionSelects(rootEl);
    const sliders = rootEl.findAll((el) => el.tagName === "input" && el.type === "range");
    expect(sliders.length).toBe(4);

    intervalCallback?.();
    await flushAsync();
    intervalCallback?.();
    await flushAsync();

    const [afterMicSelect, afterSpeakerSelect] = getDirectionSelects(rootEl);
    expect(afterMicSelect).toBe(micSelect);
    expect(afterSpeakerSelect).toBe(speakerSelect);
    expect(micSelect.isConnected).toBe(true);
    expect(speakerSelect.isConnected).toBe(true);
    expect(micSelect.detachCount).toBe(0);
    expect(speakerSelect.detachCount).toBe(0);

    for (const slider of sliders) {
      expect(slider.isConnected).toBe(true);
      expect(slider.detachCount).toBe(0);
    }
  });

  test("polls updating routes or debug text do not detach language dropdowns or sliders", async () => {
    stopApp = await startApp(rootEl as unknown as HTMLElement);
    await flushAsync();

    const [micSelect, speakerSelect] = getDirectionSelects(rootEl);
    const sliders = rootEl.findAll((el) => el.tagName === "input" && el.type === "range");

    currentSnapshot = makeSnapshot({
      debug_text_enabled: true,
      routes: {
        candidates: [
          {
            stream_id: 42,
            application: "zoom",
            stable_app_key: "zoom",
            application_name: "Zoom Workplace",
            process_binary: "zoom",
            current_sink_id: 1,
            current_sink_name: "default",
            call_like: true,
          },
        ],
        source_outputs: [],
        conflicting_stream_ids: [],
        active_route: null,
        resolution: "candidate_available",
      },
    });
    currentDebugText = {
      enabled: true,
      events: [
        {
          direction_id: "microphone",
          transcript: "Привет",
          translation: "Hello",
        },
      ],
    };

    intervalCallback?.();
    await flushAsync();

    expect(micSelect.isConnected).toBe(true);
    expect(speakerSelect.isConnected).toBe(true);
    expect(micSelect.detachCount).toBe(0);
    expect(speakerSelect.detachCount).toBe(0);
    for (const slider of sliders) {
      expect(slider.isConnected).toBe(true);
      expect(slider.detachCount).toBe(0);
    }
    expect(rootEl.textContent).toContain("Zoom Workplace");
    expect(rootEl.textContent).toContain("Hello");
  });

  test("direction select, channel toggle, and echo toggle update state in place without stale closures", async () => {
    stopApp = await startApp(rootEl as unknown as HTMLElement);
    await flushAsync();

    const micPanel = getDirectionPanel(rootEl, 0);
    const speakerPanel = getDirectionPanel(rootEl, 1);
    const micSelect = micPanel.findOne(
      (el) => el.tagName === "select" && el.getAttribute("data-control") === "target-language",
    );
    const speakerSelect = speakerPanel.findOne(
      (el) => el.tagName === "select" && el.getAttribute("data-control") === "target-language",
    );
    const micCheckboxes = micPanel.findAll((el) => el.tagName === "input" && el.type === "checkbox");
    expect(micCheckboxes.length).toBe(5);
    const micEnabledCheckbox = micCheckboxes[0]!;
    const micEchoCheckbox = micCheckboxes[1]!;
    const micVoiceCloneCheckbox = micPanel.findOne(
      (el) => el.tagName === "input" && el.getAttribute("data-control") === "voice-clone-enabled",
    );
    const micVoiceCloneSelect = micPanel.findOne(
      (el) => el.tagName === "select" && el.getAttribute("data-control") === "voice-clone-tts-model",
    );
    expect(
      speakerPanel.findAll(
        (el) => el.getAttribute("data-control") === "voice-clone-enabled",
      ).length,
    ).toBe(0);
    expect(micVoiceCloneCheckbox.disabled).toBe(false);
    expect(micVoiceCloneSelect.disabled).toBe(false);

    micSelect.value = "de";
    micSelect.dispatchEvent("change");
    await flushAsync();

    expect(micSelect.detachCount).toBe(0);
    expect(micSelect.value).toBe("de");
    expect(micPanel.findOne((el) => el.tagName === "h2").textContent).toBe("Авто → Deutsch");
    expect(invokeCalls.some(
      (c) =>
        c.command === "translator_set_direction" &&
        c.args?.directionId === "microphone" &&
        c.args?.targetLanguage === "de",
    )).toBe(true);

    // Toggle channel off, then back on using the same persistent checkbox node
    micEnabledCheckbox.checked = false;
    micEnabledCheckbox.dispatchEvent("change");
    await flushAsync();
    expect(micPanel.className).toContain("inactive");

    micEnabledCheckbox.checked = true;
    micEnabledCheckbox.dispatchEvent("change");
    await flushAsync();
    expect(micPanel.className).toContain("active");
    expect(
      invokeCalls
        .filter((c) => c.command === "translator_set_direction" && "enabled" in (c.args ?? {}))
        .map((c) => c.args?.enabled),
    ).toEqual([false, true]);

    // Toggle echo on, then back off using the same persistent checkbox node
    micEchoCheckbox.checked = true;
    micEchoCheckbox.dispatchEvent("change");
    await flushAsync();
    micEchoCheckbox.checked = false;
    micEchoCheckbox.dispatchEvent("change");
    await flushAsync();
    expect(
      invokeCalls
        .filter((c) => c.command === "translator_set_direction" && "echoTargetLanguage" in (c.args ?? {}))
        .map((c) => c.args?.echoTargetLanguage),
    ).toEqual([true, false]);

    // The daemon can update a running direction without a Start/Stop round trip.
    currentSnapshot = makeSnapshot({ translation_running: true });
    intervalCallback?.();
    await flushAsync();
    expect(micSelect.disabled).toBe(false);
    expect(speakerSelect.disabled).toBe(false);
    expect(micEchoCheckbox.disabled).toBe(false);
    micSelect.value = "es";
    micSelect.dispatchEvent("change");
    await flushAsync();
    speakerSelect.value = "fr";
    speakerSelect.dispatchEvent("change");
    await flushAsync();
    micEchoCheckbox.checked = true;
    micEchoCheckbox.dispatchEvent("change");
    await flushAsync();
    expect(currentSnapshot.directions?.map(d => d.target_language)).toEqual(["es", "fr"]);
    expect(currentSnapshot.directions?.map(d => d.echo_target_language)).toEqual([true, false]);
    expect(currentSnapshot.translation_running).toBe(true);
    expect(invokeCalls.some(c => ["translator_stop", "translator_start"].includes(c.command))).toBe(false);
    expect(micSelect.detachCount).toBe(0);
    expect(speakerSelect.detachCount).toBe(0);

    currentSnapshot = makeSnapshot({ translation_running: false });
    intervalCallback?.();
    await flushAsync();
    expect(micSelect.disabled).toBe(false);
    expect(speakerSelect.disabled).toBe(false);
    expect(micEchoCheckbox.disabled).toBe(false);
    expect(micSelect.detachCount).toBe(0);
    expect(speakerSelect.detachCount).toBe(0);
    expect(micVoiceCloneSelect.detachCount).toBe(0);
  });

  test("microphone voice clone toggle and TTS model selector stay attached across 2s polls", async () => {
    stopApp = await startApp(rootEl as unknown as HTMLElement);
    await flushAsync();

    const micPanel = getDirectionPanel(rootEl, 0);
    const toggle = micPanel.findOne(
      (el) => el.getAttribute("data-control") === "voice-clone-enabled",
    );
    const modelSelect = micPanel.findOne(
      (el) => el.getAttribute("data-control") === "voice-clone-tts-model",
    );

    expect(toggle.checked).toBe(false);
    expect(toggle.disabled).toBe(false);
    expect(modelSelect.disabled).toBe(false);

    toggle.checked = true;
    toggle.dispatchEvent("change");
    await flushAsync();
    expect(modelSelect.disabled).toBe(false);
    expect(modelSelect.detachCount).toBe(0);

    modelSelect.value = "gemini-3.8-flash-tts";
    modelSelect.dispatchEvent("change");
    await flushAsync();
    expect(modelSelect.value).toBe("gemini-3.8-flash-tts");
    expect(rootEl.textContent).toContain("Voice Clone (gemini-3.8-flash-tts)");

    // A poll must keep the running mic's voice and model controls editable.
    currentSnapshot = makeSnapshot({
      translation_running: true,
      directions: [
        {
          direction_id: "microphone",
          target_language: "en",
          echo_target_language: false,
          enabled: true,
          voice_clone_enabled: true,
          voice_clone_tts_model: "gemini-3.8-flash-tts",
        },
        {
          direction_id: "speaker",
          target_language: "ru",
          echo_target_language: false,
          enabled: true,
        },
      ],
    });
    intervalCallback?.();
    await flushAsync();

    expect(toggle.disabled).toBe(false);
    expect(modelSelect.disabled).toBe(false);
    const qwen = modelSelect.findOne(el => el.value === "local-qwen3-tts-1.7b");
    expect(qwen.disabled).toBe(true);
    modelSelect.value = "gemini-3.8-flash-lite-tts";
    modelSelect.dispatchEvent("change");
    await flushAsync();
    expect(currentSnapshot.directions?.[0]?.voice_clone_tts_model).toBe(modelSelect.value);
    toggle.checked = false;
    toggle.dispatchEvent("change");
    await flushAsync();
    expect(currentSnapshot.directions?.[0]?.voice_clone_enabled).toBe(false);
    expect(currentSnapshot.translation_running).toBe(true);
    expect(invokeCalls.some(c => ["translator_stop", "translator_start"].includes(c.command))).toBe(false);
    expect(modelSelect.detachCount).toBe(0);

    // Unavailable VOICE_ID disables toggle and shows hint
    currentSnapshot = makeSnapshot({ voice_clone_available: false });
    intervalCallback?.();
    await flushAsync();
    expect(toggle.disabled).toBe(true);
    expect(modelSelect.disabled).toBe(true);
    expect(qwen.disabled).toBe(false);
    expect(micPanel.textContent).toContain("VOICE_ID не задан");
    expect(modelSelect.detachCount).toBe(0);
  });

  test("audio-mix slider reconciles back to daemon value when poll overlaps 150ms debounce", async () => {
    stopApp = await startApp(rootEl as unknown as HTMLElement);
    await flushAsync();

    const [micSelect] = getDirectionSelects(rootEl);
    const mixLabels = rootEl.findAll((el) => el.tagName === "label" && el.className.includes("mix-slider"));
    expect(mixLabels.length).toBe(4);
    const micOrigLabel = mixLabels[0]!;
    const micOrigSlider = micOrigLabel.findOne((el) => el.tagName === "input");
    const micOrigValueNode = micOrigLabel.findOne((el) => el.tagName === "strong");

    // Drag slider to 40% (arms 150ms debounce timer without calling render())
    micOrigSlider.value = "40";
    micOrigSlider.dispatchEvent("input");
    expect(micOrigValueNode.textContent).toBe("40%");
    expect(pendingTimeouts.size).toBe(1);

    // Within 150ms, 2s poll resolves with daemon's unchanged 0%
    intervalCallback?.();
    await flushAsync();

    // Debounce timer fires afterward; currentAudioMixPatchIntent sees 0 !== 40 and returns null
    const debounceTimers = [...pendingTimeouts.values()];
    pendingTimeouts.clear();
    for (const cb of debounceTimers) {
      cb();
    }
    await flushAsync();

    expect(micOrigSlider.value).toBe("0");
    expect(micOrigValueNode.textContent).toBe("0%");
    expect(micSelect.detachCount).toBe(0);
  });

  test("audio-mix slider flush reconciles DOM when daemon returns unchanged pre-drag value", async () => {
    stopApp = await startApp(rootEl as unknown as HTMLElement);
    await flushAsync();

    const mixLabels = rootEl.findAll((el) => el.tagName === "label" && el.className.includes("mix-slider"));
    const micOrigLabel = mixLabels[0]!;
    const micOrigSlider = micOrigLabel.findOne((el) => el.tagName === "input");
    const micOrigValueNode = micOrigLabel.findOne((el) => el.tagName === "strong");

    // Drag to 40% via input and flush via change while mocked daemon still returns 0%
    micOrigSlider.value = "40";
    micOrigSlider.dispatchEvent("input");
    micOrigSlider.dispatchEvent("change");
    await flushAsync();

    expect(
      invokeCalls.some(
        (c) =>
          c.command === "translator_set_audio_mix" &&
          c.args?.microphoneOriginalPercent === 40,
      ),
    ).toBe(true);
    expect(micOrigSlider.value).toBe("0");
    expect(micOrigValueNode.textContent).toBe("0%");
  });

  test("microphone and speaker cards expose coupled video camera, lipsync, and monitor controls", async () => {
    stopApp = await startApp(rootEl as unknown as HTMLElement);
    await flushAsync();

    const micPanel = getDirectionPanel(rootEl, 0);
    const speakerPanel = getDirectionPanel(rootEl, 1);

    const camToggle = micPanel.findOne((el) => el.getAttribute("data-control") === "video-camera-toggle");
    const lipsyncToggle = micPanel.findOne((el) => el.getAttribute("data-control") === "video-lipsync-toggle");
    const camSelect = micPanel.findOne((el) => el.getAttribute("data-control") === "video-camera-device");

    const monitorToggle = speakerPanel.findOne((el) => el.getAttribute("data-control") === "video-monitor-toggle");
    const monitorSelect = speakerPanel.findOne((el) => el.getAttribute("data-control") === "video-monitor-source");
    const pickRegionBtn = speakerPanel.findOne((el) => el.getAttribute("data-control") === "video-pick-region");
    const clearRegionBtn = speakerPanel.findOne((el) => el.getAttribute("data-control") === "video-clear-region");

    lipsyncToggle.checked = true;
    lipsyncToggle.dispatchEvent("change");
    await flushAsync();
    expect(camToggle.checked).toBe(true);
    expect(lipsyncToggle.checked).toBe(true);

    camSelect.value = "/dev/video2";
    camSelect.dispatchEvent("change");
    await flushAsync();
    expect(camSelect.value).toBe("/dev/video2");
    expect(camSelect.detachCount).toBe(0);

    camToggle.checked = false;
    camToggle.dispatchEvent("change");
    await flushAsync();
    expect(camToggle.checked).toBe(false);
    expect(lipsyncToggle.checked).toBe(false);

    monitorSelect.value = "x11:0x2000003";
    monitorSelect.dispatchEvent("change");
    await flushAsync();
    expect(monitorSelect.value).toBe("x11:0x2000003");
    expect(clearRegionBtn.hidden).toBe(true);

    pickRegionBtn.dispatchEvent("click");
    await flushAsync();
    expect(monitorSelect.value).toBe("region:50,60,800,450");
    expect(clearRegionBtn.hidden).toBe(false);
    clearRegionBtn.dispatchEvent("click");
    await flushAsync();
    expect(monitorSelect.value).toBe("");
    expect(clearRegionBtn.hidden).toBe(true);

    currentSnapshot.video!.monitor_source = "x11:0x2000003@10,20,640,360";
    intervalCallback!();
    await flushAsync();
    expect(monitorSelect.value).toBe("x11:0x2000003@10,20,640,360");
    expect(clearRegionBtn.hidden).toBe(false);
    const cropOption = monitorSelect.children.find(
      (opt): opt is FakeElement =>
        opt instanceof FakeElement && opt.value === "x11:0x2000003@10,20,640,360",
    );
    expect(cropOption?.textContent).toBe("Область 640x360 · Zoom Meeting · 1280x720");
    clearRegionBtn.dispatchEvent("click");
    await flushAsync();
    expect(monitorSelect.value).toBe("x11:0x2000003");
    expect(clearRegionBtn.hidden).toBe(true);

    monitorToggle.checked = true;
    monitorToggle.dispatchEvent("change");
    await flushAsync();
    expect(monitorToggle.checked).toBe(true);
    expect(speakerPanel.textContent).toContain("Translator Monitor");
  });

  test("Pocket hot switching observes readiness and keeps the selected model when leaving English", async () => {
    const voiceClone = {
      cloud_available: true,
      local_runtime_available: true,
      local_reference_present: true,
      recording_active: false,
    };
    currentSnapshot = makeSnapshot({ translation_running: true, voice_clone: voiceClone });
    currentSnapshot.directions![0]!.voice_clone_enabled = true;
    stopApp = await startApp(rootEl as unknown as HTMLElement);
    await flushAsync();

    const micPanel = getDirectionPanel(rootEl, 0);
    const modelSelect = micPanel.findOne(el => el.getAttribute("data-control") === "voice-clone-tts-model");
    const pocket = modelSelect.findOne(el => el.value === LOCAL_POCKET_TTS_MODEL);
    const toggle = micPanel.findOne(el => el.getAttribute("data-control") === "voice-clone-enabled");
    const target = micPanel.findOne(el => el.getAttribute("data-control") === "target-language");
    const record = micPanel.findOne(el => el.getAttribute("data-control") === "voice-clone-record");
    const remove = micPanel.findOne(el => el.getAttribute("data-control") === "voice-clone-delete");
    expect(pocket.textContent).toContain("английский");
    expect(pocket.disabled).toBe(true);

    const pocketRuntime = { ...voiceClone, local_pocket_runtime_available: true };
    currentSnapshot = { ...currentSnapshot, voice_clone: pocketRuntime };
    intervalCallback?.();
    await flushAsync();
    expect(pocket.disabled).toBe(false);
    modelSelect.value = LOCAL_POCKET_TTS_MODEL;
    modelSelect.dispatchEvent("change");
    await flushAsync();
    expect(invokeCalls.at(-1)).toEqual({
      command: "translator_set_direction",
      args: { directionId: "microphone", voiceCloneTtsModel: LOCAL_POCKET_TTS_MODEL },
    });
    expect(toggle.checked).toBe(true);
    expect(record.hidden).toBe(false);
    expect(record.disabled).toBe(true);
    expect(remove.disabled).toBe(true);

    window.confirm = () => false;
    const beforeCancel = invokeCalls.length;
    target.value = "ru";
    target.dispatchEvent("change");
    expect(target.value).toBe("en");
    expect(invokeCalls).toHaveLength(beforeCancel);
    expect(toggle.checked).toBe(true);

    window.confirm = () => true;
    target.value = "ru";
    target.dispatchEvent("change");
    await flushAsync();
    expect(target.value).toBe("ru");
    expect(modelSelect.value).toBe(LOCAL_POCKET_TTS_MODEL);
    expect(toggle.checked).toBe(false);
    expect(toggle.disabled).toBe(true);
    expect(pocket.disabled).toBe(true);
    expect(micPanel.textContent).toContain("только английский язык");
    const callsBeforeEnable = invokeCalls.length;
    toggle.checked = true;
    toggle.dispatchEvent("change");
    expect(invokeCalls).toHaveLength(callsBeforeEnable);

    target.value = "en";
    target.dispatchEvent("change");
    await flushAsync();
    expect(toggle.disabled).toBe(false);
    expect(toggle.checked).toBe(false);
    expect(invokeCalls.some(c => ["translator_stop", "translator_start"].includes(c.command))).toBe(false);

    currentSnapshot = {
      ...currentSnapshot,
      translation_running: false,
      voice_clone: { ...pocketRuntime, local_reference_present: false },
    };
    intervalCallback?.();
    await flushAsync();
    expect(toggle.disabled).toBe(true);
    expect(record.disabled).toBe(false);
    expect(remove.hidden).toBe(true);
    expect(micPanel.textContent).toContain("загрузите WAV");
  });

  test("local Qwen3-TTS controls work during translation while sample management stays exclusive", async () => {
    currentSnapshot = makeSnapshot({
      voice_clone_available: false,
      voice_clone: {
        cloud_available: false,
        local_runtime_available: true,
        local_reference_present: false,
        local_reference_duration_ms: null,
        recording_active: false,
      },
      directions: [
        {
          direction_id: "microphone",
          target_language: "en",
          echo_target_language: false,
          enabled: true,
          voice_clone_enabled: false,
          voice_clone_tts_model: "local-qwen3-tts-1.7b",
        },
        {
          direction_id: "speaker",
          target_language: "ru",
          echo_target_language: false,
          enabled: true,
        },
      ],
    });
    stopApp = await startApp(rootEl as unknown as HTMLElement);
    await flushAsync();

    const micPanel = getDirectionPanel(rootEl, 0);
    const toggle = micPanel.findOne(
      (el) => el.getAttribute("data-control") === "voice-clone-enabled",
    );
    const modelSelect = micPanel.findOne(
      (el) => el.getAttribute("data-control") === "voice-clone-tts-model",
    );
    const recordBtn = micPanel.findOne(
      (el) => el.getAttribute("data-control") === "voice-clone-record",
    );
    const uploadBtn = micPanel.findOne(
      (el) => el.getAttribute("data-control") === "voice-clone-upload",
    );
    const deleteBtn = micPanel.findOne(
      (el) => el.getAttribute("data-control") === "voice-clone-delete",
    );

    // Local runtime present without reference: model select enabled, toggle disabled, record/upload enabled, delete hidden.
    expect(modelSelect.disabled).toBe(false);
    expect(toggle.disabled).toBe(true);
    expect(recordBtn.disabled).toBe(false);
    expect(uploadBtn.disabled).toBe(false);
    expect(deleteBtn.hidden).toBe(true);

    currentSnapshot = { ...currentSnapshot, translation_running: true };
    intervalCallback?.();
    await flushAsync();
    expect(modelSelect.disabled).toBe(true);

    // Quarantined reference (not usable for translation, but stored/backup files remain): toggle stays disabled while Delete is exposed!
    currentSnapshot = makeSnapshot({
      voice_clone_available: false,
      voice_clone: {
        cloud_available: false,
        local_runtime_available: true,
        local_reference_present: false,
        local_reference_deletable: true,
        local_reference_duration_ms: null,
        recording_active: false,
      },
      directions: currentSnapshot.directions,
    });
    intervalCallback?.();
    await flushAsync();
    expect(toggle.disabled).toBe(true);
    expect(deleteBtn.hidden).toBe(false);
    expect(deleteBtn.disabled).toBe(false);

    // After reference exists: toggle and delete become available!
    currentSnapshot = makeSnapshot({
      voice_clone_available: true,
      voice_clone: {
        cloud_available: false,
        local_runtime_available: true,
        local_reference_present: true,
        local_reference_duration_ms: 6000,
        recording_active: false,
      },
      directions: currentSnapshot.directions,
    });
    intervalCallback?.();
    await flushAsync();
    expect(toggle.disabled).toBe(false);
    expect(deleteBtn.hidden).toBe(false);
    expect(deleteBtn.disabled).toBe(false);

    // While translation is running: record/upload/delete are all disabled.
    currentSnapshot = makeSnapshot({
      translation_running: true,
      voice_clone_available: true,
      voice_clone: currentSnapshot.voice_clone,
      directions: currentSnapshot.directions,
    });
    intervalCallback?.();
    await flushAsync();
    expect(recordBtn.disabled).toBe(true);
    expect(uploadBtn.disabled).toBe(true);
    expect(deleteBtn.disabled).toBe(true);
    expect(recordBtn.detachCount).toBe(0);

    // Runtime disappears while a stored/quarantined reference remains AND cloud TTS is available:
    // Delete must stay visible (parent container unhidden, record/upload hidden), and model selector
    // must remain enabled while idle so the user can switch back to an available cloud model!
    const refControls = deleteBtn.parentNode!;
    currentSnapshot = makeSnapshot({
      translation_running: false,
      voice_clone_available: true,
      voice_clone: {
        cloud_available: true,
        local_runtime_available: false,
        local_reference_present: false,
        local_reference_deletable: true,
        local_reference_duration_ms: null,
        recording_active: false,
      },
      directions: [
        {
          direction_id: "microphone",
          target_language: "en",
          echo_target_language: false,
          enabled: true,
          voice_clone_enabled: false,
          voice_clone_tts_model: "local-qwen3-tts-1.7b",
        },
        {
          direction_id: "speaker",
          target_language: "ru",
          echo_target_language: false,
          enabled: true,
        },
      ],
    });
    intervalCallback?.();
    await flushAsync();
    expect(refControls.hidden).toBe(false);
    expect(recordBtn.hidden).toBe(true);
    expect(uploadBtn.hidden).toBe(true);
    expect(deleteBtn.hidden).toBe(false);
    expect(deleteBtn.disabled).toBe(false);
    expect(modelSelect.disabled).toBe(false);

    // Reference maintenance stays exclusive, but a cloud model can still be selected.
    currentSnapshot = makeSnapshot({
      ...currentSnapshot,
      translation_running: true,
    });
    intervalCallback?.();
    await flushAsync();
    expect(refControls.hidden).toBe(false);
    expect(deleteBtn.hidden).toBe(false);
    expect(deleteBtn.disabled).toBe(true);
    expect(modelSelect.disabled).toBe(false);
    expect(deleteBtn.getAttribute("aria-label")).toBe("Удалить локальный образец");
    expect(deleteBtn.textContent).toBe("Удалить локальный образец ×");

    // recording_active: true locks toggle, model selector, and ref controls and shows recording copy.
    currentSnapshot = makeSnapshot({
      translation_running: false,
      voice_clone_available: true,
      voice_clone: {
        cloud_available: true,
        local_runtime_available: true,
        local_reference_present: true,
        local_reference_deletable: true,
        local_reference_duration_ms: 6000,
        recording_active: true,
      },
      directions: [
        {
          direction_id: "microphone",
          target_language: "en",
          echo_target_language: false,
          enabled: true,
          voice_clone_enabled: false,
          voice_clone_tts_model: "local-qwen3-tts-1.7b",
        },
        {
          direction_id: "speaker",
          target_language: "ru",
          echo_target_language: false,
          enabled: true,
        },
      ],
    });
    intervalCallback?.();
    await flushAsync();
    expect(toggle.disabled).toBe(true);
    expect(modelSelect.disabled).toBe(true);
    expect(recordBtn.disabled).toBe(true);
    expect(uploadBtn.disabled).toBe(true);
    expect(deleteBtn.disabled).toBe(true);
    expect(recordBtn.textContent).toBe("Запись (6 с)...");
    expect(micPanel.textContent).toContain("говорите обычным голосом");

    // Cloud model hides Delete when local runtime is installed (so cloud view doesn't expose local delete).
    currentSnapshot = makeSnapshot({
      translation_running: false,
      voice_clone_available: true,
      voice_clone: {
        cloud_available: true,
        local_runtime_available: true,
        local_reference_present: true,
        local_reference_deletable: true,
        local_reference_duration_ms: 6000,
        recording_active: false,
      },
      directions: [
        {
          direction_id: "microphone",
          target_language: "en",
          echo_target_language: false,
          enabled: true,
          voice_clone_enabled: true,
          voice_clone_tts_model: "gemini-3.8-flash-lite-tts",
        },
        {
          direction_id: "speaker",
          target_language: "ru",
          echo_target_language: false,
          enabled: true,
        },
      ],
    });
    intervalCallback?.();
    await flushAsync();
    expect(refControls.hidden).toBe(true);
    expect(deleteBtn.hidden).toBe(true);
  });

  test("switching from active cloud Voice Clone to Qwen without reference disables clone and WAV upload enforces size/busy lock", async () => {
    currentSnapshot = makeSnapshot({
      voice_clone_available: true,
      voice_clone: {
        cloud_available: true,
        local_runtime_available: true,
        local_reference_present: false,
        local_reference_duration_ms: null,
        recording_active: false,
      },
      directions: [
        {
          direction_id: "microphone",
          target_language: "en",
          echo_target_language: false,
          enabled: true,
          voice_clone_enabled: true,
          voice_clone_tts_model: "gemini-3.8-flash-lite-tts",
        },
        {
          direction_id: "speaker",
          target_language: "ru",
          echo_target_language: false,
          enabled: true,
        },
      ],
    });
    stopApp = await startApp(rootEl as unknown as HTMLElement);
    await flushAsync();

    const micPanel = getDirectionPanel(rootEl, 0);
    const modelSelect = micPanel.findOne(
      (el) => el.getAttribute("data-control") === "voice-clone-tts-model",
    );
    const uploadInput = micPanel.findOne(
      (el) => el.getAttribute("data-control") === "voice-clone-upload-input",
    );
    const recordBtn = micPanel.findOne(
      (el) => el.getAttribute("data-control") === "voice-clone-record",
    );

    // Switching from active cloud Voice Clone to Qwen without a reference MUST pass voiceCloneEnabled: false.
    invokeCalls.length = 0;
    modelSelect.value = "local-qwen3-tts-1.7b";
    modelSelect.dispatchEvent("change");
    await flushAsync();
    expect(invokeCalls).toContainEqual({
      command: "translator_set_direction",
      args: {
        directionId: "microphone",
        voiceCloneTtsModel: "local-qwen3-tts-1.7b",
        voiceCloneEnabled: false,
      },
    });

    // Oversized WAV (> 5 MiB) is rejected client-side without invoking the daemon.
    invokeCalls.length = 0;
    (uploadInput as unknown as { files: unknown[] }).files = [
      {
        size: 5 * 1024 * 1024 + 1,
        arrayBuffer: async () => new ArrayBuffer(0),
      },
    ];
    uploadInput.dispatchEvent("change");
    await flushAsync();
    expect(invokeCalls).toEqual([]);
    expect(rootEl.textContent).toContain("максимум 5 МБ");

    // Valid WAV acquires busy lock before arrayBuffer() resolves and uploads base64 to daemon.
    let resolveBuf: ((buf: ArrayBuffer) => void) | null = null;
    (uploadInput as unknown as { files: unknown[] }).files = [
      {
        size: 4,
        arrayBuffer: () =>
          new Promise<ArrayBuffer>((resolve) => {
            resolveBuf = resolve;
          }),
      },
    ];
    uploadInput.dispatchEvent("change");
    await flushAsync();
    // Controls must already be locked while file.arrayBuffer() is pending!
    expect(recordBtn.disabled).toBe(true);
    expect(invokeCalls).toEqual([]);
    resolveBuf!(new Uint8Array([0x52, 0x49, 0x46, 0x46]).buffer);
    await flushAsync();
    expect(invokeCalls).toContainEqual({
      command: "translator_upload_voice_reference",
      args: { wavBase64: "UklGRg==" },
    });
    expect(recordBtn.disabled).toBe(false);
  });
});
