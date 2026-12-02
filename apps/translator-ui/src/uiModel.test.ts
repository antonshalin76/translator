import { describe, expect, test } from "bun:test";

import {
  DEFAULT_GEMINI_MODEL_ID,
  DebugTextRing,
  SUPPORTED_TARGET_LANGUAGES,
  audioMixPatchIntent,
  buildUiModel,
  currentAudioMixPatchIntent,
  debugToggleIntent,
  directionEchoIntent,
  directionTargetIntent,
  directionToggleIntent,
  lifecycleEventClearsDebugText,
  roundTripControlState,
  type RuntimeSnapshot,
} from "./uiModel";

const snapshotWithRawDebugText: RuntimeSnapshot = {
  translation_running: false,
  debug_text_enabled: false,
  debug_capture_enabled: false,
  provider_id: "gemini",
  model_id: DEFAULT_GEMINI_MODEL_ID,
  audio_leaves_machine: true,
  latest_debug_text: {
    direction_id: "microphone",
    transcript: "live raw phrase",
    translation: "live translated phrase",
  },
  self_test: {
    availability: "available",
    status: {
      checkpoint: "completed",
      recursion_count: 0,
      latency: {},
      debug_text: {
        transcript: "raw source phrase",
        translation: "raw translated phrase",
      },
    },
  },
};

describe("UI privacy contracts", () => {
  test("normal mode never exposes transcript or translation text", () => {
    const model = buildUiModel(snapshotWithRawDebugText);

    expect(model.debugTextWarning).toBe(false);
    expect(model.visibleDebugText).toEqual([]);
  });

  test("debug text mode surfaces latest live and self-test debug text", () => {
    const model = buildUiModel({
      ...snapshotWithRawDebugText,
      debug_text_enabled: true,
      debug_capture_enabled: false,
    });

    expect(model.debugTextWarning).toBe(true);
    expect(model.debugCaptureWarning).toBe(false);
    expect(model.visibleDebugText).toEqual([
      {
        direction_id: "microphone",
        transcript: "live raw phrase",
        translation: "live translated phrase",
      },
      {
        transcript: "raw source phrase",
        translation: "raw translated phrase",
      },
    ]);
  });

  test("debug_text and debug_capture controls call separate Tauri commands", () => {
    expect(debugToggleIntent("debug_text", true)).toEqual({
      command: "translator_set_debug_text",
      args: { enabled: true },
    });
    expect(debugToggleIntent("debug_capture", false)).toEqual({
      command: "translator_set_debug_capture",
      args: { enabled: false },
    });
  });

  test("debug text ring is bounded and clearable without browser storage", () => {
    const ring = new DebugTextRing(2, 40);

    expect(ring.push({ transcript: "one", translation: "two" })).toBe(true);
    expect(
      ring.push({
        transcript: "this event is too large for the configured ring",
        translation: "",
      }),
    ).toBe(false);
    expect(ring.push({ transcript: "three", translation: "four" })).toBe(true);
    expect(ring.push({ transcript: "five", translation: "six" })).toBe(true);

    expect(ring.snapshot()).toEqual([
      { transcript: "three", translation: "four" },
      { transcript: "five", translation: "six" },
    ]);

    ring.clear();
    expect(ring.snapshot()).toEqual([]);
    expect(ring.storageMode).toBe("memory");
  });

  test("debug text ring clears on every lifecycle trigger", () => {
    for (const event of [
      "session_stop",
      "daemon_restart",
      "ui_close",
    ] as const) {
      const ring = new DebugTextRing();
      ring.push({ transcript: "private-marker", translation: "private-marker" });

      expect(lifecycleEventClearsDebugText(event)).toBe(true);
      ring.handleLifecycleEvent(event);
      expect(ring.snapshot()).toEqual([]);
    }
  });
});

describe("Gemini Live UI contract", () => {
  test("cloud egress status and Gemini model are always visible", () => {
    const model = buildUiModel(snapshotWithRawDebugText);

    expect(model.audioLeavesMachine).toBe(true);
    expect(model.modelId).toBe("gemini-3.5-live-translate-preview");
  });

  test("target language catalog exposes all 20 supported BCP-47 languages", () => {
    expect(SUPPORTED_TARGET_LANGUAGES.length).toBe(20);
    const codes = SUPPORTED_TARGET_LANGUAGES.map(([code]) => code);
    expect(codes).toContain("en");
    expect(codes).toContain("ru");
    expect(codes).toContain("ja");
  });

  test("round-trip diagnostics expose explicit start and stop states", () => {
    expect(
      roundTripControlState({
        checkpoint: undefined,
        recursion_count: 0,
        latency: {},
      }),
    ).toMatchObject({
      primaryAction: "start",
      stopVisible: false,
      teardownComplete: false,
    });
    expect(
      roundTripControlState({
        checkpoint: "waiting_for_speech",
        recursion_count: 0,
        latency: {},
      }),
    ).toMatchObject({
      primaryAction: "stop",
      stopVisible: true,
      teardownComplete: false,
    });
    expect(
      roundTripControlState({
        checkpoint: "stopped",
        recursion_count: 0,
        latency: {},
      }),
    ).toMatchObject({
      primaryAction: "start",
      stopVisible: false,
      teardownComplete: true,
    });
  });
});

describe("audio mix controls", () => {
  test("volume model falls back to translated-only defaults", () => {
    const model = buildUiModel(snapshotWithRawDebugText);

    expect(model.audioMix).toEqual({
      microphone_original_percent: 0,
      microphone_translation_percent: 100,
      speaker_original_percent: 0,
      speaker_translation_percent: 100,
    });
  });

  test("volume model exposes independent original and translation levels", () => {
    const model = buildUiModel({
      ...snapshotWithRawDebugText,
      audio_mix: {
        microphone_original_percent: 35,
        microphone_translation_percent: 90,
        speaker_original_percent: 55,
        speaker_translation_percent: 80,
      },
    });

    expect(model.audioMix).toEqual({
      microphone_original_percent: 35,
      microphone_translation_percent: 90,
      speaker_original_percent: 55,
      speaker_translation_percent: 80,
    });
  });

  test("audio mix slider intent sends only the changed field", () => {
    expect(audioMixPatchIntent("speaker_original_percent", 65)).toEqual({
      command: "translator_set_audio_mix",
      args: { speakerOriginalPercent: 65 },
    });
  });

  test("stale audio mix slider intent is dropped after snapshot refresh", () => {
    const refreshed: RuntimeSnapshot = {
      ...snapshotWithRawDebugText,
      audio_mix: {
        microphone_original_percent: 60,
        microphone_translation_percent: 100,
        speaker_original_percent: 60,
        speaker_translation_percent: 100,
      },
    };

    expect(
      currentAudioMixPatchIntent("speaker_translation_percent", 52, refreshed),
    ).toBeNull();
    expect(
      currentAudioMixPatchIntent("speaker_translation_percent", 100, refreshed),
    ).toEqual({
      command: "translator_set_audio_mix",
      args: { speakerTranslationPercent: 100 },
    });
  });
});

describe("direction controls", () => {
  test("direction toggle intent updates only channel enabled state", () => {
    expect(directionToggleIntent("speaker", false)).toEqual({
      command: "translator_set_direction",
      args: { directionId: "speaker", enabled: false },
    });
  });

  test("direction target and echo intents map to translator_set_direction", () => {
    expect(directionTargetIntent("microphone", "de")).toEqual({
      command: "translator_set_direction",
      args: { directionId: "microphone", targetLanguage: "de" },
    });
    expect(directionEchoIntent("speaker", true)).toEqual({
      command: "translator_set_direction",
      args: { directionId: "speaker", echoTargetLanguage: true },
    });
  });
});
