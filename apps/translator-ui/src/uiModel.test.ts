import { describe, expect, test } from "bun:test";

import {
  BusyTracker,
  DEFAULT_GEMINI_MODEL_ID,
  LOCAL_POCKET_TTS_MODEL,
  LOCAL_QWEN3_TTS_1_7B_MODEL,
  SUPPORTED_TARGET_LANGUAGES,
  SUPPORTED_VOICE_CLONE_TTS_MODELS,
  SnapshotGuard,
  audioMixPatchIntent,
  buildUiModel,
  currentAudioMixPatchIntent,
  debugToggleIntent,
  directionEchoIntent,
  directionTargetIntent,
  directionToggleIntent,
  directionVoiceCloneIntent,
  directionVoiceCloneModelIntent,
  formatIncomingMonitorHint,
  formatOutgoingVideoHint,
  formatProviderHealth,
  formatVoiceCloneHint,
  isLocalVoiceCloneModel,
  isVoiceCloneModelAvailable,
  lifecycleEventClearsDebugText,
  roundTripControlState,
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
  type RuntimeSnapshot,
} from "./uiModel";

const baseSnapshot: RuntimeSnapshot = {
  translation_running: false,
  debug_text_enabled: false,
  debug_capture_enabled: false,
  provider_id: "gemini",
  provider_ready: true,
  model_id: DEFAULT_GEMINI_MODEL_ID,
  audio_leaves_machine: true,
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
  test("status model exposes privacy/debug flags without duplicating live debug text", () => {
    const disabled = buildUiModel(baseSnapshot);
    expect(disabled.debugTextWarning).toBe(false);
    expect("visibleDebugText" in disabled).toBe(false);

    const enabled = buildUiModel({
      ...baseSnapshot,
      debug_text_enabled: true,
      debug_capture_enabled: false,
    });
    expect(enabled.debugTextWarning).toBe(true);
    expect(enabled.debugCaptureWarning).toBe(false);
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

  test("lifecycle triggers clear ephemeral debug text", () => {
    for (const event of [
      "session_stop",
      "daemon_restart",
      "ui_close",
    ] as const) {
      expect(lifecycleEventClearsDebugText(event)).toBe(true);
    }
  });

  test("snapshot guard drops stale polls during and after mutations", () => {
    const guard = new SnapshotGuard();
    const pollBeforeMutation = guard.beginPoll();
    expect(guard.acceptPoll(pollBeforeMutation)).toBe(true);

    const firstMutation = guard.beginMutation();
    expect(guard.acceptPoll(pollBeforeMutation)).toBe(false);

    const pollDuringMutation = guard.beginPoll();
    expect(guard.acceptPoll(pollDuringMutation)).toBe(false);

    const secondMutation = guard.beginMutation();
    expect(guard.finishMutation(firstMutation)).toBe(false);
    expect(guard.acceptPoll(pollBeforeMutation)).toBe(false);
    expect(guard.acceptPoll(pollDuringMutation)).toBe(false);

    expect(guard.finishMutation(secondMutation)).toBe(true);
    expect(guard.acceptPoll(pollBeforeMutation)).toBe(false);

    const freshPoll = guard.beginPoll();
    expect(guard.acceptPoll(freshPoll)).toBe(true);
  });

  test("busy tracker clears active busy key even if SnapshotGuard superseded the mutation", () => {
    const busy = new BusyTracker();
    const guard = new SnapshotGuard();

    const actionBusy = busy.begin("translation");
    const actionMutation = guard.beginMutation();
    expect(busy.current).toBe("translation");

    const overlapMutation = guard.beginMutation();
    expect(guard.finishMutation(actionMutation)).toBe(false);
    // Busy ownership is independent of SnapshotGuard so UI never freezes permanently
    expect(busy.finish(actionBusy)).toBe(true);
    expect(busy.current).toBeNull();
    expect(guard.finishMutation(overlapMutation)).toBe(true);
  });
});

describe("Gemini Live UI contract", () => {
  test("cloud egress status and Gemini model are always visible", () => {
    const model = buildUiModel(baseSnapshot);

    expect(model.audioLeavesMachine).toBe(true);
    expect(model.modelId).toBe("gemini-4-live-translate");
  });

  test("target language catalog exposes all 20 canonical Gemini BCP-47 languages", () => {
    expect(SUPPORTED_TARGET_LANGUAGES.length).toBe(20);
    const codes = SUPPORTED_TARGET_LANGUAGES.map(([code]) => code);
    expect(codes).toContain("en");
    expect(codes).toContain("ru");
    expect(codes).toContain("ja");
    expect(codes).toContain("pt-BR");
    expect(codes).toContain("zh-Hans");
    expect(codes).not.toContain("pt");
    expect(codes).not.toContain("zh");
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
  test("volume model falls back to startup defaults", () => {
    const model = buildUiModel(baseSnapshot);

    expect(model.audioMix).toEqual({
      microphone_original_percent: 0,
      microphone_translation_percent: 100,
      speaker_original_percent: 70,
      speaker_translation_percent: 90,
    });
  });

  test("volume model exposes independent original and translation levels", () => {
    const model = buildUiModel({
      ...baseSnapshot,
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
      ...baseSnapshot,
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
    expect(directionVoiceCloneIntent("microphone", true)).toEqual({
      command: "translator_set_direction",
      args: { directionId: "microphone", voiceCloneEnabled: true },
    });
    expect(directionVoiceCloneModelIntent("microphone", "gemini-3.8-flash-tts")).toEqual({
      command: "translator_set_direction",
      args: { directionId: "microphone", voiceCloneTtsModel: "gemini-3.8-flash-tts" },
    });
    expect(SUPPORTED_VOICE_CLONE_TTS_MODELS.map(([id]) => id)).toEqual([
      "gemini-3.8-flash-lite-tts",
      "gemini-3.8-flash-tts",
      LOCAL_QWEN3_TTS_1_7B_MODEL,
      LOCAL_POCKET_TTS_MODEL,
    ]);
    expect(isLocalVoiceCloneModel(LOCAL_QWEN3_TTS_1_7B_MODEL)).toBe(true);
    expect(isLocalVoiceCloneModel(LOCAL_POCKET_TTS_MODEL)).toBe(true);
    expect(isLocalVoiceCloneModel("gemini-3.8-flash-lite-tts")).toBe(false);
    expect(voiceCloneRecordIntent()).toEqual({
      command: "translator_record_voice_reference",
      args: {},
    });
    expect(voiceCloneUploadIntent("AAAA")).toEqual({
      command: "translator_upload_voice_reference",
      args: { wavBase64: "AAAA" },
    });
    expect(voiceCloneDeleteIntent()).toEqual({
      command: "translator_delete_voice_reference",
      args: {},
    });
  });

  test("local voice clone availability and unsupported language hints match A3 contract", () => {
    const localOnlySnap: RuntimeSnapshot = {
      ...baseSnapshot,
      voice_clone_available: true,
      voice_clone: {
        cloud_available: false,
        local_runtime_available: true,
        local_reference_present: true,
        local_reference_duration_ms: 6000,
        recording_active: false,
      },
    };
    expect(isVoiceCloneModelAvailable(localOnlySnap, LOCAL_QWEN3_TTS_1_7B_MODEL, "en")).toBe(true);
    expect(isVoiceCloneModelAvailable(localOnlySnap, "gemini-3.8-flash-lite-tts", "en")).toBe(false);

    const plHintNoCloud = formatVoiceCloneHint(localOnlySnap, {
      direction_id: "microphone",
      target_language: "pl",
      echo_target_language: false,
      enabled: true,
      voice_clone_enabled: true,
      voice_clone_tts_model: LOCAL_QWEN3_TTS_1_7B_MODEL,
    });
    expect(plHintNoCloud).toContain("Gemini Live");

    const plHintWithCloud = formatVoiceCloneHint(
      {
        ...localOnlySnap,
        voice_clone: { ...localOnlySnap.voice_clone!, cloud_available: true },
      },
      {
        direction_id: "microphone",
        target_language: "pl",
        echo_target_language: false,
        enabled: true,
        voice_clone_enabled: true,
        voice_clone_tts_model: LOCAL_QWEN3_TTS_1_7B_MODEL,
      },
    );
    expect(plHintWithCloud).toContain("Flash Lite TTS");

    const enHintReady = formatVoiceCloneHint(localOnlySnap, {
      direction_id: "microphone",
      target_language: "en",
      echo_target_language: false,
      enabled: true,
      voice_clone_enabled: true,
      voice_clone_tts_model: LOCAL_QWEN3_TTS_1_7B_MODEL,
    });
    expect(enHintReady).toContain("Qwen3-TTS 1.7B");
    expect(enHintReady).toContain("6.0 с");

    // Pending UI-initiated recording and daemon recording_active both show the 6s recording prompt.
    const pendingRecHint = formatVoiceCloneHint(
      localOnlySnap,
      {
        direction_id: "microphone",
        target_language: "en",
        echo_target_language: false,
        enabled: true,
        voice_clone_enabled: false,
        voice_clone_tts_model: LOCAL_QWEN3_TTS_1_7B_MODEL,
      },
      true,
    );
    expect(pendingRecHint).toContain("Запись образца (6 с)");

    // Disabled unsupported-language hint uses conditional phrasing and translation_running takes precedence.
    const disabledPlHint = formatVoiceCloneHint(
      {
        ...localOnlySnap,
        voice_clone: { ...localOnlySnap.voice_clone!, cloud_available: true },
      },
      {
        direction_id: "microphone",
        target_language: "pl",
        echo_target_language: false,
        enabled: true,
        voice_clone_enabled: false,
        voice_clone_tts_model: LOCAL_QWEN3_TTS_1_7B_MODEL,
      },
    );
    expect(disabledPlHint).toContain("при включении");
    expect(disabledPlHint).toContain("Flash Lite TTS");

    const runningNoRefHint = formatVoiceCloneHint(
      {
        ...localOnlySnap,
        translation_running: true,
        voice_clone: {
          ...localOnlySnap.voice_clone!,
          local_reference_present: false,
          local_reference_duration_ms: null,
        },
      },
      {
        direction_id: "microphone",
        target_language: "en",
        echo_target_language: false,
        enabled: true,
        voice_clone_enabled: false,
        voice_clone_tts_model: LOCAL_QWEN3_TTS_1_7B_MODEL,
      },
    );
    expect(runningNoRefHint).toContain("нужен образец голоса");
    expect(formatVoiceCloneHint(
      { ...localOnlySnap, translation_running: true },
      { direction_id: "microphone", target_language: "en", enabled: true,
        echo_target_language: false, voice_clone_enabled: false,
        voice_clone_tts_model: LOCAL_QWEN3_TTS_1_7B_MODEL },
    )).toContain("можно включить Voice Clone");

    // Quarantined sample surfaces explicit damage/cleanup guidance.
    const quarantinedHint = formatVoiceCloneHint(
      {
        ...localOnlySnap,
        voice_clone: {
          ...localOnlySnap.voice_clone!,
          local_reference_present: false,
          local_reference_deletable: true,
          local_reference_duration_ms: null,
          last_error_code: "voice_clone_storage_failed",
        },
      },
      {
        direction_id: "microphone",
        target_language: "en",
        echo_target_language: false,
        enabled: true,
        voice_clone_enabled: false,
        voice_clone_tts_model: LOCAL_QWEN3_TTS_1_7B_MODEL,
      },
    );
    expect(quarantinedHint).toContain("повреждён");
    expect(quarantinedHint).toContain("voice_clone_storage_failed");

    expect(
      directionVoiceCloneModelIntent("microphone", LOCAL_QWEN3_TTS_1_7B_MODEL, false),
    ).toEqual({
      command: "translator_set_direction",
      args: {
        directionId: "microphone",
        voiceCloneTtsModel: LOCAL_QWEN3_TTS_1_7B_MODEL,
        voiceCloneEnabled: false,
      },
    });
  });

  test("Pocket needs its own runtime, a shared reference and an English target", () => {
    const voiceClone = {
      cloud_available: true,
      local_runtime_available: true,
      local_reference_present: true,
      recording_active: false,
    };
    const legacy = { ...baseSnapshot, voice_clone: voiceClone };
    const ready = {
      ...baseSnapshot,
      voice_clone: { ...voiceClone, local_pocket_runtime_available: true },
    };
    const noReference = {
      ...ready,
      voice_clone: { ...ready.voice_clone, local_reference_present: false },
    };
    const mic = {
      direction_id: "microphone",
      target_language: "en",
      echo_target_language: false,
      enabled: true,
      voice_clone_enabled: true,
      voice_clone_tts_model: LOCAL_POCKET_TTS_MODEL,
    } as const;

    expect(isVoiceCloneModelAvailable(legacy, LOCAL_POCKET_TTS_MODEL, "en")).toBe(false);
    expect(isVoiceCloneModelAvailable(noReference, LOCAL_POCKET_TTS_MODEL, "en")).toBe(false);
    expect(isVoiceCloneModelAvailable(ready, LOCAL_POCKET_TTS_MODEL, "en")).toBe(true);
    expect(isVoiceCloneModelAvailable(ready, LOCAL_POCKET_TTS_MODEL, "ru")).toBe(false);
    expect(formatVoiceCloneHint(legacy, mic)).toContain("кеш Pocket TTS");
    expect(formatVoiceCloneHint(noReference, mic)).toContain("загрузите WAV");
    expect(formatVoiceCloneHint(ready, mic)).toContain("Pocket TTS активен");
    expect(formatVoiceCloneHint(ready, { ...mic, target_language: "ru" })).toBe(
      "Pocket TTS поддерживает только английский язык",
    );
  });

  test("provider health reflects runtime provider_ready and offline state", () => {
    expect(formatProviderHealth(false, baseSnapshot)).toBe("offline");
    expect(formatProviderHealth(true, { ...baseSnapshot, provider_ready: true })).toBe("ready");
    expect(formatProviderHealth(true, { ...baseSnapshot, provider_ready: false })).toBe(
      "unavailable",
    );
  });
});

describe("video controls model", () => {
  test("outgoing camera and lipsync intents preserve coupling and monitor intents map to video commands", () => {
    expect(videoCameraToggleIntent(false)).toEqual({
      command: "translator_set_video",
      args: { cameraEnabled: false, lipsyncEnabled: false },
    });
    expect(videoLipsyncToggleIntent(true)).toEqual({
      command: "translator_set_video",
      args: { cameraEnabled: true, lipsyncEnabled: true },
    });
    expect(videoCameraDeviceIntent("/dev/video2")).toEqual({
      command: "translator_set_video",
      args: { cameraDevice: "/dev/video2" },
    });
    expect(videoMonitorToggleIntent(true)).toEqual({
      command: "translator_set_video",
      args: { monitorEnabled: true },
    });
    expect(videoMonitorSourceIntent("x11:0x2000003")).toEqual({
      command: "translator_set_video",
      args: { monitorSource: "x11:0x2000003" },
    });
    expect(videoMonitorSourceIntent("")).toEqual({
      command: "translator_set_video",
      args: { clearMonitorSource: true },
    });
    expect(videoPickRegionIntent()).toEqual({
      command: "translator_pick_monitor_region",
      args: {},
    });
    expect(videoClearMonitorRegionIntent("x11:0x2000003@10,20,640,360")).toEqual({
      command: "translator_set_video",
      args: { monitorSource: "x11:0x2000003" },
    });
    expect(videoClearMonitorRegionIntent("region:50,60,800,450")).toEqual({
      command: "translator_set_video",
      args: { clearMonitorSource: true },
    });
    expect(videoClearMonitorRegionIntent("x11:0x2000003")).toBeNull();
    expect(videoClearMonitorRegionIntent(null)).toBeNull();
    expect(
      formatOutgoingVideoHint({
        camera_enabled: true,
        lipsync_enabled: true,
        camera_device: "/dev/video0",
        virtual_camera_device: "/dev/video42",
        monitor_enabled: false,
        monitor_source: null,
        microphone_delay_ms: 1900,
        speaker_delay_ms: 0,
        camera_worker_state: "running",
        monitor_worker_state: "stopped",
        active_fps: 30,
        active_resolution: "1280x720",
      }),
    ).toBe("1280x720 @ 30 FPS · Lip-Sync ~1900 ms");
    expect(
      formatOutgoingVideoHint({
        camera_enabled: true,
        lipsync_enabled: true,
        camera_device: "/dev/video0",
        virtual_camera_device: "/dev/video42",
        monitor_enabled: false,
        monitor_source: null,
        microphone_delay_ms: 1900,
        speaker_delay_ms: 0,
        camera_worker_state: "running",
        monitor_worker_state: "stopped",
        active_fps: 30,
        active_resolution: "1280x720",
        last_error_code: "lipsync_failed",
      }),
    ).toBe("1280x720 @ 30 FPS · Passthrough (ошибка Lip-Sync: lipsync_failed)");
    expect(formatIncomingMonitorHint(undefined)).toBe("Выкл — смотрите оригинал");
  });
});
