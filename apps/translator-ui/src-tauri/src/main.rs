use std::env;
use std::fs;
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::Serialize;
use serde_json::{Value, json};
use tauri::menu::{CheckMenuItem, Menu, MenuItem, PredefinedMenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{AppHandle, Manager, Runtime, WindowEvent};

const DEFAULT_DAEMON_BASE_URL: &str = "http://127.0.0.1:47681";
const RUNTIME_DIRECTORY: &str = "translator";
const TOKEN_FILE: &str = "control.token";
const FAST_REQUEST_TIMEOUT: Duration = Duration::from_millis(1500);
const VIDEO_PATCH_TIMEOUT: Duration = Duration::from_secs(10);
const VIDEO_SOURCES_TIMEOUT: Duration = Duration::from_secs(3);
const VIDEO_PICK_REGION_TIMEOUT: Duration = Duration::from_secs(65);
const TRANSLATION_START_TIMEOUT: Duration = Duration::from_secs(135);
const TRANSLATION_STOP_TIMEOUT: Duration = Duration::from_secs(15);
const VOICE_CLONE_RECORD_TIMEOUT: Duration = Duration::from_secs(15);
const VOICE_CLONE_UPLOAD_TIMEOUT: Duration = Duration::from_secs(15);
const TRAY_ID: &str = "translator-control";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HttpMethod {
    Get,
    Post,
    Patch,
    Delete,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DaemonCommand {
    Status,
    DebugText,
    StartTranslation,
    StopTranslation,
    PatchDebugText,
    PatchDebugCapture,
    PatchDirection,
    PatchAudioMix,
    PatchVideo,
    VideoSources,
    PickMonitorRegion,
    ManualRouteOverride,
    RecordVoiceReference,
    UploadVoiceReference,
    DeleteVoiceReference,
    RoundTripStatus,
    StartRoundTrip,
    StopRoundTrip,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
struct UiError {
    code: &'static str,
    message: String,
    http_status: Option<u16>,
}

impl UiError {
    fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            http_status: None,
        }
    }

    fn with_status(code: &'static str, message: impl Into<String>, status: u16) -> Self {
        Self {
            code,
            message: message.into(),
            http_status: Some(status),
        }
    }
}

fn main() {
    // WebKitGTK 2.52 ThreadedCompositor SIGSEGVs in NVIDIA libnvidia-eglcore on the
    // DMA-BUF path and leaves this window dark. Shared-memory presentation avoids it.
    // An explicit WEBKIT_DISABLE_DMABUF_RENDERER in the environment still wins.
    if env::var_os("WEBKIT_DISABLE_DMABUF_RENDERER").is_none() {
        // SAFETY: called before Tauri starts any thread.
        unsafe { env::set_var("WEBKIT_DISABLE_DMABUF_RENDERER", "1") };
    }

    tauri::Builder::default()
        .setup(setup_tray)
        .on_window_event(|window, event| {
            if matches!(event, WindowEvent::CloseRequested { .. }) && window.label() == "main" {
                let _ = daemon_request(
                    DaemonCommand::PatchDebugText,
                    Some(json!({ "enabled": false })),
                );
            }
        })
        .invoke_handler(tauri::generate_handler![
            translator_status,
            translator_debug_text,
            translator_start,
            translator_stop,
            translator_set_debug_text,
            translator_set_debug_capture,
            translator_set_direction,
            translator_set_audio_mix,
            translator_set_video,
            translator_video_sources,
            translator_pick_monitor_region,
            translator_select_route,
            translator_record_voice_reference,
            translator_upload_voice_reference,
            translator_delete_voice_reference,
            translator_round_trip_status,
            translator_start_round_trip,
            translator_stop_round_trip,
        ])
        .run(tauri::generate_context!())
        .expect("failed to run translator UI");
}

async fn run_daemon_blocking<F>(f: F) -> Result<Value, UiError>
where
    F: FnOnce() -> Result<Value, UiError> + Send + 'static,
{
    tauri::async_runtime::spawn_blocking(f)
        .await
        .map_err(|_| UiError::new("ui_task_failed", "UI background task failed"))?
}

#[tauri::command]
async fn translator_status() -> Result<Value, UiError> {
    run_daemon_blocking(|| daemon_request(DaemonCommand::Status, None)).await
}

#[tauri::command]
async fn translator_debug_text() -> Result<Value, UiError> {
    run_daemon_blocking(|| daemon_request(DaemonCommand::DebugText, None)).await
}

#[tauri::command]
async fn translator_start(app: AppHandle) -> Result<Value, UiError> {
    run_daemon_blocking(move || {
        daemon_request_from_webview(&app, DaemonCommand::StartTranslation, None)
    })
    .await
}

#[tauri::command]
async fn translator_stop(app: AppHandle) -> Result<Value, UiError> {
    run_daemon_blocking(move || {
        daemon_request_from_webview(&app, DaemonCommand::StopTranslation, None)
    })
    .await
}

#[tauri::command]
async fn translator_set_debug_text(app: AppHandle, enabled: bool) -> Result<Value, UiError> {
    run_daemon_blocking(move || {
        daemon_request_from_webview(
            &app,
            DaemonCommand::PatchDebugText,
            Some(json!({ "enabled": enabled })),
        )
    })
    .await
}

#[tauri::command]
async fn translator_set_debug_capture(app: AppHandle, enabled: bool) -> Result<Value, UiError> {
    run_daemon_blocking(move || {
        daemon_request_from_webview(
            &app,
            DaemonCommand::PatchDebugCapture,
            Some(json!({ "enabled": enabled })),
        )
    })
    .await
}

#[tauri::command]
async fn translator_set_direction(
    app: AppHandle,
    direction_id: String,
    target_language: Option<String>,
    echo_target_language: Option<bool>,
    enabled: Option<bool>,
    voice_clone_enabled: Option<bool>,
    voice_clone_tts_model: Option<String>,
) -> Result<Value, UiError> {
    run_daemon_blocking(move || {
        daemon_request_from_webview(
            &app,
            DaemonCommand::PatchDirection,
            Some(json!({
                "direction_id": direction_id,
                "target_language": target_language,
                "echo_target_language": echo_target_language,
                "enabled": enabled,
                "voice_clone_enabled": voice_clone_enabled,
                "voice_clone_tts_model": voice_clone_tts_model,
            })),
        )
    })
    .await
}

#[tauri::command]
async fn translator_set_audio_mix(
    app: AppHandle,
    microphone_original_percent: Option<u8>,
    microphone_translation_percent: Option<u8>,
    speaker_original_percent: Option<u8>,
    speaker_translation_percent: Option<u8>,
) -> Result<Value, UiError> {
    for value in [
        microphone_original_percent,
        microphone_translation_percent,
        speaker_original_percent,
        speaker_translation_percent,
    ]
    .into_iter()
    .flatten()
    {
        if value > 100 {
            return Err(UiError::new(
                "invalid_audio_mix_volume",
                "audio mix volume must be 0..100 percent",
            ));
        }
    }
    run_daemon_blocking(move || {
        daemon_request_from_webview(
            &app,
            DaemonCommand::PatchAudioMix,
            Some(json!({
                "microphone_original_percent": microphone_original_percent,
                "microphone_translation_percent": microphone_translation_percent,
                "speaker_original_percent": speaker_original_percent,
                "speaker_translation_percent": speaker_translation_percent,
            })),
        )
    })
    .await
}

#[tauri::command]
async fn translator_select_route(app: AppHandle, stream_id: u32) -> Result<Value, UiError> {
    run_daemon_blocking(move || {
        daemon_request_from_webview(
            &app,
            DaemonCommand::ManualRouteOverride,
            Some(json!({ "stream_id": stream_id })),
        )
    })
    .await
}

#[tauri::command]
async fn translator_record_voice_reference(app: AppHandle) -> Result<Value, UiError> {
    run_daemon_blocking(move || {
        daemon_request_from_webview(&app, DaemonCommand::RecordVoiceReference, None)
    })
    .await
}

#[tauri::command]
async fn translator_upload_voice_reference(
    app: AppHandle,
    wav_base64: String,
    ref_text: Option<String>,
) -> Result<Value, UiError> {
    let mut payload = serde_json::Map::new();
    payload.insert("wav_base64".to_owned(), Value::String(wav_base64));
    if let Some(text) = ref_text {
        payload.insert("ref_text".to_owned(), Value::String(text));
    }
    run_daemon_blocking(move || {
        daemon_request_from_webview(
            &app,
            DaemonCommand::UploadVoiceReference,
            Some(Value::Object(payload)),
        )
    })
    .await
}

#[tauri::command]
async fn translator_delete_voice_reference(app: AppHandle) -> Result<Value, UiError> {
    run_daemon_blocking(move || {
        daemon_request_from_webview(&app, DaemonCommand::DeleteVoiceReference, None)
    })
    .await
}

#[tauri::command]
async fn translator_set_video(
    app: AppHandle,
    camera_enabled: Option<bool>,
    lipsync_enabled: Option<bool>,
    camera_device: Option<String>,
    monitor_enabled: Option<bool>,
    monitor_source: Option<String>,
    clear_monitor_source: Option<bool>,
) -> Result<Value, UiError> {
    let mut payload = serde_json::Map::new();
    if let Some(val) = camera_enabled {
        payload.insert("camera_enabled".to_owned(), Value::Bool(val));
    }
    if let Some(val) = lipsync_enabled {
        payload.insert("lipsync_enabled".to_owned(), Value::Bool(val));
    }
    if let Some(val) = camera_device {
        payload.insert("camera_device".to_owned(), Value::String(val));
    }
    if let Some(val) = monitor_enabled {
        payload.insert("monitor_enabled".to_owned(), Value::Bool(val));
    }
    if clear_monitor_source == Some(true) {
        payload.insert("monitor_source".to_owned(), Value::Null);
    } else if let Some(val) = monitor_source {
        payload.insert("monitor_source".to_owned(), Value::String(val));
    }
    run_daemon_blocking(move || {
        daemon_request_from_webview(
            &app,
            DaemonCommand::PatchVideo,
            Some(Value::Object(payload)),
        )
    })
    .await
}

#[tauri::command]
async fn translator_video_sources() -> Result<Value, UiError> {
    run_daemon_blocking(|| daemon_request(DaemonCommand::VideoSources, None)).await
}

#[tauri::command]
async fn translator_pick_monitor_region(app: AppHandle) -> Result<Value, UiError> {
    let main_window = app.get_webview_window("main");
    let hid_main = main_window
        .as_ref()
        .is_some_and(|win| win.is_visible().unwrap_or(false) && win.hide().is_ok());
    let app_for_req = app.clone();
    let result = run_daemon_blocking(move || {
        if hid_main {
            // Let the window manager unmap Translator before taking the fullscreen picker snapshot.
            std::thread::sleep(std::time::Duration::from_millis(180));
        }
        daemon_request_from_webview(
            &app_for_req,
            DaemonCommand::PickMonitorRegion,
            Some(json!({})),
        )
    })
    .await;
    if hid_main && let Some(win) = main_window {
        let _ = win.show();
        let _ = win.set_focus();
    }
    result
}

#[tauri::command]
async fn translator_round_trip_status() -> Result<Value, UiError> {
    run_daemon_blocking(|| daemon_request(DaemonCommand::RoundTripStatus, None)).await
}

#[tauri::command]
async fn translator_start_round_trip(app: AppHandle) -> Result<Value, UiError> {
    run_daemon_blocking(move || {
        daemon_request(DaemonCommand::StartRoundTrip, None)?;
        refresh_status_from_webview(&app, DaemonCommand::StartRoundTrip)
    })
    .await
}

#[tauri::command]
async fn translator_stop_round_trip(app: AppHandle) -> Result<Value, UiError> {
    run_daemon_blocking(move || {
        daemon_request(DaemonCommand::StopRoundTrip, None)?;
        refresh_status_from_webview(&app, DaemonCommand::StopRoundTrip)
    })
    .await
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TrayItemState {
    enabled: bool,
    checked: bool,
}

impl TrayItemState {
    const fn new(enabled: bool, checked: bool) -> Self {
        Self { enabled, checked }
    }
}

#[derive(Debug, Clone)]
struct TrayDirectionState {
    enabled: bool,
    target_language: String,
}

#[derive(Debug, Clone)]
struct TrayMenuState {
    translation_running: bool,
    round_trip_active: bool,
    debug_text_enabled: bool,
    debug_capture_enabled: bool,
    microphone: TrayDirectionState,
    speaker: TrayDirectionState,
    camera_enabled: bool,
    lipsync_enabled: bool,
    monitor_enabled: bool,
}

impl TrayMenuState {
    fn from_snapshot(snapshot: Option<&Value>) -> Self {
        let snapshot = snapshot.unwrap_or(&Value::Null);
        let video = snapshot.get("video").unwrap_or(&Value::Null);
        Self {
            translation_running: bool_field(snapshot, "translation_running", false),
            round_trip_active: round_trip_active(snapshot),
            debug_text_enabled: bool_field(snapshot, "debug_text_enabled", false),
            debug_capture_enabled: bool_field(snapshot, "debug_capture_enabled", false),
            microphone: direction_state(snapshot, "microphone", "en"),
            speaker: direction_state(snapshot, "speaker", "ru"),
            camera_enabled: bool_field(video, "camera_enabled", false),
            lipsync_enabled: bool_field(video, "lipsync_enabled", false),
            monitor_enabled: bool_field(video, "monitor_enabled", false),
        }
    }

    fn item(&self, id: &str) -> TrayItemState {
        let channel_controls_enabled = !self.translation_running;
        match id {
            "start" => TrayItemState::new(
                !self.translation_running && (self.microphone.enabled || self.speaker.enabled),
                false,
            ),
            "stop" => TrayItemState::new(self.translation_running, false),
            "self_test_start" => {
                TrayItemState::new(!self.translation_running && !self.round_trip_active, false)
            }
            "self_test_stop" => TrayItemState::new(self.round_trip_active, false),
            "debug_text_toggle" => TrayItemState::new(true, self.debug_text_enabled),
            "debug_capture_toggle" => TrayItemState::new(true, self.debug_capture_enabled),
            "mic_enabled_toggle" => TrayItemState::new(true, self.microphone.enabled),
            "speaker_enabled_toggle" => TrayItemState::new(true, self.speaker.enabled),
            "mic_target_en" => {
                self.direction_target_item(&self.microphone, channel_controls_enabled, "en")
            }
            "mic_target_ru" => {
                self.direction_target_item(&self.microphone, channel_controls_enabled, "ru")
            }
            "speaker_target_ru" => {
                self.direction_target_item(&self.speaker, channel_controls_enabled, "ru")
            }
            "speaker_target_en" => {
                self.direction_target_item(&self.speaker, channel_controls_enabled, "en")
            }
            "video_camera_toggle" => TrayItemState::new(true, self.camera_enabled),
            "video_lipsync_toggle" => TrayItemState::new(true, self.lipsync_enabled),
            "video_monitor_toggle" => TrayItemState::new(true, self.monitor_enabled),
            _ => TrayItemState::new(true, false),
        }
    }

    fn direction_target_item(
        &self,
        direction: &TrayDirectionState,
        controls_enabled: bool,
        target_language: &str,
    ) -> TrayItemState {
        let checked = direction.target_language == target_language;
        TrayItemState::new(checked || controls_enabled, checked)
    }
}

fn setup_tray(app: &mut tauri::App) -> Result<(), Box<dyn std::error::Error>> {
    let snapshot = daemon_request(DaemonCommand::Status, None).ok();
    let menu = tray_menu(app, snapshot.as_ref())?;

    let mut tray = TrayIconBuilder::with_id(TRAY_ID)
        .menu(&menu)
        .tooltip("Translator")
        .show_menu_on_left_click(true)
        .on_menu_event(|app, event| handle_tray_menu_event(app, event.id().as_ref()))
        .on_tray_icon_event(|tray, event| {
            if let TrayIconEvent::Click {
                button: MouseButton::Left,
                button_state: MouseButtonState::Up,
                ..
            } = event
            {
                let app = tray.app_handle();
                let _ = refresh_tray_menu(app);
                show_main_window(app);
            }
        });

    if let Some(icon) = app.default_window_icon().cloned() {
        tray = tray.icon(icon);
    }

    tray.build(app)?;
    Ok(())
}

fn tray_menu<M, R>(manager: &M, snapshot: Option<&Value>) -> tauri::Result<Menu<R>>
where
    M: Manager<R>,
    R: Runtime,
{
    let state = TrayMenuState::from_snapshot(snapshot);
    let show = MenuItem::with_id(manager, "show", "Show Translator", true, None::<&str>)?;
    let start = tray_menu_item(manager, "start", "Start Translation", state.item("start"))?;
    let stop = tray_menu_item(manager, "stop", "Stop Translation", state.item("stop"))?;
    let self_test_start = tray_menu_item(
        manager,
        "self_test_start",
        "Start Round-Trip Self-Test",
        state.item("self_test_start"),
    )?;
    let self_test_stop = tray_menu_item(
        manager,
        "self_test_stop",
        "Stop Round-Trip Self-Test",
        state.item("self_test_stop"),
    )?;
    let debug_text = tray_check_item(
        manager,
        "debug_text_toggle",
        "Debug Text",
        state.item("debug_text_toggle"),
    )?;
    let debug_capture = tray_check_item(
        manager,
        "debug_capture_toggle",
        "Debug Capture",
        state.item("debug_capture_toggle"),
    )?;
    let mic_enabled = tray_check_item(
        manager,
        "mic_enabled_toggle",
        "Mic Channel",
        state.item("mic_enabled_toggle"),
    )?;
    let speaker_enabled = tray_check_item(
        manager,
        "speaker_enabled_toggle",
        "Speaker Channel",
        state.item("speaker_enabled_toggle"),
    )?;
    let mic_target_en = tray_check_item(
        manager,
        "mic_target_en",
        "Mic -> EN",
        state.item("mic_target_en"),
    )?;
    let mic_target_ru = tray_check_item(
        manager,
        "mic_target_ru",
        "Mic -> RU",
        state.item("mic_target_ru"),
    )?;
    let speaker_target_ru = tray_check_item(
        manager,
        "speaker_target_ru",
        "Speaker -> RU",
        state.item("speaker_target_ru"),
    )?;
    let speaker_target_en = tray_check_item(
        manager,
        "speaker_target_en",
        "Speaker -> EN",
        state.item("speaker_target_en"),
    )?;
    let video_camera = tray_check_item(
        manager,
        "video_camera_toggle",
        "Video Camera",
        state.item("video_camera_toggle"),
    )?;
    let video_lipsync = tray_check_item(
        manager,
        "video_lipsync_toggle",
        "Lip-Sync",
        state.item("video_lipsync_toggle"),
    )?;
    let video_monitor = tray_check_item(
        manager,
        "video_monitor_toggle",
        "Sync Monitor",
        state.item("video_monitor_toggle"),
    )?;
    let quit = MenuItem::with_id(manager, "quit", "Quit", true, None::<&str>)?;
    let sep_runtime = PredefinedMenuItem::separator(manager)?;
    let sep_debug = PredefinedMenuItem::separator(manager)?;
    let sep_channels = PredefinedMenuItem::separator(manager)?;
    let sep_video = PredefinedMenuItem::separator(manager)?;
    let sep_quit = PredefinedMenuItem::separator(manager)?;

    Menu::with_items(
        manager,
        &[
            &show,
            &sep_runtime,
            &start,
            &stop,
            &self_test_start,
            &self_test_stop,
            &sep_debug,
            &debug_text,
            &debug_capture,
            &sep_channels,
            &mic_enabled,
            &speaker_enabled,
            &mic_target_en,
            &mic_target_ru,
            &speaker_target_ru,
            &speaker_target_en,
            &sep_video,
            &video_camera,
            &video_lipsync,
            &video_monitor,
            &sep_quit,
            &quit,
        ],
    )
}

fn tray_menu_item<M, R>(
    manager: &M,
    id: &str,
    text: &str,
    state: TrayItemState,
) -> tauri::Result<MenuItem<R>>
where
    M: Manager<R>,
    R: Runtime,
{
    MenuItem::with_id(manager, id, text, state.enabled, None::<&str>)
}

fn tray_check_item<M, R>(
    manager: &M,
    id: &str,
    text: &str,
    state: TrayItemState,
) -> tauri::Result<CheckMenuItem<R>>
where
    M: Manager<R>,
    R: Runtime,
{
    CheckMenuItem::with_id(
        manager,
        id,
        text,
        state.enabled,
        state.checked,
        None::<&str>,
    )
}

fn handle_tray_menu_event<R: Runtime>(app: &AppHandle<R>, id: &str) {
    let _ = match id {
        "show" => {
            show_main_window(app);
            Ok(Value::Null)
        }
        "start" => daemon_request(DaemonCommand::StartTranslation, None),
        "stop" => daemon_request(DaemonCommand::StopTranslation, None),
        "self_test_start" => daemon_request(DaemonCommand::StartRoundTrip, None),
        "self_test_stop" => daemon_request(DaemonCommand::StopRoundTrip, None),
        "debug_text_toggle" => {
            toggle_debug_flag("debug_text_enabled", DaemonCommand::PatchDebugText)
        }
        "debug_capture_toggle" => {
            toggle_debug_flag("debug_capture_enabled", DaemonCommand::PatchDebugCapture)
        }
        "mic_enabled_toggle" => toggle_direction_enabled_from_tray("microphone"),
        "speaker_enabled_toggle" => toggle_direction_enabled_from_tray("speaker"),
        "mic_target_en" => set_direction_target_from_tray("microphone", "en"),
        "mic_target_ru" => set_direction_target_from_tray("microphone", "ru"),
        "speaker_target_ru" => set_direction_target_from_tray("speaker", "ru"),
        "speaker_target_en" => set_direction_target_from_tray("speaker", "en"),
        "video_camera_toggle" => toggle_video_flag_from_tray("camera_enabled"),
        "video_lipsync_toggle" => toggle_video_flag_from_tray("lipsync_enabled"),
        "video_monitor_toggle" => toggle_video_flag_from_tray("monitor_enabled"),
        "quit" => {
            let _ = daemon_request(
                DaemonCommand::PatchDebugText,
                Some(json!({ "enabled": false })),
            );
            app.exit(0);
            Ok(Value::Null)
        }
        _ => Ok(Value::Null),
    };
    let _ = refresh_tray_menu(app);
}

fn daemon_request_from_webview<R: Runtime>(
    app: &AppHandle<R>,
    command: DaemonCommand,
    body: Option<Value>,
) -> Result<Value, UiError> {
    let snapshot = daemon_request(command, body)?;
    if webview_command_refreshes_tray(command) {
        let _ = set_tray_menu_from_snapshot(app, Some(&snapshot));
    }
    Ok(snapshot)
}

fn refresh_status_from_webview<R: Runtime>(
    app: &AppHandle<R>,
    completed_command: DaemonCommand,
) -> Result<Value, UiError> {
    let snapshot = daemon_request(DaemonCommand::Status, None)?;
    if webview_command_refreshes_tray(completed_command) {
        let _ = set_tray_menu_from_snapshot(app, Some(&snapshot));
    }
    Ok(snapshot)
}

fn webview_command_refreshes_tray(command: DaemonCommand) -> bool {
    matches!(
        command,
        DaemonCommand::StartTranslation
            | DaemonCommand::StopTranslation
            | DaemonCommand::PatchDebugText
            | DaemonCommand::PatchDebugCapture
            | DaemonCommand::PatchDirection
            | DaemonCommand::PatchVideo
            | DaemonCommand::PickMonitorRegion
            | DaemonCommand::StartRoundTrip
            | DaemonCommand::StopRoundTrip
    )
}

fn refresh_tray_menu<R: Runtime>(app: &AppHandle<R>) -> Result<(), UiError> {
    let snapshot = daemon_request(DaemonCommand::Status, None).ok();
    set_tray_menu_from_snapshot(app, snapshot.as_ref())
}

fn set_tray_menu_from_snapshot<R: Runtime>(
    app: &AppHandle<R>,
    snapshot: Option<&Value>,
) -> Result<(), UiError> {
    let menu = tray_menu(app, snapshot)
        .map_err(|_| UiError::new("tray_menu_unavailable", "tray menu could not be rebuilt"))?;
    let tray = app
        .tray_by_id(TRAY_ID)
        .ok_or_else(|| UiError::new("tray_unavailable", "tray icon is unavailable"))?;
    tray.set_menu(Some(menu))
        .map_err(|_| UiError::new("tray_menu_unavailable", "tray menu could not be set"))
}

fn bool_field(snapshot: &Value, field: &str, default: bool) -> bool {
    snapshot
        .get(field)
        .and_then(Value::as_bool)
        .unwrap_or(default)
}

fn direction_state(
    snapshot: &Value,
    direction_id: &str,
    default_target: &str,
) -> TrayDirectionState {
    let direction = snapshot
        .get("directions")
        .and_then(Value::as_array)
        .and_then(|directions| {
            directions.iter().find(|direction| {
                direction.get("direction_id").and_then(Value::as_str) == Some(direction_id)
            })
        });
    TrayDirectionState {
        enabled: direction
            .and_then(|direction| direction.get("enabled"))
            .and_then(Value::as_bool)
            .unwrap_or(direction_id == "speaker"),
        target_language: direction
            .and_then(|direction| direction.get("target_language"))
            .and_then(Value::as_str)
            .unwrap_or(default_target)
            .to_owned(),
    }
}

fn round_trip_active(snapshot: &Value) -> bool {
    snapshot
        .pointer("/self_test/status/checkpoint")
        .and_then(Value::as_str)
        .is_some_and(|checkpoint| !matches!(checkpoint, "completed" | "failed" | "stopped"))
}

fn show_main_window<R: Runtime>(app: &AppHandle<R>) {
    if let Some(window) = app.get_webview_window("main") {
        let _ = window.unminimize();
        let _ = window.show();
        let _ = window.set_focus();
    }
}

fn set_direction_target_from_tray(
    direction_id: &str,
    target_language: &str,
) -> Result<Value, UiError> {
    daemon_request(
        DaemonCommand::PatchDirection,
        Some(json!({
            "direction_id": direction_id,
            "target_language": target_language,
        })),
    )
}

fn toggle_direction_enabled_from_tray(direction_id: &str) -> Result<Value, UiError> {
    let snapshot = daemon_request(DaemonCommand::Status, None)?;
    let direction = direction_state(
        &snapshot,
        direction_id,
        default_target_language(direction_id),
    );
    daemon_request(
        DaemonCommand::PatchDirection,
        Some(json!({
            "direction_id": direction_id,
            "enabled": !direction.enabled,
        })),
    )
}

fn default_target_language(direction_id: &str) -> &'static str {
    if direction_id == "speaker" {
        "ru"
    } else {
        "en"
    }
}

fn toggle_debug_flag(field_name: &str, command: DaemonCommand) -> Result<Value, UiError> {
    let snapshot = daemon_request(DaemonCommand::Status, None)?;
    let enabled = snapshot
        .get(field_name)
        .and_then(Value::as_bool)
        .unwrap_or(false);
    daemon_request(command, Some(json!({ "enabled": !enabled })))
}

fn toggle_video_flag_from_tray(field_name: &str) -> Result<Value, UiError> {
    let snapshot = daemon_request(DaemonCommand::Status, None)?;
    let enabled = snapshot
        .pointer(&format!("/video/{field_name}"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let mut patch = serde_json::Map::new();
    patch.insert(field_name.to_owned(), Value::Bool(!enabled));
    daemon_request(DaemonCommand::PatchVideo, Some(Value::Object(patch)))
}

fn daemon_request(command: DaemonCommand, body: Option<Value>) -> Result<Value, UiError> {
    let token = read_control_token()?;
    let base_url = daemon_base_url()?;
    let client = reqwest::blocking::Client::builder()
        .timeout(daemon_request_timeout(command))
        .build()
        .map_err(|_| UiError::new("daemon_client_unavailable", "daemon client is unavailable"))?;
    let (method, path) = daemon_endpoint(command);
    let url = format!("{base_url}{path}");
    let request = match method {
        HttpMethod::Get => client.get(url),
        HttpMethod::Post => client.post(url),
        HttpMethod::Patch => client.patch(url),
        HttpMethod::Delete => client.delete(url),
    }
    .bearer_auth(token);
    let request = if let Some(body) = body {
        request.json(&body)
    } else {
        request
    };
    let response = request
        .send()
        .map_err(|_| UiError::new("daemon_unavailable", "daemon is unavailable"))?;
    let status = response.status();
    let text = response.text().map_err(|_| {
        UiError::new(
            "daemon_response_unreadable",
            "daemon response is unreadable",
        )
    })?;
    if !status.is_success() {
        let code = problem_code(&text).unwrap_or("daemon_request_failed");
        return Err(UiError::with_status(
            code,
            format!("daemon request failed with {code}"),
            status.as_u16(),
        ));
    }
    serde_json::from_str(&text)
        .map_err(|_| UiError::new("daemon_response_invalid", "daemon response is invalid"))
}

fn daemon_endpoint(command: DaemonCommand) -> (HttpMethod, &'static str) {
    match command {
        DaemonCommand::Status => (HttpMethod::Get, "/v1/status"),
        DaemonCommand::DebugText => (HttpMethod::Get, "/v1/debug-text"),
        DaemonCommand::StartTranslation => (HttpMethod::Post, "/v1/translation/start"),
        DaemonCommand::StopTranslation => (HttpMethod::Post, "/v1/translation/stop"),
        DaemonCommand::PatchDebugText => (HttpMethod::Patch, "/v1/debug-text"),
        DaemonCommand::PatchDebugCapture => (HttpMethod::Patch, "/v1/debug-capture"),
        DaemonCommand::PatchDirection => (HttpMethod::Patch, "/v1/directions"),
        DaemonCommand::PatchAudioMix => (HttpMethod::Patch, "/v1/audio-mix"),
        DaemonCommand::PatchVideo => (HttpMethod::Patch, "/v1/video"),
        DaemonCommand::VideoSources => (HttpMethod::Get, "/v1/video/sources"),
        DaemonCommand::PickMonitorRegion => (HttpMethod::Post, "/v1/video/pick-region"),
        DaemonCommand::ManualRouteOverride => (HttpMethod::Post, "/v1/routes/manual-override"),
        DaemonCommand::RecordVoiceReference => (HttpMethod::Post, "/v1/voice-clone/record"),
        DaemonCommand::UploadVoiceReference => (HttpMethod::Post, "/v1/voice-clone/reference"),
        DaemonCommand::DeleteVoiceReference => (HttpMethod::Delete, "/v1/voice-clone/reference"),
        DaemonCommand::RoundTripStatus => (HttpMethod::Get, "/v1/self-test/round-trip"),
        DaemonCommand::StartRoundTrip => (HttpMethod::Post, "/v1/self-test/round-trip/start"),
        DaemonCommand::StopRoundTrip => (HttpMethod::Post, "/v1/self-test/round-trip/stop"),
    }
}

fn daemon_request_timeout(command: DaemonCommand) -> Duration {
    match command {
        DaemonCommand::StartTranslation => TRANSLATION_START_TIMEOUT,
        DaemonCommand::StopTranslation => TRANSLATION_STOP_TIMEOUT,
        DaemonCommand::PatchDirection => TRANSLATION_STOP_TIMEOUT + TRANSLATION_START_TIMEOUT,
        DaemonCommand::PatchVideo => VIDEO_PATCH_TIMEOUT,
        DaemonCommand::VideoSources => VIDEO_SOURCES_TIMEOUT,
        DaemonCommand::PickMonitorRegion => VIDEO_PICK_REGION_TIMEOUT,
        DaemonCommand::RecordVoiceReference => VOICE_CLONE_RECORD_TIMEOUT,
        DaemonCommand::UploadVoiceReference => VOICE_CLONE_UPLOAD_TIMEOUT,
        _ => FAST_REQUEST_TIMEOUT,
    }
}

fn daemon_base_url() -> Result<String, UiError> {
    let raw =
        env::var("TRANSLATOR_DAEMON_URL").unwrap_or_else(|_| DEFAULT_DAEMON_BASE_URL.to_owned());
    parse_daemon_base_url(&raw)
}

fn parse_daemon_base_url(raw: &str) -> Result<String, UiError> {
    let url = reqwest::Url::parse(raw)
        .map_err(|_| UiError::new("invalid_daemon_url", "daemon URL is invalid"))?;
    let path_is_root = url.path().is_empty() || url.path() == "/";
    if url.scheme() != "http"
        || !url.username().is_empty()
        || url.password().is_some()
        || !path_is_root
        || url.query().is_some()
        || url.fragment().is_some()
        || !url.host_str().is_some_and(is_loopback_host)
    {
        return Err(UiError::new(
            "invalid_daemon_url",
            "daemon URL must be loopback HTTP without credentials, path, query or fragment",
        ));
    }
    Ok(raw.trim_end_matches('/').to_owned())
}

fn control_token_path(runtime_parent: &Path) -> PathBuf {
    runtime_parent.join(RUNTIME_DIRECTORY).join(TOKEN_FILE)
}

fn read_control_token() -> Result<String, UiError> {
    let runtime_dir = env::var_os("XDG_RUNTIME_DIR")
        .map(PathBuf::from)
        .ok_or_else(|| UiError::new("runtime_dir_unavailable", "XDG_RUNTIME_DIR is unavailable"))?;
    let path = control_token_path(&runtime_dir);
    let token = fs::read_to_string(path).map_err(|_| {
        UiError::new(
            "control_token_unavailable",
            "daemon control token is unavailable",
        )
    })?;
    let token = token.trim().to_owned();
    if !is_valid_control_token(&token) {
        return Err(UiError::new(
            "control_token_invalid",
            "daemon control token is invalid",
        ));
    }
    Ok(token)
}

fn is_valid_control_token(token: &str) -> bool {
    token.len() == 64
        && token
            .as_bytes()
            .iter()
            .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
}

fn is_loopback_host(host: &str) -> bool {
    let host = host.trim_start_matches('[').trim_end_matches(']');
    host == "localhost"
        || host
            .parse::<IpAddr>()
            .is_ok_and(|address| address.is_loopback())
}

fn problem_code(body: &str) -> Option<&'static str> {
    let value = serde_json::from_str::<Value>(body).ok()?;
    match value.get("code")?.as_str()? {
        "invalid_bearer" => Some("invalid_bearer"),
        "translation_controller_unavailable" => Some("translation_controller_unavailable"),
        "translation_controller_failed" => Some("translation_controller_failed"),
        "translation_precondition_failed" => Some("translation_precondition_failed"),
        "routing_controller_unavailable" => Some("routing_controller_unavailable"),
        "routing_controller_failed" => Some("routing_controller_failed"),
        "manual_route_failed" => Some("manual_route_failed"),
        "audio_mix_apply_failed" => Some("audio_mix_apply_failed"),
        "audio_mix_controller_failed" => Some("audio_mix_controller_failed"),
        "invalid_audio_mix_volume" => Some("invalid_audio_mix_volume"),
        "invalid_video_device" => Some("invalid_video_device"),
        "invalid_video_coupling" => Some("invalid_video_coupling"),
        "invalid_monitor_source" => Some("invalid_monitor_source"),
        "video_worker_unavailable" => Some("video_worker_unavailable"),
        "video_worker_spawn_failed" => Some("video_worker_spawn_failed"),
        "video_controller_unavailable" => Some("video_controller_unavailable"),
        "video_controller_failed" => Some("video_controller_failed"),
        "video_sources_failed" => Some("video_sources_failed"),
        "video_picker_busy" => Some("video_picker_busy"),
        "video_picker_failed" => Some("video_picker_failed"),
        "video_picker_spawn_failed" => Some("video_picker_spawn_failed"),
        "video_picker_invalid_output" => Some("video_picker_invalid_output"),
        "video_picker_timeout" => Some("video_picker_timeout"),
        "video_picker_unavailable" => Some("video_picker_unavailable"),
        "self_test_unavailable" => Some("self_test_unavailable"),
        "self_test_controller_failed" => Some("self_test_controller_failed"),
        "debug_capture_unavailable" => Some("debug_capture_unavailable"),
        "debug_capture_stopped" => Some("debug_capture_stopped"),
        "invalid_target_language" => Some("invalid_target_language"),
        "invalid_voice_clone_tts_model" => Some("invalid_voice_clone_tts_model"),
        "invalid_voice_clone_direction" => Some("invalid_voice_clone_direction"),
        "voice_clone_unavailable" => Some("voice_clone_unavailable"),
        "audio_operation_busy" => Some("audio_operation_busy"),
        "microphone_unavailable" => Some("microphone_unavailable"),
        "reference_too_quiet" => Some("reference_too_quiet"),
        "invalid_reference_audio" => Some("invalid_reference_audio"),
        "invalid_reference_text" => Some("invalid_reference_text"),
        "voice_clone_record_failed" => Some("voice_clone_record_failed"),
        "voice_clone_storage_failed" => Some("voice_clone_storage_failed"),
        "voice_clone_controller_failed" => Some("voice_clone_controller_failed"),
        "body_too_large" => Some("body_too_large"),
        "invalid_json" => Some("invalid_json"),
        "not_found" => Some("not_found"),
        "method_not_allowed" => Some("method_not_allowed"),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn daemon_endpoint_maps_debug_text_and_capture_to_separate_patches() {
        assert_eq!(
            daemon_endpoint(DaemonCommand::DebugText),
            (HttpMethod::Get, "/v1/debug-text")
        );
        assert_eq!(
            daemon_endpoint(DaemonCommand::PatchDebugText),
            (HttpMethod::Patch, "/v1/debug-text")
        );
        assert_eq!(
            daemon_endpoint(DaemonCommand::PatchDebugCapture),
            (HttpMethod::Patch, "/v1/debug-capture")
        );
    }

    #[test]
    fn daemon_endpoint_maps_audio_mix_patch() {
        assert_eq!(
            daemon_endpoint(DaemonCommand::PatchAudioMix),
            (HttpMethod::Patch, "/v1/audio-mix")
        );
    }

    #[test]
    fn daemon_endpoint_maps_voice_clone_reference_commands_and_errors() {
        assert_eq!(
            daemon_endpoint(DaemonCommand::RecordVoiceReference),
            (HttpMethod::Post, "/v1/voice-clone/record")
        );
        assert_eq!(
            daemon_endpoint(DaemonCommand::UploadVoiceReference),
            (HttpMethod::Post, "/v1/voice-clone/reference")
        );
        assert_eq!(
            daemon_endpoint(DaemonCommand::DeleteVoiceReference),
            (HttpMethod::Delete, "/v1/voice-clone/reference")
        );
        assert_eq!(
            daemon_request_timeout(DaemonCommand::RecordVoiceReference),
            VOICE_CLONE_RECORD_TIMEOUT
        );
        assert_eq!(
            problem_code(r#"{"code":"audio_operation_busy"}"#),
            Some("audio_operation_busy")
        );
        assert_eq!(
            problem_code(r#"{"code":"reference_too_quiet"}"#),
            Some("reference_too_quiet")
        );
    }

    #[test]
    fn daemon_endpoint_maps_video_commands_and_timeouts() {
        assert_eq!(
            daemon_endpoint(DaemonCommand::PatchVideo),
            (HttpMethod::Patch, "/v1/video")
        );
        assert_eq!(
            daemon_endpoint(DaemonCommand::VideoSources),
            (HttpMethod::Get, "/v1/video/sources")
        );
        assert_eq!(
            daemon_endpoint(DaemonCommand::PickMonitorRegion),
            (HttpMethod::Post, "/v1/video/pick-region")
        );
        assert!(
            daemon_request_timeout(DaemonCommand::PickMonitorRegion) >= Duration::from_secs(60)
        );
        assert!(daemon_request_timeout(DaemonCommand::PatchVideo) >= Duration::from_secs(5));
    }

    #[test]
    fn problem_code_keeps_translation_precondition_visible() {
        assert_eq!(
            problem_code(r#"{"code":"translation_precondition_failed"}"#),
            Some("translation_precondition_failed")
        );
        assert_eq!(
            problem_code(r#"{"code":"voice_clone_unavailable"}"#),
            Some("voice_clone_unavailable")
        );
        assert_eq!(
            problem_code(r#"{"code":"invalid_voice_clone_tts_model"}"#),
            Some("invalid_voice_clone_tts_model")
        );
    }

    #[test]
    fn tray_state_marks_selected_controls_and_dims_inactive_actions() {
        let snapshot = json!({
            "translation_running": true,
            "debug_text_enabled": true,
            "debug_capture_enabled": false,
            "provider_id": "gemini",
            "model_id": "gemini-4-live-translate",
            "audio_leaves_machine": true,
            "directions": [
                {
                    "direction_id": "microphone",
                    "target_language": "en",
                    "echo_target_language": false,
                    "enabled": true
                },
                {
                    "direction_id": "speaker",
                    "target_language": "ru",
                    "echo_target_language": false,
                    "enabled": false
                }
            ],
            "self_test": {
                "status": {
                    "checkpoint": null
                }
            }
        });

        let state = TrayMenuState::from_snapshot(Some(&snapshot));

        assert_eq!(state.item("start"), TrayItemState::new(false, false));
        assert_eq!(state.item("stop"), TrayItemState::new(true, false));
        assert_eq!(
            state.item("debug_text_toggle"),
            TrayItemState::new(true, true)
        );
        assert_eq!(
            state.item("debug_capture_toggle"),
            TrayItemState::new(true, false)
        );
        assert_eq!(
            state.item("mic_enabled_toggle"),
            TrayItemState::new(true, true)
        );
        assert_eq!(
            state.item("speaker_enabled_toggle"),
            TrayItemState::new(true, false)
        );
        assert_eq!(state.item("mic_target_en"), TrayItemState::new(true, true));
        assert_eq!(
            state.item("mic_target_ru"),
            TrayItemState::new(false, false)
        );
        assert_eq!(
            state.item("speaker_target_ru"),
            TrayItemState::new(true, true)
        );
        assert_eq!(
            state.item("speaker_target_en"),
            TrayItemState::new(false, false)
        );
    }

    #[test]
    fn webview_commands_refresh_tray_when_their_state_is_visible_in_the_menu() {
        for command in [
            DaemonCommand::StartTranslation,
            DaemonCommand::StopTranslation,
            DaemonCommand::PatchDebugText,
            DaemonCommand::PatchDebugCapture,
            DaemonCommand::PatchDirection,
            DaemonCommand::PatchVideo,
            DaemonCommand::PickMonitorRegion,
            DaemonCommand::StartRoundTrip,
            DaemonCommand::StopRoundTrip,
        ] {
            assert!(webview_command_refreshes_tray(command), "{command:?}");
        }

        for command in [
            DaemonCommand::Status,
            DaemonCommand::DebugText,
            DaemonCommand::PatchAudioMix,
            DaemonCommand::ManualRouteOverride,
            DaemonCommand::RoundTripStatus,
        ] {
            assert!(!webview_command_refreshes_tray(command), "{command:?}");
        }
    }

    #[test]
    fn daemon_endpoint_maps_round_trip_controls() {
        assert_eq!(
            daemon_endpoint(DaemonCommand::StartRoundTrip),
            (HttpMethod::Post, "/v1/self-test/round-trip/start")
        );
        assert_eq!(
            daemon_endpoint(DaemonCommand::StopRoundTrip),
            (HttpMethod::Post, "/v1/self-test/round-trip/stop")
        );
        assert_eq!(
            daemon_endpoint(DaemonCommand::RoundTripStatus),
            (HttpMethod::Get, "/v1/self-test/round-trip")
        );
    }

    #[test]
    fn long_running_translation_controls_do_not_use_fast_ui_timeout() {
        assert!(
            daemon_request_timeout(DaemonCommand::StartTranslation) >= Duration::from_secs(130)
        );
        assert!(daemon_request_timeout(DaemonCommand::StopTranslation) >= Duration::from_secs(10));
        assert!(daemon_request_timeout(DaemonCommand::PatchDirection) >= Duration::from_secs(140));
        assert_eq!(
            daemon_request_timeout(DaemonCommand::Status),
            FAST_REQUEST_TIMEOUT
        );
    }

    #[test]
    fn daemon_base_url_is_loopback_only() {
        assert!(parse_daemon_base_url("http://127.0.0.1:47681").is_ok());
        assert!(parse_daemon_base_url("http://[::1]:47681").is_ok());
        assert!(parse_daemon_base_url("http://localhost:47681").is_ok());
        assert!(parse_daemon_base_url("https://127.0.0.1:47681").is_err());
        assert!(parse_daemon_base_url("http://192.168.1.10:47681").is_err());
        assert!(parse_daemon_base_url("http://127.0.0.1:47681/path").is_err());
        assert!(parse_daemon_base_url("http://user@127.0.0.1:47681").is_err());
    }

    #[test]
    fn control_token_path_matches_daemon_runtime_contract() {
        assert_eq!(
            control_token_path(Path::new("/run/user/1000")),
            PathBuf::from("/run/user/1000/translator/control.token")
        );
    }

    #[test]
    fn control_token_validation_matches_daemon_contract() {
        assert!(is_valid_control_token(
            "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
        ));
        assert!(!is_valid_control_token(
            "0123456789ABCDEF0123456789abcdef0123456789abcdef0123456789abcdef"
        ));
        assert!(!is_valid_control_token("short"));
    }

    #[test]
    fn problem_code_maps_all_video_error_codes() {
        for code in [
            "invalid_video_device",
            "invalid_video_coupling",
            "invalid_monitor_source",
            "video_worker_unavailable",
            "video_worker_spawn_failed",
            "video_controller_unavailable",
            "video_controller_failed",
            "video_sources_failed",
            "video_picker_busy",
            "video_picker_failed",
            "video_picker_spawn_failed",
            "video_picker_invalid_output",
            "video_picker_timeout",
            "video_picker_unavailable",
        ] {
            let body = serde_json::json!({ "code": code }).to_string();
            assert_eq!(
                problem_code(&body),
                Some(code),
                "missing mapping for {code}"
            );
        }
    }
}
