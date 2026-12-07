use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::http::StatusCode;
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::watch;

use crate::{
    ControlFailure, ControlToken, RuntimeStore, VideoController, VideoState, VideoWorkerStatus,
};

pub const VIDEO_SOCKET_NAME: &str = "video.sock";
const MSG_PCM_OUT: u8 = 1;
const MSG_CTRL_JSON: u8 = 2;
const MSG_TELEMETRY_JSON: u8 = 3;
const MAX_INCOMING_FRAME_BYTES: usize = 16 * 1024;
const REGION_PICKER_TIMEOUT: Duration = Duration::from_secs(60);

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VideoCameraOption {
    pub device: String,
    pub label: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MonitorSourceOption {
    pub id: String,
    pub kind: String,
    pub label: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VideoSourcesSnapshot {
    pub cameras: Vec<VideoCameraOption>,
    pub monitor_sources: Vec<MonitorSourceOption>,
}

#[derive(Debug, Clone, Deserialize)]
struct WorkerTelemetry {
    worker: String,
    state: VideoWorkerStatus,
    #[serde(default)]
    active_fps: Option<u8>,
    #[serde(default)]
    active_resolution: Option<String>,
    #[serde(default)]
    error_code: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct RegionPickerResult {
    selected: bool,
    #[serde(default)]
    source: Option<String>,
}

/// Authenticated UDS server pushing outgoing 24 kHz PCM + live VideoState controls to Python workers.
pub struct VideoFeedServer {
    shutdown_tx: watch::Sender<bool>,
    task: Option<tokio::task::JoinHandle<()>>,
    socket_path: PathBuf,
}

impl VideoFeedServer {
    pub fn bind(
        socket_path: PathBuf,
        token: ControlToken,
        store: RuntimeStore,
    ) -> std::io::Result<Self> {
        let _ = std::fs::remove_file(&socket_path);
        let listener = UnixListener::bind(&socket_path)?;
        std::fs::set_permissions(&socket_path, std::fs::Permissions::from_mode(0o600))?;
        let (shutdown_tx, mut shutdown_rx) = watch::channel(false);

        let accept_socket_path = socket_path.clone();
        let task = tokio::spawn(async move {
            loop {
                tokio::select! {
                    _ = shutdown_rx.changed() => {
                        if *shutdown_rx.borrow() {
                            break;
                        }
                    }
                    accepted = listener.accept() => {
                        let Ok((stream, _)) = accepted else {
                            break;
                        };
                        let client_token = token.clone();
                        let client_store = store.clone();
                        let client_ctrl = store.subscribe_video_state();
                        let mut client_shutdown = shutdown_rx.clone();
                        tokio::spawn(async move {
                            tokio::select! {
                                _ = client_shutdown.changed() => {}
                                _ = handle_video_client(stream, client_token, client_store, client_ctrl) => {}
                            }
                        });
                    }
                }
            }
            let _ = std::fs::remove_file(&accept_socket_path);
        });

        Ok(Self {
            shutdown_tx,
            task: Some(task),
            socket_path,
        })
    }

    pub async fn shutdown(mut self) {
        let _ = self.shutdown_tx.send(true);
        if let Some(task) = self.task.take() {
            let _ = tokio::time::timeout(Duration::from_secs(2), task).await;
        }
        let _ = std::fs::remove_file(&self.socket_path);
    }
}

impl Drop for VideoFeedServer {
    fn drop(&mut self) {
        let _ = self.shutdown_tx.send(true);
        if let Some(task) = self.task.take() {
            task.abort();
        }
        let _ = std::fs::remove_file(&self.socket_path);
    }
}

async fn handle_video_client(
    stream: UnixStream,
    token: ControlToken,
    store: RuntimeStore,
    mut ctrl_rx: watch::Receiver<VideoState>,
) {
    let (read_half, mut write_half) = stream.into_split();
    let mut reader = BufReader::new(read_half);
    let mut line = String::new();
    let Ok(Ok(read_bytes)) =
        tokio::time::timeout(Duration::from_secs(2), reader.read_line(&mut line)).await
    else {
        return;
    };
    if read_bytes == 0 || line.len() > 256 {
        return;
    }
    let Some(presented) = line.trim_end_matches(['\r', '\n']).strip_prefix("AUTH ") else {
        return;
    };
    if !token.matches(presented) {
        return;
    }

    if write_half.write_all(b"OK\n").await.is_err() {
        return;
    }
    let initial_state = ctrl_rx.borrow_and_update().clone();
    if send_ctrl_frame(&mut write_half, &initial_state)
        .await
        .is_err()
    {
        return;
    }

    let write_loop = async {
        let mut pcm_rx = store.subscribe_outgoing_pcm();
        loop {
            tokio::select! {
                ctrl_changed = ctrl_rx.changed() => {
                    if ctrl_changed.is_err() {
                        break;
                    }
                    let next_state = ctrl_rx.borrow_and_update().clone();
                    if send_ctrl_frame(&mut write_half, &next_state).await.is_err() {
                        break;
                    }
                }
                pcm_res = pcm_rx.recv() => {
                    match pcm_res {
                        Ok(chunk) => {
                            if send_pcm_frame(&mut write_half, &chunk).await.is_err() {
                                break;
                            }
                        }
                        Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                        Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                    }
                }
            }
        }
    };
    let read_loop = async {
        loop {
            match read_telemetry_frame(&mut reader).await {
                Ok(Some(telemetry)) => {
                    store.update_video_worker_telemetry(
                        &telemetry.worker,
                        telemetry.state,
                        telemetry.active_fps,
                        telemetry.active_resolution,
                        telemetry.error_code,
                    );
                }
                Ok(None) => continue,
                Err(_) => break,
            }
        }
    };
    tokio::pin!(write_loop);
    tokio::pin!(read_loop);
    tokio::select! {
        _ = &mut read_loop => {}
        _ = &mut write_loop => {
            let _ = tokio::time::timeout(Duration::from_millis(200), &mut read_loop).await;
        }
    }
}

async fn write_frame(
    writer: &mut tokio::net::unix::OwnedWriteHalf,
    msg_type: u8,
    payload: &[u8],
) -> std::io::Result<()> {
    let total_len = u32::try_from(1 + payload.len())
        .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidInput, "frame too large"))?;
    let mut header = [0_u8; 5];
    header[..4].copy_from_slice(&total_len.to_le_bytes());
    header[4] = msg_type;
    writer.write_all(&header).await?;
    writer.write_all(payload).await?;
    Ok(())
}

async fn send_ctrl_frame(
    writer: &mut tokio::net::unix::OwnedWriteHalf,
    state: &VideoState,
) -> std::io::Result<()> {
    let payload = serde_json::to_vec(state).map_err(std::io::Error::other)?;
    write_frame(writer, MSG_CTRL_JSON, &payload).await
}

async fn send_pcm_frame(
    writer: &mut tokio::net::unix::OwnedWriteHalf,
    chunk: &crate::OutgoingPcmChunk,
) -> std::io::Result<()> {
    let mut payload = Vec::with_capacity(16 + chunk.pcm.len());
    payload.extend_from_slice(&chunk.playout_end_ns.to_le_bytes());
    payload.extend_from_slice(&chunk.sample_rate_hz.to_le_bytes());
    payload.extend_from_slice(&chunk.mic_delay_ms.to_le_bytes());
    payload.extend_from_slice(&chunk.pcm);
    write_frame(writer, MSG_PCM_OUT, &payload).await
}

async fn read_telemetry_frame<R: tokio::io::AsyncRead + Unpin>(
    reader: &mut R,
) -> std::io::Result<Option<WorkerTelemetry>> {
    let mut len_buf = [0_u8; 4];
    reader.read_exact(&mut len_buf).await?;
    let total_len = u32::from_le_bytes(len_buf) as usize;
    if total_len == 0 || total_len > MAX_INCOMING_FRAME_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "invalid incoming frame size",
        ));
    }
    let mut body = vec![0_u8; total_len];
    reader.read_exact(&mut body).await?;
    if body[0] != MSG_TELEMETRY_JSON {
        return Ok(None);
    }
    Ok(serde_json::from_slice::<WorkerTelemetry>(&body[1..]).ok())
}

pub fn parse_v4l2_devices(output: &str) -> (Vec<VideoCameraOption>, Vec<MonitorSourceOption>) {
    let mut cameras = Vec::new();
    let mut monitor_sources = Vec::new();
    let mut current_card: Option<String> = None;
    let mut card_has_video = false;

    for raw_line in output.lines() {
        if raw_line.trim().is_empty() {
            current_card = None;
            card_has_video = false;
            continue;
        }
        if !raw_line.starts_with(char::is_whitespace) {
            let header = raw_line.trim().trim_end_matches(':');
            current_card = Some(
                header
                    .split(" (")
                    .next()
                    .unwrap_or(header)
                    .trim()
                    .to_owned(),
            );
            card_has_video = false;
            continue;
        }
        let dev = raw_line.trim();
        if !dev.starts_with("/dev/video") || card_has_video {
            continue;
        }
        let label = current_card.clone().unwrap_or_else(|| dev.to_owned());
        if dev == "/dev/video42" || label.contains("Translator_Camera") {
            continue;
        }
        card_has_video = true;
        cameras.push(VideoCameraOption {
            device: dev.to_owned(),
            label: format!("{label} ({dev})"),
        });
        monitor_sources.push(MonitorSourceOption {
            id: format!("v4l2:{dev}"),
            kind: "v4l2".to_owned(),
            label: format!("V4L2: {label} ({dev})"),
            width: None,
            height: None,
        });
    }
    if cameras.is_empty() {
        cameras.push(VideoCameraOption {
            device: "/dev/video0".to_owned(),
            label: "/dev/video0".to_owned(),
        });
    }
    (cameras, monitor_sources)
}

pub fn parse_xprop_client_list(output: &str) -> Vec<String> {
    let Some(rhs) = output.split('#').nth(1) else {
        return Vec::new();
    };
    rhs.split(',')
        .map(str::trim)
        .filter(|id| id.starts_with("0x") && id.len() > 2)
        .map(str::to_owned)
        .collect()
}

pub fn parse_xprop_window_meta(output: &str) -> Option<(String, Option<String>)> {
    let mut title = None;
    let mut wm_class = None;
    for line in output.lines() {
        if line.contains("_NET_WM_WINDOW_TYPE_DESKTOP") || line.contains("_NET_WM_WINDOW_TYPE_DOCK")
        {
            return None;
        }
        if let Some((_, raw)) = line.split_once("_NET_WM_NAME(UTF8_STRING) = ") {
            let trimmed = raw.trim().trim_matches('"');
            if !trimmed.is_empty() {
                title = Some(trimmed.to_owned());
            }
        }
        if let Some((_, raw)) = line.split_once("WM_CLASS(STRING) = ") {
            let class_part = raw
                .split(',')
                .next_back()
                .unwrap_or(raw)
                .trim()
                .trim_matches('"');
            if !class_part.is_empty() {
                wm_class = Some(class_part.to_owned());
            }
        }
    }
    let title = title?;
    if title == "Translator Monitor"
        || wm_class
            .as_deref()
            .is_some_and(|cls| cls.eq_ignore_ascii_case("translator-ui"))
    {
        return None;
    }
    Some((title, wm_class))
}

pub fn parse_xwininfo_geometry(output: &str) -> Option<(i32, i32, u32, u32)> {
    let mut x = None;
    let mut y = None;
    let mut width = None;
    let mut height = None;
    for line in output.lines() {
        let trimmed = line.trim();
        if let Some(val) = trimmed.strip_prefix("Absolute upper-left X:") {
            x = val.trim().parse::<i32>().ok();
        } else if let Some(val) = trimmed.strip_prefix("Absolute upper-left Y:") {
            y = val.trim().parse::<i32>().ok();
        } else if let Some(val) = trimmed.strip_prefix("Width:") {
            width = val.trim().parse::<u32>().ok();
        } else if let Some(val) = trimmed.strip_prefix("Height:") {
            height = val.trim().parse::<u32>().ok();
        }
    }
    Some((x?, y?, width?, height?))
}

pub fn discover_video_sources() -> VideoSourcesSnapshot {
    let v4l2_output = Command::new("v4l2-ctl")
        .arg("--list-devices")
        .output()
        .ok()
        .filter(|out| out.status.success())
        .map(|out| String::from_utf8_lossy(&out.stdout).into_owned())
        .unwrap_or_default();
    let (cameras, mut monitor_sources) = parse_v4l2_devices(&v4l2_output);

    if std::env::var_os("DISPLAY").is_some_and(|d| !d.is_empty())
        && let Ok(root_out) = Command::new("xprop")
            .args(["-root", "_NET_CLIENT_LIST"])
            .output()
        && root_out.status.success()
    {
        let mut x11_sources = Vec::new();
        for wid in parse_xprop_client_list(&String::from_utf8_lossy(&root_out.stdout)) {
            let Ok(meta_out) = Command::new("xprop")
                .args([
                    "-id",
                    &wid,
                    "_NET_WM_NAME",
                    "WM_CLASS",
                    "_NET_WM_WINDOW_TYPE",
                ])
                .output()
            else {
                continue;
            };
            if !meta_out.status.success() {
                continue;
            }
            let Some((title, wm_class)) =
                parse_xprop_window_meta(&String::from_utf8_lossy(&meta_out.stdout))
            else {
                continue;
            };
            let geom = Command::new("xwininfo")
                .args(["-id", &wid])
                .output()
                .ok()
                .filter(|out| out.status.success())
                .and_then(|out| parse_xwininfo_geometry(&String::from_utf8_lossy(&out.stdout)));
            let (width, height) = match geom {
                Some((_, _, w, h)) if w >= 120 && h >= 120 => (Some(w), Some(h)),
                Some(_) => continue,
                None => (None, None),
            };
            let label = match wm_class {
                Some(cls) if !cls.eq_ignore_ascii_case(&title) => format!("{title} ({cls})"),
                _ => title,
            };
            x11_sources.push(MonitorSourceOption {
                id: format!("x11:{wid}"),
                kind: "window".to_owned(),
                label,
                width,
                height,
            });
        }
        x11_sources.extend(monitor_sources);
        monitor_sources = x11_sources;
    }

    VideoSourcesSnapshot {
        cameras,
        monitor_sources,
    }
}

#[derive(Debug, Clone)]
pub struct VideoSupervisorConfig {
    pub python: PathBuf,
    pub video_root: PathBuf,
    pub socket_path: PathBuf,
    pub token_path: PathBuf,
}

impl VideoSupervisorConfig {
    pub fn from_runtime(token_path: &Path) -> Option<Self> {
        let video_root = std::env::var_os("TRANSLATOR_VIDEO_ROOT")
            .map(PathBuf::from)
            .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../video"));
        let python = std::env::var_os("TRANSLATOR_VIDEO_PYTHON")
            .map(PathBuf::from)
            .unwrap_or_else(|| video_root.join(".venv/bin/python"));
        let socket_path = token_path.parent()?.join(VIDEO_SOCKET_NAME);
        Some(Self {
            python,
            video_root,
            socket_path,
            token_path: token_path.to_path_buf(),
        })
    }
}

/// Manages lifecycle of `camera_worker.py` and `monitor_worker.py` with UDS live control pushes.
pub struct VideoProcessSupervisor {
    config: VideoSupervisorConfig,
    store: RuntimeStore,
    camera_child: Arc<Mutex<Option<Child>>>,
    monitor_child: Arc<Mutex<Option<Child>>>,
    picker_active: Arc<AtomicBool>,
}

struct PickerActiveGuard(Arc<AtomicBool>);

impl Drop for PickerActiveGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

impl VideoProcessSupervisor {
    pub fn new(config: VideoSupervisorConfig, store: RuntimeStore) -> Self {
        Self {
            config,
            store,
            camera_child: Arc::new(Mutex::new(None)),
            monitor_child: Arc::new(Mutex::new(None)),
            picker_active: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn stop_all(&self) {
        stop_managed_child(&self.camera_child);
        stop_managed_child(&self.monitor_child);
    }

    fn spawn_worker(
        &self,
        slot: &Arc<Mutex<Option<Child>>>,
        script_name: &str,
    ) -> Result<(), ControlFailure> {
        let worker_script = self.config.video_root.join(script_name);
        if !self.config.python.is_file() || !worker_script.is_file() {
            return Err(ControlFailure {
                status: StatusCode::SERVICE_UNAVAILABLE,
                code: "video_worker_unavailable",
            });
        }
        let cache_root = resolve_video_cache_root(
            std::env::var_os("XDG_STATE_HOME").map(PathBuf::from),
            std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/state")),
            self.config
                .token_path
                .parent()
                .unwrap_or_else(|| self.config.video_root.as_path()),
        );
        let _ = std::fs::create_dir_all(&cache_root);

        let mut command = Command::new(&self.config.python);
        command
            .arg(&worker_script)
            .arg("--socket")
            .arg(&self.config.socket_path)
            .arg("--token-file")
            .arg(&self.config.token_path)
            .env("TORCHINDUCTOR_CACHE_DIR", cache_root.join("torchinductor"))
            .env("TRITON_CACHE_DIR", cache_root.join("triton"))
            .env("XDG_CACHE_HOME", cache_root.join("xdg-cache"))
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());

        let child = command.spawn().map_err(|_| ControlFailure {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            code: "video_worker_spawn_failed",
        })?;
        *slot.lock().expect("video child mutex poisoned") = Some(child);
        Ok(())
    }

    fn reconcile_slot(
        &self,
        slot: &Arc<Mutex<Option<Child>>>,
        worker_name: &str,
        script_name: &str,
    ) -> Result<(), ControlFailure> {
        let video = self.store.snapshot().video;
        let (enabled, slot_status) = match worker_name {
            "camera" => (video.camera_enabled, video.camera_worker_state),
            "monitor" => (video.monitor_enabled, video.monitor_worker_state),
            _ => (false, VideoWorkerStatus::Stopped),
        };
        let mut alive = false;
        {
            let mut guard = slot.lock().expect("video child mutex poisoned");
            if let Some(child) = guard.as_mut() {
                match child.try_wait() {
                    Ok(None) => alive = true,
                    _ => {
                        guard.take();
                    }
                }
            }
        }
        let picker_blocked = worker_name == "monitor" && self.picker_active.load(Ordering::Acquire);
        if enabled && !alive && !picker_blocked {
            if slot_status == VideoWorkerStatus::Error {
                self.store.disable_errored_video_slot(worker_name);
                return Ok(());
            }
            self.store.update_video_worker_telemetry(
                worker_name,
                VideoWorkerStatus::Starting,
                None,
                None,
                None,
            );
            if let Err(err) = self.spawn_worker(slot, script_name) {
                self.store
                    .record_video_worker_failure(worker_name, err.code);
                return Err(err);
            }
        } else if !enabled && alive {
            stop_managed_child(slot);
        }
        Ok(())
    }
}

fn stop_managed_child(slot: &Arc<Mutex<Option<Child>>>) -> bool {
    let mut guard = slot.lock().expect("video child mutex poisoned");
    if let Some(mut child) = guard.take() {
        if let Ok(pid) = i32::try_from(child.id())
            && let Some(pid) = rustix::process::Pid::from_raw(pid)
        {
            let _ = rustix::process::kill_process(pid, rustix::process::Signal::TERM);
        }
        for _ in 0..20 {
            if let Ok(Some(_)) = child.try_wait() {
                return true;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        let _ = child.kill();
        let _ = child.wait();
        return true;
    }
    false
}

fn resolve_video_cache_root(
    xdg_state_home: Option<PathBuf>,
    home_state: Option<PathBuf>,
    runtime_parent: &Path,
) -> PathBuf {
    let base = xdg_state_home
        .filter(|path| !path.as_os_str().is_empty())
        .or_else(|| home_state.filter(|path| !path.as_os_str().is_empty()))
        .unwrap_or_else(|| runtime_parent.to_path_buf());
    base.join("translator").join("video-cache")
}

impl VideoController for VideoProcessSupervisor {
    fn reconcile(&self, _state: VideoState) -> Result<(), ControlFailure> {
        let cam_res = self.reconcile_slot(&self.camera_child, "camera", "camera_worker.py");
        let mon_res = self.reconcile_slot(&self.monitor_child, "monitor", "monitor_worker.py");
        cam_res.and(mon_res)
    }

    fn list_sources(&self) -> Result<VideoSourcesSnapshot, ControlFailure> {
        Ok(discover_video_sources())
    }

    fn pick_monitor_region(&self) -> Result<Option<String>, ControlFailure> {
        let picker_script = self.config.video_root.join("region_picker.py");
        if !self.config.python.is_file() || !picker_script.is_file() {
            return Err(ControlFailure {
                status: StatusCode::SERVICE_UNAVAILABLE,
                code: "video_picker_unavailable",
            });
        }
        // Suppress concurrent reconcile respawns and unmap Monitor before grabbing screenshot.
        self.picker_active.store(true, Ordering::SeqCst);
        let _picker_guard = PickerActiveGuard(Arc::clone(&self.picker_active));
        if stop_managed_child(&self.monitor_child) {
            std::thread::sleep(Duration::from_millis(180));
        }
        let mut child = Command::new(&self.config.python)
            .arg(&picker_script)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|_| ControlFailure {
                status: StatusCode::INTERNAL_SERVER_ERROR,
                code: "video_picker_spawn_failed",
            })?;

        let deadline = Instant::now() + REGION_PICKER_TIMEOUT;
        loop {
            match child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) if Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(50));
                }
                _ => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(ControlFailure {
                        status: StatusCode::GATEWAY_TIMEOUT,
                        code: "video_picker_timeout",
                    });
                }
            }
        }
        let output = child.wait_with_output().map_err(|_| ControlFailure {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            code: "video_picker_failed",
        })?;
        if !output.status.success() {
            return Err(ControlFailure {
                status: StatusCode::INTERNAL_SERVER_ERROR,
                code: "video_picker_failed",
            });
        }
        let stdout = String::from_utf8_lossy(&output.stdout);
        let json_line = stdout
            .lines()
            .rev()
            .find(|line| !line.trim().is_empty())
            .ok_or(ControlFailure {
                status: StatusCode::INTERNAL_SERVER_ERROR,
                code: "video_picker_invalid_output",
            })?;
        let parsed: RegionPickerResult =
            serde_json::from_str(json_line).map_err(|_| ControlFailure {
                status: StatusCode::INTERNAL_SERVER_ERROR,
                code: "video_picker_invalid_output",
            })?;
        Ok(if parsed.selected { parsed.source } else { None })
    }
}

impl Drop for VideoProcessSupervisor {
    fn drop(&mut self) {
        self.stop_all();
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
    use tokio::net::UnixStream;

    use crate::{ControlToken, RuntimeStore, VideoController, VideoPatch, VideoWorkerStatus};

    use super::{
        MSG_CTRL_JSON, MSG_PCM_OUT, MSG_TELEMETRY_JSON, VideoFeedServer, parse_v4l2_devices,
        parse_xprop_client_list, parse_xprop_window_meta, parse_xwininfo_geometry,
    };

    #[tokio::test]
    async fn video_uds_server_authenticates_pushes_ctrl_and_pcm_and_ingests_telemetry() {
        let temp = tempfile::tempdir().unwrap();
        let sock_path = temp.path().join("video.sock");
        let raw_token = "a".repeat(64);
        let token = ControlToken::parse(&raw_token).unwrap();
        let store = RuntimeStore::default();
        store
            .patch_video(VideoPatch {
                camera_enabled: Some(true),
                lipsync_enabled: Some(true),
                ..Default::default()
            })
            .unwrap();

        let server = VideoFeedServer::bind(sock_path.clone(), token.clone(), store.clone())
            .expect("bind video.sock");

        // Wrong token must be rejected without OK\n
        let mut bad = UnixStream::connect(&sock_path).await.unwrap();
        bad.write_all(b"AUTH wrongtoken\n").await.unwrap();
        let mut bad_buf = [0_u8; 8];
        let n = bad.read(&mut bad_buf).await.unwrap();
        assert_eq!(n, 0);

        // Valid token authenticates cleanly and receives initial CTRL_JSON
        let good = UnixStream::connect(&sock_path).await.unwrap();
        let (r_half, mut w_half) = good.into_split();
        w_half
            .write_all(format!("AUTH {raw_token}\n").as_bytes())
            .await
            .unwrap();
        let mut reader = BufReader::new(r_half);
        let mut ok_line = String::new();
        reader.read_line(&mut ok_line).await.unwrap();
        assert_eq!(ok_line, "OK\n");

        let mut hdr = [0_u8; 5];
        reader.read_exact(&mut hdr).await.unwrap();
        assert_eq!(hdr[4], MSG_CTRL_JSON);
        let len = u32::from_le_bytes(hdr[..4].try_into().unwrap()) as usize - 1;
        let mut ctrl_payload = vec![0_u8; len];
        reader.read_exact(&mut ctrl_payload).await.unwrap();
        let parsed: crate::VideoState = serde_json::from_slice(&ctrl_payload).unwrap();
        assert!(parsed.camera_enabled);
        assert!(parsed.lipsync_enabled);

        // Publish outgoing PCM chunk and verify binary framing
        store.record_direction_delay_ms(translator_core::AudioDirection::Microphone, 1800);
        // Drain CTRL_JSON update triggered by delay change before PCM_OUT
        reader.read_exact(&mut hdr).await.unwrap();
        if hdr[4] == MSG_CTRL_JSON {
            let clen = u32::from_le_bytes(hdr[..4].try_into().unwrap()) as usize - 1;
            let mut skip = vec![0_u8; clen];
            reader.read_exact(&mut skip).await.unwrap();
            store.publish_outgoing_pcm(9_876_543, 24000, &[1, 2, 3, 4]);
            reader.read_exact(&mut hdr).await.unwrap();
        } else {
            panic!("expected CTRL_JSON update");
        }
        assert_eq!(hdr[4], MSG_PCM_OUT);
        let pcm_len = u32::from_le_bytes(hdr[..4].try_into().unwrap()) as usize - 1;
        let mut pcm_payload = vec![0_u8; pcm_len];
        reader.read_exact(&mut pcm_payload).await.unwrap();
        assert_eq!(
            u64::from_le_bytes(pcm_payload[0..8].try_into().unwrap()),
            9_876_543
        );
        assert_eq!(
            u32::from_le_bytes(pcm_payload[8..12].try_into().unwrap()),
            24000
        );
        assert_eq!(
            u32::from_le_bytes(pcm_payload[12..16].try_into().unwrap()),
            1800
        );
        assert_eq!(&pcm_payload[16..], &[1, 2, 3, 4]);

        // Worker sends TELEMETRY_JSON -> updates RuntimeStore
        let tel = br#"{"worker":"camera","state":"running","active_fps":30,"active_resolution":"1280x720"}"#;
        let mut frame = Vec::new();
        frame.extend_from_slice(&u32::try_from(1 + tel.len()).unwrap().to_le_bytes());
        frame.push(MSG_TELEMETRY_JSON);
        frame.extend_from_slice(tel);
        w_half.write_all(&frame).await.unwrap();
        tokio::time::sleep(Duration::from_millis(50)).await;
        let snap = store.snapshot();
        assert_eq!(snap.video.camera_worker_state, VideoWorkerStatus::Running);
        assert_eq!(snap.video.active_fps, 30);
        assert_eq!(snap.video.active_resolution.as_deref(), Some("1280x720"));

        server.shutdown().await;
    }

    #[test]
    fn parses_v4l2_and_x11_window_outputs_cleanly() {
        let v4l2 = "\
Translator_Camera (platform:v4l2loopback-000):
\t/dev/video42

Integrated Camera: Integrated C (usb-0000:00:14.0-11):
\t/dev/video0
\t/dev/video1
\t/dev/media0
";
        let (cams, mons) = parse_v4l2_devices(v4l2);
        assert_eq!(cams.len(), 1);
        assert_eq!(cams[0].device, "/dev/video0");
        assert_eq!(mons.len(), 1);
        assert_eq!(mons[0].id, "v4l2:/dev/video0");

        let wids =
            parse_xprop_client_list("_NET_CLIENT_LIST(WINDOW): window id # 0x2000003, 0x2c00004\n");
        assert_eq!(wids, vec!["0x2000003", "0x2c00004"]);

        let meta = parse_xprop_window_meta(
            "_NET_WM_NAME(UTF8_STRING) = \"Zoom Meeting\"\nWM_CLASS(STRING) = \"zoom\", \"zoom\"\n_NET_WM_WINDOW_TYPE(ATOM) = _NET_WM_WINDOW_TYPE_NORMAL\n",
        );
        assert_eq!(
            meta,
            Some(("Zoom Meeting".to_owned(), Some("zoom".to_owned())))
        );

        let own = parse_xprop_window_meta("_NET_WM_NAME(UTF8_STRING) = \"Translator Monitor\"\n");
        assert_eq!(own, None);
        let self_ui = parse_xprop_window_meta(
            "_NET_WM_NAME(UTF8_STRING) = \"Translator\"\nWM_CLASS(STRING) = \"translator-ui\", \"Translator-ui\"\n",
        );
        assert_eq!(self_ui, None);

        let geom = parse_xwininfo_geometry(
            "  Absolute upper-left X:  120\n  Absolute upper-left Y:  80\n  Width: 1280\n  Height: 720\n",
        );
        assert_eq!(geom, Some((120, 80, 1280, 720)));
    }

    #[tokio::test]
    async fn video_uds_pipelined_auth_and_split_telemetry_survive_concurrent_pcm_writes() {
        let temp = tempfile::tempdir().unwrap();
        let sock_path = temp.path().join("video.sock");
        let raw_token = "b".repeat(64);
        let token = ControlToken::parse(&raw_token).unwrap();
        let store = RuntimeStore::default();
        store
            .patch_video(VideoPatch {
                camera_enabled: Some(true),
                ..Default::default()
            })
            .unwrap();
        let server = VideoFeedServer::bind(sock_path.clone(), token, store.clone()).unwrap();

        let stream = UnixStream::connect(&sock_path).await.unwrap();
        let (r_half, mut w_half) = stream.into_split();

        let tel = br#"{"worker":"camera","state":"running","active_fps":25,"active_resolution":"1280x720"}"#;
        let mut frame = Vec::new();
        frame.extend_from_slice(&u32::try_from(1 + tel.len()).unwrap().to_le_bytes());
        frame.push(MSG_TELEMETRY_JSON);
        frame.extend_from_slice(tel);

        // Pipeline AUTH line and the first 3 bytes of a telemetry frame in the same write.
        let mut first_write = format!("AUTH {raw_token}\n").into_bytes();
        first_write.extend_from_slice(&frame[..3]);
        w_half.write_all(&first_write).await.unwrap();

        let mut reader = BufReader::new(r_half);
        let mut ok_line = String::new();
        reader.read_line(&mut ok_line).await.unwrap();
        assert_eq!(ok_line, "OK\n");

        // Trigger continuous outgoing PCM frames while sending the remaining telemetry bytes in chunks.
        for seq in 0..8_u64 {
            store.publish_outgoing_pcm(1000 + seq, 24000, &[seq as u8; 64]);
            if seq == 2 {
                w_half.write_all(&frame[3..12]).await.unwrap();
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        w_half.write_all(&frame[12..]).await.unwrap();

        tokio::time::sleep(Duration::from_millis(50)).await;
        let snap = store.snapshot();
        assert_eq!(snap.video.camera_worker_state, VideoWorkerStatus::Running);
        assert_eq!(snap.video.active_fps, 25);
        assert_eq!(snap.video.active_resolution.as_deref(), Some("1280x720"));

        server.shutdown().await;
    }

    #[tokio::test]
    async fn video_uds_drains_final_error_telemetry_even_when_write_loop_hits_epipe() {
        let temp = tempfile::tempdir().unwrap();
        let sock_path = temp.path().join("video.sock");
        let raw_token = "c".repeat(64);
        let token = ControlToken::parse(&raw_token).unwrap();
        let store = RuntimeStore::default();
        store
            .patch_video(VideoPatch {
                camera_enabled: Some(true),
                ..Default::default()
            })
            .unwrap();
        let server = VideoFeedServer::bind(sock_path.clone(), token, store.clone()).unwrap();

        let stream = UnixStream::connect(&sock_path).await.unwrap();
        let (r_half, mut w_half) = stream.into_split();
        w_half
            .write_all(format!("AUTH {raw_token}\n").as_bytes())
            .await
            .unwrap();
        let mut reader = BufReader::new(r_half);
        let mut ok_line = String::new();
        reader.read_line(&mut ok_line).await.unwrap();
        assert_eq!(ok_line, "OK\n");
        let mut hdr = [0_u8; 5];
        reader.read_exact(&mut hdr).await.unwrap();
        let clen = u32::from_le_bytes(hdr[..4].try_into().unwrap()) as usize - 1;
        let mut skip = vec![0_u8; clen];
        reader.read_exact(&mut skip).await.unwrap();

        // Queue outgoing PCM bursts and final error telemetry, then close client socket so write_loop hits EPIPE.
        let tel = br#"{"worker":"camera","state":"error","active_fps":0,"error_code":"camera_open_failed"}"#;
        let mut frame = Vec::new();
        frame.extend_from_slice(&u32::try_from(1 + tel.len()).unwrap().to_le_bytes());
        frame.push(MSG_TELEMETRY_JSON);
        frame.extend_from_slice(tel);
        w_half.write_all(&frame).await.unwrap();
        drop(w_half);
        drop(reader);
        store.publish_outgoing_pcm(999, 24000, &[1, 2, 3, 4]);

        tokio::time::sleep(Duration::from_millis(80)).await;
        let snap = store.snapshot();
        assert_eq!(snap.video.camera_worker_state, VideoWorkerStatus::Error);
        assert_eq!(
            snap.video.last_error_code.as_deref(),
            Some("camera_open_failed")
        );

        server.shutdown().await;
    }

    #[test]
    fn supervisor_reconciles_monitor_even_when_camera_spawn_fails() {
        let temp = tempfile::tempdir().unwrap();
        let store = RuntimeStore::default();
        let supervisor = super::VideoProcessSupervisor::new(
            super::VideoSupervisorConfig {
                socket_path: temp.path().join("video.sock"),
                token_path: temp.path().join("control.token"),
                video_root: temp.path().to_path_buf(),
                python: temp.path().join("missing-python"),
            },
            store.clone(),
        );
        store
            .patch_video(VideoPatch {
                camera_enabled: Some(true),
                monitor_enabled: Some(true),
                ..Default::default()
            })
            .unwrap();
        let state = store.snapshot().video;
        let err = supervisor.reconcile(state).unwrap_err();
        assert_eq!(err.code, "video_worker_unavailable");
        let after = store.snapshot().video;
        assert_eq!(after.monitor_worker_state, VideoWorkerStatus::Error);
        assert!(!after.camera_enabled);
        assert!(!after.monitor_enabled);
        assert_eq!(
            after.last_error_code.as_deref(),
            Some("video_worker_unavailable")
        );
        assert_eq!(
            super::resolve_video_cache_root(None, None, temp.path()),
            temp.path().join("translator").join("video-cache")
        );
    }

    #[test]
    fn pick_monitor_region_fails_closed_when_picker_exits_nonzero() {
        use std::os::unix::fs::PermissionsExt;

        let temp = tempfile::tempdir().unwrap();
        let fake_py = temp.path().join("fake-python");
        std::fs::write(&fake_py, "#!/usr/bin/env bash\nexit 1\n").unwrap();
        let mut perms = std::fs::metadata(&fake_py).unwrap().permissions();
        perms.set_mode(0o700);
        std::fs::set_permissions(&fake_py, perms).unwrap();
        std::fs::write(temp.path().join("region_picker.py"), "").unwrap();

        let supervisor = super::VideoProcessSupervisor::new(
            super::VideoSupervisorConfig {
                socket_path: temp.path().join("video.sock"),
                token_path: temp.path().join("control.token"),
                video_root: temp.path().to_path_buf(),
                python: fake_py,
            },
            RuntimeStore::default(),
        );
        let err = supervisor.pick_monitor_region().unwrap_err();
        assert_eq!(err.status, axum::http::StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(err.code, "video_picker_failed");
    }

    #[test]
    fn supervisor_ignores_stale_reconcile_snapshot_for_disabled_monitor() {
        let temp = tempfile::tempdir().unwrap();
        let store = RuntimeStore::default();
        let supervisor = super::VideoProcessSupervisor::new(
            super::VideoSupervisorConfig {
                socket_path: temp.path().join("video.sock"),
                token_path: temp.path().join("control.token"),
                video_root: temp.path().to_path_buf(),
                python: temp.path().join("missing-python"),
            },
            store.clone(),
        );
        let mut stale_state = store.snapshot().video;
        stale_state.monitor_enabled = true;
        supervisor.reconcile(stale_state).unwrap();

        let after = store.snapshot().video;
        assert_eq!(after.monitor_worker_state, VideoWorkerStatus::Stopped);
        assert!(!after.monitor_enabled);
        assert_eq!(after.last_error_code, None);
    }

    #[test]
    fn pick_monitor_region_parses_last_non_empty_json_line() {
        use std::os::unix::fs::PermissionsExt;

        let temp = tempfile::tempdir().unwrap();
        let fake_py = temp.path().join("fake-python");
        std::fs::write(
            &fake_py,
            "#!/usr/bin/env bash\nprintf 'Select a ROI and then press SPACE or ENTER button!\\n'\nprintf 'Cancel the selection process by pressing c button!\\n'\nprintf '{\"selected\":true,\"source\":\"region:10,20,300,200\"}\\n'\n",
        )
        .unwrap();
        let mut perms = std::fs::metadata(&fake_py).unwrap().permissions();
        perms.set_mode(0o700);
        std::fs::set_permissions(&fake_py, perms).unwrap();
        std::fs::write(temp.path().join("region_picker.py"), "").unwrap();

        let supervisor = super::VideoProcessSupervisor::new(
            super::VideoSupervisorConfig {
                socket_path: temp.path().join("video.sock"),
                token_path: temp.path().join("control.token"),
                video_root: temp.path().to_path_buf(),
                python: fake_py.clone(),
            },
            RuntimeStore::default(),
        );
        assert_eq!(
            supervisor.pick_monitor_region().unwrap().as_deref(),
            Some("region:10,20,300,200")
        );

        std::fs::write(&fake_py, "#!/usr/bin/env bash\nexit 0\n").unwrap();
        let err = supervisor.pick_monitor_region().unwrap_err();
        assert_eq!(err.status, axum::http::StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(err.code, "video_picker_invalid_output");
    }

    #[test]
    fn reconcile_skips_monitor_spawn_while_picker_is_active() {
        let temp = tempfile::tempdir().unwrap();
        let store = RuntimeStore::default();
        store
            .patch_video(crate::VideoPatch {
                monitor_enabled: Some(true),
                ..Default::default()
            })
            .unwrap();
        let supervisor = super::VideoProcessSupervisor::new(
            super::VideoSupervisorConfig {
                socket_path: temp.path().join("video.sock"),
                token_path: temp.path().join("control.token"),
                video_root: temp.path().to_path_buf(),
                python: temp.path().join("missing-python"),
            },
            store.clone(),
        );
        supervisor
            .picker_active
            .store(true, std::sync::atomic::Ordering::SeqCst);

        supervisor.reconcile(store.snapshot().video).unwrap();

        let after = store.snapshot().video;
        assert!(after.monitor_enabled);
        assert_eq!(after.monitor_worker_state, VideoWorkerStatus::Stopped);
        assert_eq!(after.last_error_code, None);
    }
}
