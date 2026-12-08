use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use axum::Json;
use axum::Router;
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::{StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::sse::{Event, KeepAlive};
use axum::response::{IntoResponse, Sse};
use axum::routing::{delete, get, patch, post};
use futures_util::stream;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, broadcast};
use tower::ServiceBuilder;
use tower_http::limit::RequestBodyLimitLayer;
use translator_audio::{GraphHealth, RoutingSafeError, RoutingState};

use crate::{
    AudioMixPatch, AudioMixState, ControlToken, DirectionPatch, MAX_UPLOAD_BODY_BYTES,
    RuntimeEvent, RuntimeMutationError, RuntimeSnapshot, RuntimeStore, VideoPatch,
    VideoSourcesSnapshot, VideoState, discover_video_sources,
};

const DEFAULT_MAX_BODY_BYTES: usize = 64 * 1024;
const DEFAULT_MAX_SSE_SUBSCRIBERS: usize = 4;

#[derive(Debug, Clone)]
pub struct ApiLimits {
    max_body_bytes: usize,
    max_sse_subscribers: usize,
    sse_keepalive: Duration,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ListenAddressError;

impl Default for ApiLimits {
    fn default() -> Self {
        Self {
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            max_sse_subscribers: DEFAULT_MAX_SSE_SUBSCRIBERS,
            sse_keepalive: Duration::from_secs(15),
        }
    }
}

impl ApiLimits {
    pub fn with_sse_keepalive(mut self, interval: Duration) -> Self {
        self.sse_keepalive = interval;
        self
    }
}

#[derive(Clone)]
struct ApiState {
    store: RuntimeStore,
    sse_permits: Arc<Semaphore>,
    keepalive: Duration,
    manual_routes: Option<Arc<dyn ManualRouteController>>,
    audio_mix: Option<Arc<dyn AudioMixController>>,
    translation: Option<Arc<dyn TranslationController>>,
    translation_op: Arc<tokio::sync::Mutex<()>>,
    round_trip: Option<Arc<dyn RoundTripController>>,
    video: Option<Arc<dyn VideoController>>,
    video_op: Arc<tokio::sync::Mutex<()>>,
    video_picker_op: Arc<tokio::sync::Mutex<()>>,
    voice_clone: Option<Arc<dyn VoiceCloneReferenceController>>,
}

#[derive(Debug, Clone, Serialize)]
struct ProblemDetails {
    r#type: String,
    title: &'static str,
    status: u16,
    code: &'static str,
}

impl ProblemDetails {
    fn new(status: StatusCode, code: &'static str) -> Self {
        Self {
            r#type: format!("urn:translator:error:{code}"),
            title: status.canonical_reason().unwrap_or("Request Failed"),
            status: status.as_u16(),
            code,
        }
    }
}

impl IntoResponse for ProblemDetails {
    fn into_response(self) -> axum::response::Response {
        (
            StatusCode::from_u16(self.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
            [(header::CONTENT_TYPE, "application/problem+json")],
            Json(self),
        )
            .into_response()
    }
}

#[derive(Debug, Deserialize)]
struct EnabledPatch {
    enabled: bool,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ManualRoutePatch {
    stream_id: u32,
}

pub trait ManualRouteController: Send + Sync {
    fn reconcile(&self, stream_id: u32) -> Result<RoutingState, RoutingSafeError>;

    fn refresh_audio_state(&self, _store: &RuntimeStore) {}

    fn refresh_original_loopbacks(&self, _store: &RuntimeStore) {}

    fn reset_speaker_original_loopback(&self, store: &RuntimeStore) {
        self.refresh_original_loopbacks(store);
    }

    fn refresh_audio_state_and_reset_speaker_loopback(&self, store: &RuntimeStore) {
        self.refresh_audio_state(store);
        self.reset_speaker_original_loopback(store);
    }

    fn restore(&self) -> Result<(), RoutingSafeError> {
        Ok(())
    }
}

pub trait AudioMixController: Send + Sync {
    fn apply(&self, volumes: AudioMixState) -> Result<(), ControlFailure>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ControlFailure {
    pub status: StatusCode,
    pub code: &'static str,
}

pub trait TranslationController: Send + Sync {
    fn start(&self, snapshot: RuntimeSnapshot) -> Result<(), ControlFailure>;
    fn stop(&self) -> Result<(), ControlFailure>;

    fn is_running(&self) -> bool {
        true
    }

    fn reconfigure(&self, snapshot: RuntimeSnapshot) -> Result<(), ControlFailure> {
        self.stop()?;
        self.start(snapshot)
    }
}

pub trait RoundTripController: Send + Sync {
    fn start(&self) -> Result<crate::RoundTripSelfTestState, ControlFailure>;
    fn stop(&self) -> Result<crate::RoundTripSelfTestState, ControlFailure>;
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct VoiceCloneReferenceUpload {
    wav_base64: String,
    #[serde(default)]
    ref_text: Option<String>,
}

pub trait VoiceCloneReferenceController: Send + Sync {
    fn record(&self) -> Result<(), ControlFailure>;
    fn upload(&self, wav_base64: &str, ref_text: Option<&str>) -> Result<(), ControlFailure>;
    fn delete(&self) -> Result<(), ControlFailure>;
}

pub trait VideoController: Send + Sync {
    fn reconcile(&self, state: VideoState) -> Result<(), ControlFailure>;

    fn list_sources(&self) -> Result<VideoSourcesSnapshot, ControlFailure> {
        Ok(discover_video_sources())
    }

    fn pick_monitor_region(&self) -> Result<Option<String>, ControlFailure> {
        Ok(None)
    }
}

#[derive(Clone, Default)]
pub struct ApiControllers {
    pub manual_routes: Option<Arc<dyn ManualRouteController>>,
    pub audio_mix: Option<Arc<dyn AudioMixController>>,
    pub translation: Option<Arc<dyn TranslationController>>,
    pub round_trip: Option<Arc<dyn RoundTripController>>,
    pub video: Option<Arc<dyn VideoController>>,
    pub voice_clone: Option<Arc<dyn VoiceCloneReferenceController>>,
}

pub fn build_router(store: RuntimeStore, token: ControlToken, limits: ApiLimits) -> Router {
    build_router_with_controllers(store, token, limits, ApiControllers::default())
}

pub fn build_router_with_manual_routes(
    store: RuntimeStore,
    token: ControlToken,
    limits: ApiLimits,
    manual_routes: Option<Arc<dyn ManualRouteController>>,
) -> Router {
    build_router_with_controllers(
        store,
        token,
        limits,
        ApiControllers {
            manual_routes,
            ..ApiControllers::default()
        },
    )
}

pub fn build_router_with_controllers(
    store: RuntimeStore,
    token: ControlToken,
    limits: ApiLimits,
    controllers: ApiControllers,
) -> Router {
    let state = ApiState {
        store,
        sse_permits: Arc::new(Semaphore::new(limits.max_sse_subscribers)),
        keepalive: limits.sse_keepalive,
        manual_routes: controllers.manual_routes,
        audio_mix: controllers.audio_mix,
        translation: controllers.translation,
        translation_op: Arc::new(tokio::sync::Mutex::new(())),
        round_trip: controllers.round_trip,
        video: controllers.video,
        video_op: Arc::new(tokio::sync::Mutex::new(())),
        video_picker_op: Arc::new(tokio::sync::Mutex::new(())),
        voice_clone: controllers.voice_clone,
    };
    let outer_middleware = ServiceBuilder::new()
        .layer(middleware::from_fn_with_state(token, authenticate))
        .layer(middleware::from_fn(normalize_error_response));

    let standard_routes = Router::new()
        .route("/v1/status", get(status))
        .route("/v1/audio-graph", get(audio_graph))
        .route("/v1/routes", get(routes))
        .route("/v1/routes/candidates", get(route_candidates))
        .route("/v1/translation/start", post(start_translation))
        .route("/v1/translation/stop", post(stop_translation))
        .route("/v1/directions", patch(patch_direction))
        .route("/v1/audio-mix", patch(patch_audio_mix))
        .route("/v1/video", patch(patch_video))
        .route("/v1/video/sources", get(video_sources))
        .route("/v1/video/pick-region", post(pick_monitor_region))
        .route("/v1/voice-clone/record", post(record_voice_clone_reference))
        .route("/v1/debug-capture", patch(patch_debug_capture))
        .route(
            "/v1/debug-text",
            get(get_debug_text).patch(patch_debug_text),
        )
        .route("/v1/routes/manual-override", post(manual_route_override))
        .route(
            "/v1/self-test/round-trip/start",
            post(start_round_trip_self_test),
        )
        .route(
            "/v1/self-test/round-trip/stop",
            post(stop_round_trip_self_test),
        )
        .route("/v1/self-test/round-trip", get(round_trip_self_test_status))
        .route("/v1/events/stream", get(events))
        .fallback(not_found)
        .layer(RequestBodyLimitLayer::new(limits.max_body_bytes));

    let upload_reference = post(upload_voice_clone_reference)
        .layer::<_, Infallible>(DefaultBodyLimit::max(MAX_UPLOAD_BODY_BYTES))
        .layer::<_, Infallible>(RequestBodyLimitLayer::new(MAX_UPLOAD_BODY_BYTES));
    let delete_reference = delete(delete_voice_clone_reference)
        .layer::<_, Infallible>(RequestBodyLimitLayer::new(limits.max_body_bytes));
    let reference_routes = Router::new().route(
        "/v1/voice-clone/reference",
        upload_reference.merge(delete_reference),
    );

    standard_routes
        .merge(reference_routes)
        .with_state(state)
        .layer(outer_middleware)
}

pub fn validate_listen_address(address: SocketAddr) -> Result<(), ListenAddressError> {
    if address.ip().is_loopback() {
        Ok(())
    } else {
        Err(ListenAddressError)
    }
}

async fn authenticate(
    State(token): State<ControlToken>,
    request: Request,
    next: Next,
) -> axum::response::Response {
    let authorized = request
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.strip_prefix("Bearer "))
        .is_some_and(|candidate| token.matches(candidate));
    if !authorized {
        return ProblemDetails::new(StatusCode::UNAUTHORIZED, "invalid_bearer").into_response();
    }
    next.run(request).await
}

async fn normalize_error_response(request: Request, next: Next) -> axum::response::Response {
    let response = next.run(request).await;
    if response.status().is_success()
        || response
            .headers()
            .get(header::CONTENT_TYPE)
            .is_some_and(|value| value == "application/problem+json")
    {
        return response;
    }
    let (status, code) = match response.status() {
        StatusCode::PAYLOAD_TOO_LARGE => (StatusCode::PAYLOAD_TOO_LARGE, "body_too_large"),
        StatusCode::BAD_REQUEST | StatusCode::UNPROCESSABLE_ENTITY => {
            (StatusCode::BAD_REQUEST, "invalid_json")
        }
        StatusCode::NOT_FOUND => (StatusCode::NOT_FOUND, "not_found"),
        StatusCode::METHOD_NOT_ALLOWED => (StatusCode::METHOD_NOT_ALLOWED, "method_not_allowed"),
        _ => (StatusCode::INTERNAL_SERVER_ERROR, "internal_error"),
    };
    ProblemDetails::new(status, code).into_response()
}

async fn status(State(state): State<ApiState>) -> Json<RuntimeSnapshot> {
    Json(state.store.snapshot())
}

async fn audio_graph(State(state): State<ApiState>) -> Json<Value> {
    let graph = state.store.audio_graph();
    let available = graph
        .as_ref()
        .is_some_and(|state| state.health == GraphHealth::Ready);
    Json(json!({
        "available": available,
        "value": graph,
    }))
}

async fn routes(State(state): State<ApiState>) -> Json<Value> {
    let routes = state.store.routes();
    Json(json!({
        "available": routes.is_some(),
        "value": routes,
    }))
}

async fn route_candidates(State(state): State<ApiState>) -> Json<Value> {
    Json(json!(state.store.route_candidates()))
}

async fn start_translation(State(state): State<ApiState>) -> axum::response::Response {
    let Some(controller) = state.translation else {
        return ProblemDetails::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "translation_controller_unavailable",
        )
        .into_response();
    };
    let _guard = state.translation_op.lock().await;
    let manual_routes = state.manual_routes.clone();
    let audio_mix = state.audio_mix.clone();
    let snapshot = match manual_routes.clone() {
        Some(manual_routes) => {
            let store = state.store.clone();
            match tokio::task::spawn_blocking(move || {
                manual_routes.refresh_audio_state(&store);
                store.snapshot()
            })
            .await
            {
                Ok(snapshot) => snapshot,
                Err(_) => {
                    return ProblemDetails::new(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "audio_refresh_failed",
                    )
                    .into_response();
                }
            }
        }
        None => state.store.snapshot(),
    };
    match tokio::task::spawn_blocking(move || controller.start(snapshot)).await {
        Ok(Ok(())) => {
            sync_effective_audio_mix(manual_routes, audio_mix, state.store.clone(), false).await;
            Json(state.store.snapshot()).into_response()
        }
        Ok(Err(error)) => ProblemDetails::new(error.status, error.code).into_response(),
        Err(_) => ProblemDetails::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "translation_controller_failed",
        )
        .into_response(),
    }
}

async fn stop_translation(State(state): State<ApiState>) -> axum::response::Response {
    let Some(controller) = state.translation else {
        return ProblemDetails::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "translation_controller_unavailable",
        )
        .into_response();
    };
    let _guard = state.translation_op.lock().await;
    let was_speaker_active = state.store.snapshot().speaker_translation_active();
    match tokio::task::spawn_blocking(move || controller.stop()).await {
        Ok(Ok(())) => {
            let manual_routes = state.manual_routes.clone();
            let audio_mix = state.audio_mix.clone();
            let store = state.store.clone();
            if tokio::task::spawn_blocking(move || {
                if let Some(manual_routes) = manual_routes {
                    if was_speaker_active {
                        manual_routes.refresh_audio_state_and_reset_speaker_loopback(&store);
                    } else {
                        manual_routes.refresh_audio_state(&store);
                    }
                }
                if let Some(audio_mix) = audio_mix
                    && let Err(error) = audio_mix.apply(store.snapshot().effective_audio_mix())
                {
                    tracing::warn!(event = "audio_mix_sync_failed", code = error.code);
                }
            })
            .await
            .is_err()
            {
                return ProblemDetails::new(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "audio_refresh_failed",
                )
                .into_response();
            }
            Json(state.store.snapshot()).into_response()
        }
        Ok(Err(error)) => {
            if error.code == "translation_not_running" {
                let manual_routes = state.manual_routes;
                let audio_mix = state.audio_mix;
                let store = state.store.clone();
                if manual_routes.is_some() || audio_mix.is_some() {
                    let result = tokio::task::spawn_blocking(move || {
                        if let Some(routes) = manual_routes {
                            routes.refresh_audio_state_and_reset_speaker_loopback(&store);
                        }
                        if let Some(audio_mix) = audio_mix
                            && let Err(error) =
                                audio_mix.apply(store.snapshot().effective_audio_mix())
                        {
                            tracing::warn!(event = "audio_mix_sync_failed", code = error.code);
                        }
                    })
                    .await;
                    if result.is_err() {
                        tracing::warn!(
                            event = "audio_mix_sync_failed",
                            code = "audio_mix_sync_join_failed"
                        );
                    }
                }
            }
            ProblemDetails::new(error.status, error.code).into_response()
        }
        Err(_) => ProblemDetails::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "translation_controller_failed",
        )
        .into_response(),
    }
}

async fn get_debug_text(State(state): State<ApiState>) -> Json<Value> {
    let (enabled, events) = state.store.debug_text_snapshot();
    Json(json!({
        "enabled": enabled,
        "events": events,
    }))
}

async fn patch_debug_text(
    State(state): State<ApiState>,
    Json(patch): Json<EnabledPatch>,
) -> Json<RuntimeSnapshot> {
    state.store.set_debug_text_enabled(patch.enabled);
    Json(state.store.snapshot())
}

fn mutation_error_response(error: RuntimeMutationError) -> axum::response::Response {
    match error {
        RuntimeMutationError::InvalidTargetLanguage => {
            ProblemDetails::new(StatusCode::BAD_REQUEST, "invalid_target_language").into_response()
        }
        RuntimeMutationError::InvalidVoiceCloneTtsModel => {
            ProblemDetails::new(StatusCode::BAD_REQUEST, "invalid_voice_clone_tts_model")
                .into_response()
        }
        RuntimeMutationError::InvalidVoiceCloneDirection => {
            ProblemDetails::new(StatusCode::BAD_REQUEST, "invalid_voice_clone_direction")
                .into_response()
        }
        RuntimeMutationError::VoiceCloneUnavailable => {
            ProblemDetails::new(StatusCode::SERVICE_UNAVAILABLE, "voice_clone_unavailable")
                .into_response()
        }
        RuntimeMutationError::DebugCaptureUnavailable => {
            ProblemDetails::new(StatusCode::SERVICE_UNAVAILABLE, "debug_capture_unavailable")
                .into_response()
        }
        RuntimeMutationError::DebugCaptureStopped(_) => {
            ProblemDetails::new(StatusCode::SERVICE_UNAVAILABLE, "debug_capture_stopped")
                .into_response()
        }
        RuntimeMutationError::InvalidAudioMixVolume => {
            ProblemDetails::new(StatusCode::BAD_REQUEST, "invalid_audio_mix_volume").into_response()
        }
        RuntimeMutationError::InvalidVideoDevice => {
            ProblemDetails::new(StatusCode::BAD_REQUEST, "invalid_video_device").into_response()
        }
        RuntimeMutationError::InvalidVideoCoupling => {
            ProblemDetails::new(StatusCode::BAD_REQUEST, "invalid_video_coupling").into_response()
        }
        RuntimeMutationError::InvalidMonitorSource => {
            ProblemDetails::new(StatusCode::BAD_REQUEST, "invalid_monitor_source").into_response()
        }
    }
}

async fn patch_debug_capture(
    State(state): State<ApiState>,
    Json(patch): Json<EnabledPatch>,
) -> axum::response::Response {
    match state.store.set_debug_capture_enabled(patch.enabled) {
        Ok(()) => Json(state.store.snapshot()).into_response(),
        Err(error) => mutation_error_response(error),
    }
}

async fn sync_effective_audio_mix(
    manual_routes: Option<Arc<dyn ManualRouteController>>,
    audio_mix: Option<Arc<dyn AudioMixController>>,
    store: RuntimeStore,
    reset_speaker_loopback: bool,
) {
    if manual_routes.is_none() && audio_mix.is_none() {
        return;
    }
    let result = tokio::task::spawn_blocking(move || {
        if let Some(manual_routes) = manual_routes {
            if reset_speaker_loopback {
                manual_routes.reset_speaker_original_loopback(&store);
            } else {
                manual_routes.refresh_original_loopbacks(&store);
            }
        }
        if let Some(audio_mix) = audio_mix
            && let Err(error) = audio_mix.apply(store.snapshot().effective_audio_mix())
        {
            tracing::warn!(event = "audio_mix_sync_failed", code = error.code);
        }
    })
    .await;
    if result.is_err() {
        tracing::warn!(
            event = "audio_mix_sync_failed",
            code = "audio_mix_sync_join_failed"
        );
    }
}

async fn patch_direction(
    State(state): State<ApiState>,
    Json(patch): Json<DirectionPatch>,
) -> axum::response::Response {
    let _guard = state.translation_op.lock().await;
    let snapshot_before = state.store.snapshot();
    let was_running = snapshot_before.translation_running;
    let was_speaker_active = snapshot_before.speaker_translation_active();
    if let Err(error) = state.store.set_direction(patch) {
        return mutation_error_response(error);
    }
    let mut reconfigure_error = None;
    if was_running {
        if let Some(controller) = state.translation {
            let snapshot = state.store.snapshot();
            reconfigure_error =
                match tokio::task::spawn_blocking(move || controller.reconfigure(snapshot)).await {
                    Ok(Ok(())) => None,
                    Ok(Err(error)) if error.code == "translation_not_running" => None,
                    Ok(Err(error)) => Some(ProblemDetails::new(error.status, error.code)),
                    Err(_) => Some(ProblemDetails::new(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "translation_controller_failed",
                    )),
                };
        } else {
            reconfigure_error = Some(ProblemDetails::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "translation_controller_unavailable",
            ));
        }
    }
    let reset_speaker_loopback =
        was_speaker_active && !state.store.snapshot().speaker_translation_active();
    sync_effective_audio_mix(
        state.manual_routes,
        state.audio_mix,
        state.store.clone(),
        reset_speaker_loopback,
    )
    .await;
    if let Some(problem) = reconfigure_error {
        return problem.into_response();
    }
    Json(state.store.snapshot()).into_response()
}

async fn patch_audio_mix(
    State(state): State<ApiState>,
    Json(patch): Json<AudioMixPatch>,
) -> axum::response::Response {
    if let Err(error) = state.store.set_audio_mix(patch) {
        return mutation_error_response(error);
    }
    let manual_routes = state.manual_routes;
    let audio_mix = state.audio_mix;
    if manual_routes.is_some() || audio_mix.is_some() {
        let store = state.store.clone();
        match tokio::task::spawn_blocking(move || {
            if let Some(manual_routes) = manual_routes {
                manual_routes.refresh_original_loopbacks(&store);
            }
            if let Some(audio_mix) = audio_mix {
                let effective = store.snapshot().effective_audio_mix();
                audio_mix.apply(effective)?;
            }
            Ok::<(), ControlFailure>(())
        })
        .await
        {
            Ok(Ok(())) => {}
            Ok(Err(error)) => {
                return ProblemDetails::new(error.status, error.code).into_response();
            }
            Err(_) => {
                return ProblemDetails::new(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "audio_mix_controller_failed",
                )
                .into_response();
            }
        }
    }
    Json(state.store.snapshot()).into_response()
}

async fn patch_video(
    State(state): State<ApiState>,
    Json(patch): Json<VideoPatch>,
) -> axum::response::Response {
    if state.video.is_none()
        && (patch.camera_enabled == Some(true)
            || patch.lipsync_enabled == Some(true)
            || patch.monitor_enabled == Some(true))
    {
        return ProblemDetails::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "video_controller_unavailable",
        )
        .into_response();
    }
    let _guard = state.video_op.lock().await;
    let snapshot = match state.store.patch_video(patch) {
        Ok(snapshot) => snapshot,
        Err(error) => return mutation_error_response(error),
    };
    if let Some(controller) = state.video {
        let video_state = snapshot.video.clone();
        match tokio::task::spawn_blocking(move || controller.reconcile(video_state)).await {
            Ok(Ok(())) => {}
            Ok(Err(error)) => return ProblemDetails::new(error.status, error.code).into_response(),
            Err(_) => {
                return ProblemDetails::new(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "video_controller_failed",
                )
                .into_response();
            }
        }
    }
    Json(state.store.snapshot()).into_response()
}

async fn record_voice_clone_reference(
    State(state): State<ApiState>,
    _body: axum::body::Bytes,
) -> axum::response::Response {
    let Some(controller) = state.voice_clone else {
        return ProblemDetails::new(StatusCode::SERVICE_UNAVAILABLE, "voice_clone_unavailable")
            .into_response();
    };
    match tokio::task::spawn_blocking(move || controller.record()).await {
        Ok(Ok(())) => Json(state.store.snapshot()).into_response(),
        Ok(Err(error)) => ProblemDetails::new(error.status, error.code).into_response(),
        Err(_) => ProblemDetails::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "voice_clone_controller_failed",
        )
        .into_response(),
    }
}

async fn upload_voice_clone_reference(
    State(state): State<ApiState>,
    Json(upload): Json<VoiceCloneReferenceUpload>,
) -> axum::response::Response {
    let Some(controller) = state.voice_clone else {
        return ProblemDetails::new(StatusCode::SERVICE_UNAVAILABLE, "voice_clone_unavailable")
            .into_response();
    };
    match tokio::task::spawn_blocking(move || {
        controller.upload(&upload.wav_base64, upload.ref_text.as_deref())
    })
    .await
    {
        Ok(Ok(())) => Json(state.store.snapshot()).into_response(),
        Ok(Err(error)) => ProblemDetails::new(error.status, error.code).into_response(),
        Err(_) => ProblemDetails::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "voice_clone_controller_failed",
        )
        .into_response(),
    }
}

async fn delete_voice_clone_reference(
    State(state): State<ApiState>,
    _body: axum::body::Bytes,
) -> axum::response::Response {
    let Some(controller) = state.voice_clone else {
        return ProblemDetails::new(StatusCode::SERVICE_UNAVAILABLE, "voice_clone_unavailable")
            .into_response();
    };
    match tokio::task::spawn_blocking(move || controller.delete()).await {
        Ok(Ok(())) => Json(state.store.snapshot()).into_response(),
        Ok(Err(error)) => ProblemDetails::new(error.status, error.code).into_response(),
        Err(_) => ProblemDetails::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "voice_clone_controller_failed",
        )
        .into_response(),
    }
}

async fn video_sources(State(state): State<ApiState>) -> axum::response::Response {
    if let Some(controller) = state.video {
        match tokio::task::spawn_blocking(move || controller.list_sources()).await {
            Ok(Ok(sources)) => Json(sources).into_response(),
            Ok(Err(error)) => ProblemDetails::new(error.status, error.code).into_response(),
            Err(_) => {
                ProblemDetails::new(StatusCode::INTERNAL_SERVER_ERROR, "video_sources_failed")
                    .into_response()
            }
        }
    } else {
        let sources = tokio::task::spawn_blocking(discover_video_sources)
            .await
            .unwrap_or_default();
        Json(sources).into_response()
    }
}

async fn reconcile_video_state(
    controller: Arc<dyn VideoController>,
    video_state: VideoState,
) -> Result<(), axum::response::Response> {
    match tokio::task::spawn_blocking(move || controller.reconcile(video_state)).await {
        Ok(Ok(())) => Ok(()),
        Ok(Err(error)) => Err(ProblemDetails::new(error.status, error.code).into_response()),
        Err(_) => Err(ProblemDetails::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "video_controller_failed",
        )
        .into_response()),
    }
}

async fn reconcile_current_video(
    state: &ApiState,
    controller: Arc<dyn VideoController>,
) -> Result<(), axum::response::Response> {
    let _guard = state.video_op.lock().await;
    let video_state = state.store.snapshot().video;
    reconcile_video_state(controller, video_state).await
}

async fn pick_monitor_region(State(state): State<ApiState>) -> axum::response::Response {
    let Some(controller) = state.video.clone() else {
        return ProblemDetails::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "video_controller_unavailable",
        )
        .into_response();
    };
    let Ok(_picker_guard) = state.video_picker_op.try_lock() else {
        return ProblemDetails::new(StatusCode::CONFLICT, "video_picker_busy").into_response();
    };
    let pick_ctrl = Arc::clone(&controller);
    let selected = match tokio::task::spawn_blocking(move || pick_ctrl.pick_monitor_region()).await
    {
        Ok(Ok(source)) => source,
        Ok(Err(error)) => {
            let _ = reconcile_current_video(&state, controller).await;
            return ProblemDetails::new(error.status, error.code).into_response();
        }
        Err(_) => {
            let _ = reconcile_current_video(&state, controller).await;
            return ProblemDetails::new(StatusCode::INTERNAL_SERVER_ERROR, "video_picker_failed")
                .into_response();
        }
    };
    if let Some(source) = selected {
        let _guard = state.video_op.lock().await;
        let snapshot = match state.store.patch_video(VideoPatch {
            monitor_source: Some(Some(source)),
            ..Default::default()
        }) {
            Ok(snapshot) => snapshot,
            Err(error) => {
                drop(_guard);
                let _ = reconcile_current_video(&state, controller).await;
                return mutation_error_response(error);
            }
        };
        if let Err(response) = reconcile_video_state(controller, snapshot.video).await {
            return response;
        }
    } else if let Err(response) = reconcile_current_video(&state, controller).await {
        return response;
    }
    Json(state.store.snapshot()).into_response()
}

async fn manual_route_override(
    State(state): State<ApiState>,
    Json(patch): Json<ManualRoutePatch>,
) -> axum::response::Response {
    let Some(controller) = state.manual_routes.clone() else {
        return ProblemDetails::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "routing_controller_unavailable",
        )
        .into_response();
    };
    let result = tokio::task::spawn_blocking(move || controller.reconcile(patch.stream_id)).await;
    match result {
        Ok(Ok(routes)) => {
            state.store.set_routes(routes);
            sync_effective_audio_mix(
                state.manual_routes,
                state.audio_mix,
                state.store.clone(),
                false,
            )
            .await;
            Json(state.store.snapshot()).into_response()
        }
        Ok(Err(error)) => {
            tracing::warn!(event = "manual_route_failed", code = ?error.code);
            ProblemDetails::new(StatusCode::CONFLICT, "manual_route_failed").into_response()
        }
        Err(_) => ProblemDetails::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "routing_controller_failed",
        )
        .into_response(),
    }
}

async fn start_round_trip_self_test(State(state): State<ApiState>) -> axum::response::Response {
    let Some(controller) = state.round_trip else {
        return ProblemDetails::new(StatusCode::SERVICE_UNAVAILABLE, "self_test_unavailable")
            .into_response();
    };
    match tokio::task::spawn_blocking(move || controller.start()).await {
        Ok(Ok(self_test)) => {
            state.store.set_self_test(self_test);
            Json(state.store.snapshot().self_test).into_response()
        }
        Ok(Err(error)) => ProblemDetails::new(error.status, error.code).into_response(),
        Err(_) => ProblemDetails::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "self_test_controller_failed",
        )
        .into_response(),
    }
}

async fn stop_round_trip_self_test(State(state): State<ApiState>) -> axum::response::Response {
    let Some(controller) = state.round_trip else {
        return ProblemDetails::new(StatusCode::SERVICE_UNAVAILABLE, "self_test_unavailable")
            .into_response();
    };
    match tokio::task::spawn_blocking(move || controller.stop()).await {
        Ok(Ok(mut self_test)) => {
            self_test.status.debug_text = None;
            state.store.set_self_test(self_test);
            Json(state.store.snapshot().self_test).into_response()
        }
        Ok(Err(error)) => ProblemDetails::new(error.status, error.code).into_response(),
        Err(_) => ProblemDetails::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "self_test_controller_failed",
        )
        .into_response(),
    }
}

async fn round_trip_self_test_status(State(state): State<ApiState>) -> Json<Value> {
    Json(json!(state.store.snapshot().self_test))
}

async fn not_found() -> ProblemDetails {
    ProblemDetails::new(StatusCode::NOT_FOUND, "not_found")
}

struct EventStreamState {
    receiver: broadcast::Receiver<RuntimeEvent>,
    store: RuntimeStore,
    pending_snapshot: bool,
    initial_snapshot: bool,
    _permit: OwnedSemaphorePermit,
}

async fn events(State(state): State<ApiState>) -> axum::response::Response {
    let permit = match Arc::clone(&state.sse_permits).try_acquire_owned() {
        Ok(permit) => permit,
        Err(_) => {
            return ProblemDetails::new(StatusCode::TOO_MANY_REQUESTS, "sse_subscriber_limit")
                .into_response();
        }
    };
    let Some(receiver) = state.store.subscribe() else {
        return ProblemDetails::new(StatusCode::SERVICE_UNAVAILABLE, "event_stream_unavailable")
            .into_response();
    };
    let event_state = EventStreamState {
        receiver,
        store: state.store,
        pending_snapshot: false,
        initial_snapshot: true,
        _permit: permit,
    };
    let stream = stream::unfold(event_state, |mut state| async move {
        if state.initial_snapshot || state.pending_snapshot {
            state.initial_snapshot = false;
            state.pending_snapshot = false;
            return Some((Ok::<_, Infallible>(snapshot_event(&state.store)), state));
        }
        match state.receiver.recv().await {
            Ok(RuntimeEvent::SnapshotChanged) => Some((Ok(snapshot_event(&state.store)), state)),
            Err(broadcast::error::RecvError::Lagged(_)) => {
                state.pending_snapshot = true;
                Some((
                    Ok(Event::default()
                        .event("resync_required")
                        .data(r#"{"reason":"lagged"}"#)),
                    state,
                ))
            }
            Err(broadcast::error::RecvError::Closed) => None,
        }
    });
    Sse::new(stream)
        .keep_alive(KeepAlive::new().interval(state.keepalive).text(""))
        .into_response()
}

fn snapshot_event(store: &RuntimeStore) -> Event {
    let data = serde_json::to_string(&store.snapshot()).unwrap_or_else(|_| "{}".to_owned());
    Event::default().event("snapshot").data(data)
}
