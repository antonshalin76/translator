use std::convert::Infallible;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
};
use std::time::Duration;

use axum::body::Body;
use axum::http::{Method, Request, StatusCode, header};
use bytes::Bytes;
use futures_util::stream;
use http_body_util::BodyExt;
use serde_json::Value;
use tower::ServiceExt;
use translator_audio::{
    AudioGraphState, GraphHealth, RouteResolution, RoutingSafeError, RoutingState,
};
use translator_daemon::{
    ApiControllers, ApiLimits, AudioMixController, AudioMixState, ControlFailure, ControlToken,
    DebugCaptureLimits, DebugCaptureStore, DebugTextEvent, ManualRouteController,
    MonitorSourceOption, RoundTripController, RoundTripDebugText, RoundTripSelfTestState,
    RoundTripStatus, RuntimeSnapshot, RuntimeStore, TranslationController, VideoCameraOption,
    VideoController, VideoSourcesSnapshot, VideoState, build_router, build_router_with_controllers,
    build_router_with_manual_routes, validate_listen_address,
};

const TOKEN: &str = "4242424242424242424242424242424242424242424242424242424242424242";

struct FakeManualRoutes {
    selected_stream: AtomicUsize,
}

impl ManualRouteController for FakeManualRoutes {
    fn reconcile(&self, stream_id: u32) -> Result<RoutingState, RoutingSafeError> {
        self.selected_stream
            .store(stream_id as usize, Ordering::SeqCst);
        Ok(RoutingState {
            candidates: Vec::new(),
            source_outputs: Vec::new(),
            conflicting_stream_ids: Vec::new(),
            active_route: None,
            resolution: RouteResolution::NoCandidate,
        })
    }
}

struct RefreshingManualRoutes {
    refreshes: AtomicUsize,
    running_at_refresh: AtomicUsize,
}

impl ManualRouteController for RefreshingManualRoutes {
    fn reconcile(&self, _stream_id: u32) -> Result<RoutingState, RoutingSafeError> {
        Ok(RoutingState {
            candidates: Vec::new(),
            source_outputs: Vec::new(),
            conflicting_stream_ids: Vec::new(),
            active_route: None,
            resolution: RouteResolution::NoCandidate,
        })
    }

    fn refresh_audio_state(&self, store: &RuntimeStore) {
        let running = usize::from(store.snapshot().translation_running);
        self.refreshes.fetch_add(1, Ordering::SeqCst);
        self.running_at_refresh.store(running, Ordering::SeqCst);
        store.set_audio_graph(AudioGraphState {
            health: GraphHealth::Ready,
            endpoints: Vec::new(),
            owned_module_ids: Vec::new(),
            safe_error: None,
        });
    }
}

struct FakeTranslationController {
    store: RuntimeStore,
    starts: AtomicUsize,
    stops: AtomicUsize,
    snapshots: Mutex<Vec<RuntimeSnapshot>>,
}

impl FakeTranslationController {
    fn new(store: RuntimeStore) -> Self {
        Self {
            store,
            starts: AtomicUsize::new(0),
            stops: AtomicUsize::new(0),
            snapshots: Mutex::new(Vec::new()),
        }
    }
}

impl TranslationController for FakeTranslationController {
    fn start(&self, snapshot: RuntimeSnapshot) -> Result<(), ControlFailure> {
        self.starts.fetch_add(1, Ordering::SeqCst);
        self.snapshots.lock().unwrap().push(snapshot);
        self.store.set_translation_running(true);
        Ok(())
    }

    fn stop(&self) -> Result<(), ControlFailure> {
        self.stops.fetch_add(1, Ordering::SeqCst);
        self.store.set_translation_running(false);
        Ok(())
    }

    fn is_running(&self) -> bool {
        self.store.snapshot().translation_running
    }
}

struct RejectingTranslationController;

impl TranslationController for RejectingTranslationController {
    fn start(&self, _snapshot: RuntimeSnapshot) -> Result<(), ControlFailure> {
        Err(ControlFailure {
            status: StatusCode::SERVICE_UNAVAILABLE,
            code: "provider_unavailable",
        })
    }

    fn stop(&self) -> Result<(), ControlFailure> {
        Err(ControlFailure {
            status: StatusCode::SERVICE_UNAVAILABLE,
            code: "pipeline_stop_failed",
        })
    }
}

struct LeakyRoundTripController {
    marker: &'static str,
}

impl RoundTripController for LeakyRoundTripController {
    fn start(&self) -> Result<RoundTripSelfTestState, ControlFailure> {
        Ok(self.state())
    }

    fn stop(&self) -> Result<RoundTripSelfTestState, ControlFailure> {
        Ok(self.state())
    }
}

impl LeakyRoundTripController {
    fn state(&self) -> RoundTripSelfTestState {
        RoundTripSelfTestState {
            availability: "available",
            preconditions: None,
            status: RoundTripStatus {
                debug_text: Some(RoundTripDebugText {
                    transcript: self.marker.to_owned(),
                    translation: self.marker.to_owned(),
                }),
                ..RoundTripStatus::default()
            },
        }
    }
}

fn app() -> axum::Router {
    app_with(RuntimeStore::default(), ApiLimits::default())
}

fn app_with(store: RuntimeStore, limits: ApiLimits) -> axum::Router {
    build_router(store, ControlToken::parse(TOKEN).unwrap(), limits)
}

fn request(method: Method, uri: &str, token: Option<&str>, body: Body) -> Request<Body> {
    let mut builder = Request::builder().method(method).uri(uri);
    if let Some(token) = token {
        builder = builder.header(header::AUTHORIZATION, format!("Bearer {token}"));
    }
    builder
        .header(header::CONTENT_TYPE, "application/json")
        .body(body)
        .unwrap()
}

async fn json_body(response: axum::response::Response) -> Value {
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    serde_json::from_slice(&bytes).unwrap()
}

async fn assert_problem(
    response: axum::response::Response,
    status: StatusCode,
    title: &str,
    code: &str,
) -> Value {
    assert_eq!(response.status(), status);
    assert_eq!(
        response.headers()[header::CONTENT_TYPE],
        "application/problem+json"
    );
    let body = json_body(response).await;
    assert_eq!(body["type"], format!("urn:translator:error:{code}"));
    assert_eq!(body["title"], title);
    assert_eq!(body["status"], status.as_u16());
    assert_eq!(body["code"], code);
    body
}

struct SseReader {
    body: Body,
    buffered: Vec<u8>,
}

impl SseReader {
    fn new(body: Body) -> Self {
        Self {
            body,
            buffered: Vec::new(),
        }
    }

    async fn next_record(&mut self) -> Option<String> {
        loop {
            if let Some(end) = self
                .buffered
                .windows(2)
                .position(|window| window == b"\n\n")
            {
                let record = self.buffered.drain(..end + 2).collect::<Vec<_>>();
                return Some(String::from_utf8(record).unwrap());
            }
            let frame = tokio::time::timeout(Duration::from_secs(2), self.body.frame())
                .await
                .expect("SSE record timed out")?
                .unwrap();
            self.buffered.extend_from_slice(&frame.into_data().unwrap());
        }
    }
}

#[tokio::test]
async fn invalid_bearer_is_rejected_before_body_limit_or_json_parsing() {
    let body_polls = Arc::new(AtomicUsize::new(0));
    let observed_polls = Arc::clone(&body_polls);
    let unreadable_body = Body::from_stream(stream::poll_fn(move |_| {
        observed_polls.fetch_add(1, Ordering::SeqCst);
        panic!("unauthorized request body must not be polled");
        #[allow(unreachable_code)]
        std::task::Poll::Ready(Some(Ok::<Bytes, Infallible>(Bytes::new())))
    }));

    let response = app()
        .oneshot(request(
            Method::PATCH,
            "/v1/debug-text",
            Some("wrong-token"),
            unreadable_body,
        ))
        .await
        .unwrap();

    assert_problem(
        response,
        StatusCode::UNAUTHORIZED,
        "Unauthorized",
        "invalid_bearer",
    )
    .await;
    assert_eq!(body_polls.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn authorized_control_body_is_limited_to_64_kib() {
    let response = app()
        .oneshot(request(
            Method::PATCH,
            "/v1/debug-text",
            Some(TOKEN),
            Body::from(vec![b'x'; 65_537]),
        ))
        .await
        .unwrap();

    assert_problem(
        response,
        StatusCode::PAYLOAD_TOO_LARGE,
        "Payload Too Large",
        "body_too_large",
    )
    .await;
}

#[tokio::test]
async fn malformed_authorized_json_uses_privacy_safe_problem_details() {
    let marker = "private-json-marker";
    let response = app()
        .oneshot(request(
            Method::PATCH,
            "/v1/debug-text",
            Some(TOKEN),
            Body::from(format!("{{\"enabled\":{marker}}}")),
        ))
        .await
        .unwrap();

    let body = assert_problem(
        response,
        StatusCode::BAD_REQUEST,
        "Bad Request",
        "invalid_json",
    )
    .await;
    assert!(!body.to_string().contains(marker));
}

#[tokio::test]
async fn missing_bearer_cannot_read_status() {
    let response = app()
        .oneshot(request(Method::GET, "/v1/status", None, Body::empty()))
        .await
        .unwrap();

    assert_problem(
        response,
        StatusCode::UNAUTHORIZED,
        "Unauthorized",
        "invalid_bearer",
    )
    .await;
}

#[tokio::test]
async fn valid_bearer_reads_privacy_safe_status() {
    let response = app()
        .oneshot(request(
            Method::GET,
            "/v1/status",
            Some(TOKEN),
            Body::empty(),
        ))
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::OK);
    let body = json_body(response).await;
    assert_eq!(body["translation_running"], false);
    assert_eq!(body["debug_text_enabled"], false);
    assert_eq!(body["debug_capture_enabled"], false);
    assert_eq!(body["provider_id"], "gemini");
    assert_eq!(body["voice_clone_available"], false);
    assert_eq!(body["audio_leaves_machine"], true);
    assert_eq!(body["model_id"], translator_core::DEFAULT_GEMINI_MODEL_ID);
    assert_eq!(body["directions"][0]["direction_id"], "microphone");
    assert_eq!(body["directions"][0]["target_language"], "en");
    assert_eq!(body["directions"][0]["echo_target_language"], false);
    assert_eq!(body["directions"][0]["enabled"], false);
    assert_eq!(body["directions"][0]["voice_clone_enabled"], false);
    assert_eq!(
        body["directions"][0]["voice_clone_tts_model"],
        translator_core::DEFAULT_VOICE_CLONE_TTS_MODEL
    );
    assert_eq!(body["directions"][1]["direction_id"], "speaker");
    assert_eq!(body["directions"][1]["target_language"], "ru");
    assert_eq!(body["directions"][1]["echo_target_language"], false);
    assert_eq!(body["directions"][1]["enabled"], true);
    assert_eq!(body["directions"][1]["voice_clone_enabled"], false);
    assert!(body.get("latency_policy").is_none());
    assert_eq!(body["audio_mix"]["microphone_original_percent"], 0);
    assert_eq!(body["audio_mix"]["microphone_translation_percent"], 100);
    assert_eq!(body["audio_mix"]["speaker_original_percent"], 70);
    assert_eq!(body["audio_mix"]["speaker_translation_percent"], 90);
    assert!(body.get("latest_debug_text").is_none());
    assert!(body.get("control_token").is_none());
}

#[tokio::test]
async fn debug_text_endpoint_isolates_live_text_from_status_and_events() {
    let store = RuntimeStore::default();
    let router = build_router(
        store.clone(),
        ControlToken::parse(TOKEN).unwrap(),
        ApiLimits::default(),
    );

    store.set_debug_text_enabled(true);
    assert!(store.record_live_debug_text(
        translator_core::AudioDirection::Microphone,
        Some(("raw-mic".to_owned(), true)),
        Some(("translated-mic".to_owned(), true)),
    ));

    let status_res = router
        .clone()
        .oneshot(request(
            Method::GET,
            "/v1/status",
            Some(TOKEN),
            Body::empty(),
        ))
        .await
        .unwrap();
    let status_body = json_body(status_res).await;
    assert!(!status_body.to_string().contains("raw-mic"));
    assert!(!status_body.to_string().contains("translated-mic"));

    let debug_res = router
        .clone()
        .oneshot(request(
            Method::GET,
            "/v1/debug-text",
            Some(TOKEN),
            Body::empty(),
        ))
        .await
        .unwrap();
    assert_eq!(debug_res.status(), StatusCode::OK);
    let debug_body = json_body(debug_res).await;
    assert_eq!(debug_body["enabled"], true);
    assert_eq!(debug_body["events"][0]["transcript"], "raw-mic");
    assert_eq!(debug_body["events"][0]["translation"], "translated-mic");

    store.set_debug_text_enabled(false);
    let disabled_res = router
        .oneshot(request(
            Method::GET,
            "/v1/debug-text",
            Some(TOKEN),
            Body::empty(),
        ))
        .await
        .unwrap();
    let disabled_body = json_body(disabled_res).await;
    assert_eq!(disabled_body["enabled"], false);
    assert_eq!(disabled_body["events"], serde_json::json!([]));
}

#[tokio::test]
async fn graph_and_route_reads_report_typed_unavailable_state() {
    let router = app();
    let graph = router
        .clone()
        .oneshot(request(
            Method::GET,
            "/v1/audio-graph",
            Some(TOKEN),
            Body::empty(),
        ))
        .await
        .unwrap();
    let graph = json_body(graph).await;
    assert_eq!(graph["available"], false);
    assert!(graph["value"].is_null());

    let routes = router
        .clone()
        .oneshot(request(
            Method::GET,
            "/v1/routes",
            Some(TOKEN),
            Body::empty(),
        ))
        .await
        .unwrap();
    let routes = json_body(routes).await;
    assert_eq!(routes["available"], false);
    assert!(routes["value"].is_null());

    let candidates = router
        .oneshot(request(
            Method::GET,
            "/v1/routes/candidates",
            Some(TOKEN),
            Body::empty(),
        ))
        .await
        .unwrap();
    assert_eq!(json_body(candidates).await, serde_json::json!([]));
}

#[tokio::test]
async fn audio_graph_is_available_only_when_health_is_ready() {
    for (health, expected) in [
        (GraphHealth::Ready, true),
        (GraphHealth::Degraded, false),
        (GraphHealth::Error, false),
    ] {
        let store = RuntimeStore::default();
        store.set_audio_graph(AudioGraphState {
            health,
            endpoints: Vec::new(),
            owned_module_ids: Vec::new(),
            safe_error: None,
        });
        let response = app_with(store, ApiLimits::default())
            .oneshot(request(
                Method::GET,
                "/v1/audio-graph",
                Some(TOKEN),
                Body::empty(),
            ))
            .await
            .unwrap();
        assert_eq!(json_body(response).await["available"], expected);
    }
}

#[tokio::test]
async fn self_test_controller_text_obeys_global_debug_text_lifecycle() {
    let marker = "private-controller-round-trip-marker";
    let store = RuntimeStore::default();
    let router = build_router_with_controllers(
        store.clone(),
        ControlToken::parse(TOKEN).unwrap(),
        ApiLimits::default(),
        ApiControllers {
            round_trip: Some(Arc::new(LeakyRoundTripController { marker })),
            ..ApiControllers::default()
        },
    );

    let hidden_start = router
        .clone()
        .oneshot(request(
            Method::POST,
            "/v1/self-test/round-trip/start",
            Some(TOKEN),
            Body::from("{}"),
        ))
        .await
        .unwrap();
    assert_eq!(hidden_start.status(), StatusCode::OK);
    assert!(!json_body(hidden_start).await.to_string().contains(marker));
    assert!(
        !serde_json::to_string(&store.snapshot())
            .unwrap()
            .contains(marker)
    );

    store.set_debug_text_enabled(true);
    let visible_start = router
        .clone()
        .oneshot(request(
            Method::POST,
            "/v1/self-test/round-trip/start",
            Some(TOKEN),
            Body::from("{}"),
        ))
        .await
        .unwrap();
    assert_eq!(visible_start.status(), StatusCode::OK);
    assert!(json_body(visible_start).await.to_string().contains(marker));

    let stopped = router
        .clone()
        .oneshot(request(
            Method::POST,
            "/v1/self-test/round-trip/stop",
            Some(TOKEN),
            Body::from("{}"),
        ))
        .await
        .unwrap();
    assert_eq!(stopped.status(), StatusCode::OK);
    assert!(!json_body(stopped).await.to_string().contains(marker));

    let stopped_status = router
        .clone()
        .oneshot(request(
            Method::GET,
            "/v1/self-test/round-trip",
            Some(TOKEN),
            Body::empty(),
        ))
        .await
        .unwrap();
    assert_eq!(stopped_status.status(), StatusCode::OK);
    assert!(!json_body(stopped_status).await.to_string().contains(marker));

    let visible_start = router
        .clone()
        .oneshot(request(
            Method::POST,
            "/v1/self-test/round-trip/start",
            Some(TOKEN),
            Body::from("{}"),
        ))
        .await
        .unwrap();
    assert!(json_body(visible_start).await.to_string().contains(marker));

    store.set_debug_text_enabled(false);
    store.set_debug_text_enabled(true);
    let after_reenable = router
        .oneshot(request(
            Method::GET,
            "/v1/self-test/round-trip",
            Some(TOKEN),
            Body::empty(),
        ))
        .await
        .unwrap();
    assert_eq!(after_reenable.status(), StatusCode::OK);
    assert!(!json_body(after_reenable).await.to_string().contains(marker));
}

#[tokio::test]
async fn typed_control_patches_and_removed_legacy_routes_behave_correctly() {
    let router = app();
    let direction = router
        .clone()
        .oneshot(request(
            Method::PATCH,
            "/v1/directions",
            Some(TOKEN),
            Body::from(
                r#"{"direction_id":"microphone","target_language":"de","echo_target_language":true}"#,
            ),
        ))
        .await
        .unwrap();
    let direction = json_body(direction).await;
    assert_eq!(direction["directions"][0]["target_language"], "de");
    assert_eq!(direction["directions"][0]["echo_target_language"], true);
    assert_eq!(direction["directions"][0]["enabled"], false);
    assert_eq!(direction["directions"][1]["target_language"], "ru");

    let disabled = router
        .clone()
        .oneshot(request(
            Method::PATCH,
            "/v1/directions",
            Some(TOKEN),
            Body::from(r#"{"direction_id":"speaker","enabled":false}"#),
        ))
        .await
        .unwrap();
    let disabled = json_body(disabled).await;
    assert_eq!(disabled["directions"][0]["enabled"], false);
    assert_eq!(disabled["directions"][0]["target_language"], "de");
    assert_eq!(disabled["directions"][1]["enabled"], false);
    assert_eq!(disabled["directions"][1]["target_language"], "ru");

    for removed_route in ["/v1/provider", "/v1/latency-policy", "/v1/voice-profiles"] {
        let response = router
            .clone()
            .oneshot(request(
                Method::PATCH,
                removed_route,
                Some(TOKEN),
                Body::from("{}"),
            ))
            .await
            .unwrap();
        assert_problem(response, StatusCode::NOT_FOUND, "Not Found", "not_found").await;
    }

    let audio_mix = router
        .oneshot(request(
            Method::PATCH,
            "/v1/audio-mix",
            Some(TOKEN),
            Body::from(r#"{"speaker_original_percent":55,"microphone_translation_percent":72}"#),
        ))
        .await
        .unwrap();
    let audio_mix = json_body(audio_mix).await;
    assert_eq!(audio_mix["audio_mix"]["speaker_original_percent"], 55);
    assert_eq!(audio_mix["audio_mix"]["microphone_translation_percent"], 72);
    assert_eq!(audio_mix["audio_mix"]["microphone_original_percent"], 0);
    assert_eq!(audio_mix["audio_mix"]["speaker_translation_percent"], 90);
}

#[tokio::test]
async fn invalid_target_language_is_typed_problem_details() {
    for bad in ["", "russian", "123", "en_US", "en-us"] {
        let body = format!(r#"{{"direction_id":"microphone","target_language":"{bad}"}}"#);
        let invalid = app()
            .oneshot(request(
                Method::PATCH,
                "/v1/directions",
                Some(TOKEN),
                Body::from(body),
            ))
            .await
            .unwrap();
        assert_problem(
            invalid,
            StatusCode::BAD_REQUEST,
            "Bad Request",
            "invalid_target_language",
        )
        .await;
    }
}

#[tokio::test]
async fn voice_clone_direction_patch_validates_availability_direction_and_tts_model() {
    let store = RuntimeStore::default();
    let router = app_with(store.clone(), ApiLimits::default());

    let unavailable = router
        .clone()
        .oneshot(request(
            Method::PATCH,
            "/v1/directions",
            Some(TOKEN),
            Body::from(r#"{"direction_id":"microphone","voice_clone_enabled":true}"#),
        ))
        .await
        .unwrap();
    assert_problem(
        unavailable,
        StatusCode::SERVICE_UNAVAILABLE,
        "Service Unavailable",
        "voice_clone_unavailable",
    )
    .await;

    store.set_voice_clone_available(true);
    let after_available = store.snapshot();
    assert!(after_available.voice_clone_available);
    assert!(after_available.directions[0].voice_clone_enabled);

    let explicitly_disabled = router
        .clone()
        .oneshot(request(
            Method::PATCH,
            "/v1/directions",
            Some(TOKEN),
            Body::from(r#"{"direction_id":"microphone","voice_clone_enabled":false}"#),
        ))
        .await
        .unwrap();
    let explicitly_disabled_body = json_body(explicitly_disabled).await;
    assert_eq!(explicitly_disabled_body["voice_clone_available"], true);
    assert_eq!(
        explicitly_disabled_body["directions"][0]["voice_clone_enabled"],
        false
    );

    let speaker_rejected = router
        .clone()
        .oneshot(request(
            Method::PATCH,
            "/v1/directions",
            Some(TOKEN),
            Body::from(r#"{"direction_id":"speaker","voice_clone_enabled":true}"#),
        ))
        .await
        .unwrap();
    assert_problem(
        speaker_rejected,
        StatusCode::BAD_REQUEST,
        "Bad Request",
        "invalid_voice_clone_direction",
    )
    .await;

    let bad_model = router
        .clone()
        .oneshot(request(
            Method::PATCH,
            "/v1/directions",
            Some(TOKEN),
            Body::from(
                r#"{"direction_id":"microphone","voice_clone_tts_model":"gemini-unknown-tts"}"#,
            ),
        ))
        .await
        .unwrap();
    assert_problem(
        bad_model,
        StatusCode::BAD_REQUEST,
        "Bad Request",
        "invalid_voice_clone_tts_model",
    )
    .await;

    let enabled = router
        .clone()
        .oneshot(request(
            Method::PATCH,
            "/v1/directions",
            Some(TOKEN),
            Body::from(
                r#"{"direction_id":"microphone","voice_clone_enabled":true,"voice_clone_tts_model":"gemini-3.8-flash-tts"}"#,
            ),
        ))
        .await
        .unwrap();
    let body = json_body(enabled).await;
    assert_eq!(body["voice_clone_available"], true);
    assert_eq!(body["directions"][0]["voice_clone_enabled"], true);
    assert_eq!(
        body["directions"][0]["voice_clone_tts_model"],
        "gemini-3.8-flash-tts"
    );

    store.set_voice_clone_available(false);
    let after_clear = store.snapshot();
    assert!(!after_clear.voice_clone_available);
    assert!(!after_clear.directions[0].voice_clone_enabled);
}

#[tokio::test]
async fn audio_mix_rejects_out_of_range_and_unknown_fields() {
    let too_loud = app()
        .oneshot(request(
            Method::PATCH,
            "/v1/audio-mix",
            Some(TOKEN),
            Body::from(r#"{"speaker_translation_percent":101}"#),
        ))
        .await
        .unwrap();
    assert_problem(
        too_loud,
        StatusCode::BAD_REQUEST,
        "Bad Request",
        "invalid_audio_mix_volume",
    )
    .await;

    let unknown = app()
        .oneshot(request(
            Method::PATCH,
            "/v1/audio-mix",
            Some(TOKEN),
            Body::from(r#"{"speaker_translation_percent":80,"master_percent":80}"#),
        ))
        .await
        .unwrap();
    assert_problem(
        unknown,
        StatusCode::BAD_REQUEST,
        "Bad Request",
        "invalid_json",
    )
    .await;
}

#[tokio::test]
async fn debug_capture_enable_fails_closed_without_hardened_store() {
    let response = app()
        .oneshot(request(
            Method::PATCH,
            "/v1/debug-capture",
            Some(TOKEN),
            Body::from(r#"{"enabled":true}"#),
        ))
        .await
        .unwrap();
    assert_problem(
        response,
        StatusCode::SERVICE_UNAVAILABLE,
        "Service Unavailable",
        "debug_capture_unavailable",
    )
    .await;
}

#[tokio::test]
async fn debug_capture_api_creates_and_closes_real_exclusive_session() {
    let temp = tempfile::tempdir().unwrap();
    let store = RuntimeStore::default();
    store.configure_debug_capture(
        DebugCaptureStore::open(temp.path(), DebugCaptureLimits::new(1_000, 1_024, 0)).unwrap(),
    );
    let router = app_with(store, ApiLimits::default());

    let enabled = router
        .clone()
        .oneshot(request(
            Method::PATCH,
            "/v1/debug-capture",
            Some(TOKEN),
            Body::from(r#"{"enabled":true}"#),
        ))
        .await
        .unwrap();
    assert_eq!(json_body(enabled).await["debug_capture_enabled"], true);
    let captures = std::fs::read_dir(temp.path().join("translator/debug"))
        .unwrap()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert_eq!(captures.len(), 1);

    let disabled = router
        .oneshot(request(
            Method::PATCH,
            "/v1/debug-capture",
            Some(TOKEN),
            Body::from(r#"{"enabled":false}"#),
        ))
        .await
        .unwrap();
    assert_eq!(json_body(disabled).await["debug_capture_enabled"], false);
}

#[tokio::test]
async fn unavailable_manual_route_controller_fails_closed() {
    let response = app()
        .oneshot(request(
            Method::POST,
            "/v1/routes/manual-override",
            Some(TOKEN),
            Body::from(r#"{"stream_id":42}"#),
        ))
        .await
        .unwrap();
    assert_problem(
        response,
        StatusCode::SERVICE_UNAVAILABLE,
        "Service Unavailable",
        "routing_controller_unavailable",
    )
    .await;
}

#[tokio::test]
async fn manual_route_controller_result_is_published_to_runtime_state() {
    let controller = Arc::new(FakeManualRoutes {
        selected_stream: AtomicUsize::new(0),
    });
    let router = build_router_with_manual_routes(
        RuntimeStore::default(),
        ControlToken::parse(TOKEN).unwrap(),
        ApiLimits::default(),
        Some(controller.clone()),
    );
    let response = router
        .oneshot(request(
            Method::POST,
            "/v1/routes/manual-override",
            Some(TOKEN),
            Body::from(r#"{"stream_id":42}"#),
        ))
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        json_body(response).await["routes"]["resolution"],
        "no_candidate"
    );
    assert_eq!(controller.selected_stream.load(Ordering::SeqCst), 42);
}

#[tokio::test]
async fn fifth_sse_subscriber_is_rejected_and_disconnect_releases_permit() {
    let router = app();
    let mut responses = Vec::new();
    for _ in 0..4 {
        let response = router
            .clone()
            .oneshot(request(
                Method::GET,
                "/v1/events/stream",
                Some(TOKEN),
                Body::empty(),
            ))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response.headers()[header::CONTENT_TYPE],
            "text/event-stream"
        );
        responses.push(response);
    }

    let fifth = router
        .clone()
        .oneshot(request(
            Method::GET,
            "/v1/events/stream",
            Some(TOKEN),
            Body::empty(),
        ))
        .await
        .unwrap();
    assert_problem(
        fifth,
        StatusCode::TOO_MANY_REQUESTS,
        "Too Many Requests",
        "sse_subscriber_limit",
    )
    .await;

    responses.pop();
    tokio::task::yield_now().await;

    let replacement = router
        .oneshot(request(
            Method::GET,
            "/v1/events/stream",
            Some(TOKEN),
            Body::empty(),
        ))
        .await
        .unwrap();
    assert_eq!(replacement.status(), StatusCode::OK);
}

#[tokio::test]
async fn partially_consumed_sse_holds_permit_until_body_is_dropped() {
    let router = app();
    let mut responses = Vec::new();
    for _ in 0..4 {
        let response = router
            .clone()
            .oneshot(request(
                Method::GET,
                "/v1/events/stream",
                Some(TOKEN),
                Body::empty(),
            ))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        responses.push(response);
    }

    let mut partial = responses.pop().unwrap();
    let mut partial_reader = SseReader::new(std::mem::take(partial.body_mut()));
    let first = partial_reader.next_record().await.unwrap();
    assert!(first.contains("event: snapshot"));

    let rejected = router
        .clone()
        .oneshot(request(
            Method::GET,
            "/v1/events/stream",
            Some(TOKEN),
            Body::empty(),
        ))
        .await
        .unwrap();
    assert_problem(
        rejected,
        StatusCode::TOO_MANY_REQUESTS,
        "Too Many Requests",
        "sse_subscriber_limit",
    )
    .await;

    drop(partial_reader);
    drop(partial);
    tokio::task::yield_now().await;
    let replacement = router
        .oneshot(request(
            Method::GET,
            "/v1/events/stream",
            Some(TOKEN),
            Body::empty(),
        ))
        .await
        .unwrap();
    assert_eq!(replacement.status(), StatusCode::OK);
}

#[tokio::test]
async fn broadcast_lag_emits_resync_then_exactly_one_fresh_snapshot() {
    let store = RuntimeStore::with_event_capacity(1);
    let router = app_with(store.clone(), ApiLimits::default());
    let response = router
        .oneshot(request(
            Method::GET,
            "/v1/events/stream",
            Some(TOKEN),
            Body::empty(),
        ))
        .await
        .unwrap();
    let mut events = SseReader::new(response.into_body());
    assert!(
        events
            .next_record()
            .await
            .unwrap()
            .contains("event: snapshot")
    );

    store.publish_snapshot_changed();
    store.publish_snapshot_changed();
    store.publish_snapshot_changed();

    let resync = events.next_record().await.unwrap();
    let snapshot = events.next_record().await.unwrap();
    assert!(resync.contains("event: resync_required"));
    assert!(!resync.contains("event: snapshot"));
    assert!(snapshot.contains("event: snapshot"));
    assert_eq!(snapshot.matches("event: snapshot").count(), 1);
}

#[tokio::test]
async fn event_bus_shutdown_terminates_stream_cleanly() {
    let store = RuntimeStore::default();
    let router = app_with(store.clone(), ApiLimits::default());
    let response = router
        .clone()
        .oneshot(request(
            Method::GET,
            "/v1/events/stream",
            Some(TOKEN),
            Body::empty(),
        ))
        .await
        .unwrap();
    let mut events = SseReader::new(response.into_body());
    assert!(
        events
            .next_record()
            .await
            .unwrap()
            .contains("event: snapshot")
    );

    store.shutdown_events();
    assert!(events.next_record().await.is_none());

    let replacement = router
        .oneshot(request(
            Method::GET,
            "/v1/events/stream",
            Some(TOKEN),
            Body::empty(),
        ))
        .await
        .unwrap();
    assert_eq!(replacement.status(), StatusCode::SERVICE_UNAVAILABLE);
}

#[tokio::test(start_paused = true)]
async fn sse_keepalive_is_comment_only() {
    let limits = ApiLimits::default().with_sse_keepalive(Duration::from_millis(10));
    let response = app_with(RuntimeStore::default(), limits)
        .oneshot(request(
            Method::GET,
            "/v1/events/stream",
            Some(TOKEN),
            Body::empty(),
        ))
        .await
        .unwrap();
    let mut events = SseReader::new(response.into_body());
    assert!(
        events
            .next_record()
            .await
            .unwrap()
            .contains("event: snapshot")
    );

    tokio::time::advance(Duration::from_millis(11)).await;
    let keepalive = events.next_record().await.unwrap();
    assert!(keepalive.starts_with(':'));
    assert!(!keepalive.contains("data:"));
}

#[tokio::test]
async fn rejecting_fifth_sse_subscriber_does_not_interrupt_existing_streams() {
    let store = RuntimeStore::default();
    let router = app_with(store.clone(), ApiLimits::default());
    let mut responses = Vec::new();
    for _ in 0..4 {
        let response = router
            .clone()
            .oneshot(request(
                Method::GET,
                "/v1/events/stream",
                Some(TOKEN),
                Body::empty(),
            ))
            .await
            .unwrap();
        responses.push(response);
    }

    let fifth = router
        .clone()
        .oneshot(request(
            Method::GET,
            "/v1/events/stream",
            Some(TOKEN),
            Body::empty(),
        ))
        .await
        .unwrap();
    assert_problem(
        fifth,
        StatusCode::TOO_MANY_REQUESTS,
        "Too Many Requests",
        "sse_subscriber_limit",
    )
    .await;

    store.publish_snapshot_changed();
    for response in &mut responses {
        let mut events = SseReader::new(std::mem::take(response.body_mut()));
        assert!(
            events
                .next_record()
                .await
                .unwrap()
                .contains("event: snapshot")
        );
        assert!(
            events
                .next_record()
                .await
                .unwrap()
                .contains("event: snapshot")
        );
    }
}

#[tokio::test]
async fn self_test_start_is_typed_unavailable_until_task7_controller_exists() {
    let response = app()
        .oneshot(request(
            Method::POST,
            "/v1/self-test/round-trip/start",
            Some(TOKEN),
            Body::from("{}"),
        ))
        .await
        .unwrap();

    assert_problem(
        response,
        StatusCode::SERVICE_UNAVAILABLE,
        "Service Unavailable",
        "self_test_unavailable",
    )
    .await;
}

#[tokio::test]
async fn self_test_stop_is_typed_unavailable_until_task7_controller_exists() {
    let response = app()
        .oneshot(request(
            Method::POST,
            "/v1/self-test/round-trip/stop",
            Some(TOKEN),
            Body::from("{}"),
        ))
        .await
        .unwrap();

    assert_problem(
        response,
        StatusCode::SERVICE_UNAVAILABLE,
        "Service Unavailable",
        "self_test_unavailable",
    )
    .await;
}

#[tokio::test]
async fn translation_mutations_fail_closed_without_provider_controller() {
    for path in ["/v1/translation/start", "/v1/translation/stop"] {
        let response = app()
            .oneshot(request(Method::POST, path, Some(TOKEN), Body::from("{}")))
            .await
            .unwrap();
        assert_problem(
            response,
            StatusCode::SERVICE_UNAVAILABLE,
            "Service Unavailable",
            "translation_controller_unavailable",
        )
        .await;
    }
}

#[tokio::test]
async fn translation_controller_success_owns_running_state_and_stop_clears_debug_text() {
    let store = RuntimeStore::default();
    store.set_debug_text_enabled(true);
    store.record_debug_text(DebugTextEvent::new("private-session-marker", "translation"));
    let controller = Arc::new(FakeTranslationController::new(store.clone()));
    let router = build_router_with_controllers(
        store.clone(),
        ControlToken::parse(TOKEN).unwrap(),
        ApiLimits::default(),
        ApiControllers {
            translation: Some(controller.clone()),
            ..ApiControllers::default()
        },
    );

    let started = router
        .clone()
        .oneshot(request(
            Method::POST,
            "/v1/translation/start",
            Some(TOKEN),
            Body::from("{}"),
        ))
        .await
        .unwrap();
    assert_eq!(json_body(started).await["translation_running"], true);
    let stopped = router
        .oneshot(request(
            Method::POST,
            "/v1/translation/stop",
            Some(TOKEN),
            Body::from("{}"),
        ))
        .await
        .unwrap();
    assert_eq!(json_body(stopped).await["translation_running"], false);
    assert_eq!(store.debug_text_status().event_count, 0);
    assert_eq!(controller.starts.load(Ordering::SeqCst), 1);
    assert_eq!(controller.stops.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn start_translation_refreshes_audio_state_before_launch() {
    let store = RuntimeStore::default();
    store.set_audio_graph(AudioGraphState {
        health: GraphHealth::Degraded,
        endpoints: Vec::new(),
        owned_module_ids: Vec::new(),
        safe_error: None,
    });
    let manual_routes = Arc::new(RefreshingManualRoutes {
        refreshes: AtomicUsize::new(0),
        running_at_refresh: AtomicUsize::new(usize::MAX),
    });
    let controller = Arc::new(FakeTranslationController::new(store.clone()));
    let router = build_router_with_controllers(
        store,
        ControlToken::parse(TOKEN).unwrap(),
        ApiLimits::default(),
        ApiControllers {
            manual_routes: Some(manual_routes.clone()),
            translation: Some(controller.clone()),
            ..ApiControllers::default()
        },
    );

    let started = router
        .oneshot(request(
            Method::POST,
            "/v1/translation/start",
            Some(TOKEN),
            Body::from("{}"),
        ))
        .await
        .unwrap();

    assert_eq!(json_body(started).await["translation_running"], true);
    assert_eq!(manual_routes.refreshes.load(Ordering::SeqCst), 1);
    assert_eq!(manual_routes.running_at_refresh.load(Ordering::SeqCst), 0);
    let snapshots = controller.snapshots.lock().unwrap();
    assert_eq!(
        snapshots[0].audio_graph.as_ref().map(|state| state.health),
        Some(GraphHealth::Ready)
    );
}

#[tokio::test]
async fn stop_translation_refreshes_audio_state_after_clearing_running() {
    let store = RuntimeStore::default();
    store.set_translation_running(true);
    let manual_routes = Arc::new(RefreshingManualRoutes {
        refreshes: AtomicUsize::new(0),
        running_at_refresh: AtomicUsize::new(usize::MAX),
    });
    let controller = Arc::new(FakeTranslationController::new(store.clone()));
    let router = build_router_with_controllers(
        store,
        ControlToken::parse(TOKEN).unwrap(),
        ApiLimits::default(),
        ApiControllers {
            manual_routes: Some(manual_routes.clone()),
            translation: Some(controller.clone()),
            ..ApiControllers::default()
        },
    );

    let stopped = router
        .oneshot(request(
            Method::POST,
            "/v1/translation/stop",
            Some(TOKEN),
            Body::from("{}"),
        ))
        .await
        .unwrap();

    assert_eq!(json_body(stopped).await["translation_running"], false);
    assert_eq!(controller.stops.load(Ordering::SeqCst), 1);
    assert_eq!(manual_routes.refreshes.load(Ordering::SeqCst), 1);
    assert_eq!(manual_routes.running_at_refresh.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn direction_patch_reconfigures_active_translation_for_channel_bypass() {
    let store = RuntimeStore::default();
    let controller = Arc::new(FakeTranslationController::new(store.clone()));
    let router = build_router_with_controllers(
        store,
        ControlToken::parse(TOKEN).unwrap(),
        ApiLimits::default(),
        ApiControllers {
            translation: Some(controller.clone()),
            ..ApiControllers::default()
        },
    );

    let started = router
        .clone()
        .oneshot(request(
            Method::POST,
            "/v1/translation/start",
            Some(TOKEN),
            Body::from("{}"),
        ))
        .await
        .unwrap();
    assert_eq!(json_body(started).await["translation_running"], true);

    let disabled = router
        .oneshot(request(
            Method::PATCH,
            "/v1/directions",
            Some(TOKEN),
            Body::from(r#"{"direction_id":"speaker","enabled":false}"#),
        ))
        .await
        .unwrap();
    let disabled = json_body(disabled).await;

    assert_eq!(disabled["translation_running"], true);
    assert_eq!(disabled["directions"][1]["enabled"], false);
    assert_eq!(controller.starts.load(Ordering::SeqCst), 2);
    assert_eq!(controller.stops.load(Ordering::SeqCst), 1);
    let snapshots = controller.snapshots.lock().unwrap();
    assert_eq!(snapshots.len(), 2);
    assert!(snapshots[0].directions[1].enabled);
    assert!(!snapshots[1].directions[1].enabled);
}

#[tokio::test]
async fn target_language_patch_reconfigures_active_translation() {
    let store = RuntimeStore::default();
    let controller = Arc::new(FakeTranslationController::new(store.clone()));
    let router = build_router_with_controllers(
        store,
        ControlToken::parse(TOKEN).unwrap(),
        ApiLimits::default(),
        ApiControllers {
            translation: Some(controller.clone()),
            ..ApiControllers::default()
        },
    );

    let started = router
        .clone()
        .oneshot(request(
            Method::POST,
            "/v1/translation/start",
            Some(TOKEN),
            Body::from("{}"),
        ))
        .await
        .unwrap();
    assert_eq!(json_body(started).await["translation_running"], true);

    let patched = router
        .oneshot(request(
            Method::PATCH,
            "/v1/directions",
            Some(TOKEN),
            Body::from(r#"{"direction_id":"speaker","target_language":"ja"}"#),
        ))
        .await
        .unwrap();
    let patched = json_body(patched).await;

    assert_eq!(patched["translation_running"], true);
    assert_eq!(patched["directions"][1]["target_language"], "ja");
    assert_eq!(controller.starts.load(Ordering::SeqCst), 2);
    assert_eq!(controller.stops.load(Ordering::SeqCst), 1);
    let snapshots = controller.snapshots.lock().unwrap();
    assert_eq!(snapshots.len(), 2);
    assert_eq!(snapshots[0].directions[1].target_language.as_str(), "ru");
    assert_eq!(snapshots[1].directions[1].target_language.as_str(), "ja");
}

#[tokio::test]
async fn translation_controller_failure_never_reports_a_false_runtime_transition() {
    let store = RuntimeStore::default();
    let router = build_router_with_controllers(
        store.clone(),
        ControlToken::parse(TOKEN).unwrap(),
        ApiLimits::default(),
        ApiControllers {
            translation: Some(Arc::new(RejectingTranslationController)),
            ..ApiControllers::default()
        },
    );

    let rejected_start = router
        .clone()
        .oneshot(request(
            Method::POST,
            "/v1/translation/start",
            Some(TOKEN),
            Body::from("{}"),
        ))
        .await
        .unwrap();
    assert_problem(
        rejected_start,
        StatusCode::SERVICE_UNAVAILABLE,
        "Service Unavailable",
        "provider_unavailable",
    )
    .await;
    assert!(!store.snapshot().translation_running);

    store.set_translation_running(true);
    let rejected_stop = router
        .oneshot(request(
            Method::POST,
            "/v1/translation/stop",
            Some(TOKEN),
            Body::from("{}"),
        ))
        .await
        .unwrap();
    assert_problem(
        rejected_stop,
        StatusCode::SERVICE_UNAVAILABLE,
        "Service Unavailable",
        "pipeline_stop_failed",
    )
    .await;
    assert!(store.snapshot().translation_running);
}

#[tokio::test]
async fn authenticated_unknown_path_and_wrong_method_are_problem_details() {
    let missing = app()
        .oneshot(request(
            Method::GET,
            "/v1/not-a-route",
            Some(TOKEN),
            Body::empty(),
        ))
        .await
        .unwrap();
    assert_problem(missing, StatusCode::NOT_FOUND, "Not Found", "not_found").await;

    let wrong_method = app()
        .oneshot(request(
            Method::GET,
            "/v1/self-test/round-trip/start",
            Some(TOKEN),
            Body::empty(),
        ))
        .await
        .unwrap();
    assert_problem(
        wrong_method,
        StatusCode::METHOD_NOT_ALLOWED,
        "Method Not Allowed",
        "method_not_allowed",
    )
    .await;
}

#[test]
fn listener_accepts_only_ipv4_and_ipv6_loopback_addresses() {
    assert!(
        validate_listen_address(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 47_681)).is_ok()
    );
    assert!(
        validate_listen_address(SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 47_681))
            .is_err()
    );
    assert!(
        validate_listen_address(SocketAddr::new(
            IpAddr::V4(Ipv4Addr::new(192, 168, 1, 50)),
            47_681
        ))
        .is_err()
    );
    assert!(
        validate_listen_address(SocketAddr::new(IpAddr::V6(Ipv6Addr::LOCALHOST), 47_681)).is_ok()
    );
    assert!(
        validate_listen_address(SocketAddr::new(IpAddr::V6(Ipv6Addr::UNSPECIFIED), 47_681))
            .is_err()
    );
    assert!(
        validate_listen_address(SocketAddr::new("2001:db8::1".parse().unwrap(), 47_681)).is_err()
    );
}

#[tokio::test]
async fn start_translation_does_not_overwrite_fatal_exit_when_controller_manages_store() {
    struct StoreManagedFatalController {
        store: RuntimeStore,
    }

    impl TranslationController for StoreManagedFatalController {
        fn start(&self, _snapshot: RuntimeSnapshot) -> Result<(), ControlFailure> {
            self.store.set_translation_running(true);
            // Simulate immediate post-ack background fatal exit before API inspects store.
            self.store.set_translation_running(false);
            Ok(())
        }

        fn stop(&self) -> Result<(), ControlFailure> {
            Ok(())
        }

        fn is_running(&self) -> bool {
            // Simulate the pre-teardown window where finished has not flipped yet.
            true
        }
    }

    let store = RuntimeStore::default();
    let controller = Arc::new(StoreManagedFatalController {
        store: store.clone(),
    });
    let router = build_router_with_controllers(
        store.clone(),
        ControlToken::parse(TOKEN).unwrap(),
        ApiLimits::default(),
        ApiControllers {
            translation: Some(controller),
            ..ApiControllers::default()
        },
    );

    let response = router
        .oneshot(request(
            Method::POST,
            "/v1/translation/start",
            Some(TOKEN),
            Body::from("{}"),
        ))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = json_body(response).await;
    assert_eq!(body["translation_running"], false);
    assert!(!store.snapshot().translation_running);
}

#[tokio::test]
async fn concurrent_direction_patch_during_in_flight_start_converges_on_latest_direction_config() {
    struct BlockingStartController {
        store: RuntimeStore,
        start_entered: std::sync::mpsc::SyncSender<()>,
        release_start: Mutex<Option<std::sync::mpsc::Receiver<()>>>,
        history: Mutex<Vec<(&'static str, bool)>>,
    }

    impl TranslationController for BlockingStartController {
        fn start(&self, snapshot: RuntimeSnapshot) -> Result<(), ControlFailure> {
            let mic_enabled = snapshot.directions[0].enabled;
            self.history.lock().unwrap().push(("start", mic_enabled));
            let _ = self.start_entered.send(());
            if let Some(rx) = self.release_start.lock().unwrap().take() {
                let _ = rx.recv();
            }
            self.store.set_translation_running(true);
            Ok(())
        }

        fn stop(&self) -> Result<(), ControlFailure> {
            self.history.lock().unwrap().push(("stop", false));
            self.store.set_translation_running(false);
            Ok(())
        }

        fn is_running(&self) -> bool {
            self.store.snapshot().translation_running
        }

        fn reconfigure(&self, snapshot: RuntimeSnapshot) -> Result<(), ControlFailure> {
            let mic_enabled = snapshot.directions[0].enabled;
            self.history
                .lock()
                .unwrap()
                .push(("reconfigure", mic_enabled));
            self.store.set_translation_running(true);
            Ok(())
        }
    }

    let store = RuntimeStore::default();
    let (entered_tx, entered_rx) = std::sync::mpsc::sync_channel(1);
    let (release_tx, release_rx) = std::sync::mpsc::sync_channel(1);
    let controller = Arc::new(BlockingStartController {
        store: store.clone(),
        start_entered: entered_tx,
        release_start: Mutex::new(Some(release_rx)),
        history: Mutex::new(Vec::new()),
    });
    let router = build_router_with_controllers(
        store.clone(),
        ControlToken::parse(TOKEN).unwrap(),
        ApiLimits::default(),
        ApiControllers {
            translation: Some(controller.clone()),
            ..ApiControllers::default()
        },
    );

    let start_router = router.clone();
    let start_task = tokio::spawn(async move {
        start_router
            .oneshot(request(
                Method::POST,
                "/v1/translation/start",
                Some(TOKEN),
                Body::from("{}"),
            ))
            .await
            .unwrap()
    });
    tokio::task::spawn_blocking(move || entered_rx.recv().unwrap())
        .await
        .unwrap();

    let patch_router = router;
    let patch_task = tokio::spawn(async move {
        patch_router
            .oneshot(request(
                Method::PATCH,
                "/v1/directions",
                Some(TOKEN),
                Body::from(r#"{"direction_id":"microphone","enabled":true}"#),
            ))
            .await
            .unwrap()
    });
    tokio::task::yield_now().await;
    let _ = release_tx.send(());

    let (start_resp, patch_resp) = tokio::join!(start_task, patch_task);
    assert_eq!(start_resp.unwrap().status(), StatusCode::OK);
    let patch_body = json_body(patch_resp.unwrap()).await;
    assert_eq!(patch_body["directions"][0]["enabled"], true);
    assert_eq!(patch_body["translation_running"], true);
    assert_eq!(
        *controller.history.lock().unwrap(),
        vec![("start", false), ("reconfigure", true)]
    );
}

#[tokio::test]
async fn channel_toggle_and_audio_mix_apply_effective_bypass_without_mutating_sliders() {
    struct RecordingManualRoutes {
        loopback_refreshes: AtomicUsize,
    }

    impl ManualRouteController for RecordingManualRoutes {
        fn reconcile(&self, _stream_id: u32) -> Result<RoutingState, RoutingSafeError> {
            Ok(RoutingState {
                candidates: Vec::new(),
                source_outputs: Vec::new(),
                conflicting_stream_ids: Vec::new(),
                active_route: None,
                resolution: RouteResolution::NoCandidate,
            })
        }

        fn refresh_original_loopbacks(&self, _store: &RuntimeStore) {
            self.loopback_refreshes.fetch_add(1, Ordering::SeqCst);
        }
    }

    struct RecordingAudioMixController {
        applied: Mutex<Vec<AudioMixState>>,
    }

    impl AudioMixController for RecordingAudioMixController {
        fn apply(&self, volumes: AudioMixState) -> Result<(), ControlFailure> {
            self.applied.lock().unwrap().push(volumes);
            Ok(())
        }
    }

    let store = RuntimeStore::default();
    let manual_routes = Arc::new(RecordingManualRoutes {
        loopback_refreshes: AtomicUsize::new(0),
    });
    let audio_mix = Arc::new(RecordingAudioMixController {
        applied: Mutex::new(Vec::new()),
    });
    let controller = Arc::new(FakeTranslationController::new(store.clone()));
    let router = build_router_with_controllers(
        store.clone(),
        ControlToken::parse(TOKEN).unwrap(),
        ApiLimits::default(),
        ApiControllers {
            manual_routes: Some(manual_routes.clone()),
            audio_mix: Some(audio_mix.clone()),
            translation: Some(controller),
            ..ApiControllers::default()
        },
    );

    // 1. Stopped: patching sliders stores raw values while applying 100/0, 100/0.
    let pre_patch = router
        .clone()
        .oneshot(request(
            Method::PATCH,
            "/v1/audio-mix",
            Some(TOKEN),
            Body::from(r#"{"microphone_original_percent":10}"#),
        ))
        .await
        .unwrap();
    assert_eq!(pre_patch.status(), StatusCode::OK);
    let pre_body = json_body(pre_patch).await;
    assert_eq!(pre_body["audio_mix"]["microphone_original_percent"], 10);

    // Reset mic original slider back to 0 to match startup defaults before start.
    let reset_patch = router
        .clone()
        .oneshot(request(
            Method::PATCH,
            "/v1/audio-mix",
            Some(TOKEN),
            Body::from(r#"{"microphone_original_percent":0}"#),
        ))
        .await
        .unwrap();
    assert_eq!(reset_patch.status(), StatusCode::OK);

    // 2. Start with default Mic OFF (0/100) and Speaker ON (70/90).
    let started = router
        .clone()
        .oneshot(request(
            Method::POST,
            "/v1/translation/start",
            Some(TOKEN),
            Body::from("{}"),
        ))
        .await
        .unwrap();
    let started_body = json_body(started).await;
    assert_eq!(started_body["translation_running"], true);
    assert_eq!(started_body["audio_mix"]["microphone_original_percent"], 0);
    assert_eq!(
        started_body["audio_mix"]["microphone_translation_percent"],
        100
    );
    assert_eq!(started_body["audio_mix"]["speaker_original_percent"], 70);
    assert_eq!(started_body["audio_mix"]["speaker_translation_percent"], 90);

    // 3. While running with Mic OFF, drag Mic sliders to 35/80 -> UI sliders update, Mic effective stays 100/0.
    let while_mic_off = router
        .clone()
        .oneshot(request(
            Method::PATCH,
            "/v1/audio-mix",
            Some(TOKEN),
            Body::from(r#"{"microphone_original_percent":35,"microphone_translation_percent":80}"#),
        ))
        .await
        .unwrap();
    let while_mic_off_body = json_body(while_mic_off).await;
    assert_eq!(
        while_mic_off_body["audio_mix"]["microphone_original_percent"],
        35
    );
    assert_eq!(
        while_mic_off_body["audio_mix"]["microphone_translation_percent"],
        80
    );

    // 4. Enable Mic -> immediately applies stored 35/80 for Mic and 70/90 for Speaker.
    let mic_on = router
        .clone()
        .oneshot(request(
            Method::PATCH,
            "/v1/directions",
            Some(TOKEN),
            Body::from(r#"{"direction_id":"microphone","enabled":true}"#),
        ))
        .await
        .unwrap();
    let mic_on_body = json_body(mic_on).await;
    assert_eq!(mic_on_body["directions"][0]["enabled"], true);
    assert_eq!(mic_on_body["audio_mix"]["microphone_original_percent"], 35);
    assert_eq!(
        mic_on_body["audio_mix"]["microphone_translation_percent"],
        80
    );

    // 5. Disable Speaker -> immediately applies 100/0 for Speaker without changing 70/90 sliders.
    let speaker_off = router
        .clone()
        .oneshot(request(
            Method::PATCH,
            "/v1/directions",
            Some(TOKEN),
            Body::from(r#"{"direction_id":"speaker","enabled":false}"#),
        ))
        .await
        .unwrap();
    let speaker_off_body = json_body(speaker_off).await;
    assert_eq!(speaker_off_body["directions"][1]["enabled"], false);
    assert_eq!(
        speaker_off_body["audio_mix"]["speaker_original_percent"],
        70
    );
    assert_eq!(
        speaker_off_body["audio_mix"]["speaker_translation_percent"],
        90
    );

    // 6. Stop translation -> immediately restores 100/0, 100/0 without changing sliders.
    let stopped = router
        .oneshot(request(
            Method::POST,
            "/v1/translation/stop",
            Some(TOKEN),
            Body::from("{}"),
        ))
        .await
        .unwrap();
    assert_eq!(json_body(stopped).await["translation_running"], false);

    assert_eq!(manual_routes.loopback_refreshes.load(Ordering::SeqCst), 6);
    assert_eq!(
        *audio_mix.applied.lock().unwrap(),
        vec![
            AudioMixState {
                microphone_original_percent: 100,
                microphone_translation_percent: 0,
                speaker_original_percent: 100,
                speaker_translation_percent: 0,
            },
            AudioMixState {
                microphone_original_percent: 100,
                microphone_translation_percent: 0,
                speaker_original_percent: 100,
                speaker_translation_percent: 0,
            },
            AudioMixState {
                microphone_original_percent: 100,
                microphone_translation_percent: 0,
                speaker_original_percent: 70,
                speaker_translation_percent: 90,
            },
            AudioMixState {
                microphone_original_percent: 100,
                microphone_translation_percent: 0,
                speaker_original_percent: 70,
                speaker_translation_percent: 90,
            },
            AudioMixState {
                microphone_original_percent: 35,
                microphone_translation_percent: 80,
                speaker_original_percent: 70,
                speaker_translation_percent: 90,
            },
            AudioMixState {
                microphone_original_percent: 35,
                microphone_translation_percent: 80,
                speaker_original_percent: 100,
                speaker_translation_percent: 0,
            },
            AudioMixState {
                microphone_original_percent: 100,
                microphone_translation_percent: 0,
                speaker_original_percent: 100,
                speaker_translation_percent: 0,
            },
        ]
    );
}

#[tokio::test]
async fn patch_direction_reconfigure_failure_and_stop_not_running_sync_effective_audio_mix() {
    struct ReconfigureFailingController {
        store: RuntimeStore,
    }

    impl TranslationController for ReconfigureFailingController {
        fn start(&self, _snapshot: RuntimeSnapshot) -> Result<(), ControlFailure> {
            self.store.set_translation_running(true);
            Ok(())
        }

        fn stop(&self) -> Result<(), ControlFailure> {
            self.store.set_translation_running(false);
            Err(ControlFailure {
                status: StatusCode::CONFLICT,
                code: "translation_not_running",
            })
        }

        fn reconfigure(&self, _snapshot: RuntimeSnapshot) -> Result<(), ControlFailure> {
            self.store.set_translation_running(false);
            Err(ControlFailure {
                status: StatusCode::SERVICE_UNAVAILABLE,
                code: "provider_unavailable",
            })
        }
    }

    struct RecordingManualRoutes {
        loopback_refreshes: AtomicUsize,
    }

    impl ManualRouteController for RecordingManualRoutes {
        fn reconcile(&self, _stream_id: u32) -> Result<RoutingState, RoutingSafeError> {
            Ok(RoutingState {
                candidates: Vec::new(),
                source_outputs: Vec::new(),
                conflicting_stream_ids: Vec::new(),
                active_route: None,
                resolution: RouteResolution::NoCandidate,
            })
        }

        fn refresh_original_loopbacks(&self, _store: &RuntimeStore) {
            self.loopback_refreshes.fetch_add(1, Ordering::SeqCst);
        }
    }

    struct RecordingAudioMixController {
        applied: Mutex<Vec<AudioMixState>>,
    }

    impl AudioMixController for RecordingAudioMixController {
        fn apply(&self, volumes: AudioMixState) -> Result<(), ControlFailure> {
            self.applied.lock().unwrap().push(volumes);
            Ok(())
        }
    }

    let store = RuntimeStore::default();
    store.set_translation_running(true);
    let manual_routes = Arc::new(RecordingManualRoutes {
        loopback_refreshes: AtomicUsize::new(0),
    });
    let audio_mix = Arc::new(RecordingAudioMixController {
        applied: Mutex::new(Vec::new()),
    });
    let controller = Arc::new(ReconfigureFailingController {
        store: store.clone(),
    });
    let router = build_router_with_controllers(
        store.clone(),
        ControlToken::parse(TOKEN).unwrap(),
        ApiLimits::default(),
        ApiControllers {
            manual_routes: Some(manual_routes.clone()),
            audio_mix: Some(audio_mix.clone()),
            translation: Some(controller),
            ..ApiControllers::default()
        },
    );

    let patch_resp = router
        .clone()
        .oneshot(request(
            Method::PATCH,
            "/v1/directions",
            Some(TOKEN),
            Body::from(r#"{"direction_id":"microphone","enabled":true}"#),
        ))
        .await
        .unwrap();
    assert_problem(
        patch_resp,
        StatusCode::SERVICE_UNAVAILABLE,
        "Service Unavailable",
        "provider_unavailable",
    )
    .await;

    let stop_resp = router
        .oneshot(request(
            Method::POST,
            "/v1/translation/stop",
            Some(TOKEN),
            Body::from("{}"),
        ))
        .await
        .unwrap();
    assert_problem(
        stop_resp,
        StatusCode::CONFLICT,
        "Conflict",
        "translation_not_running",
    )
    .await;

    let expected_bypass = AudioMixState {
        microphone_original_percent: 100,
        microphone_translation_percent: 0,
        speaker_original_percent: 100,
        speaker_translation_percent: 0,
    };
    assert_eq!(manual_routes.loopback_refreshes.load(Ordering::SeqCst), 2);
    assert_eq!(
        *audio_mix.applied.lock().unwrap(),
        vec![expected_bypass, expected_bypass]
    );
}

struct RecordingVideoController {
    reconciled: Mutex<Vec<VideoState>>,
}

impl VideoController for RecordingVideoController {
    fn reconcile(&self, state: VideoState) -> Result<(), ControlFailure> {
        self.reconciled.lock().unwrap().push(state);
        Ok(())
    }

    fn list_sources(&self) -> Result<VideoSourcesSnapshot, ControlFailure> {
        Ok(VideoSourcesSnapshot {
            cameras: vec![VideoCameraOption {
                device: "/dev/video0".to_owned(),
                label: "Integrated Camera (/dev/video0)".to_owned(),
            }],
            monitor_sources: vec![MonitorSourceOption {
                id: "x11:0x2000003".to_owned(),
                kind: "window".to_owned(),
                label: "Zoom Meeting".to_owned(),
                width: Some(1280),
                height: Some(720),
            }],
        })
    }

    fn pick_monitor_region(&self) -> Result<Option<String>, ControlFailure> {
        Ok(Some("region:100,120,640,360".to_owned()))
    }
}

#[tokio::test]
async fn patch_video_enforces_auth_validation_coupling_and_invokes_controller() {
    let store = RuntimeStore::default();
    let video_ctrl = Arc::new(RecordingVideoController {
        reconciled: Mutex::new(Vec::new()),
    });
    let router = build_router_with_controllers(
        store,
        ControlToken::parse(TOKEN).unwrap(),
        ApiLimits::default(),
        ApiControllers {
            video: Some(video_ctrl.clone()),
            ..ApiControllers::default()
        },
    );

    // Unauthenticated request rejected
    let unauth = router
        .clone()
        .oneshot(request(
            Method::PATCH,
            "/v1/video",
            None,
            Body::from(r#"{"camera_enabled":true}"#),
        ))
        .await
        .unwrap();
    assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

    // Invalid video device path or virtual camera loopback self-reference rejected
    for bad_dev_body in [
        r#"{"camera_device":"/etc/passwd"}"#,
        r#"{"camera_device":"/dev/video42"}"#,
    ] {
        let bad_dev = router
            .clone()
            .oneshot(request(
                Method::PATCH,
                "/v1/video",
                Some(TOKEN),
                Body::from(bad_dev_body),
            ))
            .await
            .unwrap();
        assert_problem(
            bad_dev,
            StatusCode::BAD_REQUEST,
            "Bad Request",
            "invalid_video_device",
        )
        .await;
    }

    // Invalid monitor source rejected
    let bad_mon = router
        .clone()
        .oneshot(request(
            Method::PATCH,
            "/v1/video",
            Some(TOKEN),
            Body::from(r#"{"monitor_source":"not-a-source"}"#),
        ))
        .await
        .unwrap();
    assert_problem(
        bad_mon,
        StatusCode::BAD_REQUEST,
        "Bad Request",
        "invalid_monitor_source",
    )
    .await;

    // Invalid coupling (camera=false + lipsync=true) rejected
    let bad_coupling = router
        .clone()
        .oneshot(request(
            Method::PATCH,
            "/v1/video",
            Some(TOKEN),
            Body::from(r#"{"camera_enabled":false,"lipsync_enabled":true}"#),
        ))
        .await
        .unwrap();
    assert_problem(
        bad_coupling,
        StatusCode::BAD_REQUEST,
        "Bad Request",
        "invalid_video_coupling",
    )
    .await;

    // Valid lipsync=true auto-enables camera and reconciles controller
    let ok_on = router
        .clone()
        .oneshot(request(
            Method::PATCH,
            "/v1/video",
            Some(TOKEN),
            Body::from(r#"{"lipsync_enabled":true,"camera_device":"/dev/video0"}"#),
        ))
        .await
        .unwrap();
    assert_eq!(ok_on.status(), StatusCode::OK);
    let body_on: Value =
        serde_json::from_slice(&ok_on.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(body_on["video"]["camera_enabled"], Value::Bool(true));
    assert_eq!(body_on["video"]["lipsync_enabled"], Value::Bool(true));

    // Disabling camera forces lipsync off and reconciles controller again
    let ok_off = router
        .oneshot(request(
            Method::PATCH,
            "/v1/video",
            Some(TOKEN),
            Body::from(r#"{"camera_enabled":false}"#),
        ))
        .await
        .unwrap();
    assert_eq!(ok_off.status(), StatusCode::OK);
    let body_off: Value =
        serde_json::from_slice(&ok_off.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(body_off["video"]["camera_enabled"], Value::Bool(false));
    assert_eq!(body_off["video"]["lipsync_enabled"], Value::Bool(false));

    let calls = video_ctrl.reconciled.lock().unwrap();
    assert_eq!(calls.len(), 2);
    assert!(calls[0].camera_enabled && calls[0].lipsync_enabled);
    assert!(!calls[1].camera_enabled && !calls[1].lipsync_enabled);
}

#[tokio::test]
async fn video_sources_and_region_picker_endpoints_require_auth_and_update_snapshot() {
    let store = RuntimeStore::default();
    let video_ctrl = Arc::new(RecordingVideoController {
        reconciled: Mutex::new(Vec::new()),
    });
    let router = build_router_with_controllers(
        store,
        ControlToken::parse(TOKEN).unwrap(),
        ApiLimits::default(),
        ApiControllers {
            video: Some(video_ctrl.clone()),
            ..ApiControllers::default()
        },
    );

    let unauth = router
        .clone()
        .oneshot(request(
            Method::GET,
            "/v1/video/sources",
            None,
            Body::empty(),
        ))
        .await
        .unwrap();
    assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

    let sources_resp = router
        .clone()
        .oneshot(request(
            Method::GET,
            "/v1/video/sources",
            Some(TOKEN),
            Body::empty(),
        ))
        .await
        .unwrap();
    assert_eq!(sources_resp.status(), StatusCode::OK);
    let sources_json: Value =
        serde_json::from_slice(&sources_resp.into_body().collect().await.unwrap().to_bytes())
            .unwrap();
    assert_eq!(sources_json["cameras"][0]["device"], "/dev/video0");
    assert_eq!(sources_json["monitor_sources"][0]["id"], "x11:0x2000003");

    let pick_resp = router
        .oneshot(request(
            Method::POST,
            "/v1/video/pick-region",
            Some(TOKEN),
            Body::from("{}"),
        ))
        .await
        .unwrap();
    assert_eq!(pick_resp.status(), StatusCode::OK);
    let pick_json: Value =
        serde_json::from_slice(&pick_resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(
        pick_json["video"]["monitor_source"],
        "region:100,120,640,360"
    );
    assert_eq!(
        video_ctrl.reconciled.lock().unwrap()[0]
            .monitor_source
            .as_deref(),
        Some("region:100,120,640,360")
    );
}

#[tokio::test]
async fn pick_monitor_region_cancel_reconciles_existing_monitor_state() {
    struct CancelingPickerController {
        reconciled: Mutex<Vec<VideoState>>,
    }

    impl VideoController for CancelingPickerController {
        fn reconcile(&self, state: VideoState) -> Result<(), ControlFailure> {
            self.reconciled.lock().unwrap().push(state);
            Ok(())
        }

        fn pick_monitor_region(&self) -> Result<Option<String>, ControlFailure> {
            Ok(None)
        }
    }

    let store = RuntimeStore::default();
    store
        .patch_video(translator_daemon::VideoPatch {
            monitor_enabled: Some(true),
            monitor_source: Some(Some("x11:0x2000003".to_owned())),
            ..Default::default()
        })
        .unwrap();

    let controller = Arc::new(CancelingPickerController {
        reconciled: Mutex::new(Vec::new()),
    });
    let router = build_router_with_controllers(
        store.clone(),
        ControlToken::parse(TOKEN).unwrap(),
        ApiLimits::default(),
        ApiControllers {
            video: Some(controller.clone()),
            ..ApiControllers::default()
        },
    );

    let resp = router
        .oneshot(request(
            Method::POST,
            "/v1/video/pick-region",
            Some(TOKEN),
            Body::from("{}"),
        ))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let reconciled = controller.reconciled.lock().unwrap();
    assert_eq!(reconciled.len(), 1);
    assert!(reconciled[0].monitor_enabled);
    assert_eq!(
        reconciled[0].monitor_source.as_deref(),
        Some("x11:0x2000003")
    );
    assert_eq!(
        store.snapshot().video.monitor_source.as_deref(),
        Some("x11:0x2000003")
    );
}

#[tokio::test]
async fn pick_monitor_region_invalid_source_reconciles_existing_monitor_state() {
    struct InvalidSourcePickerController {
        reconciled: Mutex<Vec<VideoState>>,
    }

    impl VideoController for InvalidSourcePickerController {
        fn reconcile(&self, state: VideoState) -> Result<(), ControlFailure> {
            self.reconciled.lock().unwrap().push(state);
            Ok(())
        }

        fn pick_monitor_region(&self) -> Result<Option<String>, ControlFailure> {
            Ok(Some("not-a-valid-source".to_owned()))
        }
    }

    let store = RuntimeStore::default();
    store
        .patch_video(translator_daemon::VideoPatch {
            monitor_enabled: Some(true),
            monitor_source: Some(Some("x11:0x2000003".to_owned())),
            ..Default::default()
        })
        .unwrap();

    let controller = Arc::new(InvalidSourcePickerController {
        reconciled: Mutex::new(Vec::new()),
    });
    let router = build_router_with_controllers(
        store.clone(),
        ControlToken::parse(TOKEN).unwrap(),
        ApiLimits::default(),
        ApiControllers {
            video: Some(controller.clone()),
            ..ApiControllers::default()
        },
    );

    let resp = router
        .oneshot(request(
            Method::POST,
            "/v1/video/pick-region",
            Some(TOKEN),
            Body::from("{}"),
        ))
        .await
        .unwrap();
    assert_problem(
        resp,
        StatusCode::BAD_REQUEST,
        "Bad Request",
        "invalid_monitor_source",
    )
    .await;
    let reconciled = controller.reconciled.lock().unwrap();
    assert_eq!(reconciled.len(), 1);
    assert!(reconciled[0].monitor_enabled);
    assert_eq!(
        reconciled[0].monitor_source.as_deref(),
        Some("x11:0x2000003")
    );
    assert_eq!(
        store.snapshot().video.monitor_source.as_deref(),
        Some("x11:0x2000003")
    );
}

#[tokio::test]
async fn patch_video_does_not_block_while_monitor_region_picker_is_open() {
    struct BlockingPickerController {
        started: Arc<tokio::sync::Notify>,
        release: Arc<std::sync::Condvar>,
        gate: Arc<std::sync::Mutex<bool>>,
    }

    impl VideoController for BlockingPickerController {
        fn reconcile(&self, _state: VideoState) -> Result<(), ControlFailure> {
            Ok(())
        }

        fn pick_monitor_region(&self) -> Result<Option<String>, ControlFailure> {
            self.started.notify_one();
            let mut open = self.gate.lock().unwrap();
            while *open {
                open = self.release.wait(open).unwrap();
            }
            Ok(Some("region:10,20,320,240".to_owned()))
        }
    }

    let started = Arc::new(tokio::sync::Notify::new());
    let gate = Arc::new(std::sync::Mutex::new(true));
    let release = Arc::new(std::sync::Condvar::new());
    let controller = Arc::new(BlockingPickerController {
        started: Arc::clone(&started),
        release: Arc::clone(&release),
        gate: Arc::clone(&gate),
    });
    let store = RuntimeStore::default();
    let router = build_router_with_controllers(
        store.clone(),
        ControlToken::parse(TOKEN).unwrap(),
        ApiLimits::default(),
        ApiControllers {
            video: Some(controller),
            ..ApiControllers::default()
        },
    );

    let picker_task = tokio::spawn({
        let router = router.clone();
        async move {
            router
                .oneshot(request(
                    Method::POST,
                    "/v1/video/pick-region",
                    Some(TOKEN),
                    Body::from("{}"),
                ))
                .await
                .unwrap()
        }
    });
    started.notified().await;

    // Concurrent second picker request fails fast with 409 CONFLICT while picker is open.
    let busy_resp = router
        .clone()
        .oneshot(request(
            Method::POST,
            "/v1/video/pick-region",
            Some(TOKEN),
            Body::from("{}"),
        ))
        .await
        .unwrap();
    assert_eq!(busy_resp.status(), StatusCode::CONFLICT);

    // Concurrent PATCH /v1/video completes promptly without waiting for picker close.
    let patch_resp = tokio::time::timeout(
        std::time::Duration::from_millis(500),
        router.oneshot(request(
            Method::PATCH,
            "/v1/video",
            Some(TOKEN),
            Body::from(r#"{"camera_enabled":true}"#),
        )),
    )
    .await
    .expect("PATCH /v1/video must not block on pick-region")
    .unwrap();
    assert_eq!(patch_resp.status(), StatusCode::OK);
    assert!(store.snapshot().video.camera_enabled);

    *gate.lock().unwrap() = false;
    release.notify_all();
    let picker_resp = picker_task.await.unwrap();
    assert_eq!(picker_resp.status(), StatusCode::OK);
    assert_eq!(
        store.snapshot().video.monitor_source.as_deref(),
        Some("region:10,20,320,240")
    );
}

#[tokio::test]
async fn patch_video_enabling_workers_without_controller_returns_503() {
    let store = RuntimeStore::default();
    let router = build_router(
        store.clone(),
        ControlToken::parse(TOKEN).unwrap(),
        ApiLimits::default(),
    );

    let resp = router
        .oneshot(request(
            Method::PATCH,
            "/v1/video",
            Some(TOKEN),
            Body::from(r#"{"camera_enabled":true}"#),
        ))
        .await
        .unwrap();
    assert_problem(
        resp,
        StatusCode::SERVICE_UNAVAILABLE,
        "Service Unavailable",
        "video_controller_unavailable",
    )
    .await;
    assert!(!store.snapshot().video.camera_enabled);
}

struct FakeVoiceRecorder {
    result: Mutex<Result<Vec<u8>, translator_daemon::VoiceCloneReferenceError>>,
}

impl translator_daemon::ReferenceRecorder for FakeVoiceRecorder {
    fn record_24k_mono_6s(
        &self,
        _source_name: &str,
    ) -> Result<Vec<u8>, translator_daemon::VoiceCloneReferenceError> {
        self.result.lock().unwrap().clone()
    }
}

fn synthetic_voice_pcm_24k(seconds: usize, amplitude: i16) -> Vec<u8> {
    let total = 24_000 * seconds;
    let mut pcm = Vec::with_capacity(total * 2);
    for idx in 0..total {
        let t = idx as f64 / 24_000.0;
        let s =
            (f64::from(amplitude) * (2.0 * std::f64::consts::PI * 210.0 * t).sin()).round() as i16;
        pcm.extend_from_slice(&s.to_le_bytes());
    }
    pcm
}

fn ready_mic_devices() -> translator_audio::DeviceState {
    translator_audio::DeviceState {
        source: translator_audio::DeviceSelectionState {
            health: translator_audio::DeviceHealth::Available,
            selected: Some(translator_audio::PhysicalDevice {
                id: 1,
                name: "alsa_input.usb-mic".to_owned(),
                description: "USB Mic".to_owned(),
                active_port: None,
                active_port_type: None,
                available: true,
            }),
            pinned_name: None,
            current_default: Some("alsa_input.usb-mic".to_owned()),
            pending_default: None,
        },
        sink: translator_audio::DeviceSelectionState {
            health: translator_audio::DeviceHealth::Available,
            selected: None,
            pinned_name: None,
            current_default: None,
            pending_default: None,
        },
        acoustic: translator_audio::AcousticSafety {
            mode: translator_audio::OutputMode::Headphones,
            aec_capability: translator_audio::AecCapability::Unavailable,
            full_duplex_allowed: true,
            warning: None,
        },
    }
}

#[tokio::test]
async fn voice_clone_record_upload_delete_and_gate_invariants() {
    use base64::Engine as _;
    use base64::engine::general_purpose::STANDARD as BASE64;

    let temp = tempfile::tempdir().unwrap();
    let store = RuntimeStore::default();
    store.set_local_voice_clone_state(true, false, None, None);
    let gate = translator_daemon::AudioOperationGate::new();
    let ref_store = translator_daemon::VoiceCloneReferenceStore::new(temp.path().join("vc"));
    let recorder = Arc::new(FakeVoiceRecorder {
        result: Mutex::new(Ok(synthetic_voice_pcm_24k(6, 1800))),
    });
    let controller = Arc::new(
        translator_daemon::VoiceCloneReferenceManager::with_recorder(
            store.clone(),
            ref_store.clone(),
            gate.clone(),
            recorder.clone(),
        ),
    );
    let router = build_router_with_controllers(
        store.clone(),
        ControlToken::parse(TOKEN).unwrap(),
        ApiLimits::default(),
        ApiControllers {
            voice_clone: Some(controller),
            ..ApiControllers::default()
        },
    );

    // Scenario 3: missing microphone -> 503 microphone_unavailable
    let no_mic = router
        .clone()
        .oneshot(request(
            Method::POST,
            "/v1/voice-clone/record",
            Some(TOKEN),
            Body::empty(),
        ))
        .await
        .unwrap();
    assert_problem(
        no_mic,
        StatusCode::SERVICE_UNAVAILABLE,
        "Service Unavailable",
        "microphone_unavailable",
    )
    .await;

    store.set_devices(ready_mic_devices());

    // Scenario 3: silent recording -> 422 reference_too_quiet
    *recorder.result.lock().unwrap() = Ok(vec![0u8; translator_daemon::RECORD_PCM_BYTES]);
    let quiet = router
        .clone()
        .oneshot(request(
            Method::POST,
            "/v1/voice-clone/record",
            Some(TOKEN),
            Body::empty(),
        ))
        .await
        .unwrap();
    assert_problem(
        quiet,
        StatusCode::UNPROCESSABLE_ENTITY,
        "Unprocessable Entity",
        "reference_too_quiet",
    )
    .await;
    assert!(!store.snapshot().voice_clone.local_reference_present);

    // Scenario 1: valid 6s recording succeeds and enables local availability without VOICE_ID
    *recorder.result.lock().unwrap() = Ok(synthetic_voice_pcm_24k(6, 2000));
    let recorded = router
        .clone()
        .oneshot(request(
            Method::POST,
            "/v1/voice-clone/record",
            Some(TOKEN),
            Body::empty(),
        ))
        .await
        .unwrap();
    assert_eq!(recorded.status(), StatusCode::OK);
    let body = json_body(recorded).await;
    assert_eq!(body["voice_clone_available"], true);
    assert_eq!(body["voice_clone"]["local_reference_present"], true);
    assert_eq!(body["voice_clone"]["local_reference_duration_ms"], 6000);
    assert_eq!(body["voice_clone"]["recording_active"], false);

    // Scenario 5: without VOICE_ID, local model can be enabled while cloud model is rejected
    let enable_cloud = router
        .clone()
        .oneshot(request(
            Method::PATCH,
            "/v1/directions",
            Some(TOKEN),
            Body::from(
                r#"{"direction_id":"microphone","voice_clone_enabled":true,"voice_clone_tts_model":"gemini-3.8-flash-lite-tts"}"#,
            ),
        ))
        .await
        .unwrap();
    assert_problem(
        enable_cloud,
        StatusCode::SERVICE_UNAVAILABLE,
        "Service Unavailable",
        "voice_clone_unavailable",
    )
    .await;

    let enable_local = router
        .clone()
        .oneshot(request(
            Method::PATCH,
            "/v1/directions",
            Some(TOKEN),
            Body::from(
                r#"{"direction_id":"microphone","voice_clone_enabled":true,"voice_clone_tts_model":"local-qwen3-tts-1.7b"}"#,
            ),
        ))
        .await
        .unwrap();
    assert_eq!(enable_local.status(), StatusCode::OK);
    assert!(store.snapshot().directions[0].voice_clone_enabled);
    assert_eq!(
        store.snapshot().directions[0]
            .voice_clone_tts_model
            .as_str(),
        "local-qwen3-tts-1.7b"
    );

    // Scenario 2: while AudioOperationGate is held (e.g. translation running), record/upload/delete all fail 409
    let lease = gate.acquire_production().unwrap();
    let wav_large =
        translator_daemon::encode_mono_s16le_wav(24_000, &synthetic_voice_pcm_24k(4, 1500));
    let upload_json = serde_json::json!({
        "wav_base64": BASE64.encode(&wav_large),
        "ref_text": "sample text",
    })
    .to_string();
    for (method, path, payload) in [
        (Method::POST, "/v1/voice-clone/record", Body::empty()),
        (
            Method::POST,
            "/v1/voice-clone/reference",
            Body::from(upload_json.clone()),
        ),
        (Method::DELETE, "/v1/voice-clone/reference", Body::empty()),
    ] {
        let busy = router
            .clone()
            .oneshot(request(method, path, Some(TOKEN), payload))
            .await
            .unwrap();
        assert_problem(
            busy,
            StatusCode::CONFLICT,
            "Conflict",
            "audio_operation_busy",
        )
        .await;
    }
    drop(lease);

    // Scenario 3: >64 KiB WAV upload succeeds on POST /v1/voice-clone/reference while >64 KiB standard route rejects 413
    assert!(upload_json.len() > 64 * 1024);
    let uploaded = router
        .clone()
        .oneshot(request(
            Method::POST,
            "/v1/voice-clone/reference",
            Some(TOKEN),
            Body::from(upload_json),
        ))
        .await
        .unwrap();
    assert_eq!(uploaded.status(), StatusCode::OK);
    assert_eq!(
        store.snapshot().voice_clone.local_reference_duration_ms,
        Some(4000)
    );
    assert!(ref_store.txt_path().exists());

    let oversized_standard = router
        .clone()
        .oneshot(request(
            Method::PATCH,
            "/v1/directions",
            Some(TOKEN),
            Body::from(vec![b' '; 70 * 1024]),
        ))
        .await
        .unwrap();
    assert_problem(
        oversized_standard,
        StatusCode::PAYLOAD_TOO_LARGE,
        "Payload Too Large",
        "body_too_large",
    )
    .await;

    let oversized_upload = router
        .clone()
        .oneshot(request(
            Method::POST,
            "/v1/voice-clone/reference",
            Some(TOKEN),
            Body::from(vec![b'a'; translator_daemon::MAX_UPLOAD_BODY_BYTES + 1024]),
        ))
        .await
        .unwrap();
    assert_problem(
        oversized_upload,
        StatusCode::PAYLOAD_TOO_LARGE,
        "Payload Too Large",
        "body_too_large",
    )
    .await;

    // Valid WAV exceeding Axum's 2 MiB DefaultBodyLimit (~2.75 MiB WAV / ~3.66 MiB JSON) must succeed 200 OK.
    let pcm_48k_30s: Vec<u8> = (0..(48_000 * 30))
        .flat_map(|idx| {
            let sample = if (idx / 24) % 2 == 0 {
                1500_i16
            } else {
                -1500_i16
            };
            sample.to_le_bytes()
        })
        .collect();
    let wav_over_2mib = translator_daemon::encode_mono_s16le_wav(48_000, &pcm_48k_30s);
    assert!(wav_over_2mib.len() > 2 * 1024 * 1024);
    assert!(wav_over_2mib.len() <= translator_daemon::MAX_UPLOAD_WAV_BYTES);
    let upload_over_2mib_json = serde_json::json!({
        "wav_base64": BASE64.encode(&wav_over_2mib),
        "ref_text": "30 second sample",
    })
    .to_string();
    assert!(upload_over_2mib_json.len() > 3 * 1024 * 1024);
    assert!(upload_over_2mib_json.len() < translator_daemon::MAX_UPLOAD_BODY_BYTES);
    let uploaded_over_2mib = router
        .clone()
        .oneshot(request(
            Method::POST,
            "/v1/voice-clone/reference",
            Some(TOKEN),
            Body::from(upload_over_2mib_json),
        ))
        .await
        .unwrap();
    assert_eq!(uploaded_over_2mib.status(), StatusCode::OK);
    assert_eq!(
        store.snapshot().voice_clone.local_reference_duration_ms,
        Some(30_000)
    );

    // Base64 payload decoding to MAX_UPLOAD_WAV_BYTES + 1 bytes (~6.67 MiB JSON, inside 8 MiB HTTP limit)
    // must be rejected by upload()'s 5 MiB decoded-WAV cap with 413 body_too_large.
    let over_5mib_wav_json = serde_json::json!({
        "wav_base64": BASE64.encode(vec![0_u8; translator_daemon::MAX_UPLOAD_WAV_BYTES + 1]),
    })
    .to_string();
    assert!(over_5mib_wav_json.len() < translator_daemon::MAX_UPLOAD_BODY_BYTES);
    let over_5mib_rejected = router
        .clone()
        .oneshot(request(
            Method::POST,
            "/v1/voice-clone/reference",
            Some(TOKEN),
            Body::from(over_5mib_wav_json),
        ))
        .await
        .unwrap();
    assert_problem(
        over_5mib_rejected,
        StatusCode::PAYLOAD_TOO_LARGE,
        "Payload Too Large",
        "body_too_large",
    )
    .await;

    // Streaming/chunked DELETE without Content-Length > 64 KiB must fail 413 BEFORE deleting!
    let chunked_delete_body = Body::from_stream(futures_util::stream::iter([
        Ok::<bytes::Bytes, std::io::Error>(bytes::Bytes::from(vec![b'x'; 40 * 1024])),
        Ok::<bytes::Bytes, std::io::Error>(bytes::Bytes::from(vec![b'x'; 40 * 1024])),
    ]));
    let oversized_delete = router
        .clone()
        .oneshot(request(
            Method::DELETE,
            "/v1/voice-clone/reference",
            Some(TOKEN),
            chunked_delete_body,
        ))
        .await
        .unwrap();
    assert_problem(
        oversized_delete,
        StatusCode::PAYLOAD_TOO_LARGE,
        "Payload Too Large",
        "body_too_large",
    )
    .await;
    assert!(store.snapshot().voice_clone.local_reference_present);
    assert!(ref_store.wav_path().exists());

    // Scenario 4 (cloud_available = false): deleting reference disables local voice_clone_enabled & preserves model
    let deleted = router
        .clone()
        .oneshot(request(
            Method::DELETE,
            "/v1/voice-clone/reference",
            Some(TOKEN),
            Body::empty(),
        ))
        .await
        .unwrap();
    assert_eq!(deleted.status(), StatusCode::OK);
    let snap = store.snapshot();
    assert!(!snap.voice_clone.local_reference_present);
    assert!(!snap.voice_clone_available);
    assert!(!snap.directions[0].voice_clone_enabled);
    assert_eq!(
        snap.directions[0].voice_clone_tts_model.as_str(),
        "local-qwen3-tts-1.7b"
    );

    // Scenario 4 (cloud_available = true): deleting reference STILL disables local voice_clone_enabled!
    store.set_voice_clone_available(true);
    let reupload = router
        .clone()
        .oneshot(request(
            Method::POST,
            "/v1/voice-clone/reference",
            Some(TOKEN),
            Body::from(
                serde_json::json!({
                    "wav_base64": BASE64.encode(&wav_large),
                })
                .to_string(),
            ),
        ))
        .await
        .unwrap();
    assert_eq!(reupload.status(), StatusCode::OK);
    let reenable = router
        .clone()
        .oneshot(request(
            Method::PATCH,
            "/v1/directions",
            Some(TOKEN),
            Body::from(
                r#"{"direction_id":"microphone","voice_clone_enabled":true,"voice_clone_tts_model":"local-qwen3-tts-1.7b"}"#,
            ),
        ))
        .await
        .unwrap();
    assert_eq!(reenable.status(), StatusCode::OK);
    assert!(store.snapshot().directions[0].voice_clone_enabled);

    let deleted_with_cloud = router
        .oneshot(request(
            Method::DELETE,
            "/v1/voice-clone/reference",
            Some(TOKEN),
            Body::empty(),
        ))
        .await
        .unwrap();
    assert_eq!(deleted_with_cloud.status(), StatusCode::OK);
    let snap2 = store.snapshot();
    assert!(snap2.voice_clone.cloud_available);
    assert!(snap2.voice_clone_available);
    assert!(!snap2.voice_clone.local_reference_present);
    assert!(!snap2.directions[0].voice_clone_enabled);
    assert_eq!(
        snap2.directions[0].voice_clone_tts_model.as_str(),
        "local-qwen3-tts-1.7b"
    );
}

#[tokio::test]
async fn stop_translation_resets_speaker_loopback_and_manual_route_syncs_loopbacks() {
    struct TrackingManualRoutes {
        refreshes: AtomicUsize,
        speaker_resets: AtomicUsize,
    }

    impl ManualRouteController for TrackingManualRoutes {
        fn reconcile(&self, _stream_id: u32) -> Result<RoutingState, RoutingSafeError> {
            Ok(RoutingState {
                candidates: Vec::new(),
                source_outputs: Vec::new(),
                conflicting_stream_ids: Vec::new(),
                active_route: None,
                resolution: RouteResolution::Routed,
            })
        }

        fn refresh_original_loopbacks(&self, _store: &RuntimeStore) {
            self.refreshes.fetch_add(1, Ordering::SeqCst);
        }

        fn reset_speaker_original_loopback(&self, _store: &RuntimeStore) {
            self.speaker_resets.fetch_add(1, Ordering::SeqCst);
        }
    }

    struct CountingAudioMix {
        applies: AtomicUsize,
    }

    impl AudioMixController for CountingAudioMix {
        fn apply(&self, _volumes: AudioMixState) -> Result<(), ControlFailure> {
            self.applies.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
    }

    struct StatefulTranslationController {
        store: RuntimeStore,
    }

    impl TranslationController for StatefulTranslationController {
        fn start(&self, _snapshot: RuntimeSnapshot) -> Result<(), ControlFailure> {
            self.store.set_translation_running(true);
            Ok(())
        }

        fn stop(&self) -> Result<(), ControlFailure> {
            if !self.store.snapshot().translation_running {
                return Err(ControlFailure {
                    status: StatusCode::CONFLICT,
                    code: "translation_not_running",
                });
            }
            self.store.set_translation_running(false);
            Ok(())
        }

        fn is_running(&self) -> bool {
            self.store.snapshot().translation_running
        }
    }

    let store = RuntimeStore::default();
    let manual_routes = Arc::new(TrackingManualRoutes {
        refreshes: AtomicUsize::new(0),
        speaker_resets: AtomicUsize::new(0),
    });
    let audio_mix = Arc::new(CountingAudioMix {
        applies: AtomicUsize::new(0),
    });
    let controller = Arc::new(StatefulTranslationController {
        store: store.clone(),
    });
    let router = build_router_with_controllers(
        store,
        ControlToken::parse(TOKEN).unwrap(),
        ApiLimits::default(),
        ApiControllers {
            manual_routes: Some(manual_routes.clone()),
            audio_mix: Some(audio_mix.clone()),
            translation: Some(controller),
            ..ApiControllers::default()
        },
    );

    // Manual route override must immediately refresh loopbacks and apply audio mix.
    let routed = router
        .clone()
        .oneshot(request(
            Method::POST,
            "/v1/routes/manual-override",
            Some(TOKEN),
            Body::from(r#"{"stream_id":42}"#),
        ))
        .await
        .unwrap();
    assert_eq!(routed.status(), StatusCode::OK);
    assert_eq!(manual_routes.refreshes.load(Ordering::SeqCst), 1);
    assert_eq!(audio_mix.applies.load(Ordering::SeqCst), 1);

    // Start then disable Speaker direction while running: disabling Speaker must recycle speaker loopback.
    let started = router
        .clone()
        .oneshot(request(
            Method::POST,
            "/v1/translation/start",
            Some(TOKEN),
            Body::from("{}"),
        ))
        .await
        .unwrap();
    assert_eq!(started.status(), StatusCode::OK);

    let speaker_disabled = router
        .clone()
        .oneshot(request(
            Method::PATCH,
            "/v1/directions",
            Some(TOKEN),
            Body::from(r#"{"direction_id":"speaker","enabled":false}"#),
        ))
        .await
        .unwrap();
    assert_eq!(speaker_disabled.status(), StatusCode::OK);
    assert_eq!(manual_routes.speaker_resets.load(Ordering::SeqCst), 1);

    // Stopping while Speaker is already disabled does not trigger an extra speaker reset.
    let stopped_with_speaker_off = router
        .clone()
        .oneshot(request(
            Method::POST,
            "/v1/translation/stop",
            Some(TOKEN),
            Body::from("{}"),
        ))
        .await
        .unwrap();
    assert_eq!(stopped_with_speaker_off.status(), StatusCode::OK);
    assert_eq!(manual_routes.speaker_resets.load(Ordering::SeqCst), 1);

    // Re-enable Speaker, start, then stop: stop must recycle/reset speaker loopback.
    let speaker_enabled = router
        .clone()
        .oneshot(request(
            Method::PATCH,
            "/v1/directions",
            Some(TOKEN),
            Body::from(r#"{"direction_id":"speaker","enabled":true}"#),
        ))
        .await
        .unwrap();
    assert_eq!(speaker_enabled.status(), StatusCode::OK);
    let restarted = router
        .clone()
        .oneshot(request(
            Method::POST,
            "/v1/translation/start",
            Some(TOKEN),
            Body::from("{}"),
        ))
        .await
        .unwrap();
    assert_eq!(restarted.status(), StatusCode::OK);

    let stopped = router
        .clone()
        .oneshot(request(
            Method::POST,
            "/v1/translation/stop",
            Some(TOKEN),
            Body::from("{}"),
        ))
        .await
        .unwrap();
    assert_eq!(stopped.status(), StatusCode::OK);
    assert_eq!(manual_routes.speaker_resets.load(Ordering::SeqCst), 2);

    // Calling stop again while already stopped still resets any stale speaker loopback.
    let stopped_again = router
        .oneshot(request(
            Method::POST,
            "/v1/translation/stop",
            Some(TOKEN),
            Body::from("{}"),
        ))
        .await
        .unwrap();
    assert_eq!(stopped_again.status(), StatusCode::CONFLICT);
    assert_eq!(manual_routes.speaker_resets.load(Ordering::SeqCst), 3);
}
