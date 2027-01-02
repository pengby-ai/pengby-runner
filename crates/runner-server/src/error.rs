//! Errors in the form that each API uses.

use axum::Json;
use axum::extract::rejection::JsonRejection;
use axum::extract::{FromRequest, Request};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use runner_cluster::ClusterError;
use runner_engine::EngineError;
use runner_protocol::anthropic::{ErrorBody, ErrorResponse};
use runner_protocol::openai::{ApiError, ApiErrorBody};
use runner_store::StoreError;
use serde::de::DeserializeOwned;
use serde_json::json;

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Problem {
    pub status: StatusCode,
    pub message: String,
    pub code: Option<&'static str>,
    /// How long a prompt is that does not fit, and how much does.
    pub overflow: Option<(u64, u64)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Dialect {
    OpenAi,
    Anthropic,
    Ollama,
}

impl Dialect {
    fn of(path: &str) -> Self {
        if path.starts_with("/v1/messages") {
            Self::Anthropic
        } else if path.starts_with("/api/") && !path.starts_with("/api/v1/") {
            Self::Ollama
        } else {
            Self::OpenAi
        }
    }
}

impl Problem {
    pub fn new(status: StatusCode, message: impl Into<String>) -> Self {
        Self { status, message: message.into(), code: None, overflow: None }
    }

    pub fn bad(message: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, message)
    }

    pub fn unknown_model(model: &str) -> Self {
        let message = format!("the model `{model}` is not installed; `pengby-runner pull {model}` fetches it");
        Self { code: Some("model_not_found"), ..Self::new(StatusCode::NOT_FOUND, message) }
    }

    pub fn openai_body(&self) -> ApiError {
        let kind = match self.status.as_u16() {
            401 => "authentication_error",
            403 => "permission_error",
            429 => "rate_limit_error",
            400..500 => "invalid_request_error",
            _ => "server_error",
        };
        ApiError {
            error: ApiErrorBody {
                message: self.message.clone(),
                kind: Some(kind.into()),
                param: None,
                code: self.code.map(Into::into),
                n_prompt_tokens: self.overflow.map(|(prompt, _)| prompt),
                n_ctx: self.overflow.map(|(_, limit)| limit),
            },
        }
    }

    pub fn anthropic_body(&self) -> ErrorResponse {
        let kind = match self.status.as_u16() {
            401 => "authentication_error",
            403 => "permission_error",
            404 => "not_found_error",
            413 => "request_too_large",
            429 | 503 => "overloaded_error",
            400..500 => "invalid_request_error",
            _ => "api_error",
        };
        ErrorResponse { kind: "error".into(), error: ErrorBody { kind: kind.into(), message: self.message.clone() } }
    }

    pub fn respond(&self, dialect: Dialect) -> Response {
        match dialect {
            Dialect::OpenAi => (self.status, Json(self.openai_body())).into_response(),
            Dialect::Anthropic => (self.status, Json(self.anthropic_body())).into_response(),
            Dialect::Ollama => (self.status, Json(json!({"error": self.message}))).into_response(),
        }
    }

    pub fn for_path(&self, path: &str) -> Response {
        self.respond(Dialect::of(path))
    }
}

impl IntoResponse for Problem {
    fn into_response(self) -> Response {
        self.respond(Dialect::OpenAi)
    }
}

impl From<EngineError> for Problem {
    fn from(error: EngineError) -> Self {
        use EngineError as E;
        let (status, code) = match &error {
            E::InvalidRequest(_) => (400, None),
            E::ContextOverflow { .. } => (400, Some("context_length_exceeded")),
            E::UnsupportedModel { .. } => (422, Some("model_not_supported")),
            E::Overloaded => (429, Some("too_many_requests")),
            E::Cancelled => (499, None),
            E::Unavailable { .. } => (503, Some("engine_unavailable")),
            E::Unloaded => (503, Some("model_unloaded")),
            E::Worker(_) => (502, Some("worker_failed")),
            E::PeerLost { .. } => (502, Some("peer_lost")),
            E::Load { .. } => (500, Some("model_load_failed")),
            E::Runtime(_) => (500, None),
        };
        let status = StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        let overflow = match &error {
            E::ContextOverflow { prompt, limit } => Some((*prompt as u64, *limit as u64)),
            _ => None,
        };
        Self { code, overflow, ..Self::new(status, error.to_string()) }
    }
}

impl From<StoreError> for Problem {
    fn from(error: StoreError) -> Self {
        use StoreError as E;
        let code = match &error {
            E::AlreadyInstalled(_) => Some("model_installed"),
            E::AlreadyDownloading(_) => Some("model_downloading"),
            _ => None,
        };
        let status = match &error {
            E::UnknownModel { .. } | E::UnknownRepository(_) => 404,
            E::AlreadyInstalled(_) | E::AlreadyDownloading(_) => 409,
            E::BadReference(_) | E::UnsafePath(_) | E::Executable(_) | E::NoUsableFiles(_) | E::InvalidModel { .. } => {
                400
            }
            E::DiskFull { .. } => 507,
            E::Network(_) | E::HttpStatus { .. } | E::BadReply(_) => 502,
            _ => 500,
        };
        let status = StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        Self { code, ..Self::new(status, error.to_string()) }
    }
}

impl From<ClusterError> for Problem {
    fn from(error: ClusterError) -> Self {
        use ClusterError as E;
        let status = match error {
            E::Engine(error) => return error.into(),
            E::Store(error) => return error.into(),
            E::WrongPin => StatusCode::FORBIDDEN,
            E::Locked { .. } => StatusCode::TOO_MANY_REQUESTS,
            E::NotPairing => StatusCode::CONFLICT,
            E::UnknownPeer(_) => StatusCode::NOT_FOUND,
            E::Connect { .. } | E::Peer { .. } | E::Pairing(_) => StatusCode::BAD_GATEWAY,
            E::Invalid(_) => StatusCode::BAD_REQUEST,
            E::Io { .. } | E::Identity(_) | E::Listen { .. } => StatusCode::INTERNAL_SERVER_ERROR,
        };
        Self::new(status, error.to_string())
    }
}

impl From<std::io::Error> for Problem {
    fn from(error: std::io::Error) -> Self {
        Self::new(StatusCode::INTERNAL_SERVER_ERROR, error.to_string())
    }
}

/// A JSON body whose errors have the form of the API that was called. The content type does
/// not matter, because many simple clients leave it out.
pub(crate) struct Body<T>(pub T);

impl<S: Send + Sync, T: DeserializeOwned> FromRequest<S> for Body<T> {
    type Rejection = Response;

    async fn from_request(mut request: Request, state: &S) -> Result<Self, Response> {
        let path = request.uri().path().to_owned();
        let json = axum::http::HeaderValue::from_static("application/json");
        request.headers_mut().insert(axum::http::header::CONTENT_TYPE, json);
        match Json::<T>::from_request(request, state).await {
            Ok(Json(value)) => Ok(Self(value)),
            Err(rejection) => {
                let status = match &rejection {
                    JsonRejection::BytesRejection(_) => rejection.status(),
                    _ => StatusCode::BAD_REQUEST,
                };
                Err(Problem::new(status, rejection.body_text()).for_path(&path))
            }
        }
    }
}
