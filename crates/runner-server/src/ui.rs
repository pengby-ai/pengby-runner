//! The dashboard. Its files are part of the program, and it loads nothing from elsewhere.

use crate::app::App;
use crate::error::{Body, Problem};
use axum::extract::{Query, Request, State};
use axum::http::{StatusCode, header};
use axum::middleware::Next;
use axum::response::{IntoResponse, Redirect, Response};
use serde::Deserialize;
use std::sync::Arc;

const PAGE: &str = include_str!("ui/index.html");
const STYLE: &str = include_str!("ui/app.css");
const SCRIPT: &str = include_str!("ui/app.js");
const ICON: &str = include_str!("ui/icon.svg");

fn file(kind: &'static str, content: &'static str) -> Response {
    // Browsers have to ask again, or they would show an old dashboard after an update.
    ([(header::CONTENT_TYPE, kind), (header::CACHE_CONTROL, "no-cache")], content).into_response()
}

pub(crate) async fn page() -> Response {
    file("text/html; charset=utf-8", PAGE)
}

pub(crate) async fn style() -> Response {
    file("text/css; charset=utf-8", STYLE)
}

pub(crate) async fn script() -> Response {
    file("text/javascript; charset=utf-8", SCRIPT)
}

pub(crate) async fn icon() -> Response {
    file("image/svg+xml", ICON)
}

/// The dashboard only opens under this server's own name.
pub(crate) async fn own_name_only(State(app): State<Arc<App>>, request: Request, next: Next) -> Response {
    match app.auth.check_browser(request.method(), request.headers()) {
        Ok(()) => next.run(request).await,
        Err(problem) => problem.into_response(),
    }
}

#[derive(Deserialize)]
pub(crate) struct Ticket {
    ticket: String,
}

/// Where `pengby-runner open` sends the browser.
pub(crate) async fn redeem(State(app): State<Arc<App>>, Query(Ticket { ticket }): Query<Ticket>) -> Response {
    // With a used ticket the dashboard asks for the token.
    if app.auth.redeem(&ticket) {
        ([(header::SET_COOKIE, app.auth.session_cookie())], Redirect::to("/ui")).into_response()
    } else {
        Redirect::to("/ui").into_response()
    }
}

#[derive(Deserialize)]
pub(crate) struct Login {
    token: String,
}

pub(crate) async fn login(State(app): State<Arc<App>>, Body(login): Body<Login>) -> Result<Response, Problem> {
    if !app.auth.is_token(login.token.trim()) {
        return Err(Problem::new(StatusCode::UNAUTHORIZED, "the token is not valid"));
    }
    Ok(([(header::SET_COOKIE, app.auth.session_cookie())], StatusCode::NO_CONTENT).into_response())
}
