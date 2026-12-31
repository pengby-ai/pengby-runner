//! Who may use the server.
//!
//! Programs send the token from `<home>/token` with each request. The dashboard gets a cookie
//! instead, which scripts cannot read. A browser attaches cookies to requests that any web page
//! makes, so for these three more things are checked: a header that other pages cannot send, the
//! page that the request comes from, and the name under which the browser knows this server. The
//! last one stops pages that point their own domain at this computer.

use crate::app::App;
use crate::error::Problem;
use axum::extract::{Request, State};
use axum::http::uri::Authority;
use axum::http::{HeaderMap, HeaderName, HeaderValue, Method, StatusCode, header};
use axum::middleware::Next;
use axum::response::Response;
use hmac::{Hmac, KeyInit, Mac};
use sha2::Sha256;
use std::collections::HashMap;
use std::net::IpAddr;
use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use subtle::ConstantTimeEq;

pub(crate) const UI_HEADER: HeaderName = HeaderName::from_static("x-pengby-ui");
const COOKIE: &str = "pengby_runner_session";
const SESSION: Duration = Duration::from_secs(30 * 24 * 3600);
const TICKET: Duration = Duration::from_secs(60);

pub(crate) struct Auth {
    token: String,
    required: bool,
    /// Names of this server besides its addresses, in lower case.
    names: Vec<String>,
    tickets: Mutex<HashMap<String, Instant>>,
}

/// 256 random bits as text.
fn random() -> std::io::Result<String> {
    let mut bytes = [0; 32];
    getrandom::fill(&mut bytes).map_err(|e| std::io::Error::other(e.to_string()))?;
    Ok(hex::encode(bytes))
}

/// Reads the token, or makes one that only the owner of the file can read.
pub fn load_token(path: &Path) -> std::io::Result<String> {
    match std::fs::read_to_string(path) {
        Ok(text) if text.trim().len() >= 32 => {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))?;
            }
            return Ok(text.trim().to_owned());
        }
        Ok(_) => std::fs::remove_file(path)?,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error),
    }
    let token = random()?;
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    std::io::Write::write_all(&mut options.open(path)?, token.as_bytes())?;
    Ok(token)
}

fn same(a: &str, b: &str) -> bool {
    a.as_bytes().ct_eq(b.as_bytes()).into()
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs()
}

fn text(headers: &HeaderMap, name: impl header::AsHeaderName) -> Option<&str> {
    headers.get(name).and_then(|value| value.to_str().ok())
}

impl Auth {
    pub fn new(token: String, required: bool, names: Vec<String>) -> Self {
        let names = names.into_iter().map(|name| name.trim_end_matches('.').to_ascii_lowercase()).collect();
        Self { token, required, names, tickets: Mutex::default() }
    }

    pub fn token(&self) -> &str {
        &self.token
    }

    pub fn is_token(&self, candidate: &str) -> bool {
        same(candidate, &self.token)
    }

    /// Something that can be exchanged for a session once, within a minute. It may appear in the
    /// address of a page, where the token must not.
    pub fn ticket(&self) -> std::io::Result<String> {
        let ticket = random()?;
        let mut tickets = self.tickets.lock().unwrap_or_else(PoisonError::into_inner);
        tickets.retain(|_, issued| issued.elapsed() < TICKET);
        tickets.insert(ticket.clone(), Instant::now());
        Ok(ticket)
    }

    pub fn redeem(&self, ticket: &str) -> bool {
        let issued = self.tickets.lock().unwrap_or_else(PoisonError::into_inner).remove(ticket);
        issued.is_some_and(|issued| issued.elapsed() < TICKET)
    }

    fn sign(&self, expires: u64) -> String {
        let mut mac = Hmac::<Sha256>::new_from_slice(self.token.as_bytes()).expect("HMAC takes keys of any length");
        mac.update(format!("session {expires}").as_bytes());
        hex::encode(mac.finalize().into_bytes())
    }

    /// A cookie that proves that its owner has had the token. A new token ends it.
    pub fn session_cookie(&self) -> HeaderValue {
        let expires = now() + SESSION.as_secs();
        let value = format!(
            "{COOKIE}={expires}.{}; Path=/; HttpOnly; SameSite=Strict; Max-Age={}",
            self.sign(expires),
            SESSION.as_secs()
        );
        HeaderValue::from_str(&value).expect("the cookie has only plain characters")
    }

    fn has_session(&self, headers: &HeaderMap) -> bool {
        let cookies = headers.get_all(header::COOKIE).into_iter().filter_map(|value| value.to_str().ok());
        cookies.flat_map(|list| list.split(';')).filter_map(|cookie| cookie.trim().split_once('=')).any(
            |(name, value)| {
                let valid = |(expires, signature): (&str, &str)| {
                    expires.parse().is_ok_and(|expires: u64| expires > now() && same(signature, &self.sign(expires)))
                };
                name == COOKIE && value.split_once('.').is_some_and(valid)
            },
        )
    }

    /// Whether the browser used a name that belongs to this server. Addresses are always fine,
    /// since nobody can point them somewhere else.
    pub fn is_own_host(&self, host: &str) -> bool {
        let Ok(authority) = host.parse::<Authority>() else { return false };
        let name = authority.host().trim_end_matches('.').to_ascii_lowercase();
        let address = name.trim_start_matches('[').trim_end_matches(']');
        name == "localhost" || address.parse::<IpAddr>().is_ok() || self.names.contains(&name)
    }

    /// Refuses what another web page has sent.
    pub fn check_browser(&self, method: &Method, headers: &HeaderMap) -> Result<(), Problem> {
        let host = text(headers, header::HOST).unwrap_or_default();
        if !self.is_own_host(host) {
            return Err(Problem::new(StatusCode::FORBIDDEN, "this server does not go by that name"));
        }
        let foreign = || Err(Problem::new(StatusCode::FORBIDDEN, "requests from other web pages are not accepted"));
        if let Some(origin) = headers.get(header::ORIGIN) {
            let own = origin.to_str().is_ok_and(|origin| {
                origin
                    .split_once("://")
                    .is_some_and(|(scheme, rest)| matches!(scheme, "http" | "https") && rest.eq_ignore_ascii_case(host))
            });
            if !own {
                return foreign();
            }
        }
        match text(headers, "sec-fetch-site") {
            None | Some("same-origin" | "none") => Ok(()),
            // Following a link to the dashboard changes nothing.
            Some(_) if method == Method::GET && text(headers, "sec-fetch-mode") == Some("navigate") => Ok(()),
            Some(_) => foreign(),
        }
    }

    fn check(&self, method: &Method, headers: &HeaderMap) -> Result<(), Problem> {
        let bearer = text(headers, header::AUTHORIZATION).and_then(|value| {
            let (scheme, token) = value.split_once(' ')?;
            scheme.eq_ignore_ascii_case("bearer").then(|| token.trim())
        });
        if let Some(candidate) = bearer.or_else(|| text(headers, "x-api-key")) {
            if self.is_token(candidate) {
                return Ok(());
            }
            if self.required {
                return Err(Problem::new(StatusCode::UNAUTHORIZED, "the token is not valid"));
            }
        }
        // Without a token a web page could be behind the request.
        self.check_browser(method, headers)?;
        if !self.required {
            return Ok(());
        }
        if !self.has_session(headers) {
            let help = "a token is required; it is in the file `token` in the runner's home folder";
            return Err(Problem::new(StatusCode::UNAUTHORIZED, help));
        }
        if !headers.contains_key(UI_HEADER) {
            return Err(Problem::new(StatusCode::FORBIDDEN, "the dashboard's header is missing"));
        }
        Ok(())
    }
}

/// Lets only authorized requests through.
pub(crate) async fn guard(State(app): State<Arc<App>>, request: Request, next: Next) -> Response {
    match app.auth.check(request.method(), request.headers()) {
        Ok(()) => next.run(request).await,
        Err(problem) => problem.for_path(request.uri().path()),
    }
}

/// Tells browsers to be strict with everything that this server sends.
pub(crate) async fn secure(request: Request, next: Next) -> Response {
    let mut response = next.run(request).await;
    let headers = response.headers_mut();
    let fixed = [
        (
            header::CONTENT_SECURITY_POLICY,
            "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; \
             form-action 'self'; base-uri 'none'; frame-ancestors 'none'",
        ),
        (header::X_CONTENT_TYPE_OPTIONS, "nosniff"),
        (header::X_FRAME_OPTIONS, "DENY"),
        (header::REFERRER_POLICY, "no-referrer"),
        (HeaderName::from_static("cross-origin-opener-policy"), "same-origin"),
        (HeaderName::from_static("cross-origin-resource-policy"), "same-origin"),
    ];
    for (name, value) in fixed {
        headers.insert(name, HeaderValue::from_static(value));
    }
    // Answers belong to whoever asked. The parts of the dashboard set their own rule.
    headers.entry(header::CACHE_CONTROL).or_insert(HeaderValue::from_static("no-store"));
    response
}

#[cfg(test)]
mod tests {
    use super::*;

    fn headers(list: &[(&'static str, &str)]) -> HeaderMap {
        list.iter()
            .map(|(name, value)| (HeaderName::from_static(name), HeaderValue::from_str(value).unwrap()))
            .collect()
    }

    fn auth(required: bool) -> Auth {
        Auth::new("t".repeat(64), required, vec!["Studio.local".into()])
    }

    fn status(auth: &Auth, method: Method, list: &[(&'static str, &str)]) -> u16 {
        auth.check(&method, &headers(list)).map_or_else(|problem| problem.status.as_u16(), |()| 200)
    }

    #[test]
    fn a_token_is_made_once_and_kept_private() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("token");
        let token = load_token(&path).unwrap();
        assert_eq!((token.len(), load_token(&path).unwrap()), (64, token));
        std::fs::write(&path, "").unwrap();
        assert_eq!(load_token(&path).unwrap().len(), 64);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600);
        }
    }

    #[test]
    fn programs_need_the_token() {
        let auth = auth(true);
        let bearer = format!("Bearer {}", auth.token());
        assert_eq!(status(&auth, Method::POST, &[("authorization", &bearer), ("host", "any.example")]), 200);
        assert_eq!(status(&auth, Method::POST, &[("x-api-key", auth.token())]), 200);
        for value in ["Bearer wrong", "Bearer ", "Basic x", "x"] {
            assert_eq!(status(&auth, Method::GET, &[("authorization", value), ("host", "127.0.0.1")]), 401, "{value}");
        }
        assert_eq!(status(&auth, Method::GET, &[("host", "127.0.0.1:11440")]), 401);
    }

    #[test]
    fn a_session_only_works_from_the_dashboard_itself() {
        let auth = auth(true);
        let cookie = auth.session_cookie().to_str().unwrap().split(';').next().unwrap().to_owned();
        let own = [("host", "127.0.0.1:11440"), ("cookie", cookie.as_str()), ("x-pengby-ui", "1")];
        let with = |extra: &[(&'static str, &str)]| status(&auth, Method::POST, &[&own, extra].concat());
        assert_eq!(with(&[]), 200);
        assert_eq!(with(&[("origin", "http://127.0.0.1:11440"), ("sec-fetch-site", "same-origin")]), 200);
        assert_eq!(with(&[("origin", "http://evil.example")]), 403);
        assert_eq!(with(&[("origin", "http://127.0.0.1:3000")]), 403);
        assert_eq!(with(&[("origin", "null")]), 403);
        assert_eq!(with(&[("sec-fetch-site", "cross-site")]), 403);
        assert_eq!(status(&auth, Method::POST, &own[..2]), 403);
        for host in ["evil.example", "127.0.0.1.evil.example", ""] {
            assert_eq!(status(&auth, Method::GET, &[("host", host), own[1], own[2]]), 403, "{host}");
        }
        for host in ["localhost:11440", "[::1]:11440", "studio.local:11440", "STUDIO.local."] {
            assert_eq!(status(&auth, Method::GET, &[("host", host), own[1], own[2]]), 200, "{host}");
        }
        // A changed or expired cookie, and one for another token.
        let old = format!("{COOKIE}=1.{}", auth.sign(1));
        for forged in [cookie.replace('=', "=9"), old, format!("{COOKIE}={}.", now() + 100)] {
            assert_eq!(status(&auth, Method::GET, &[own[0], ("cookie", &forged), own[2]]), 401, "{forged}");
        }
        let other = Auth::new("u".repeat(64), true, Vec::new());
        assert_eq!(status(&other, Method::GET, &own), 401);
    }

    #[test]
    fn without_a_token_other_pages_are_still_refused() {
        let auth = auth(false);
        assert_eq!(status(&auth, Method::POST, &[("host", "localhost:11440")]), 200);
        assert_eq!(
            status(&auth, Method::POST, &[("host", "localhost:11440"), ("origin", "https://evil.example")]),
            403
        );
        assert_eq!(status(&auth, Method::GET, &[("host", "evil.example")]), 403);
        assert_eq!(status(&auth, Method::GET, &[("host", "localhost"), ("sec-fetch-site", "cross-site")]), 403);
    }

    #[test]
    fn a_ticket_works_once() {
        let auth = auth(true);
        let ticket = auth.ticket().unwrap();
        assert!(!auth.redeem("x") && auth.redeem(&ticket) && !auth.redeem(&ticket));
    }
}
