//! `cluster` and `cloud`.

use crate::args::{CloudAction, ClusterAction};
use crate::client::Client;
use crate::show::{self, ACCENT, BAD, DIM, GOOD, Live, STRONG, Side, WARN, paint};
use crate::{Context, Result};
use runner_protocol::manage::*;
use serde_json::{Value, json};
use std::io::{BufRead, IsTerminal, Write};
use std::time::Duration;

fn now_ms() -> i64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_millis() as i64
}

pub async fn cluster(context: &Context, action: ClusterAction) -> Result<()> {
    let client = context.connect().await?;
    let answer = match action {
        ClusterAction::On => client.post("/cluster/enable", &json!({})).await?,
        ClusterAction::Off => client.post("/cluster/disable", &json!({})).await?,
        ClusterAction::Discover => return discover(context, &client).await,
        ClusterAction::Pair { target: None, .. } => return show_pin(context, &client).await,
        ClusterAction::Pair { target, pin } => {
            let pin = match pin {
                Some(pin) => pin,
                None => ask("PIN of the other computer: ", false)?,
            };
            let pin = pin.replace([' ', '-'], "");
            let answer = client.post("/cluster/pair", &PairPeer { target, pin: Some(pin), close: false }).await?;
            show::note(format!("{} Paired", paint(GOOD, "✓")));
            answer
        }
        ClusterAction::Unpair { peer } => client.post("/cluster/unpair", &PeerName { peer }).await?,
        ClusterAction::Placement { model: Some(model), place: Some(placement) } => {
            let answer = client.post("/cluster/placement", &PlaceModel { model, placement }).await?;
            return placements(context, answer);
        }
        ClusterAction::Placement { .. } => return placements(context, client.get("/cluster/state").await?),
        _ => client.get("/cluster/state").await?,
    };
    if context.json {
        show::json(&answer);
        return Ok(());
    }
    status(&serde_json::from_value(answer)?);
    Ok(())
}

fn status(state: &ClusterState) {
    if !state.enabled {
        show::line(format!("{} The cluster is off. `pengby-runner cluster on` starts it", paint(DIM, "○")));
        return;
    }
    let address = state.address.as_deref().unwrap_or_default();
    let here = paint(DIM, format!("this computer, {address}"));
    show::line(format!("{} {} {here}", paint(GOOD, "●"), paint(STRONG, &state.node_name)));
    if state.peers.is_empty() {
        show::note(paint(DIM, "No other computer is paired. `pengby-runner cluster pair` begins."));
        return;
    }
    let row = |peer: &ClusterPeer| {
        let health = match peer.health {
            PeerHealth::Online => paint(GOOD, "● online"),
            PeerHealth::Degraded => paint(WARN, "● slow"),
            PeerHealth::Offline => paint(BAD, "○ offline"),
        };
        let latency = peer.round_trip_ms.filter(|_| peer.health != PeerHealth::Offline);
        vec![
            paint(STRONG, &peer.name),
            health,
            latency.map_or_else(|| "–".into(), |time| format!("{time:.1} ms")),
            format!("{} of {}", show::bytes(peer.free_memory_bytes), show::bytes(peer.total_memory_bytes)),
            if peer.loaded_models.is_empty() { "–".into() } else { peer.loaded_models.join(", ") },
            peer.worker_address.clone().unwrap_or_else(|| "–".into()),
            paint(DIM, &peer.address),
        ]
    };
    use Side::{Left, Right};
    let columns = [
        ("COMPUTER", Left),
        ("STATE", Left),
        ("LATENCY", Right),
        ("FREE MEMORY", Right),
        ("LOADED", Left),
        ("SPLIT PART", Left),
        ("ADDRESS", Left),
    ];
    show::table(&columns, &state.peers.iter().map(row).collect::<Vec<_>>());
}

async fn discover(context: &Context, client: &Client) -> Result<()> {
    let state: ClusterState = serde_json::from_value(client.get("/cluster/state").await?)?;
    if !state.enabled {
        return Err("the cluster is off; `pengby-runner cluster on` starts it".into());
    }
    let mut found = client.get("/cluster/discover").await?;
    // Computers need a moment to answer.
    for _ in 0..10 {
        if found.as_array().is_some_and(|found| !found.is_empty()) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(300)).await;
        found = client.get("/cluster/discover").await?;
    }
    if context.json {
        show::json(&found);
        return Ok(());
    }
    let found: Vec<DiscoveredNode> = serde_json::from_value(found)?;
    if found.is_empty() {
        show::note(
            "No other runner answers in this network. `pengby-runner cluster pair <host:port>` works without discovery.",
        );
        return Ok(());
    }
    let row = |node: DiscoveredNode| {
        vec![paint(STRONG, node.name), node.address, if node.paired { paint(GOOD, "paired") } else { String::new() }]
    };
    show::table(
        &[("COMPUTER", Side::Left), ("ADDRESS", Side::Left), ("", Side::Left)],
        &found.into_iter().map(row).collect::<Vec<_>>(),
    );
    Ok(())
}

/// Shows a PIN until another computer has used it.
async fn show_pin(context: &Context, client: &Client) -> Result<()> {
    let answer = client.post("/cluster/pair", &PairPeer::default()).await?;
    if context.json {
        show::json(&answer["pairing"]);
        return Ok(());
    }
    let before: ClusterState = serde_json::from_value(answer)?;
    let window = before.pairing.ok_or("the runner did not show a PIN")?;
    let (first, second) = window.pin.split_at(window.pin.len() / 2);
    show::line(format!("PIN  {}", paint(ACCENT.bold(), format!("{first} {second}"))));
    let address = before.address.clone().unwrap_or_default();
    show::note(format!("On the other computer: {}", paint(STRONG, format!("pengby-runner cluster pair {address}"))));
    let mut live = Live::new();
    loop {
        let left = u64::try_from(window.expires_at_ms - now_ms()).unwrap_or(0) / 1000;
        live.show(
            "Waiting for the other computer",
            &paint(DIM, format!("Waiting for the other computer, {left} s left…")),
        );
        tokio::select! {
            () = tokio::time::sleep(Duration::from_millis(400)) => {}
            _ = tokio::signal::ctrl_c() => {
                client.post("/cluster/pair", &PairPeer { close: true, ..Default::default() }).await?;
                live.clear();
                return Err("stopped; the PIN is no longer valid".into());
            }
        }
        let state: ClusterState = serde_json::from_value(client.get("/cluster/state").await?)?;
        let new = state.peers.iter().find(|peer| !before.peers.iter().any(|known| known.node_id == peer.node_id));
        if let Some(peer) = new {
            live.clear();
            show::note(format!("{} Paired with {}", paint(GOOD, "✓"), paint(STRONG, &peer.name)));
            return Ok(());
        }
        if state.pairing.is_none_or(|now| now.pin != window.pin) {
            live.clear();
            return Err("the PIN is no longer valid, and no computer has paired".into());
        }
    }
}

fn placements(context: &Context, answer: Value) -> Result<()> {
    if context.json {
        show::json(&answer["placements"]);
        return Ok(());
    }
    let state: ClusterState = serde_json::from_value(answer)?;
    if state.placements.is_empty() {
        show::note("Every model runs where it answers soonest.");
        return Ok(());
    }
    let rows: Vec<_> =
        state.placements.iter().map(|(model, place)| vec![paint(STRONG, model), place.to_string()]).collect();
    show::table(&[("MODEL", Side::Left), ("PLACEMENT", Side::Left)], &rows);
    Ok(())
}

pub async fn cloud(context: &Context, action: CloudAction) -> Result<()> {
    let client = context.connect().await?;
    let nothing = json!({});
    let answer = match action {
        CloudAction::Status => client.get("/cloud/status").await?,
        CloudAction::Join { url, key, models } => {
            let key = match key {
                Some(key) => key,
                None => ask("Key of the endpoint: ", true)?,
            };
            client.post("/cloud/join", &json!({"url": url, "key": key, "models": models})).await?
        }
        CloudAction::Leave => client.post("/cloud/leave", &nothing).await?,
        CloudAction::Pause => client.post("/cloud/pause", &nothing).await?,
        CloudAction::Resume => client.post("/cloud/resume", &nothing).await?,
    };
    if context.json {
        show::json(&answer);
        return Ok(());
    }
    let link: CloudEndpointStatus = serde_json::from_value(answer)?;
    show::line(match link.state {
        CloudLinkState::Disconnected => format!("{} Not joined to Pengby Cloud", paint(DIM, "○")),
        CloudLinkState::Connecting => format!("{} Connecting to Pengby Cloud", paint(WARN, "●")),
        CloudLinkState::Connected => format!("{} Connected to Pengby Cloud", paint(GOOD, "●")),
        CloudLinkState::Paused => format!("{} Paused", paint(WARN, "◐")),
        CloudLinkState::Failed => format!("{} The connection failed", paint(BAD, "✗")),
    });
    if link.state != CloudLinkState::Disconnected {
        let shared = if link.shared_models.is_empty() { "all models".into() } else { link.shared_models.join(", ") };
        let mut facts = vec![("  Shared", shared)];
        facts.extend(link.endpoint_id.map(|id| ("  Endpoint", id)));
        facts.extend(link.public_url.map(|url| ("  Address", url)));
        facts.extend(link.last_error.map(|problem| ("  Problem", problem)));
        show::facts(&facts);
    }
    Ok(())
}

/// Asks for one line. What is typed stays invisible if it is `secret`.
fn ask(question: &str, secret: bool) -> Result<String> {
    let input = std::io::stdin();
    let mut line = String::new();
    if !input.is_terminal() {
        input.lock().read_line(&mut line)?;
        return Ok(line.trim().to_owned());
    }
    let _ = write!(anstream::stderr(), "{question}");
    let _ = std::io::stderr().flush();
    #[cfg(unix)]
    {
        use rustix::termios::{LocalModes, OptionalActions, tcgetattr, tcsetattr};
        let before = tcgetattr(&input)?;
        let mut silent = before.clone();
        if secret {
            silent.local_modes.remove(LocalModes::ECHO);
            silent.local_modes.insert(LocalModes::ECHONL);
        }
        tcsetattr(&input, OptionalActions::Now, &silent)?;
        let read = input.lock().read_line(&mut line);
        tcsetattr(&input, OptionalActions::Now, &before)?;
        read?;
    }
    #[cfg(windows)]
    if secret {
        let read = crate::win32::without_echo(|| input.lock().read_line(&mut line));
        // The Enter key was not shown either.
        let _ = writeln!(anstream::stderr());
        read?;
    } else {
        input.lock().read_line(&mut line)?;
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = secret;
        input.lock().read_line(&mut line)?;
    }
    Ok(line.trim().to_owned())
}
