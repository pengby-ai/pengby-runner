//! Commands about models: which there are, and how they come and go.

use crate::client::{Client, Refusal, escape};
use crate::show::{self, ACCENT, BAD, DIM, GOOD, Live, STRONG, Side, paint};
use crate::{Context, Result};
use runner_protocol::manage::*;
use serde_json::json;
use std::path::Path;
use std::time::Duration;

fn abilities(can: Capabilities) -> String {
    let list =
        [("tools", can.tools), ("reasoning", can.reasoning), ("vision", can.vision), ("embeddings", can.embeddings)];
    list.iter().filter(|(_, has)| *has).map(|(name, _)| *name).collect::<Vec<_>>().join(" ")
}

pub async fn catalog(context: &Context, search: Option<&str>) -> Result<()> {
    let mut answer = context.connect().await?.get("/catalog").await?;
    if let Some(search) = search {
        let words: Vec<String> = search.to_lowercase().split_whitespace().map(Into::into).collect();
        if let Some(models) = answer["models"].as_array_mut() {
            models.retain(|model| {
                let entry = serde_json::from_value::<CatalogEntry>(model.clone());
                entry.is_ok_and(|CatalogEntry { model, .. }| {
                    let text = format!("{} {} {}", model.id, model.name, abilities(model.capabilities)).to_lowercase();
                    words.iter().all(|word| text.contains(word))
                })
            });
        }
    }
    if context.json {
        show::json(&answer);
        return Ok(());
    }
    let CatalogResponse { from_hub, models } = serde_json::from_value(answer)?;
    let rows: Vec<Vec<String>> = models
        .iter()
        .map(|entry| {
            vec![
                paint(STRONG, &entry.model.id),
                show::fit(entry.fit.verdict),
                show::bytes(entry.choice.total_bytes),
                format!("{} {}", show::format_name(entry.choice.format), paint(DIM, &entry.choice.quantization)),
                abilities(entry.model.capabilities),
                if entry.installed { paint(GOOD, "installed") } else { String::new() },
            ]
        })
        .collect();
    if rows.is_empty() {
        show::note("No model matches.");
        return Ok(());
    }
    use Side::{Left, Right};
    show::table(
        &[("MODEL", Left), ("FIT", Left), ("SIZE", Right), ("FORMAT", Left), ("ABILITIES", Left), ("", Left)],
        &rows,
    );
    if !from_hub {
        show::note(paint(DIM, "The hub does not answer. This is the list that came with the runner."));
    }
    Ok(())
}

pub async fn list(context: &Context) -> Result<()> {
    let answer = context.connect().await?.get("/models").await?;
    if context.json {
        show::json(&answer);
        return Ok(());
    }
    let ModelsResponse { models, remote } = serde_json::from_value(answer)?;
    if models.is_empty() && remote.is_empty() {
        show::note("No models yet. `pengby-runner catalog` shows what there is.");
        return Ok(());
    }
    let mut rows: Vec<Vec<String>> = models
        .iter()
        .map(|ModelEntry { model, engine, problem, fit, loaded, .. }| {
            let state = match (problem, loaded) {
                (Some(problem), _) => paint(BAD, problem),
                (None, Some(_)) => paint(GOOD, "● loaded"),
                (None, None) => show::fit(fit.verdict),
            };
            vec![
                paint(STRONG, &model.id),
                show::bytes(model.total_bytes),
                format!("{} {}", show::format_name(model.format), paint(DIM, &model.quantization)),
                engine.map(|engine| engine.to_string()).unwrap_or_default(),
                state,
            ]
        })
        .collect();
    rows.extend(remote.into_iter().map(|RemoteModel { id, peers }| {
        vec![
            paint(STRONG, id),
            String::new(),
            String::new(),
            String::new(),
            paint(ACCENT, format!("on {}", peers.join(", "))),
        ]
    }));
    use Side::{Left, Right};
    show::table(&[("MODEL", Left), ("SIZE", Right), ("FORMAT", Left), ("ENGINE", Left), ("STATE", Left)], &rows);
    Ok(())
}

pub async fn loaded(context: &Context) -> Result<()> {
    let client = Client::find(&context.home).await?;
    let models: Vec<LoadedModel> = match client {
        Some(client) => serde_json::from_value(client.get("/status").await?["loaded_models"].take())?,
        None => Vec::new(),
    };
    if context.json {
        show::json(&models);
        return Ok(());
    }
    if models.is_empty() {
        show::note("No model is loaded.");
        return Ok(());
    }
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_millis() as i64;
    let rows: Vec<Vec<String>> = models
        .iter()
        .map(|model| {
            vec![
                paint(STRONG, &model.id),
                model.engine.to_string(),
                show::bytes(model.memory_bytes),
                show::count(model.context_length.into()),
                format!("{} of {}", model.active_requests, model.slots),
                model.expires_at_ms.map_or_else(
                    || "until it is unloaded".into(),
                    |at| format!("for {}", show::duration(u64::try_from(at - now).unwrap_or(0) / 1000)),
                ),
            ]
        })
        .collect();
    use Side::{Left, Right};
    let columns = [
        ("MODEL", Left),
        ("ENGINE", Left),
        ("MEMORY", Right),
        ("CONTEXT", Right),
        ("REQUESTS", Right),
        ("STAYS", Left),
    ];
    show::table(&columns, &rows);
    Ok(())
}

pub async fn pull(context: &Context, model: &str, format: Option<ModelFormat>) -> Result<()> {
    let client = context.connect().await?;
    match pull_with(&client, model, format).await {
        Ok(done) if context.json => show::json(&done),
        Ok(_) => {}
        // Scripts pull what they need each time, so there being nothing to do is no failure.
        Err(error) if Refusal::code_of(&*error) == Some("model_installed") => {
            show::note(format!("{} {error}", paint(GOOD, "✓")));
            if context.json {
                show::json(&json!({"model_id": model, "state": DownloadState::Completed, "already_installed": true}));
            }
        }
        Err(error) => return Err(error),
    }
    Ok(())
}

/// Downloads a model and shows how far it is.
pub async fn pull_with(client: &Client, model: &str, format: Option<ModelFormat>) -> Result<DownloadProgress> {
    let request = PullModel { model: model.to_owned(), format };
    let list =
        async || -> Result<Vec<DownloadProgress>> { Ok(serde_json::from_value(client.get("/downloads").await?)?) };
    let (mut progress, is_own) = match client.post("/models/pull", &request).await {
        Ok(started) => (serde_json::from_value::<DownloadProgress>(started)?, true),
        // The dashboard or another command has asked for it, so this one only watches.
        Err(error) if Refusal::code_of(&*error) == Some("model_downloading") => {
            let is_it =
                |known: &DownloadProgress| known.model_id.eq_ignore_ascii_case(model.trim()) && !known.state.is_final();
            (list().await?.into_iter().find(is_it).ok_or(error)?, false)
        }
        Err(error) => return Err(error),
    };
    let mut live = Live::new();
    while !progress.state.is_final() {
        draw(
            &mut live,
            &progress.model_id,
            progress.state,
            progress.downloaded_bytes,
            progress.total_bytes,
            progress.bytes_per_second,
        );
        tokio::select! {
            () = tokio::time::sleep(Duration::from_millis(150)) => {}
            _ = tokio::signal::ctrl_c() => {
                live.clear();
                if !is_own {
                    return Err("stopped; the download goes on, because something else has started it".into());
                }
                let _ = client.delete(&format!("/downloads/{}", escape(&progress.id))).await;
                return Err("stopped; the same command continues from here".into());
            }
        }
        let known = list().await?.into_iter().find(|known| known.id == progress.id);
        progress = known.ok_or("the runner has lost the download")?;
    }
    live.clear();
    match progress.state {
        DownloadState::Completed => {
            let size = show::bytes(progress.total_bytes);
            show::note(format!(
                "{} {} is installed ({size}, SHA-256 verified)",
                paint(GOOD, "✓"),
                paint(STRONG, &progress.model_id)
            ));
            Ok(progress)
        }
        DownloadState::Cancelled => Err("the download was stopped".into()),
        _ => Err(progress.error.unwrap_or_else(|| "the download failed".into()).into()),
    }
}

fn draw(live: &mut Live, name: &str, state: DownloadState, moved: u64, total: u64, speed: f64) {
    match state {
        DownloadState::Verifying => {
            live.show(
                &format!("Checking the SHA-256 of {name}"),
                &format!("{}  Checking SHA-256…", paint(STRONG, name)),
            );
        }
        DownloadState::Queued => {
            live.show(&format!("Waiting for {name}"), &format!("{}  Waiting…", paint(STRONG, name)))
        }
        _ => {
            let left = if speed > 0.0 {
                show::duration((total.saturating_sub(moved) as f64 / speed) as u64)
            } else {
                "–".into()
            };
            let text = format!(
                "{}  {} {:>4}  {} of {}  {:.1} MB/s  {left} left",
                paint(STRONG, name),
                show::bar(moved, total, 24),
                show::percent(moved, total),
                show::bytes(moved),
                show::bytes(total),
                speed / 1e6
            );
            live.show(&format!("Loading {name} ({})", show::bytes(total)), &text);
        }
    }
}

pub async fn remove(context: &Context, model: &str, format: Option<ModelFormat>) -> Result<()> {
    let which = match format {
        Some(ModelFormat::Gguf) => "?format=gguf",
        Some(ModelFormat::Mlx) => "?format=mlx",
        None => "",
    };
    let answer = context.connect().await?.delete(&format!("/models/{}{which}", escape(model))).await?;
    if context.json {
        show::json(&answer);
    } else {
        show::note(format!("Deleted {}", answer["deleted"].as_str().unwrap_or(model)));
    }
    Ok(())
}

pub async fn unload(context: &Context, model: &str) -> Result<()> {
    let answer = context.running().await?.post(&format!("/models/{}/unload", escape(model)), &json!({})).await?;
    if context.json {
        show::json(&answer);
    } else if answer["unloaded"] == true {
        show::note(format!("{model} is no longer in memory"));
    } else {
        show::note(format!("{model} was not loaded"));
    }
    Ok(())
}

pub async fn import(
    context: &Context,
    path: &Path,
    name: Option<String>,
    mmproj: Option<&Path>,
    copy: bool,
) -> Result<()> {
    // The runner has another working folder.
    let whole = |path: &Path| -> Result<String> {
        let path = std::fs::canonicalize(path).map_err(|error| format!("{}: {error}", path.display()))?;
        Ok(path.to_str().ok_or("the path has characters that cannot be sent")?.to_owned())
    };
    let request = ImportModel { path: whole(path)?, id: name, link: !copy, mmproj: mmproj.map(whole).transpose()? };
    let answer = context.connect().await?.post("/models/import", &request).await?;
    if context.json {
        show::json(&answer);
        return Ok(());
    }
    let model: InstalledModel = serde_json::from_value(answer)?;
    let kind = format!("{}, {}", show::format_name(model.format), show::bytes(model.total_bytes));
    show::note(format!("{} {} is installed ({kind})", paint(GOOD, "✓"), paint(STRONG, model.id)));
    if !copy && matches!(model.source, ModelSource::Import { linked: false, .. }) {
        show::note("Windows allowed no link to the original, so the runner keeps the files itself.");
    }
    Ok(())
}

pub async fn send(context: &Context, model: &str, peer: &str) -> Result<()> {
    let client = context.running().await?;
    let request = SendModel { model: model.to_owned(), peer: peer.to_owned() };
    let mut progress: TransferProgress = serde_json::from_value(client.post("/cluster/send", &request).await?)?;
    let mut live = Live::new();
    while !progress.state.is_final() {
        let name = format!("{} to {}", progress.model_id, progress.peer);
        draw(&mut live, &name, progress.state, progress.sent_bytes, progress.total_bytes, progress.bytes_per_second);
        tokio::select! {
            () = tokio::time::sleep(Duration::from_millis(150)) => {}
            _ = tokio::signal::ctrl_c() => {
                let _ = client.delete(&format!("/downloads/{}", escape(&progress.id))).await;
                live.clear();
                return Err("stopped; the same command continues from here".into());
            }
        }
        let state: ClusterState = serde_json::from_value(client.get("/cluster/state").await?)?;
        let known = state.transfers.into_iter().find(|known| known.id == progress.id);
        progress = known.ok_or("the runner has lost the transfer")?;
    }
    live.clear();
    if progress.state != DownloadState::Completed {
        return Err(progress.error.unwrap_or_else(|| "the transfer was stopped".into()).into());
    }
    if context.json {
        show::json(&progress);
    } else {
        show::note(format!(
            "{} {} is now on {} too",
            paint(GOOD, "✓"),
            paint(STRONG, &progress.model_id),
            progress.peer
        ));
    }
    Ok(())
}
