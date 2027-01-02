//! Works out which files make up a model, and where to fetch them.
//!
//! The Pengby Model Hub is asked first. When it cannot be reached, the catalog built into
//! the binary takes over, so the runner never depends on the hub being up.

use crate::{Result, StoreError, catalog, paths};
use runner_protocol::manage::{Capabilities, CatalogModel, ModelFormat, ModelTier, ModelVariant, RemoteFile};
use serde::Deserialize;
use serde_json::Value;
use std::sync::{PoisonError, RwLock};
use std::time::{Duration, Instant};
use tokio::sync::Mutex;
use url::Url;

pub const DEFAULT_HUB_URL: &str = "https://pengby.com/api/v1/local-models";
pub const DEFAULT_WEIGHTS_URL: &str = "https://huggingface.co";

const HUB_DEADLINE: Duration = Duration::from_secs(5);
const CATALOG_LIFETIME: Duration = Duration::from_secs(300);
/// How long the built-in list stands in for a hub that did not answer, before it is asked again.
const FALLBACK_LIFETIME: Duration = Duration::from_secs(30);
const USER_AGENT: &str = concat!("pengby-runner/", env!("CARGO_PKG_VERSION"));

/// What the user asked for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelRef {
    Catalog(String),
    /// `hf:org/repo` or `hf:org/repo:quant`.
    HuggingFace {
        repo: String,
        quant: Option<String>,
    },
}

impl std::str::FromStr for ModelRef {
    type Err = StoreError;

    fn from_str(text: &str) -> Result<Self> {
        let bad = || StoreError::BadReference(text.to_owned());
        let Some(rest) = text.trim().strip_prefix("hf:") else {
            let id = text.trim();
            let valid = !id.is_empty() && id.split(':').count() <= 2 && id.split(':').all(word);
            return if valid { Ok(Self::Catalog(id.to_owned())) } else { Err(bad()) };
        };
        let (repo, quant) = match rest.split_once(':') {
            Some((repo, quant)) => (repo, Some(quant)),
            None => (rest, None),
        };
        let (org, name) = repo.split_once('/').ok_or_else(bad)?;
        if !word(org) || !word(name) || quant.is_some_and(|q| !word(q)) {
            return Err(bad());
        }
        Ok(Self::HuggingFace { repo: repo.to_owned(), quant: quant.map(str::to_owned) })
    }
}

/// True for text that stays one harmless segment of an address or a path.
fn word(text: &str) -> bool {
    !text.is_empty()
        && !text.starts_with('.')
        && !text.contains("..")
        && text.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
}

/// Everything needed to install one model.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedModel {
    pub id: String,
    pub format: ModelFormat,
    pub quantization: String,
    /// Empty when it can only be read from the files themselves.
    pub architecture: String,
    pub repo: String,
    pub revision: String,
    pub files: Vec<RemoteFile>,
    /// Where the hub says each of the files is. Empty if all of them come from `repo`.
    pub links: Vec<Url>,
    pub capabilities: Option<Capabilities>,
    pub context_length: Option<u32>,
}

impl ResolvedModel {
    pub fn total_bytes(&self) -> u64 {
        self.files.iter().map(|f| f.size).sum()
    }
}

#[derive(Debug, Clone)]
pub struct HubConfig {
    pub hub_url: String,
    pub weights_url: String,
    /// Sent to `weights_url` only, for gated repositories.
    pub token: Option<String>,
}

impl HubConfig {
    /// Reads `PENGBY_RUNNER_HUB_URL`, `PENGBY_RUNNER_WEIGHTS_URL` and `PENGBY_RUNNER_HF_TOKEN`.
    pub fn from_env() -> Self {
        let read = |name: &str| std::env::var(name).ok().filter(|v| !v.trim().is_empty());
        Self {
            hub_url: read("PENGBY_RUNNER_HUB_URL").unwrap_or_else(|| DEFAULT_HUB_URL.to_owned()),
            weights_url: read("PENGBY_RUNNER_WEIGHTS_URL").unwrap_or_else(|| DEFAULT_WEIGHTS_URL.to_owned()),
            token: read("PENGBY_RUNNER_HF_TOKEN"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CatalogOrigin {
    Hub,
    BuiltIn,
}

pub struct HubClient {
    http: reqwest::Client,
    config: HubConfig,
    hub_url: RwLock<String>,
    cached: Mutex<Option<(Instant, CatalogOrigin, Vec<CatalogModel>)>>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum HubReply {
    /// Pengby Cloud. Each entry is read by itself, so that one of a kind that this version
    /// does not know hides no others.
    Items {
        items: Vec<Value>,
    },
    Wrapped {
        models: Vec<CatalogModel>,
    },
    Bare(Vec<CatalogModel>),
}

/// A model in the list of Pengby Cloud.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct HubModel {
    slug: String,
    display_name: String,
    family: String,
    license: String,
    tier: ModelTier,
    #[serde(default)]
    capabilities: Capabilities,
    context_length: u32,
    #[serde(default)]
    parameter_label: String,
    variants: Vec<HubVariant>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct HubVariant {
    tag: String,
    /// Not only those that the runner can use.
    format: String,
    quantization: String,
    total_bytes: u64,
    #[serde(alias = "upstreamHfRepo")]
    upstream_repo: String,
    upstream_revision: String,
}

/// The files of one variant.
#[derive(Deserialize)]
struct HubManifest {
    variant: HubVariant,
    files: Vec<HubFile>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct HubFile {
    filename: String,
    size_bytes: u64,
    sha256: String,
    /// Relative to the hub, or the address of another server.
    url: String,
}

impl HubModel {
    fn into_catalog(self) -> CatalogModel {
        let known = catalog::find(&self.slug);
        let variants = self.variants.into_iter().filter_map(|variant| {
            let format = variant.known_format()?;
            // The hub does not say what the weights declare. Without it, the native engine is
            // not chosen by itself, which is right for a model that nobody has tried with it.
            let of_format = |v: &&ModelVariant| v.format == format;
            let same =
                known.and_then(|k| k.variants.iter().filter(of_format).find(|v| v.repo == variant.upstream_repo));
            let like = same.or_else(|| known.and_then(|k| k.variants.iter().find(of_format)));
            Some(ModelVariant {
                format,
                // The folder of a model follows this name, and must not depend on who was asked.
                quantization: same.map_or(variant.quantization, |v| v.quantization.clone()),
                architecture: like.map(|v| v.architecture.clone()).unwrap_or_default(),
                repo: variant.upstream_repo,
                revision: variant.upstream_revision,
                total_bytes: variant.total_bytes,
                files: Vec::new(),
                tag: Some(variant.tag),
            })
        });
        CatalogModel {
            variants: variants.collect(),
            id: self.slug,
            name: self.display_name,
            family: self.family,
            tier: self.tier,
            capabilities: self.capabilities,
            parameters: known.map_or_else(|| parameters(&self.parameter_label), |k| k.parameters),
            context_length: self.context_length,
            license: self.license,
            is_moe: self.parameter_label.to_ascii_lowercase().contains("moe"),
        }
    }
}

impl HubVariant {
    fn known_format(&self) -> Option<ModelFormat> {
        serde_json::from_value(Value::from(self.format.as_str())).ok()
    }
}

/// The number that a label such as `0.6B`, `E4B` or `30B MoE` stands for. Zero if it has none.
fn parameters(label: &str) -> u64 {
    let digits = label.trim_start_matches(|c: char| !c.is_ascii_digit());
    let end = digits.find(|c: char| !c.is_ascii_digit() && c != '.').unwrap_or(digits.len());
    let unit = match digits[end..].chars().next() {
        Some('K' | 'k') => 1e3,
        Some('M' | 'm') => 1e6,
        Some('B' | 'b') => 1e9,
        Some('T' | 't') => 1e12,
        _ => return 0,
    };
    digits[..end].parse::<f64>().map_or(0, |number| (number * unit).round() as u64)
}

#[derive(Deserialize)]
struct RepoInfo {
    sha: String,
}

#[derive(Deserialize)]
struct TreeItem {
    #[serde(rename = "type")]
    kind: String,
    path: String,
    #[serde(default)]
    size: u64,
    lfs: Option<LargeFile>,
}

#[derive(Deserialize)]
struct LargeFile {
    oid: String,
}

impl HubClient {
    pub fn new(config: HubConfig) -> Result<Self> {
        let http = reqwest::Client::builder()
            .user_agent(USER_AGENT)
            // HTTP/2 would send all segments of all downloads through one connection, and that
            // is slow when the server is far away.
            .http1_only()
            .connect_timeout(Duration::from_secs(10))
            .read_timeout(Duration::from_secs(30))
            .build()?;
        Ok(Self { http, hub_url: RwLock::new(config.hub_url.clone()), config, cached: Mutex::new(None) })
    }

    pub fn hub_url(&self) -> String {
        self.hub_url.read().unwrap_or_else(PoisonError::into_inner).clone()
    }

    /// Asks another hub from now on.
    pub async fn set_hub_url(&self, url: &str) -> Result<()> {
        let valid = Url::parse(url).is_ok_and(|url| matches!(url.scheme(), "http" | "https") && url.has_host());
        if !valid {
            return Err(StoreError::BadReference(url.to_owned()));
        }
        url.clone_into(&mut self.hub_url.write().unwrap_or_else(PoisonError::into_inner));
        *self.cached.lock().await = None;
        Ok(())
    }

    pub(crate) fn http(&self) -> &reqwest::Client {
        &self.http
    }

    pub(crate) fn token(&self) -> Option<&str> {
        self.config.token.as_deref()
    }

    /// The model catalog, from the hub if it answers and from the binary if not.
    ///
    /// Hub entries replace built-in ones with the same id. Built-in models the hub does not
    /// list stay available.
    pub async fn catalog(&self) -> (CatalogOrigin, Vec<CatalogModel>) {
        let mut cached = self.cached.lock().await;
        if let Some((at, origin, models)) = cached.as_ref()
            && at.elapsed() < if *origin == CatalogOrigin::Hub { CATALOG_LIFETIME } else { FALLBACK_LIFETIME }
        {
            return (*origin, models.clone());
        }
        let (origin, models) = match self.fetch_catalog().await {
            Ok(mut models) => {
                let extra: Vec<_> =
                    catalog::built_in().iter().filter(|b| !models.iter().any(|m| m.id == b.id)).cloned().collect();
                models.extend(extra);
                (CatalogOrigin::Hub, models)
            }
            Err(error) => {
                tracing::debug!(%error, "model hub unavailable, using the built-in catalog");
                (CatalogOrigin::BuiltIn, catalog::built_in().to_vec())
            }
        };
        *cached = Some((Instant::now(), origin, models.clone()));
        (origin, models)
    }

    async fn fetch_catalog(&self) -> Result<Vec<CatalogModel>> {
        let reply = self.http.get(self.hub_url()).timeout(HUB_DEADLINE).send().await?;
        let reply: HubReply = checked(reply)?.json().await?;
        let models = match reply {
            HubReply::Wrapped { models } | HubReply::Bare(models) => models,
            HubReply::Items { items } => {
                let read = |item| {
                    serde_json::from_value::<HubModel>(item)
                        .inspect_err(|error| tracing::warn!(%error, "ignoring a hub entry that cannot be read"))
                        .ok()
                };
                let models = items.into_iter().filter_map(read).map(HubModel::into_catalog);
                // Some models have only files that no engine here can use.
                models.filter(|model| !model.variants.is_empty()).collect()
            }
        };
        if models.is_empty() {
            return Err(StoreError::BadReply("the hub's catalog is empty".into()));
        }
        // The hub decides what to list, but not where files may be written.
        Ok(models.into_iter().filter(is_sound).collect())
    }

    /// Finds the files for `reference`. `format` and `prefer_mlx` work as in
    /// [`catalog::choose_variant`].
    pub async fn resolve(
        &self,
        reference: &ModelRef,
        format: Option<ModelFormat>,
        prefer_mlx: bool,
    ) -> Result<ResolvedModel> {
        match reference {
            ModelRef::Catalog(id) => {
                let (_, models) = self.catalog().await;
                let model = models
                    .iter()
                    .find(|m| m.id.eq_ignore_ascii_case(id))
                    .ok_or_else(|| StoreError::UnknownModel { id: id.clone(), similar: similar(id, &models) })?;
                let variant = catalog::choose_variant(model, format, prefer_mlx)
                    .ok_or_else(|| StoreError::NoUsableFiles(format!("`{id}` is not available in that format")))?;
                let resolved = |variant: &ModelVariant| ResolvedModel {
                    id: model.id.clone(),
                    format: variant.format,
                    quantization: variant.quantization.clone(),
                    architecture: variant.architecture.clone(),
                    repo: variant.repo.clone(),
                    revision: variant.revision.clone(),
                    files: variant.files.clone(),
                    links: Vec::new(),
                    capabilities: Some(model.capabilities),
                    context_length: Some(model.context_length),
                };
                let Some(tag) = &variant.tag else { return Ok(resolved(variant)) };
                let error = match self.manifest(&model.id, variant.format, tag).await {
                    Ok(Manifest { repo, revision, files, links }) => {
                        return Ok(ResolvedModel { repo, revision, files, links, ..resolved(variant) });
                    }
                    Err(error) => error,
                };
                // The list was read a while ago, or the hub has trouble with this model only.
                let own =
                    catalog::find(&model.id).and_then(|m| catalog::choose_variant(m, Some(variant.format), false));
                let own = if variant.files.is_empty() { own } else { Some(variant) };
                let own = own.ok_or_else(|| {
                    tracing::warn!(model = %model.id, %error, "the hub did not say which files to fetch");
                    error
                })?;
                tracing::info!(model = %model.id, "the hub did not say which files to fetch, using the known ones");
                Ok(resolved(own))
            }
            ModelRef::HuggingFace { repo, quant } => self.resolve_repo(repo, quant.as_deref(), format).await,
        }
    }

    /// Asks the hub for the files of one variant. Nothing of a reply that has a flaw is used.
    async fn manifest(&self, id: &str, format: ModelFormat, tag: &str) -> Result<Manifest> {
        let bad = |reason: String| StoreError::BadReply(format!("the hub's file list for `{id}` {reason}"));
        let hub = Url::parse(&self.hub_url()).map_err(|e| StoreError::BadReply(e.to_string()))?;
        let mut address = hub.clone();
        address
            .path_segments_mut()
            .map_err(|()| StoreError::BadReply("the hub's address cannot hold a path".into()))?
            .pop_if_empty()
            .extend([id, "manifests", tag]);
        let name = if format == ModelFormat::Mlx { "mlx" } else { "gguf" };
        address.query_pairs_mut().append_pair("format", name);
        let reply = self.http.get(address).timeout(HUB_DEADLINE).send().await?;
        let reply: HubManifest = checked(reply)?.json().await?;

        if reply.variant.known_format() != Some(format) {
            return Err(bad(format!("is for the format {}", reply.variant.format)));
        }
        let (repo, revision) = (reply.variant.upstream_repo, reply.variant.upstream_revision);
        if !is_source(&repo, &revision) {
            return Err(bad(format!("names an impossible source, `{repo}` at `{revision}`")));
        }
        let (mut files, mut links) = (Vec::<RemoteFile>::new(), Vec::new());
        for file in reply.files {
            if !paths::is_model_data(&file.filename) || files.iter().any(|known| known.name == file.filename) {
                return Err(bad(format!("cannot contain `{}`", file.filename)));
            }
            if file.sha256.len() != 64 || !file.sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(bad(format!("has no SHA-256 for `{}`", file.filename)));
            }
            let link =
                hub.join(&file.url).ok().filter(|url| matches!(url.scheme(), "http" | "https") && url.has_host());
            links.push(link.ok_or_else(|| bad(format!("has no usable address for `{}`", file.filename)))?);
            files.push(RemoteFile { name: file.filename, size: file.size_bytes, sha256: Some(file.sha256) });
        }
        if files.is_empty() {
            return Err(bad("is empty".into()));
        }
        Ok(Manifest { repo, revision, files, links })
    }

    async fn resolve_repo(
        &self,
        repo: &str,
        quant: Option<&str>,
        format: Option<ModelFormat>,
    ) -> Result<ResolvedModel> {
        let base = self.config.weights_url.trim_end_matches('/');
        let info = self.weights_json(&format!("{base}/api/models/{repo}")).await;
        let info: RepoInfo = match info {
            Err(StoreError::HttpStatus { status: 401 | 403 | 404, .. }) => {
                return Err(StoreError::UnknownRepository(repo.to_owned()));
            }
            other => other?.0,
        };
        if info.sha.len() != 40 || !info.sha.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(StoreError::BadReply(format!("`{}` is not a revision", info.sha)));
        }
        let mut files = Vec::new();
        let mut next = Some(format!("{base}/api/models/{repo}/tree/{}?recursive=true", info.sha));
        // Long listings come in pages. No real model needs more than a few.
        for _ in 0..20 {
            let Some(url) = next.take() else { break };
            let (items, following): (Vec<TreeItem>, _) = self.weights_json(&url).await?;
            files.extend(items.into_iter().filter(|i| i.kind == "file").map(|item| RemoteFile {
                name: item.path,
                size: item.size,
                sha256: item.lfs.map(|lfs| lfs.oid),
            }));
            next = following.filter(|link| same_origin(link, base));
        }
        let choice = choose_files(repo, files, quant, format)?;
        let label = quant.map(|q| format!(":{q}")).unwrap_or_default();
        Ok(ResolvedModel {
            id: format!("hf:{repo}{label}"),
            format: choice.format,
            quantization: choice.quantization,
            architecture: String::new(),
            repo: repo.to_owned(),
            revision: info.sha,
            files: choice.files,
            links: Vec::new(),
            capabilities: None,
            context_length: None,
        })
    }

    async fn weights_json<T: serde::de::DeserializeOwned>(&self, url: &str) -> Result<(T, Option<String>)> {
        let mut request = self.http.get(url);
        if let Some(token) = self.token() {
            request = request.bearer_auth(token);
        }
        let reply = checked(request.send().await?)?;
        let next = reply.headers().get("link").and_then(|v| v.to_str().ok()).and_then(next_link);
        Ok((reply.json().await?, next))
    }

    /// The only server that may see the token for gated repositories.
    pub(crate) fn weights_origin(&self) -> Option<url::Origin> {
        Url::parse(&self.config.weights_url).ok().map(|url| url.origin())
    }

    /// The address of one file at a pinned revision.
    pub fn file_url(&self, repo: &str, revision: &str, name: &str) -> Result<Url> {
        let mut url = Url::parse(&self.config.weights_url).map_err(|e| StoreError::BadReply(e.to_string()))?;
        url.path_segments_mut()
            .map_err(|()| StoreError::BadReply("the weights address cannot hold a path".into()))?
            .pop_if_empty()
            .extend(repo.split('/'))
            .push("resolve")
            .push(revision)
            .extend(name.split('/'));
        Ok(url)
    }
}

struct Manifest {
    repo: String,
    revision: String,
    files: Vec<RemoteFile>,
    links: Vec<Url>,
}

pub(crate) fn checked(reply: reqwest::Response) -> Result<reqwest::Response> {
    if reply.status().is_success() {
        return Ok(reply);
    }
    // Drop the query: redirect targets can carry signed credentials.
    let mut url = reply.url().clone();
    url.set_query(None);
    Err(StoreError::HttpStatus { status: reply.status().as_u16(), url: url.into() })
}

/// A few names from the catalog that someone may have meant, such as `qwen3:4b` for `qwen3`.
fn similar(id: &str, models: &[CatalogModel]) -> Vec<String> {
    let family = id.split(':').next().unwrap_or(id).to_ascii_lowercase();
    let matches = models.iter().map(|model| &model.id).filter(|known| known.to_ascii_lowercase().starts_with(&family));
    matches.take(5).cloned().collect()
}

/// Whether this can be a repository and one of its revisions.
fn is_source(repo: &str, revision: &str) -> bool {
    let repo_ok = matches!(format!("hf:{repo}").parse(), Ok(ModelRef::HuggingFace { quant: None, .. }));
    repo_ok && !revision.is_empty() && revision.bytes().all(|b| b.is_ascii_alphanumeric())
}

fn is_sound(model: &CatalogModel) -> bool {
    let id_ok = matches!(model.id.parse(), Ok(ModelRef::Catalog(_)));
    let variants_ok = !model.variants.is_empty()
        && model.variants.iter().all(|v| {
            // A variant with a tag gets its files later.
            let files_ok = v.tag.as_deref().map_or(!v.files.is_empty(), word);
            is_source(&v.repo, &v.revision) && files_ok && v.files.iter().all(|f| paths::is_model_data(&f.name))
        });
    if !(id_ok && variants_ok) {
        tracing::warn!(id = %model.id, "ignoring a malformed hub entry");
    }
    id_ok && variants_ok
}

fn next_link(header: &str) -> Option<String> {
    header.split(',').find_map(|part| {
        let (target, attributes) = part.split_once(';')?;
        attributes.contains("rel=\"next\"").then(|| target.trim().trim_matches(['<', '>']).to_owned())
    })
}

/// Whether a file comes from the public server of the weights, and not from a copy.
pub(crate) fn is_default_weights(link: &Url) -> bool {
    same_origin(link.as_str(), DEFAULT_WEIGHTS_URL)
}

fn same_origin(link: &str, base: &str) -> bool {
    matches!((Url::parse(link), Url::parse(base)), (Ok(a), Ok(b)) if a.origin() == b.origin())
}

struct FileChoice {
    format: ModelFormat,
    quantization: String,
    files: Vec<RemoteFile>,
}

/// Quantizations to look for when the user names none, best trade-off first.
const PREFERRED_QUANTS: &[&str] = &["Q4_K_M", "Q4_K_S", "Q5_K_M", "Q4_0", "Q6_K", "Q8_0", "F16", "BF16"];

fn choose_files(
    repo: &str,
    files: Vec<RemoteFile>,
    quant: Option<&str>,
    format: Option<ModelFormat>,
) -> Result<FileChoice> {
    let files: Vec<RemoteFile> = files.into_iter().filter(|f| paths::is_model_data(&f.name)).collect();
    let has = |suffix: &str| files.iter().any(|f| f.name.to_ascii_lowercase().ends_with(suffix));
    let none = |reason: String| StoreError::NoUsableFiles(format!("{repo}: {reason}"));

    if has(".gguf") && format != Some(ModelFormat::Mlx) {
        let sets = gguf_sets(&files);
        let wanted = |quant: &str| {
            let quant = quant.to_ascii_lowercase();
            // Prefer the shortest name, so Q4_K does not select a Q4_K_M or an "uncensored" file.
            sets.iter().filter(|(stem, _)| has_word(stem, &quant)).min_by_key(|(stem, _)| stem.len())
        };
        let (stem, set) = match quant {
            Some(quant) => wanted(quant).ok_or_else(|| {
                let names: Vec<&str> = sets.iter().map(|(stem, _)| stem.as_str()).collect();
                none(format!("no GGUF file matches `{quant}`; it has {}", names.join(", ")))
            })?,
            None => PREFERRED_QUANTS
                .iter()
                .find_map(|q| wanted(q))
                .or_else(|| sets.first())
                .ok_or_else(|| none("it has no complete GGUF model".into()))?,
        };
        let quantization = PREFERRED_QUANTS
            .iter()
            .find(|q| has_word(stem, &q.to_ascii_lowercase()))
            .map(|q| (*q).to_owned())
            .or_else(|| quant.map(str::to_uppercase))
            .unwrap_or_else(|| "unknown".to_owned());
        return Ok(FileChoice { format: ModelFormat::Gguf, quantization, files: set.clone() });
    }
    if format == Some(ModelFormat::Gguf) {
        return Err(none("it has no GGUF files".into()));
    }
    let top_level: Vec<RemoteFile> = files.into_iter().filter(|f| !f.name.contains('/')).collect();
    let named = |name: &str| top_level.iter().any(|f| f.name == name);
    if !top_level.iter().any(|f| f.name.ends_with(".safetensors")) {
        return Err(none("it has neither GGUF nor safetensors weights".into()));
    }
    if !named("config.json") || !named("tokenizer.json") {
        return Err(none("config.json or tokenizer.json is missing".into()));
    }
    Ok(FileChoice { format: ModelFormat::Mlx, quantization: quant.unwrap_or("unknown").to_owned(), files: top_level })
}

/// True if `word` occurs in `text` with no letter, digit or `_` right next to it.
fn has_word(text: &str, word: &str) -> bool {
    let text = text.to_ascii_lowercase();
    let joined = |c: Option<char>| c.is_some_and(|c| c.is_ascii_alphanumeric() || c == '_');
    text.match_indices(word)
        .any(|(at, _)| !joined(text[..at].chars().next_back()) && !joined(text[at + word.len()..].chars().next()))
}

/// The name of a GGUF file without its extension, which some programs write in capitals.
pub(crate) fn gguf_stem(name: &str) -> Option<&str> {
    name.rsplit_once('.').filter(|(_, extension)| extension.eq_ignore_ascii_case("gguf")).map(|(stem, _)| stem)
}

/// Whether a GGUF file is a vision projector, by its name. It turns images into something that a
/// model can read, and is no model itself.
pub fn is_mmproj_name(name: &str) -> bool {
    let base = name.rsplit('/').next().unwrap_or(name).to_ascii_lowercase();
    gguf_stem(&base).is_some()
        && (base.starts_with("mmproj") || [".mmproj", "-mmproj", "_mmproj"].iter().any(|mark| base.contains(mark)))
}

/// Splits `name-00001-of-00003.gguf` into its stem, part number and part count.
pub(crate) fn split_part(name: &str) -> Option<(&str, u32, u32)> {
    let stem = gguf_stem(name)?;
    let (rest, count) = stem.rsplit_once("-of-")?;
    let (base, part) = rest.rsplit_once('-')?;
    (count.len() == 5 && part.len() == 5).then_some((base, part.parse().ok()?, count.parse().ok()?))
}

/// Groups GGUF files into models: single files, and split sets with every part present.
/// Vision projectors and calibration data are not models.
fn gguf_sets(files: &[RemoteFile]) -> Vec<(String, Vec<RemoteFile>)> {
    let mut sets: Vec<(String, Vec<RemoteFile>)> = Vec::new();
    for file in files.iter().filter(|f| gguf_stem(&f.name).is_some()) {
        let base = file.name.rsplit('/').next().unwrap_or(&file.name).to_ascii_lowercase();
        if is_mmproj_name(&base) || base.contains("imatrix") {
            continue;
        }
        match split_part(&file.name) {
            Some((stem, 1, count)) => {
                let part = |n: u32| {
                    let name = format!("{stem}-{n:05}-of-{count:05}.gguf");
                    files.iter().find(|f| f.name.eq_ignore_ascii_case(&name)).cloned()
                };
                if let Some(parts) = (1..=count).map(part).collect::<Option<Vec<_>>>() {
                    sets.push((stem.to_owned(), parts));
                }
            }
            Some(_) => {}
            None => sets.push((file.name[..file.name.len() - 5].to_owned(), vec![file.clone()])),
        }
    }
    sets
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn another_hub_replaces_the_cached_catalog() {
        let config = |url: &str| HubConfig { hub_url: url.into(), weights_url: url.into(), token: None };
        // Nothing listens at this port, so both lists are the built-in one.
        let hub = HubClient::new(config("http://127.0.0.1:1/a")).unwrap();
        assert_eq!(hub.catalog().await.0, CatalogOrigin::BuiltIn);
        assert!(hub.cached.lock().await.is_some());
        hub.set_hub_url("http://127.0.0.1:1/b").await.unwrap();
        assert_eq!((hub.hub_url().as_str(), hub.cached.lock().await.is_none()), ("http://127.0.0.1:1/b", true));
        for url in ["file:///etc/passwd", "hub", ""] {
            assert!(hub.set_hub_url(url).await.is_err(), "{url}");
        }
    }

    fn file(name: &str) -> RemoteFile {
        RemoteFile { name: name.into(), size: 1, sha256: None }
    }

    fn names(files: &[RemoteFile]) -> Vec<&str> {
        files.iter().map(|f| f.name.as_str()).collect()
    }

    fn choose(files: &[&str], quant: Option<&str>) -> Result<FileChoice> {
        choose_files("o/r", files.iter().map(|n| file(n)).collect(), quant, None)
    }

    #[test]
    fn references_parse_strictly() {
        let parse = |t: &str| t.parse::<ModelRef>();
        assert_eq!(parse("qwen3:0.6b").unwrap(), ModelRef::Catalog("qwen3:0.6b".into()));
        assert_eq!(
            parse("hf:Qwen/Qwen3-8B-GGUF:Q8_0").unwrap(),
            ModelRef::HuggingFace { repo: "Qwen/Qwen3-8B-GGUF".into(), quant: Some("Q8_0".into()) }
        );
        for bad in
            ["", "hf:", "hf:only", "hf:a/b/c", "hf:../b", "hf:a/..", "hf:a/b:", "a:b:c", "a/b", "hf:a/b?x", "x y"]
        {
            assert!(parse(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn picks_the_requested_quant_or_a_good_default() {
        let files = ["m-Q8_0.gguf", "m-Q4_K_M.gguf", "m-Q4_K_L.gguf", "mmproj-F16.gguf", "m-imatrix.gguf", "README.md"];
        assert_eq!(names(&choose(&files, None).unwrap().files), ["m-Q4_K_M.gguf"]);
        let choice = choose(&files, Some("q8_0")).unwrap();
        assert_eq!((names(&choice.files), choice.quantization.as_str()), (vec!["m-Q8_0.gguf"], "Q8_0"));
        assert_eq!(names(&choose(&files, Some("Q4_K_L")).unwrap().files), ["m-Q4_K_L.gguf"]);
        let error = choose(&files, Some("Q4_K")).err().unwrap().to_string();
        assert!(error.contains("m-Q8_0"), "{error}");
        assert!(choose(&["mmproj-F16.gguf"], None).is_err());
    }

    #[test]
    fn projectors_are_told_from_models() {
        for name in [
            "mmproj-Qwen3.8-27B-Q8_0.gguf",
            "RVN-Q4_K_M-multilingual.mmproj-Qwen3.8-27B-Q8_0.gguf",
            "mmproj-BF16.gguf",
            "MMPROJ-F16.GGUF",
            "gemma-3-4b-it-mmproj.gguf",
            "model_mmproj_f16.gguf",
            "vision/mmproj-F16.gguf",
        ] {
            assert!(is_mmproj_name(name), "{name}");
        }
        for name in
            ["RVN-Q4_K_M-multilingual.gguf", "mmproj.json", "mmproj-F16.safetensors", "ammproj.gguf", "mmproj/m.gguf"]
        {
            assert!(!is_mmproj_name(name), "{name}");
        }
        assert_eq!(names(&choose(&["m-Q4_K_M.gguf", "m.mmproj-Q4_K_M.gguf"], None).unwrap().files), ["m-Q4_K_M.gguf"]);
    }

    #[test]
    fn split_models_are_taken_whole_or_not_at_all() {
        let complete = ["big-Q4_K_M-00002-of-00002.gguf", "big-Q4_K_M-00001-of-00002.gguf"];
        assert_eq!(
            names(&choose(&complete, None).unwrap().files),
            ["big-Q4_K_M-00001-of-00002.gguf", "big-Q4_K_M-00002-of-00002.gguf"]
        );
        assert!(choose(&complete[..1], None).is_err());
        assert!(choose(&complete[1..], None).is_err());
    }

    #[test]
    fn safetensors_repositories_leave_code_behind() {
        let files = [
            "config.json",
            "tokenizer.json",
            "model.safetensors",
            "modeling_x.py",
            "pytorch_model.bin",
            "onnx/config.json",
        ];
        let choice = choose(&files, None).unwrap();
        assert_eq!(choice.format, ModelFormat::Mlx);
        assert_eq!(names(&choice.files), ["config.json", "tokenizer.json", "model.safetensors"]);
        assert!(choose(&["model.safetensors", "config.json"], None).is_err());
        assert!(choose(&["pytorch_model.bin"], None).is_err());
    }

    #[test]
    fn file_addresses_are_escaped_and_pinned() {
        let hub = HubClient::new(HubConfig {
            hub_url: DEFAULT_HUB_URL.into(),
            weights_url: DEFAULT_WEIGHTS_URL.into(),
            token: None,
        })
        .unwrap();
        let url = hub.file_url("o/r", "abc", "sub/a file#1.gguf").unwrap();
        assert_eq!(url.as_str(), "https://huggingface.co/o/r/resolve/abc/sub/a%20file%231.gguf");
    }

    #[test]
    fn page_links_are_followed_on_the_same_host_only() {
        let header = "<https://huggingface.co/api/x?cursor=2>; rel=\"next\"";
        let link = next_link(header).unwrap();
        assert!(same_origin(&link, DEFAULT_WEIGHTS_URL));
        assert!(!same_origin("https://evil.example/x", DEFAULT_WEIGHTS_URL));
        assert_eq!(next_link("<https://a/b>; rel=\"prev\""), None);
    }

    #[test]
    fn labels_tell_the_number_of_parameters() {
        let labels = ["0.6B", "137M", "E4B", "30B MoE", "21b", "1.5T", "", "large", "7", "8x7B"].map(parameters);
        assert_eq!(
            labels,
            [600_000_000, 137_000_000, 4_000_000_000, 30_000_000_000, 21_000_000_000, 1_500_000_000_000, 0, 0, 0, 0]
        );
    }

    #[test]
    fn hub_entries_with_unsafe_contents_are_ignored() {
        let good = catalog::built_in()[0].clone();
        assert!(is_sound(&good));
        let mut script = good.clone();
        script.variants[0].files[0].name = "setup.py".into();
        let mut repo = good.clone();
        repo.variants[0].repo = "../../x".into();
        let mut empty = good.clone();
        empty.variants.clear();
        assert!(!is_sound(&script) && !is_sound(&repo) && !is_sound(&empty));
        // Without files, a variant has to say how to ask for them.
        let mut listed = good;
        listed.variants.iter_mut().for_each(|variant| variant.files.clear());
        assert!(!is_sound(&listed));
        for (tag, sound) in [("q8_0", true), ("..", false), ("a/b", false), ("", false)] {
            listed.variants.iter_mut().for_each(|variant| variant.tag = Some(tag.into()));
            assert_eq!(is_sound(&listed), sound, "{tag:?}");
        }
    }
}
