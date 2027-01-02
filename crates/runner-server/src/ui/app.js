// The dashboard of the runner. Plain browser code without dependencies.
//
// Everything that comes from the server is inserted as text, never as markup.
"use strict";

(() => {
  // ------------------------------------------------------------ theme, before anything is drawn

  const root = document.documentElement;
  const saved = (key) => {
    try { return localStorage.getItem(`pengby-runner:${key}`); } catch { return null; }
  };
  const save = (key, value) => {
    try { localStorage.setItem(`pengby-runner:${key}`, value); } catch { /* private windows */ }
  };
  if (["dark", "light"].includes(saved("theme"))) root.dataset.theme = saved("theme");
  const isLight = () =>
    (root.dataset.theme ?? (matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark")) === "light";

  // ------------------------------------------------------------ elements

  const SVG = "http://www.w3.org/2000/svg";

  function fill(node, attributes, children) {
    for (const [name, value] of Object.entries(attributes ?? {})) {
      if (value === undefined || value === null || value === false) continue;
      if (name.startsWith("on")) node.addEventListener(name.slice(2), value);
      else if (name === "value") node.value = value;
      else node.setAttribute(name, value === true ? "" : value);
    }
    node.append(...children.flat(3).filter((child) => child !== undefined && child !== null && child !== false));
    return node;
  }
  const h = (tag, attributes, ...children) => fill(document.createElement(tag), attributes, children);
  const s = (tag, attributes, ...children) => fill(document.createElementNS(SVG, tag), attributes, children);

  const PATHS = {
    models: "M12 3 4 7v10l8 4 8-4V7zM4 7l8 4 8-4M12 11v10",
    playground: "M21 12a8 8 0 0 1-8 8H4l2-3a8 8 0 1 1 15-5zM9 11h7M9 14h4",
    activity: "M4 20V10M10 20V4M16 20v-7M22 20H2",
    cluster: "M9 5a3 3 0 1 0 6 0 3 3 0 0 0-6 0M2 18a3 3 0 1 0 6 0 3 3 0 0 0-6 0M16 18a3 3 0 1 0 6 0 3 3 0 0 0-6 0M10.5 7.7 6.5 15.3M13.5 7.7l4 7.6M8 18h8",
    cache: "M13 2 4 14h7l-1 8 9-12h-7z",
    connect: "m8 7-5 5 5 5M16 7l5 5-5 5M14 4l-4 16",
    settings: "M4 7h9M19 7h1M4 17h1M11 17h9M13 7a3 3 0 1 0 6 0 3 3 0 0 0-6 0M5 17a3 3 0 1 0 6 0 3 3 0 0 0-6 0",
    good: "m5 12.5 4.5 4.5L19 7.5",
    warn: "M12 4 2.5 20h19zM12 10v4.5M12 17.3v.2",
    danger: "M6 6l12 12M18 6 6 18",
    info: "M12 11v6M12 7v.2",
    link: "M9 15l6-6M8 11l-2 2a3.5 3.5 0 0 0 5 5l2-2M16 13l2-2a3.5 3.5 0 0 0-5-5l-2 2",
  };
  const icon = (name) =>
    s("svg", { viewBox: "0 0 24 24", fill: "none", stroke: "currentColor", "stroke-width": 1.9, "stroke-linecap": "round", "stroke-linejoin": "round", "aria-hidden": "true" },
      s("path", { d: PATHS[name] }));

  /** A place whose content changes. It is only rebuilt when `state` differs, and keeps the focus. */
  function slot(attributes) {
    const node = h("div", attributes);
    let last;
    node.show = (state, build) => {
      const now = JSON.stringify(state);
      if (now === last) return;
      last = now;
      const focused = node.contains(document.activeElement) ? document.activeElement.dataset.key : undefined;
      node.replaceChildren(...[build()].flat(3).filter(Boolean));
      if (focused) node.querySelector(`[data-key="${CSS.escape(focused)}"]`)?.focus();
    };
    return node;
  }

  // ------------------------------------------------------------ numbers and times

  const number = new Intl.NumberFormat("en-US");
  const compact = new Intl.NumberFormat("en-US", { notation: "compact", maximumFractionDigits: 1 });
  const count = (value) => (value < 10000 ? number.format(value) : compact.format(value));
  const plural = (value, one, many = `${one}s`) => `${count(value)} ${value === 1 ? one : many}`;
  const GIB = 2 ** 30;
  function bytes(value) {
    if (value >= GIB) return `${(value / GIB).toFixed(value >= 100 * GIB ? 0 : 1)} GB`;
    if (value >= 2 ** 20) return `${(value / 2 ** 20).toFixed(0)} MB`;
    return `${Math.ceil(value / 1024)} KB`;
  }
  const speed = (value) => (value === null || value === undefined ? "–" : value >= 100 ? value.toFixed(0) : value.toFixed(1));
  const time = (ms) => (ms === null || ms === undefined ? "–" : ms < 1000 ? `${ms.toFixed(0)} ms` : `${(ms / 1000).toFixed(ms < 10000 ? 2 : 1)} s`);
  const percent = (part, whole) => (whole > 0 ? `${Math.round((100 * part) / whole)}%` : "–");
  function duration(seconds) {
    if (!Number.isFinite(seconds)) return "–";
    if (seconds < 60) return `${Math.max(0, Math.round(seconds))} s`;
    if (seconds < 3600) return `${Math.floor(seconds / 60)} min ${Math.round(seconds % 60)} s`;
    if (seconds < 86400) return `${Math.floor(seconds / 3600)} h ${Math.floor((seconds % 3600) / 60)} min`;
    return `${Math.floor(seconds / 86400)} d ${Math.floor((seconds % 86400) / 3600)} h`;
  }
  const ago = (ms) => (Date.now() - ms < 5000 ? "just now" : `${duration((Date.now() - ms) / 1000)} ago`);
  const parameters = (value) => (value ? `${compact.format(value)} parameters` : null);

  // ------------------------------------------------------------ requests

  class Refused extends Error {}

  async function request(method, path, body, signal) {
    const headers = { "x-pengby-ui": "1" };
    if (body !== undefined) headers["content-type"] = "application/json";
    const response = await fetch(path, { method, headers, signal, body: body === undefined ? undefined : JSON.stringify(body) });
    if (response.ok) return response;
    const problem = await response.json().catch(() => null);
    const text = problem?.error?.message ?? problem?.error ?? `The runner answered with status ${response.status}.`;
    if (response.status === 401) {
      lock();
      throw new Refused(text);
    }
    throw new Error(text);
  }
  const api = async (method, path, body) => (await request(method, `/api/v1${path}`, body)).json();

  function toast(text, kind = "good") {
    const node = h("div", { class: `toast ${kind}` }, icon(kind), h("span", {}, text));
    document.getElementById("toasts").append(node);
    setTimeout(() => node.remove(), kind === "danger" ? 9000 : 4000);
  }

  /** Runs what a button does, and shows what went wrong. */
  function act(work, done) {
    return async (event) => {
      const button = event?.currentTarget;
      if (button instanceof HTMLButtonElement) button.disabled = true;
      try {
        await work(event);
        if (done) toast(done);
        await refresh();
      } catch (error) {
        if (!(error instanceof Refused)) toast(error.message, "danger");
      } finally {
        if (button instanceof HTMLButtonElement) button.disabled = false;
      }
    };
  }

  async function copy(text) {
    try {
      await navigator.clipboard.writeText(text);
      toast("Copied");
    } catch {
      // Without HTTPS the clipboard is only open on this computer.
      ask("Copy this text", [h("textarea", { rows: 8, readonly: true, value: text })], "Done");
    }
  }

  /** Asks something in a dialog. `submit` may throw, which keeps the dialog open. */
  function ask(title, content, action, submit, kind = "primary") {
    const problem = h("p", { class: "problem", role: "alert" });
    const go = h("button", { class: kind, type: "submit" }, action);
    const close = () => dialog.close();
    const form = h("form", { method: "dialog" }, h("h2", {}, title), content, problem,
      h("div", { class: "row" }, submit && h("button", { type: "button", onclick: close }, "Cancel"), go));
    const dialog = h("dialog", { onclose: () => dialog.remove() }, form);
    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      if (!submit) return close();
      go.disabled = true;
      problem.textContent = "";
      try {
        await submit();
        close();
        await refresh();
      } catch (error) {
        problem.textContent = error.message;
      }
      go.disabled = false;
    });
    document.body.append(dialog);
    dialog.showModal();
  }

  const field = (label, control, help) => h("label", { class: "field" }, h("span", {}, label), control, help && h("small", {}, help));
  const choice = (options, value, attributes) => {
    const select = h("select", attributes, options.map(([id, label]) => h("option", { value: id }, label)));
    if (value !== undefined && value !== null) select.value = value;
    return select;
  };
  const pill = (kind, label, title) => h("span", { class: `tag pill ${kind}`, title }, icon(kind), label);
  const tag = (label) => h("span", { class: "tag" }, label);
  const empty = (...content) => h("div", { class: "empty" }, content);
  const head = (title, text, ...side) =>
    h("header", { class: "head" }, h("div", {}, h("h1", {}, title), h("p", {}, text)), h("div", { class: "row" }, side));
  const tile = (label, value, note) =>
    h("div", { class: "tile" }, h("div", { class: "label" }, label), h("div", { class: "value" }, value), note && h("small", {}, note));

  /** `used` of `total`. With `tight`, a full bar is a warning. */
  function meter(label, used, total, tight = false) {
    const share = total > 0 ? Math.min(1, used / total) : 0;
    const level = tight && share > 0.95 ? "danger" : tight && share > 0.85 ? "warn" : "";
    const bar = h("i");
    bar.style.width = `${(share * 100).toFixed(1)}%`;
    return h("div", { class: `meter ${level}`, role: "meter", "aria-label": label, "aria-valuemin": 0, "aria-valuemax": 100, "aria-valuenow": Math.round(share * 100) }, bar);
  }

  function table(columns, rows) {
    return h("div", { class: "scroll" }, h("table", {},
      h("thead", {}, h("tr", {}, columns.map(([label, kind]) => h("th", { class: kind, scope: "col" }, label)))),
      h("tbody", {}, rows.map((row) => h("tr", {}, row.map((cell, n) => h("td", { class: columns[n][1] }, cell)))))));
  }

  // ------------------------------------------------------------ frame

  const state = { status: null, hardware: null, view: null, timer: 0, turn: 0 };
  const VIEWS = {};
  const view = () => document.getElementById("view");

  function lock() {
    clearTimeout(state.timer);
    state.view = null;
    document.getElementById("shell").hidden = true;
    document.getElementById("login").hidden = false;
    document.getElementById("login-token").focus();
  }

  function drawFrame() {
    const live = document.getElementById("live");
    const { status, hardware } = state;
    if (!status) {
      live.replaceChildren(h("span", { class: "dot danger" }), "Not reachable");
      return;
    }
    const working = status.active_requests + status.queued_requests;
    const loaded = status.loaded_models.length;
    const text = working ? `Working on ${plural(working, "request")}` : loaded ? `${plural(loaded, "model")} ready` : "Ready";
    live.replaceChildren(h("span", { class: `dot good ${working ? "busy" : ""}` }), text);
    if (hardware) {
      const gpu = hardware.gpus[0];
      const several = hardware.gpus.length > 1 ? `${hardware.gpus.length} × ` : "";
      const [name, memory] = gpu && !hardware.memory.unified
        ? [`${several}${gpu.name}`, gpu.memory_total_bytes]
        : [hardware.cpu.brand || hardware.arch, hardware.memory.total_bytes];
      document.getElementById("hardware").replaceChildren(
        `${name} · ${Math.round(memory / GIB)} GB`,
        h("small", {}, `Version ${status.version}, up ${duration(status.uptime_seconds)}`));
    }
  }

  function drawTheme() {
    const button = document.getElementById("theme");
    button.textContent = isLight() ? "Switch to dark" : "Switch to light";
  }

  /** Asks the server again and updates what is on the screen. */
  async function refresh() {
    clearTimeout(state.timer);
    const current = state.view;
    if (!current) return;
    const turn = ++state.turn;
    try {
      const [status, hardware] = await Promise.all([api("GET", "/status"), api("GET", "/hardware")]);
      Object.assign(state, { status, hardware });
      await current.update?.();
    } catch (error) {
      if (error instanceof Refused) return;
      if (error instanceof TypeError) state.status = null;
      else if (current.problem !== error.message) toast(error.message, "danger");
      current.problem = error.message;
    }
    if (state.view !== current) return;
    drawFrame();
    // Another call may have started in the meantime, which then sets the timer.
    if (turn === state.turn) state.timer = setTimeout(refresh, document.hidden ? 15000 : (current.pace?.() ?? 3000));
  }

  function open() {
    const name = location.hash.slice(1).split("?")[0];
    const { id, build } = VIEWS[name] ?? VIEWS.models;
    for (const link of document.querySelectorAll("#nav a")) {
      if (link.hash === `#${id}`) link.setAttribute("aria-current", "page");
      else link.removeAttribute("aria-current");
    }
    document.title = `${VIEWS[id].label} · Pengby Model Runner`;
    state.view?.close?.();
    state.view = build();
    view().replaceChildren(h("div", { class: "view" }, state.view.nodes));
    view().scrollTop = 0;
    refresh();
  }

  function register(id, label, build) {
    VIEWS[id] = { id, label, build };
  }

  // ------------------------------------------------------------ models

  const FITS = {
    fits_fast: ["good", "Fits fast"],
    fits_tight: ["warn", "Fits tight"],
    hybrid_offload: ["warn", "Hybrid"],
    ssd_stream: ["warn", "Reads from disk"],
    cluster_split: ["info", "Cluster"],
    too_large: ["danger", "Too large"],
  };
  const fit = ({ verdict, explanation }) => pill(...FITS[verdict], explanation);
  const abilities = (can) => ["tools", "reasoning", "vision", "embeddings"].filter((name) => can[name]).map(tag);
  const FORMATS = { gguf: "GGUF", mlx: "MLX" };
  const running = (download) => ["queued", "downloading", "verifying"].includes(download.state);
  const modelPath = (id) => `/models/${encodeURIComponent(id)}`;
  const onWindows = () => state.hardware?.os === "windows";

  /** Takes a model to the playground. */
  function chatWith(id) {
    save("model", id);
    location.hash = "#playground";
  }

  /** What to try first on a new computer: the best small model that is fast here. If none is, the
      smallest one, because it still answers soon. */
  function firstChoice(models) {
    const chats = models.filter((model) => !model.installed && !model.capabilities.embeddings && model.fit.verdict !== "too_large");
    const small = chats.filter((model) => model.tier === "fast");
    const able = ({ capabilities: can }) => Number(can.tools) + Number(can.reasoning);
    const pool = small.length ? small : chats;
    const fast = pool.filter((model) => model.fit.verdict === "fits_fast");
    return fast.length
      ? fast.sort((a, b) => able(b) - able(a) || b.parameters - a.parameters)[0]
      : pool.sort((a, b) => a.choice.total_bytes - b.choice.total_bytes)[0];
  }

  function progress(download, moved = download.downloaded_bytes) {
    const left = (download.total_bytes - moved) / download.bytes_per_second;
    const text = download.state === "verifying" ? "Checking SHA-256"
      : download.state === "queued" ? "Waiting"
      : `${(download.bytes_per_second / 1e6).toFixed(1)} MB/s, ${duration(left)} left`;
    return h("div", { class: "stack" },
      meter(`Progress of ${download.model_id}`, moved, download.total_bytes),
      h("div", { class: "row apart" },
        h("small", {}, `${bytes(moved)} of ${bytes(download.total_bytes)} · ${text}`),
        h("button", { class: "small", type: "button", "data-key": `stop ${download.id}`,
          onclick: act(() => api("DELETE", `/downloads/${encodeURIComponent(download.id)}`), "Stopped. The next pull continues from here.") }, "Stop")));
  }

  function importDialog() {
    const example = onWindows() ? "C:\\Models\\model.gguf" : "/path/to/model-folder or model.gguf";
    const path = h("input", { required: true, spellcheck: "false", placeholder: example });
    // Windows puts quotation marks around a path that is copied in the Explorer.
    const plain = (text) => text.trim().replace(/^"(.*)"$/, "$1");
    const id = h("input", { spellcheck: "false", placeholder: "Taken from the file name" });
    const link = h("input", { type: "checkbox", checked: true });
    ask("Import a model", [
      field("Folder or file on the runner's computer", path, "A folder in MLX format, or a GGUF file."),
      field("Name", id),
      h("label", { class: "check" }, link, h("span", {}, "Leave the files where they are, and only link to them")),
    ], "Import", async () => {
      const model = await api("POST", "/models/import", { path: plain(path.value), id: id.value.trim() || null, link: link.checked });
      toast(`${model.id} is installed`);
    });
  }

  register("models", "Models & Hub", () => {
    const title = h("h2", {}, "Installed");
    const installed = slot({ class: "grid" });
    const others = slot({ class: "stack" });
    const hub = slot({ class: "grid" });
    const note = slot();
    const search = h("input", { type: "search", placeholder: "Search the hub", "aria-label": "Search the hub", oninput: () => drawHub() });
    const kind = choice([["", "All kinds"], ["tools", "Tools"], ["reasoning", "Reasoning"], ["vision", "Vision"], ["embeddings", "Embeddings"]], "", { "aria-label": "Kind of model", onchange: () => drawHub() });
    const fitting = h("input", { type: "checkbox", onchange: () => drawHub() });
    let catalog = null;
    let asking = null;
    let downloads = [];
    let models = null;
    // The model that "Download & try" has asked for. The playground opens once it is here.
    let trying = null;
    const pulling = (id) => downloads.find((download) => running(download) && download.model_id.toLowerCase() === id.toLowerCase());

    function installedCard(model) {
      const engine = model.engine ? tag(`${model.engine} engine`) : pill("danger", "Cannot run", model.problem);
      return h("article", { class: "card" },
        h("div", { class: "row apart" }, h("h3", { class: "name grow" }, model.id),
          model.loaded ? pill("good", model.loaded.active_requests ? "Working" : "Loaded") : fit(model.fit)),
        h("div", { class: "row" }, tag(FORMATS[model.format]), model.quantization && tag(model.quantization), engine, abilities(model.capabilities)),
        h("div", { class: "stack" },
          h("small", {}, [bytes(model.total_bytes), model.context_length && `${count(model.context_length)} tokens of context`,
            model.loaded && `${bytes(model.loaded.memory_bytes)} in memory`,
            model.loaded && (model.loaded.expires_at_ms ? `stays for ${duration((model.loaded.expires_at_ms - Date.now()) / 1000)}` : "stays loaded"),
          ].filter(Boolean).join(" · ")),
          model.problem && h("small", { class: "problem" }, model.problem)),
        h("div", { class: "row foot" },
          !model.problem && !model.capabilities.embeddings && h("button", { class: "small", type: "button", "data-key": `chat ${model.id}`,
            onclick: () => chatWith(model.id) }, "Try it"),
          model.loaded && h("button", { class: "small", type: "button", "data-key": `unload ${model.id}`,
            onclick: act(() => api("POST", `${modelPath(model.id)}/unload`), `${model.id} left the memory`) }, "Unload"),
          h("button", { class: "small danger", type: "button", "data-key": `delete ${model.id} ${model.format}`, onclick: () =>
            ask(`Delete ${model.id}?`, [h("p", { class: "muted" }, model.source.kind !== "import"
              ? `This frees ${bytes(model.total_bytes)}. The model can be pulled again later.`
              : model.source.linked ? "The runner forgets this model. The original files stay where they are."
              : `The runner deletes its own files of this model. What it was imported from is not touched: ${model.source.origin}`)],
            "Delete", () => api("DELETE", `${modelPath(model.id)}?format=${model.format}`), "danger") }, "Delete")));
    }

    function hubCard(model) {
      const download = pulling(model.id);
      return h("article", { class: "card" },
        h("div", { class: "row apart" }, h("div", { class: "grow" }, h("h3", { class: "name" }, model.name), h("small", { class: "mono" }, model.id)), fit(model.fit)),
        h("div", { class: "row" }, tag(FORMATS[model.choice.format]), tag(model.choice.quantization), abilities(model.capabilities)),
        h("small", {}, [bytes(model.choice.total_bytes), parameters(model.parameters), `${count(model.context_length)} tokens of context`, model.license].filter(Boolean).join(" · ")),
        h("div", { class: "foot" }, download ? progress(download)
          : model.installed ? pill("good", "Installed")
          : h("button", { class: model.fit.verdict === "too_large" ? "" : "primary", type: "button", "data-key": `pull ${model.id}`,
            onclick: act(() => api("POST", "/models/pull", { model: model.id })) }, `Pull ${bytes(model.choice.total_bytes)}`)));
    }

    /** For a computer without any model: one suggestion, and one button. */
    function welcome(model) {
      const download = pulling(model.id);
      return h("article", { class: "card hero" },
        h("small", { class: "over" }, "Recommended for this machine"),
        h("div", {}, h("h3", { class: "name" }, model.name),
          h("p", { class: "muted" }, [parameters(model.parameters), `${bytes(model.choice.total_bytes)} to download`, FITS[model.fit.verdict][1].toLowerCase()].filter(Boolean).join(" · "))),
        download ? progress(download)
          : h("div", {}, h("button", { class: "primary", type: "button", "data-key": "first model", title: model.fit.explanation,
            onclick: act(async () => { await api("POST", "/models/pull", { model: model.id }); trying = model.id; }) }, "Download & try")));
    }

    function drawInstalled() {
      if (!models) return;
      // Pulls of models that the hub's list does not have.
      const known = new Set(catalog?.models.map((model) => model.id.toLowerCase()));
      const extra = catalog ? downloads.filter((download) => running(download) && !known.has(download.model_id.toLowerCase())) : [];
      const minute = models.models.some((model) => model.loaded?.expires_at_ms) ? Math.floor(Date.now() / 5000) : 0;
      const isNew = !models.models.length && !extra.length;
      // Whatever is on its way already is the first choice of this person.
      const coming = isNew && catalog?.models.find((model) => pulling(model.id));
      const first = isNew && catalog ? coming || firstChoice(catalog.models) : null;
      installed.className = first ? "" : "grid";
      title.hidden = Boolean(first);
      installed.show([models.models, extra, minute, first, first && pulling(first.id), Boolean(catalog)], () => first ? welcome(first)
        : !isNew ? [extra.map((download) => h("article", { class: "card" }, h("h3", { class: "name" }, download.model_id), progress(download))), models.models.map(installedCard)]
        : catalog ? empty("Nothing is installed yet. Pull a model below, or import one that you already have.") : []);
    }

    /** The hub may take a while to answer. The rest of the page does not wait for it. */
    function askHub() {
      asking ??= api("GET", "/catalog").then((offered) => {
        catalog = offered;
        drawInstalled();
        drawHub();
      }, () => { /* The next round asks again. */ }).finally(() => { asking = null; });
    }

    function drawHub() {
      if (!catalog) return hub.show(null, () => h("small", {}, "Looking at what is on offer…"));
      const words = search.value.toLowerCase().split(/\s+/).filter(Boolean);
      const models = catalog.models.filter((model) => {
        const text = `${model.id} ${model.name} ${model.family} ${model.tier}`.toLowerCase();
        return words.every((word) => text.includes(word)) && (!kind.value || model.capabilities[kind.value])
          && (!fitting.checked || model.fit.verdict !== "too_large");
      });
      const active = downloads.filter(running);
      note.show(catalog.from_hub, () => catalog.from_hub ? [] : h("small", { class: "aside" }, h("span", { class: "dot" }), `Offline list: ${plural(catalog.models.length, "model")} that came with the runner. Pengby Hub is not reachable right now.`));
      hub.show([models, active], () => models.length ? models.map(hubCard) : empty("No model matches."));
    }

    return {
      nodes: [
        head("Models & Hub", "What is installed here, and what Pengby Hub offers for this computer.",
          h("button", { type: "button", onclick: importDialog }, "Import…")),
        h("section", { class: "stack" }, title, installed, others),
        h("section", { class: "stack" }, h("h2", {}, "Pengby Hub"),
          h("div", { class: "row" }, h("div", { class: "grow" }, search), kind, h("label", { class: "check" }, fitting, "Only what runs here")), note, hub),
      ],
      pace: () => (downloads.some(running) ? 700 : 3000),
      async update() {
        const [present, moving] = await Promise.all([api("GET", "/models"), api("GET", "/downloads")]);
        let ready = null;
        for (const download of moving) {
          const before = downloads.find((known) => known.id === download.id);
          if (before && running(before) && download.state === "completed") toast(`${download.model_id} is ready`);
          if (before && running(before) && download.state === "failed") toast(`${download.model_id}: ${download.error}`, "danger");
          if (trying === download.model_id && !running(download)) {
            if (download.state === "completed") ready = trying;
            trying = null;
          }
        }
        [downloads, models] = [moving, present];
        drawInstalled();
        others.show(models.remote, () => models.remote.length > 0 && [
          h("h3", {}, "Also available, from other servers"),
          h("div", { class: "row" }, models.remote.map((model) => h("span", { class: "tag" }, `${model.id} · ${model.peers.join(", ")}`))),
        ]);
        drawHub();
        askHub();
        // Not under an open dialog.
        if (ready && !document.querySelector("dialog[open]")) chatWith(ready);
      },
    };
  });

  // ------------------------------------------------------------ playground

  const WEATHER = [{
    type: "function",
    function: {
      name: "get_weather",
      description: "Tells the current weather in a city.",
      parameters: { type: "object", properties: { city: { type: "string" }, unit: { type: "string", enum: ["celsius", "fahrenheit"] } }, required: ["city"] },
    },
  }];
  const TRIES = [
    ["Explain", "Explain in three sentences why the sky is blue at noon and red in the evening."],
    ["Reason", "A bat and a ball cost 1.10 together. The bat costs 1.00 more than the ball. What does the ball cost?"],
    ["Code", "Write a Python function that merges overlapping intervals, with a short example."],
    ["Use a tool", "What is the weather like in Lisbon right now?", WEATHER],
    ["Write long", "Write a detailed story of about 600 words about a lighthouse keeper who repairs radios."],
  ];

  /** Text with headings, code blocks, `code` and **bold** parts. Everything else stays as it is. */
  function words(text) {
    const inline = (part) => part.split(/(`[^`\n]+`|\*\*[^*\n]+\*\*|^#{1,6} .+$)/m).map((piece) =>
      /^#{1,6} /.test(piece) ? h("strong", { class: "heading" }, piece.replace(/^#+ /, "").replaceAll("**", ""))
        : piece.length > 2 && piece.startsWith("`") && piece.endsWith("`") ? h("code", {}, piece.slice(1, -1))
        : piece.length > 4 && piece.startsWith("**") && piece.endsWith("**") ? h("strong", {}, piece.slice(2, -2)) : piece);
    return text.split(/^```/m).map((part, n) => {
      if (n % 2 === 0) return inline(n ? part.replace(/^\n/, "") : part);
      const line = part.indexOf("\n");
      return h("pre", {}, h("code", {}, line < 0 ? part : part.slice(line + 1).replace(/\n$/, "")));
    });
  }

  function pretty(text) {
    return isJson(text) ? JSON.stringify(JSON.parse(text), null, 2) : text;
  }

  function isJson(text) {
    try { JSON.parse(text); return true; } catch { return false; }
  }

  async function* events(response) {
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let rest = "";
    try {
      for (;;) {
        const { value, done } = await reader.read();
        if (done) return;
        const parts = (rest + value).split("\n\n");
        rest = parts.pop();
        for (const part of parts) {
          const data = part.split("\n").filter((line) => line.startsWith("data:")).map((line) => line.slice(5).trim()).join("\n");
          if (data && data !== "[DONE]") yield JSON.parse(data);
        }
      }
    } finally {
      // Whoever stops listening also ends the answer, so that the model stops as well.
      reader.cancel().catch(() => {});
    }
  }

  // The conversation lives as long as the page and is stored nowhere.
  const talk = { messages: [], turns: [], abort: null, changed: () => {} };

  register("playground", "Playground", () => {
    const thread = h("div", { class: "thread", "aria-live": "off" });
    const model = h("select", { "aria-label": "Model", onchange: () => save("model", model.value) });
    const system = h("textarea", { rows: 3, placeholder: "You are a helpful assistant." , value: saved("system") ?? "", onchange: () => save("system", system.value) });
    const heat = h("input", { type: "number", min: 0, max: 2, step: 0.1, placeholder: "Auto", value: saved("temperature") ?? "", onchange: () => save("temperature", heat.value) });
    const most = h("input", { type: "number", min: 1, step: 1, placeholder: "Auto", value: saved("most") ?? "", onchange: () => save("most", most.value) });
    const think = choice([["", "As the model does"], ["high", "Think first"], ["none", "Answer at once"]], saved("think") ?? "", { onchange: () => save("think", think.value) });
    const tools = h("textarea", { rows: 5, class: "mono", spellcheck: "false", placeholder: "A JSON list, as in the OpenAI API", "aria-label": "Tools as JSON" });
    const box = h("textarea", { rows: 2, placeholder: "Ask something. Enter sends, Shift+Enter starts a new line.", "aria-label": "Message", onkeydown: (event) => {
      if (event.key === "Enter" && !event.shiftKey && !event.isComposing) { event.preventDefault(); send(); }
      if (event.key === "Escape") talk.abort?.abort();
    } });
    const go = h("button", { class: "primary", type: "button", onclick: () => (talk.abort ? talk.abort.abort() : send()) }, "Send");
    const tries = slot({ class: "row" });
    // Unknown until the runner has answered.
    let available = null;

    const strip = (metrics) => h("div", { class: "strip" }, metrics.map(([label, value]) => h("span", {}, h("b", {}, value), ` ${label}`)));

    function drawTurn(turn) {
      turn.node ??= h("article", { class: `turn ${turn.role}` });
      if (turn.role === "user") {
        turn.node.replaceChildren(h("div", { class: "words" }, turn.text));
        return turn.node;
      }
      const nodes = [];
      if (turn.reasoning) {
        const open = turn.open ?? (turn.live && !turn.text);
        const thought = h("details", { class: "thought", open }, h("summary", { onclick: () => { turn.open = !open; } }, turn.live && !turn.text ? "Thinking…" : "Thoughts"), h("div", { class: "words" }, turn.reasoning));
        nodes.push(thought);
      }
      if (turn.text || (turn.live && !turn.reasoning)) nodes.push(h("div", { class: `words ${turn.live ? "caret" : ""}` }, words(turn.text)));
      nodes.push(...turn.calls.map((call) => {
        // The call still grows, but what was typed here has to stay.
        call.input ??= h("input", { placeholder: "What the tool returned, for example 24 °C and sunny", "aria-label": `Result of ${call.name}` });
        return h("div", { class: "call" },
          h("div", { class: "row apart" }, h("strong", {}, `Calls ${call.name}`), h("small", { class: "mono" }, call.id)),
          h("pre", { class: "json" }, pretty(call.arguments)), call.input);
      }));
      if (turn.calls.length && !turn.live && !turn.answered) {
        nodes.push(h("div", {}, h("button", { type: "button", onclick: () => {
          turn.answered = true;
          for (const call of turn.calls) {
            call.input.disabled = true;
            talk.messages.push({ role: "tool", tool_call_id: call.id, content: call.input.value });
          }
          drawTurn(turn);
          answer();
        } }, turn.calls.length > 1 ? "Send the results" : "Send the result")));
      }
      if (turn.problem) nodes.push(h("p", { class: "problem" }, turn.problem));
      if (turn.note) nodes.push(h("small", {}, turn.note));
      const button = !turn.live && turn.text && h("button", { class: "small quiet", type: "button", "aria-label": "Copy this reply", onclick: () => copy(turn.text) }, "Copy");
      if (turn.metrics || button) nodes.push(h("div", { class: "after" }, strip(turn.metrics ?? []), button));
      turn.node.replaceChildren(...nodes);
      return turn.node;
    }

    function drawThread() {
      const hello = available?.length === 0
        ? empty("There is no model to talk to yet. ", h("a", { href: "#models" }, "Get one"), " and come back.")
        : empty("Pick a model and ask something, or start with one of the prompts below. Nothing from here is stored.");
      thread.replaceChildren(...(talk.turns.length ? talk.turns.map(drawTurn) : [hello]));
    }
    const follow = () => {
      const page = document.scrollingElement;
      return page.scrollHeight - page.scrollTop - page.clientHeight < 140;
    };

    async function answer() {
      const turn = { role: "assistant", text: "", reasoning: "", calls: [], live: true };
      talk.turns.push(turn);
      drawThread();
      document.scrollingElement.scrollTop = document.scrollingElement.scrollHeight;
      const abort = new AbortController();
      talk.abort = abort;
      talk.changed();
      // A new chat replaces this list.
      const { messages } = talk;
      const started = performance.now();
      let first = null;
      let drawn = 0;
      const draw = () => {
        drawn = 0;
        const stay = turn.node?.isConnected && follow();
        drawTurn(turn);
        // The answer goes on while another part of the dashboard is open, which must not move.
        if (stay) document.scrollingElement.scrollTop = document.scrollingElement.scrollHeight;
      };
      try {
        const body = { model: model.value, messages, stream: true, stream_options: { include_usage: true } };
        if (system.value.trim()) body.messages = [{ role: "system", content: system.value }, ...messages];
        if (heat.value !== "") body.temperature = Number(heat.value);
        if (most.value !== "") body.max_tokens = Number(most.value);
        if (think.value) body.reasoning_effort = think.value;
        if (tools.value.trim()) {
          try { body.tools = JSON.parse(tools.value); } catch { throw new Error("The tools are not valid JSON."); }
        }
        const response = await request("POST", "/v1/chat/completions", body, abort.signal);
        const [engine, peer, load] = ["engine", "peer", "load-ms"].map((name) => response.headers.get(`x-runner-${name}`));
        for await (const event of events(response)) {
          // What has arrived but was not read yet is not wanted any more either.
          abort.signal.throwIfAborted();
          if (event.error) throw new Error(event.error.message);
          const delta = event.choices[0]?.delta;
          if (first === null && (delta?.content || delta?.reasoning_content || delta?.tool_calls)) {
            first = performance.now() - started;
            turn.metrics = [["to the first token", time(first)]];
          }
          turn.text += delta?.content ?? "";
          turn.reasoning += delta?.reasoning_content ?? "";
          // The first part of a call has its name, and the others have more of its arguments.
          for (const { index, id, function: part } of delta?.tool_calls ?? []) {
            const call = (turn.calls[index] ??= { id, name: part.name, arguments: "" });
            call.arguments += part.arguments ?? "";
          }
          if (event.choices[0]?.finish_reason === "length") turn.note = "The answer reached the limit for its length.";
          if (event.usage) {
            const { prompt_tokens: prompt, completion_tokens: written, prompt_tokens_details: details } = event.usage;
            const cached = details?.cached_tokens ?? 0;
            turn.metrics = [
              ["to the first token", time(event.timings.ttft_ms)],
              ["tokens/s", speed(event.timings.decode_tps)],
              ["prompt tokens", count(prompt)],
              [`from the cache (${percent(cached, prompt)})`, count(cached)],
              ["written", count(written)],
              ["engine", peer ? `${engine} on ${peer}` : engine],
              ...(Number(load) > 0 ? [["to load", time(Number(load))]] : []),
            ];
          }
          drawn ||= requestAnimationFrame(draw);
        }
      } catch (error) {
        if (abort.signal.aborted) turn.note = "Stopped.";
        else turn.problem = error.message;
      }
      cancelAnimationFrame(drawn);
      turn.live = false;
      // A call that was cut off can neither be answered nor sent back.
      turn.calls = turn.calls.filter((call) => isJson(call.arguments));
      if (talk.abort === abort) talk.abort = null;
      talk.changed();
      const message = { role: "assistant", content: turn.text };
      if (turn.calls.length) {
        message.tool_calls = turn.calls.map((call) => ({ id: call.id, type: "function", function: { name: call.name, arguments: call.arguments } }));
      }
      if (turn.text || turn.calls.length) messages.push(message);
      // Two questions in a row confuse many models, so one without an answer is forgotten.
      else if (messages.at(-1)?.role === "user") messages.pop();
      draw();
    }

    function send(text = box.value, given) {
      if (!text.trim() || talk.abort) return;
      if (!model.value) return toast("Install a model that can chat first.", "danger");
      save("model", model.value);
      if (given) {
        tools.value = JSON.stringify(given, null, 2);
        tools.closest("details").open = true;
      }
      // Calls nobody answered would confuse the model.
      const last = talk.turns.at(-1);
      if (last?.calls?.length && !last.answered) {
        last.answered = true;
        for (const call of last.calls) talk.messages.push({ role: "tool", tool_call_id: call.id, content: call.input.value || "no result" });
      }
      box.value = "";
      talk.messages.push({ role: "user", content: text });
      talk.turns.push({ role: "user", text });
      answer();
    }

    function clear() {
      talk.abort?.abort();
      Object.assign(talk, { messages: [], turns: [], abort: null });
      talk.changed();
      drawThread();
      box.focus();
    }

    drawThread();
    talk.changed = () => { go.textContent = talk.abort ? "Stop" : "Send"; };
    talk.changed();
    tries.show(TRIES, () => TRIES.map(([label, text, given]) => h("button", { class: "small", type: "button", title: text, onclick: () => send(text, given) }, label)));
    return {
      nodes: [
        head("Playground", "Talk to any model and see how fast it is.", model, h("button", { type: "button", onclick: clear }, "New chat")),
        h("div", { class: "play" },
          h("div", { class: "talk" }, thread, h("div", { class: "composer" }, box, h("div", { class: "row apart" }, tries, go))),
          h("div", { class: "card" }, field("System prompt", system), field("Temperature", heat, "Auto is what suits the model."), field("Most tokens to write", most), field("Thinking", think),
            h("details", {}, h("summary", {}, "Tools"), tools))),
      ],
      pace: () => 5000,
      async update() {
        const { models, remote } = await api("GET", "/models");
        const now = [...models.filter((entry) => !entry.problem && !entry.capabilities.embeddings).map((entry) => entry.id), ...remote.map((entry) => entry.id)];
        if (JSON.stringify(now) === JSON.stringify(available)) return;
        const wanted = model.value || saved("model");
        available = [...new Set(now)];
        model.replaceChildren(...available.map((id) => h("option", { value: id }, id)));
        if (available.includes(wanted)) model.value = wanted;
        if (!talk.turns.length) drawThread();
      },
      close: () => { for (const turn of talk.turns) if (!turn.live) turn.node = undefined; },
    };
  });

  // ------------------------------------------------------------ charts

  function showTip(anchor, value, label, more = []) {
    const node = document.getElementById("tip");
    node.replaceChildren(h("div", {}, h("strong", {}, value), h("small", {}, label)), ...more.map((line) => h("small", {}, line)));
    node.hidden = false;
    const [at, own] = [anchor.getBoundingClientRect(), node.getBoundingClientRect()];
    node.style.left = `${Math.min(innerWidth - own.width - 8, Math.max(8, at.left + at.width / 2 - own.width / 2))}px`;
    node.style.top = `${at.top - own.height - 8 < 8 ? at.bottom + 8 : at.top - own.height - 8}px`;
  }
  const hideTip = () => { document.getElementById("tip").hidden = true; };

  /** A round number at or above `value`, that divides well by two. */
  function ceiling(value) {
    if (value <= 0) return 1;
    const unit = 10 ** Math.floor(Math.log10(value));
    return [1, 2, 4, 6, 8, 10].map((step) => step * unit).find((step) => step >= value);
  }

  const asTable = new Set();

  /** One measure over time: as columns, or as a line that has gaps where nothing was measured. */
  function chart({ title, unit, points, form, show, details }) {
    const [W, H, left, bottom, top] = [320, 180, 38, 22, 10];
    const most = ceiling(Math.max(0, ...points.map((point) => point.value ?? 0)));
    const whole = form === "columns" && most < 2 ? 2 : most;
    const step = (W - left) / points.length;
    const x = (n) => left + step * (n + 0.5);
    const y = (value) => top + (H - top - bottom) * (1 - value / whole);
    const parts = [];
    for (const tick of [0, whole / 2, whole]) {
      parts.push(s("line", { class: "gridline", x1: left, x2: W, y1: y(tick), y2: y(tick) }),
        s("text", { x: left - 7, y: y(tick) + 4, "text-anchor": "end" }, count(tick)));
    }
    for (const n of [0, Math.floor(points.length / 2), points.length - 1]) {
      parts.push(s("text", { x: n === 0 ? left : n === points.length - 1 ? W : x(n), y: H - 5, "text-anchor": n === 0 ? "start" : n === points.length - 1 ? "end" : "middle" }, points[n].label));
    }
    if (form === "line") {
      let path = "";
      points.forEach((point, n) => {
        if (point.value === null) return;
        path += `${n > 0 && points[n - 1].value !== null ? "L" : "M"}${x(n).toFixed(1)} ${y(point.value).toFixed(1)}`;
      });
      parts.push(s("path", { class: "curve", d: path }));
    }
    points.forEach((point, n) => {
      const over = (event) => {
        event.currentTarget.parentNode.classList.add("hot");
        showTip(event.currentTarget, point.value === null ? "Nothing" : show(point.value), point.span, details(point));
      };
      const out = (event) => { event.currentTarget.parentNode.classList.remove("hot"); hideTip(); };
      const marks = [];
      if (form === "columns" && point.value > 0) {
        const width = Math.min(24, Math.max(2, step - 2));
        const height = Math.max(1.5, y(0) - y(point.value));
        const round = Math.min(4, width / 2, height);
        const [l, r, t, b] = [x(n) - width / 2, x(n) + width / 2, y(0) - height, y(0)];
        marks.push(s("path", { class: "bar", d: `M${l} ${b}V${t + round}Q${l} ${t} ${l + round} ${t}H${r - round}Q${r} ${t} ${r} ${t + round}V${b}Z` }));
      }
      if (form === "line" && point.value !== null) {
        const alone = (points[n - 1]?.value ?? null) === null && (points[n + 1]?.value ?? null) === null;
        const final = points.slice(n + 1).every((later) => later.value === null);
        marks.push(s("line", { class: "hair", x1: x(n), x2: x(n), y1: top, y2: y(0) }));
        if (alone || final) marks.push(s("circle", { class: "point", cx: x(n), cy: y(point.value), r: 4 }));
      }
      parts.push(s("g", {}, marks, s("rect", { class: "slot", x: x(n) - step / 2, y: top, width: step, height: H - top - bottom, tabindex: point.value ? 0 : -1, role: "img",
        "aria-label": `${point.span}: ${point.value === null ? "nothing" : show(point.value)}`, onpointerenter: over, onpointerleave: out, onfocus: over, onblur: out })));
    });
    const drawing = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "group", "aria-label": title }, parts);
    const rows = h("div", { hidden: !asTable.has(title) }, table([["From"], [unit, "num"]], points.filter((point) => point.value).map((point) => [point.span, show(point.value)])));
    const toggle = h("button", { class: "quiet small", type: "button", "data-key": `table ${title}`, onclick: () => {
      if (!asTable.delete(title)) asTable.add(title);
      turn();
    } });
    const turn = () => {
      rows.hidden = !asTable.has(title);
      drawing.toggleAttribute("hidden", !rows.hidden);
      toggle.textContent = rows.hidden ? "Table" : "Chart";
    };
    turn();
    return h("figure", { class: "card chart" }, h("figcaption", { class: "row apart" }, h("div", {}, h("h3", {}, title), h("small", {}, unit)), toggle), drawing, rows);
  }

  // ------------------------------------------------------------ activity

  const STATUS = { ok: ["good", "Done"], cancelled: ["warn", "Cancelled"], error: ["danger", "Failed"] };
  const benches = [];

  register("activity", "Activity & Benchmarks", () => {
    const body = slot({ class: "stack" });
    const results = slot({ class: "stack" });
    let range = saved("range") ?? "24h";
    const ranges = h("div", { class: "segments", role: "group", "aria-label": "Time range" });
    const drawRanges = () => ranges.replaceChildren(...["24h", "7d", "30d"].map((name) =>
      h("button", { type: "button", "aria-pressed": String(name === range), onclick: () => {
        range = name;
        save("range", name);
        drawRanges();
        body.classList.add("reloading");
        refresh();
      } }, name)));
    drawRanges();

    const model = h("select", {});
    const prompt = h("input", { type: "number", min: 1, value: "512" });
    const write = h("input", { type: "number", min: 1, value: "128" });
    const repeats = h("input", { type: "number", min: 1, max: 100, value: "3" });
    const together = h("input", { type: "number", min: 1, max: 1024, value: "1" });
    const start = h("button", { class: "primary", type: "button", onclick: act(async () => {
      if (!model.value) throw new Error("Install a model first.");
      start.textContent = "Measuring…";
      try {
        benches.unshift(await api("POST", "/bench", { model: model.value, prompt_tokens: Number(prompt.value), output_tokens: Number(write.value), repeats: Number(repeats.value), concurrency: Number(together.value) }));
      } finally {
        start.textContent = "Run benchmark";
      }
    }) }, "Run benchmark");
    let names = [];

    function buckets(timeline) {
      const day = range !== "24h";
      const width = timeline.length > 1 ? timeline[1].start_ms - timeline[0].start_ms : 0;
      const short = new Intl.DateTimeFormat(undefined, day ? { month: "short", day: "numeric" } : { hour: "2-digit", minute: "2-digit" });
      const long = new Intl.DateTimeFormat(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
      return timeline.map((bucket) => ({ ...bucket, label: short.format(bucket.start_ms), span: `${long.format(bucket.start_ms)} – ${long.format(bucket.start_ms + width)}` }));
    }

    function draw(activity) {
      const points = buckets(activity.timeline);
      const tokens = activity.prompt_tokens + activity.completion_tokens;
      return [
        h("div", { class: "tiles" },
          tile("Requests", count(activity.requests), [activity.errors && `${count(activity.errors)} failed`, activity.cancelled && `${count(activity.cancelled)} cancelled`].filter(Boolean).join(", ") || "None failed"),
          tile("Tokens", count(tokens), `${count(activity.completion_tokens)} written`),
          tile("From the cache", percent(activity.cached_tokens, activity.prompt_tokens), `${count(activity.cached_tokens)} prompt tokens`),
          tile("Writing speed", [speed(activity.mean_decode_tps), h("small", {}, " tokens/s")], "Mean"),
          tile("First token", time(activity.mean_ttft_ms), "Mean")),
        h("div", { class: "charts" },
          chart({ title: "Requests", unit: "Number", form: "columns", show: (value) => plural(value, "request"), details: () => [],
            points: points.map((point) => ({ ...point, value: point.requests })) }),
          chart({ title: "Tokens", unit: "Read and written", form: "columns", show: (value) => plural(value, "token"),
            details: (point) => (point.value ? [`${count(point.prompt_tokens)} read, ${count(point.completion_tokens)} written`] : []),
            points: points.map((point) => ({ ...point, value: point.prompt_tokens + point.completion_tokens })) }),
          chart({ title: "Writing speed", unit: "Tokens per second", form: "line", show: (value) => `${speed(value)} tokens/s`, details: () => [],
            points: points.map((point) => ({ ...point, value: point.mean_decode_tps ?? null })) })),
        activity.by_model.length > 0 && h("section", { class: "card" }, h("h2", {}, "By model"),
          table([["Model", "name"], ["Requests", "num"], ["Read", "num"], ["Cached", "num"], ["Written", "num"], ["First token", "num"], ["Tokens/s", "num"]],
            activity.by_model.map((row) => [row.model_id, count(row.requests), count(row.prompt_tokens), percent(row.cached_tokens, row.prompt_tokens), count(row.completion_tokens), time(row.mean_ttft_ms), speed(row.mean_decode_tps)]))),
        activity.recent.length > 0 && h("section", { class: "card" }, h("div", { class: "row apart" }, h("h2", {}, "Latest requests"),
          h("button", { class: "small danger", type: "button", "data-key": "clear", onclick: () => ask("Clear the activity?", [h("p", { class: "muted" }, "All counts and speeds are deleted. Prompts and answers were never stored.")], "Clear", () => api("DELETE", "/activity"), "danger") }, "Clear")),
          table([["Time"], ["Model", "name"], ["Result"], ["Read", "num"], ["Written", "num"], ["Total", "num"], ["Tokens/s", "num"], ["Where"]],
            activity.recent.slice(0, 20).map((row) => [new Date(row.timestamp_ms).toLocaleTimeString(), row.model_id, pill(...STATUS[row.status]), count(row.prompt_tokens), count(row.completion_tokens), time(row.total_ms), speed(row.decode_tps), row.peer_node ?? `Here, ${row.engine}`]))),
      ];
    }

    return {
      nodes: [
        head("Activity & Benchmarks", "Counts and speeds only. Prompts and answers are never stored."),
        h("div", { class: "row" }, ranges),
        body,
        h("section", { class: "card" }, h("h2", {}, "Benchmark"),
          h("p", { class: "muted" }, "Every prompt is new and every answer has full length, so neither the cache nor an early end changes the result."),
          h("div", { class: "fields" }, field("Model", model), field("Prompt tokens", prompt), field("Tokens to write", write), field("Repeats", repeats), field("At the same time", together)),
          h("div", {}, start), results),
      ],
      pace: () => 4000,
      async update() {
        const asked = range;
        const [activity, { models }] = await Promise.all([api("GET", `/activity?range=${asked}&recent=20`), api("GET", "/models")]);
        if (asked !== range) return;
        // The time axis moves on once a minute.
        const { timeline, ...rest } = activity;
        body.show([rest, asked, Math.floor(Date.now() / 60000)], () => draw(activity));
        body.classList.remove("reloading");
        const now = models.filter((entry) => !entry.problem && !entry.capabilities.embeddings).map((entry) => entry.id);
        if (JSON.stringify(now) !== JSON.stringify(names)) {
          const wanted = model.value;
          names = now;
          model.replaceChildren(...names.map((id) => h("option", { value: id }, id)));
          if (names.includes(wanted)) model.value = wanted;
        }
        results.show(benches, () => benches.length > 0 && table(
          [["Model", "name"], ["Engine"], ["Read", "num"], ["Written", "num"], ["Together", "num"], ["Load", "num"], ["First token", "num"], ["Reading tokens/s", "num"], ["Writing tokens/s", "num"], ["Memory", "num"]],
          benches.map((row) => [row.model, row.engine, count(row.prompt_tokens), count(row.output_tokens), count(row.concurrency), row.load_ms > 0 ? time(row.load_ms) : "Was loaded", time(row.median_ttft_ms), speed(row.median_prefill_tps), speed(row.median_decode_tps), row.peak_memory_bytes ? bytes(row.peak_memory_bytes) : "–"])));
      },
      close: hideTip,
    };
  });

  // ------------------------------------------------------------ cluster

  const HEALTH = { online: ["good", "Online"], degraded: ["warn", "Slow to answer"], offline: ["danger", "Offline"] };
  const PLACES = [["auto", "Best computer"], ["local_only", "Only here"], ["pipeline", "Split by layers"], ["tensor", "Split every layer"]];
  const placeOf = (placement) => (placement.policy === "split" ? placement.mode : placement.policy);
  const placement = (name) => (["pipeline", "tensor"].includes(name) ? { policy: "split", mode: name } : { policy: name });

  function pairDialog(target = "") {
    const address = h("input", { required: true, value: target, spellcheck: "false", placeholder: "192.168.1.20:11441" });
    const pin = h("input", { required: true, inputmode: "numeric", autocomplete: "off", pattern: "[0-9 ]{6,7}", placeholder: "6 digits", class: "mono" });
    ask("Pair with a computer", [
      h("p", { class: "muted" }, "Open this page on the other computer and choose “Show a PIN”. The PIN itself is never sent."),
      field("Address or name", address), field("PIN", pin),
    ], "Pair", async () => {
      await api("POST", "/cluster/pair", { target: address.value.trim(), pin: pin.value.replace(/\s/g, "") });
      toast("Paired");
    });
  }

  function sendDialog(models, peer) {
    const model = choice(models.map(({ id }) => [id, id]));
    ask(`Send a model to ${peer}`, [field("Model", model, "It is copied over the encrypted link. A broken transfer continues where it stopped.")], "Send",
      () => api("POST", "/cluster/send", { model: model.value, peer }));
  }

  /** What a peer computes for a split model. For MLX that is a range of layers, such as `mlx:12..24`. */
  function sharePart(worker) {
    const layers = /^mlx:(\d+)\.\.(\d+)$/.exec(worker ?? "");
    return layers ? `MLX layers ${Number(layers[1]) + 1} to ${layers[2]}` : worker;
  }

  register("cluster", "Cluster", () => {
    const toggle = h("button", { class: "switch", type: "button", role: "switch", "aria-checked": "false", "aria-label": "Cluster", onclick: act(async () => {
      await api("POST", `/cluster/${toggle.getAttribute("aria-checked") === "true" ? "disable" : "enable"}`);
    }) });
    const body = slot({ class: "stack" });
    let current = null;

    const node = (name, pillNode, free, total, facts, buttons, lost) => h("article", { class: `card ${lost ? "lost" : ""}` },
      h("div", { class: "row apart" }, h("h3", { class: "name grow" }, name), pillNode),
      h("div", { class: "stack" }, meter(`Memory of ${name}`, total - free, total, true), h("small", {}, total ? `${bytes(free)} free of ${bytes(total)}` : "Memory unknown")),
      h("dl", { class: "facts" }, facts.filter(([, value]) => value).map(([label, value]) => [h("dt", {}, label), h("dd", {}, value)])),
      buttons && h("div", { class: "row foot" }, buttons));

    function draw(cluster, models) {
      const { hardware, status } = state;
      const { gpus } = hardware;
      const sum = (key) => gpus.reduce((total, gpu) => total + gpu[key], 0);
      const [free, total] = gpus.length ? [sum("memory_free_bytes"), sum("memory_total_bytes")] : [hardware.memory.available_bytes, hardware.memory.total_bytes];
      const here = node(cluster.node_name, pill("good", "This computer"), free, total, [
        ["Loaded", status.loaded_models.map((model) => model.id).join(", ") || "Nothing"],
        ["Requests", count(status.active_requests)],
        ["Address", cluster.address],
        ["Fingerprint", h("span", { class: "mono" }, cluster.fingerprint.slice(0, 16))],
      ]);
      if (!cluster.enabled) {
        return [h("div", { class: "grid" }, here), empty("The cluster is off, and nothing listens for other computers. Turn it on to share models between computers, or to split one that is too large for each of them.")];
      }
      const peers = cluster.peers.map((peer) => node(peer.name, pill(...HEALTH[peer.health]), peer.free_memory_bytes, peer.total_memory_bytes, [
        ["Loaded", peer.loaded_models.join(", ") || "Nothing"],
        ["Installed", peer.installed_models.length ? plural(peer.installed_models.length, "model") : "Nothing"],
        ["Latency", peer.round_trip_ms !== null && peer.health !== "offline" ? `${peer.round_trip_ms.toFixed(1)} ms` : `Last seen ${ago(peer.last_seen_ms)}`],
        ["Speed", peer.decode_tps ? `${speed(peer.decode_tps)} tokens/s` : null],
        ["Requests", count(peer.active_requests)],
        ["Split part", sharePart(peer.worker_address)],
        ["Address", peer.address],
      ], [
        models.length > 0 && h("button", { class: "small", type: "button", "data-key": `send ${peer.node_id}`, disabled: peer.health === "offline", onclick: () => sendDialog(models, peer.name) }, "Send a model"),
        h("button", { class: "small danger", type: "button", "data-key": `unpair ${peer.node_id}`, onclick: () => ask(`Unpair ${peer.name}?`, [h("p", { class: "muted" }, "Both computers have to pair again before they can work together.")], "Unpair", () => api("POST", "/cluster/unpair", { peer: peer.node_id }), "danger") }, "Unpair"),
      ], peer.health === "offline"));
      const nearby = cluster.discovered.filter((found) => !found.paired);
      const moving = cluster.transfers.filter(running);
      const failed = cluster.transfers.filter((transfer) => transfer.state === "failed");
      return [
        h("div", { class: "grid" }, here, peers),
        (moving.length > 0 || failed.length > 0) && h("section", { class: "card" }, h("h2", {}, "Transfers"),
          moving.map((transfer) => h("div", { class: "stack" }, h("strong", {}, `${transfer.model_id} to ${transfer.peer}`), progress(transfer, transfer.sent_bytes))),
          failed.map((transfer) => h("p", { class: "problem" }, `${transfer.model_id} to ${transfer.peer}: ${transfer.error}`))),
        h("div", { class: "halves" },
          h("section", { class: "card" }, h("h2", {}, "Pair another computer"),
            cluster.pairing
              ? [h("div", { class: "pin", "aria-label": "PIN" }, `${cluster.pairing.pin.slice(0, 3)} ${cluster.pairing.pin.slice(3)}`),
                h("p", {}, "At the address ", h("code", {}, cluster.address)),
                h("p", { class: "muted" }, `Enter both on the other computer. The PIN works once, for another ${duration((cluster.pairing.expires_at_ms - Date.now()) / 1000)}.`),
                h("div", {}, h("button", { type: "button", "data-key": "hide pin", onclick: act(() => api("POST", "/cluster/pair", { close: true })) }, "Take back"))]
              : [h("p", { class: "muted" }, "Show a PIN here and enter it on the other computer, or the other way round."),
                h("div", { class: "row" }, h("button", { class: "primary", type: "button", "data-key": "show pin", onclick: act(() => api("POST", "/cluster/pair", {})) }, "Show a PIN"),
                  h("button", { type: "button", "data-key": "enter pin", onclick: () => pairDialog() }, "Enter a PIN…"))]),
          h("section", { class: "card" }, h("h2", {}, "Found nearby"),
            nearby.length ? nearby.map((found) => h("div", { class: "row apart" }, h("div", {}, h("strong", {}, found.name), h("br"), h("small", { class: "mono" }, found.address)),
              h("button", { class: "small", type: "button", "data-key": `pair ${found.node_id}`, onclick: () => pairDialog(found.address) }, "Pair…")))
              : h("p", { class: "muted" }, "No other runner answers in this network. Networks that block discovery still work with an address."))),
        models.length > 0 && h("section", { class: "card" }, h("h2", {}, "Where models run"),
          h("p", { class: "muted" }, "By default each request goes to the computer that will answer it soonest. Splitting joins the memory of all computers for one GGUF model, or of all Macs for one MLX model."),
          table([["Model", "name"], ["Size", "num"], ["Runs on"]], models.map((model) => [model.id, bytes(model.total_bytes),
            choice(PLACES.filter(([id]) => model.format === "gguf" || id !== "tensor"), placeOf(model.placement), { "aria-label": `Where ${model.id} runs`, "data-key": `place ${model.id}`,
              onchange: act((event) => api("POST", "/cluster/placement", { model: model.id, placement: placement(event.target.value) }), "Saved") })]))),
      ];
    }

    return {
      nodes: [head("Cluster", "Computers that trust each other and share their models.", h("span", { class: "muted" }, "Cluster"), toggle), body],
      pace: () => (current?.transfers.some(running) || current?.pairing ? 1000 : 2000),
      async update() {
        const [cluster, { models }] = await Promise.all([api("GET", "/cluster/state"), api("GET", "/models")]);
        for (const peer of cluster.peers) {
          const before = current?.peers.find((known) => known.node_id === peer.node_id);
          if (before && before.health !== "offline" && peer.health === "offline") toast(`${peer.name} does not answer any more`, "danger");
        }
        current = cluster;
        toggle.setAttribute("aria-checked", String(cluster.enabled));
        // An open menu must not be replaced under the pointer.
        if (body.contains(document.activeElement) && document.activeElement.tagName === "SELECT") return;
        body.show([cluster, models.map(({ id, placement }) => [id, placement]), state.status.loaded_models, state.hardware.memory, cluster.pairing && Math.floor(Date.now() / 1000)], () => draw(cluster, models));
      },
    };
  });

  // ------------------------------------------------------------ cache

  register("cache", "Cache", () => {
    const body = slot({ class: "stack" });
    return {
      nodes: [
        head("Cache", "Prompts that begin like an earlier one continue from its saved state.",
          h("button", { class: "danger", type: "button", onclick: () => ask("Clear the cache?", [h("p", { class: "muted" }, "Saved states in memory and on the disk are deleted. The next prompts take longer to start.")], "Clear", () => api("DELETE", "/cache"), "danger") }, "Clear cache")),
        body,
      ],
      pace: () => 2000,
      async update() {
        const cache = await api("GET", "/cache");
        const place = (title, text, used, budget) => h("section", { class: "card" }, h("div", { class: "row apart" }, h("h2", {}, title), h("span", {}, `${bytes(used)} of ${bytes(budget)}`)),
          meter(title, used, budget), h("small", {}, text));
        body.show(cache, () => [
          h("div", { class: "tiles" },
            tile("Hit rate", percent(cache.hits, cache.hits + cache.misses), `${count(cache.hits)} of ${plural(cache.hits + cache.misses, "prompt")}`),
            tile("Tokens saved", count(cache.total_saved_prompt_tokens), "Not computed again"),
            tile("Saved states", count(cache.entry_count), "In memory and on the disk")),
          h("div", { class: "halves" },
            place("Memory", "The fastest place. What was not used for longest moves to the disk.", cache.ram_used_bytes, cache.ram_budget_bytes),
            place("Disk", "Survives a restart. What was not used for longest is deleted.", cache.ssd_used_bytes, cache.ssd_budget_bytes)),
          h("small", {}, "The limits are in the settings."),
        ]);
      },
    };
  });

  // ------------------------------------------------------------ connect

  /** Sets an environment variable, in PowerShell or in the shells of other systems. */
  const setting = (name, value) => (onWindows() ? `$env:${name} = "${value}"` : `export ${name}=${value}`);

  const SNIPPETS = {
    "Pengby CLI": (at, key, model) => `# On this computer it finds the runner and its token by itself.\npengby-runner run ${model} "Say hello"\n\n# Elsewhere, such as in a container, say where the runner is.\n${setting("PENGBY_RUNNER_URL", at)}\n${setting("PENGBY_RUNNER_TOKEN", key)}\npengby-runner run ${model}`,
    "OpenAI Python": (at, key, model) => `from openai import OpenAI\n\nclient = OpenAI(base_url="${at}/v1", api_key="${key}")\nstream = client.chat.completions.create(\n    model="${model}",\n    messages=[{"role": "user", "content": "Say hello"}],\n    stream=True,\n)\nfor chunk in stream:\n    if chunk.choices:\n        print(chunk.choices[0].delta.content or "", end="", flush=True)`,
    "OpenAI TypeScript": (at, key, model) => `import OpenAI from "openai";\n\nconst client = new OpenAI({ baseURL: "${at}/v1", apiKey: "${key}" });\nconst stream = await client.chat.completions.create({\n  model: "${model}",\n  messages: [{ role: "user", content: "Say hello" }],\n  stream: true,\n});\nfor await (const chunk of stream) {\n  process.stdout.write(chunk.choices[0]?.delta?.content ?? "");\n}`,
    "Anthropic SDK": (at, key, model) => `from anthropic import Anthropic\n\nclient = Anthropic(base_url="${at}", api_key="${key}")\nwith client.messages.stream(\n    model="${model}",\n    max_tokens=1024,\n    messages=[{"role": "user", "content": "Say hello"}],\n) as stream:\n    for text in stream.text_stream:\n        print(text, end="", flush=True)`,
    "Claude Code": (at, key, model) => `${setting("ANTHROPIC_BASE_URL", at)}\n${setting("ANTHROPIC_AUTH_TOKEN", key)}\nclaude --model ${model}`,
    PowerShell: (at, key, model) => `$body = @{\n  model = "${model}"\n  messages = @(@{ role = "user"; content = "Say hello" })\n} | ConvertTo-Json -Depth 5\n$answer = Invoke-RestMethod "${at}/v1/chat/completions" -Method Post -Body $body \`\n  -ContentType "application/json; charset=utf-8" -Headers @{ Authorization = "Bearer ${key}" }\n$answer.choices[0].message.content`,
    curl: (at, key, model) => `curl ${at}/v1/chat/completions \\\n  -H "Authorization: Bearer ${key}" \\\n  -H "Content-Type: application/json" \\\n  -d '{"model": "${model}", "stream": true,\n       "messages": [{"role": "user", "content": "Say hello"}]}'`,
  };

  /** The examples for the system of the runner. In PowerShell, curl is a different program. */
  const programs = () => Object.keys(SNIPPETS).filter((name) => name !== (onWindows() ? "curl" : "PowerShell"));

  /** The file with the token, the way people write its path on the system of the runner. */
  function tokenFile(home) {
    const [usual, short, slash] = onWindows()
      ? ["\\AppData\\Local\\pengby\\runner", "%LOCALAPPDATA%\\pengby\\runner", "\\"]
      : ["/.local/share/pengby/runner", "~/.local/share/pengby/runner", "/"];
    return `${home.endsWith(usual) ? short : home}${slash}token`;
  }

  register("connect", "API & Connect", () => {
    let access = null;
    let shown = false;
    let tab = saved("snippet");
    let names = [];
    const model = h("select", { "aria-label": "Model in the examples", onchange: () => draw() });
    const body = slot({ class: "stack" });
    const masked = () => `${access.token.slice(0, 4)}${"•".repeat(16)}${access.token.slice(-4)}`;

    function draw() {
      const name = model.value || "MODEL";
      if (!programs().includes(tab)) tab = "Pengby CLI";
      const file = tokenFile(state.status.home);
      const text = (key) => SNIPPETS[tab](access.base_url, key, name);
      body.show([access, shown, tab, name, file], () => [
        h("section", { class: "card" },
          h("dl", { class: "facts" },
            h("dt", {}, "Address"), h("dd", { class: "row" }, h("code", {}, access.base_url), h("button", { class: "small", type: "button", "data-key": "copy address", onclick: () => copy(access.base_url) }, "Copy")),
            h("dt", {}, "Token"), h("dd", { class: "row" }, h("code", {}, shown ? access.token : masked()),
              h("button", { class: "small", type: "button", "data-key": "show token", onclick: () => { shown = !shown; draw(); } }, shown ? "Hide" : "Show"),
              h("button", { class: "small", type: "button", "data-key": "copy token", onclick: () => copy(access.token) }, "Copy")),
            h("dt", {}, "Token file"), h("dd", {}, h("code", {}, file))),
          h("small", {}, "Whoever has the token can use every model and change every setting. Send it only to programs you trust.")),
        h("section", { class: "card" },
          h("div", { class: "row apart" }, h("div", { class: "segments", role: "tablist", "aria-label": "Program" }, programs().map((label) =>
            h("button", { type: "button", role: "tab", "aria-selected": String(label === tab), "data-key": `tab ${label}`, onclick: () => { tab = label; save("snippet", label); draw(); } }, label)))),
          h("div", { class: "snippet" }, h("pre", {}, h("code", {}, text(shown ? access.token : masked()))),
            h("button", { class: "small", type: "button", "data-key": "copy snippet", title: "Copies the text with the whole token", onclick: () => copy(text(access.token)) }, "Copy"))),
        h("section", { class: "card" }, h("h2", {}, "What it understands"), table([["API"], ["Routes"]], [
          ["OpenAI", h("code", {}, "/v1/models, /v1/chat/completions, /v1/completions, /v1/embeddings, /v1/responses")],
          ["Anthropic", h("code", {}, "/v1/messages")],
          ["Ollama", h("code", {}, "/api/tags, /api/show, /api/ps, /api/pull, /api/chat, /api/generate")],
          ["Monitoring", h("code", {}, "/healthz, /metrics")],
        ])),
      ]);
    }

    return {
      nodes: [head("API & Connect", "Use the models from your own programs.", model), body],
      pace: () => 10000,
      async update() {
        const [token, { models, remote }] = await Promise.all([api("GET", "/token"), api("GET", "/models")]);
        // The name under which this browser reaches the runner also works for programs here.
        access = { ...token, base_url: location.origin };
        // The examples are about conversations.
        const now = [...models.filter((entry) => !entry.capabilities.embeddings), ...remote].map((entry) => entry.id);
        if (JSON.stringify(now) !== JSON.stringify(names)) {
          const wanted = model.value || saved("model");
          names = now;
          model.replaceChildren(...[...new Set(names)].map((id) => h("option", { value: id }, id)));
          if (names.includes(wanted)) model.value = wanted;
        }
        draw();
      },
    };
  });

  // ------------------------------------------------------------ settings

  const LINKS = { disconnected: ["info", "Not joined"], connecting: ["warn", "Connecting"], connected: ["good", "Connected"], paused: ["warn", "Paused"], failed: ["danger", "Failed"] };

  register("settings", "Settings", () => {
    const engines = slot({ class: "stack" });
    const form = slot({ class: "stack" });
    const cloud = slot({ class: "stack" });
    const gigabytes = (value) => String(Math.round((value / GIB) * 100) / 100);

    function drawForm(settings) {
      const keep = settings.keep_alive_seconds;
      const alive = choice([["0", "Not at all"], ["60", "1 minute"], ["300", "5 minutes"], ["600", "10 minutes"], ["1800", "30 minutes"], ["3600", "1 hour"], ["86400", "1 day"], ["-1", "Until the runner stops"]], String(keep ?? -1));
      if (alive.selectedIndex < 0) alive.append(h("option", { value: String(keep), selected: true }, duration(keep)));
      const ram = h("input", { type: "number", min: 0, step: "any", value: gigabytes(settings.ram_cache_bytes) });
      const ssd = h("input", { type: "number", min: 0, step: "any", value: gigabytes(settings.ssd_cache_bytes) });
      const hub = h("input", { type: "url", value: settings.hub_url, spellcheck: "false" });
      const worker = h("input", { type: "url", value: settings.worker_url ?? "", spellcheck: "false", placeholder: "http://127.0.0.1:8000" });
      const size = (input, before) => (input.value === gigabytes(before) ? before : Math.round(Number(input.value) * GIB));
      return h("section", { class: "card" }, h("h2", {}, "Runner"),
        h("div", { class: "fields" }, field("Keep unused models loaded", alive), field("Cache in memory, in GB", ram), field("Cache on the disk, in GB", ssd)),
        field("Address of Pengby Hub", hub), field("Address of a vLLM or SGLang server", worker, "The rack engine sends requests there. Leave it empty to use the GPUs directly."),
        h("div", {}, h("button", { class: "primary", type: "button", "data-key": "save", onclick: act(() => api("POST", "/settings", {
          keep_alive_seconds: Number(alive.value), ram_cache_bytes: size(ram, settings.ram_cache_bytes), ssd_cache_bytes: size(ssd, settings.ssd_cache_bytes),
          ...(hub.value.trim() !== settings.hub_url && { hub_url: hub.value.trim() }), ...(worker.value.trim() !== (settings.worker_url ?? "") && { worker_url: worker.value.trim() }),
        }), "Saved") }, "Save")));
    }

    function drawEngines(chosen, list) {
      const pick = (kind) => h("button", { type: "button", "aria-pressed": String(kind === chosen), "data-key": `engine ${kind}`, onclick: act(() => api("POST", "/engines", { engine: kind }), "Saved") }, kind);
      return h("section", { class: "card" }, h("div", { class: "row apart" }, h("h2", {}, "Engine"), h("div", { class: "segments", role: "group", "aria-label": "Engine" }, ["auto", "mlx", "ggml", "rack"].map(pick))),
        h("p", { class: "muted" }, "Auto picks the fastest engine that can run the format of a model."),
        table([["Engine"], ["State"], ["Details", "name"], ["Devices", "name"]], list.map((engine) => [engine.kind, engine.available ? pill("good", "Works here") : pill("danger", "Not here"), [engine.detail, engine.version && h("small", {}, ` ${engine.version}`)], engine.devices.join(", ") || "–"])));
    }

    function joinDialog(models) {
      const url = h("input", { type: "url", required: true, placeholder: "wss://…", spellcheck: "false" });
      const key = h("input", { type: "password", required: true, autocomplete: "off" });
      const boxes = models.map(({ id }) => h("input", { type: "checkbox", value: id }));
      ask("Join a Pengby Cloud endpoint", [
        h("p", { class: "muted" }, "The runner opens a connection to the endpoint. Only requests to models pass through it, never the settings or files of this computer."),
        field("Address of the endpoint", url), field("Key", key),
        models.length > 0 && h("div", { class: "stack" }, h("strong", {}, "Models to share"), h("small", {}, "Without a choice, all are shared."), boxes.map((box) => h("label", { class: "check" }, box, box.value))),
      ], "Join", () => api("POST", "/cloud/join", { url: url.value.trim(), key: key.value.trim(), models: boxes.filter((box) => box.checked).map((box) => box.value) }));
    }

    function drawCloud(link, models) {
      const joined = link.state !== "disconnected";
      const call = (name, label, kind) => h("button", { class: kind, type: "button", "data-key": `cloud ${name}`, onclick: act(() => api("POST", `/cloud/${name}`)) }, label);
      return h("section", { class: "card" }, h("div", { class: "row apart" }, h("h2", {}, "Pengby Cloud"), pill(...LINKS[link.state])),
        joined ? h("dl", { class: "facts" }, [["Endpoint", link.endpoint_id], ["Address", link.public_url], ["Shared", link.shared_models.join(", ") || "All models"], ["Since", link.connected_since_ms && ago(link.connected_since_ms)], ["Problem", link.last_error]]
          .filter(([, value]) => value).map(([label, value]) => [h("dt", {}, label), h("dd", {}, value)]))
          : h("p", { class: "muted" }, "Join an endpoint to reach the models of this computer from elsewhere, without opening a port."),
        h("div", { class: "row" }, joined ? [link.state === "paused" ? call("resume", "Resume", "primary") : call("pause", "Pause"), call("leave", "Leave", "danger")]
          : h("button", { type: "button", "data-key": "cloud join", onclick: () => joinDialog(models) }, "Join…")));
    }

    return {
      nodes: [head("Settings", "They apply at once and survive a restart."), engines, form, cloud],
      pace: () => 4000,
      async update() {
        const [settings, list, link, { models }] = await Promise.all([api("GET", "/settings"), api("GET", "/engines"), api("GET", "/cloud/status"), api("GET", "/models")]);
        engines.show(list, () => drawEngines(list.choice, list.engines));
        const { engine, ...others } = settings;
        form.show(others, () => drawForm(settings));
        cloud.show([link, models.map(({ id }) => id)], () => drawCloud(link, models));
      },
    };
  });

  // ------------------------------------------------------------ start

  document.addEventListener("DOMContentLoaded", () => {
    document.getElementById("nav").append(...Object.values(VIEWS).map(({ id, label }) => h("a", { href: `#${id}` }, icon(id), label)));
    document.getElementById("theme").addEventListener("click", () => {
      root.dataset.theme = isLight() ? "dark" : "light";
      save("theme", root.dataset.theme);
      drawTheme();
    });
    drawTheme();
    matchMedia("(prefers-color-scheme: light)").addEventListener("change", drawTheme);
    document.getElementById("login").addEventListener("submit", async (event) => {
      event.preventDefault();
      const [token, problem] = [document.getElementById("login-token"), document.getElementById("login-problem")];
      problem.textContent = "";
      try {
        const response = await fetch("/ui/session", { method: "POST", headers: { "content-type": "application/json", "x-pengby-ui": "1" }, body: JSON.stringify({ token: token.value.trim() }) });
        if (!response.ok) throw new Error("This token is not valid.");
        token.value = "";
        start();
      } catch (error) {
        problem.textContent = error.message;
      }
    });
    addEventListener("hashchange", () => { if (state.view) open(); });
    document.addEventListener("visibilitychange", () => { if (!document.hidden) refresh(); });
    start();
  });

  function start() {
    document.getElementById("login").hidden = true;
    document.getElementById("shell").hidden = false;
    open();
  }
})();
