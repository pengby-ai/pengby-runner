<p align="center">
  <a href="https://pengby.com/product/runner">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset=".github/assets/banner-dark.png">
      <img alt="Pengby Model Runner — run open models everywhere." src=".github/assets/banner-light.png" width="100%">
    </picture>
  </a>
</p>

<p align="center">
  <a href="#quick-start"><b>Quick start</b></a>&nbsp;&nbsp;·&nbsp;&nbsp;<a href="#benchmarks"><b>Benchmarks</b></a>&nbsp;&nbsp;·&nbsp;&nbsp;<a href="#models"><b>19 Verified Models</b></a>&nbsp;&nbsp;·&nbsp;&nbsp;<a href="#cluster"><b>Clusters</b></a>&nbsp;&nbsp;·&nbsp;&nbsp;<a href="#rack-mode"><b>GPU Racks</b></a>&nbsp;&nbsp;·&nbsp;&nbsp;<a href="#security"><b>Security</b></a>&nbsp;&nbsp;·&nbsp;&nbsp;<a href="https://pengby.com/product/runner"><b>pengby.com</b></a>
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: Apache 2.0" src="https://img.shields.io/badge/license-Apache_2.0-dba273?style=flat-square&labelColor=232120"></a>
  <img alt="Written in Rust" src="https://img.shields.io/badge/Rust-1.94-eae5dd?style=flat-square&labelColor=232120&logo=rust&logoColor=eae5dd">
  <img alt="Apple Silicon MLX + GGML CUDA/Vulkan + vLLM Rack" src="https://img.shields.io/badge/MLX_·_GGML_·_CUDA_·_vLLM-eae5dd?style=flat-square&labelColor=232120&label=engines">
  <img alt="OpenAI, Anthropic and Ollama APIs" src="https://img.shields.io/badge/OpenAI_·_Anthropic_·_Ollama-eae5dd?style=flat-square&labelColor=232120&label=APIs">
</p>

**Pengby Model Runner is one Rust binary that runs open models everywhere — Apple silicon Macs, Linux and Windows GPUs, server racks and multi-node clusters.** On Apple silicon it calls MLX directly from Rust with zero Python (and degrades cleanly to GGML Metal if `libmlxc` isn't installed); on Linux and Windows it runs GGUF models across CUDA, Vulkan and CPU via GGML; on GPU server racks it runs multi-GPU continuous batching or fronts your vLLM/SGLang workers behind the same API with zero measurable overhead.

Every machine gets the same **OpenAI, Anthropic and Ollama APIs**, a **tiered RAM + SSD/NVMe prompt KV cache** that survives restarts, **per-family tuned sampling defaults** out of the box, an embedded **dark/light web dashboard at `/ui`**, and **one-command pairing** across Macs and Linux servers over SPAKE2 and pinned-certificate mTLS.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/ui-models-dark.png">
    <img alt="Pengby Model Runner embedded dashboard showing installed models, hardware fit ratings, loaded state and Pengby Hub catalog" src=".github/assets/ui-models-light.png" width="100%">
  </picture>
</p>

## Why Pengby Model Runner

<table>
<tr>
<td width="50%" valign="top">

**Native MLX on Apple silicon — zero Python.** `runner-mlx` talks straight to `libmlxc` on Metal GPU with safetensors verification, wired memory limits, unified memory KV caching and no untrusted model code execution. On an M5 Max it decodes `qwen3:4b` at **101–106 tok/s** vs Ollama's **60 tok/s**.

</td>
<td width="50%" valign="top">

**GGML CUDA, Vulkan & CPU everywhere else.** Runs any GGUF across single or multi-GPU Linux boxes, automatically splits layers across GPUs and RAM, switches KV cache to `q8` on large models and long contexts, and keeps contiguous slots so concurrent throughput stays high.

</td>
</tr>
<tr>
<td valign="top">

**GPU rack ready.** Built-in multi-GPU continuous batching plus first-class `rack` worker mode (`--engine vllm` / `--engine sglang`) that supervises or proxies vLLM/SGLang with **0% measured proxy overhead** at 1–8× concurrency and exposes every model through the same `/v1` and `/api` endpoints.

</td>
<td valign="top">

**Tiered RAM + SSD/NVMe prompt cache.** Long system prompts and coding contexts are computed once, kept in memory, and persisted to SSD/NVMe. On a 1,760-token prompt, TTFT drops from **2,923 ms cold → 100 ms from RAM (29×)** and **255 ms after a full restart from SSD (11×)**.

</td>
</tr>
<tr>
<td valign="top">

**Multi-Mac & hybrid clusters.** Discover nodes over mDNS or IP, pair with a 6-digit PIN (**SPAKE2** bound to TLS 1.3 pinned-cert fingerprints), route requests to the best node, stream verified models P2P with `pengby-runner send`, or split giant models across nodes: GGUF between any systems, native MLX between Macs.

</td>
<td valign="top">

**Out-of-the-box defaults that just work.** Per-family sampling presets (Qwen3 thinking/direct, Qwen 2.5 Coder, Gemma 3 & 4, Llama 3.x, DeepSeek-R1, Ministral, Phi-4 Mini, SmolLM3, GPT-OSS) plus `generation_config.json` loading, tool-call and reasoning parsers across all 19 curated models.

</td>
</tr>
</table>

## Quick start

Install with one command into `~/.local/bin` (or `%LOCALAPPDATA%\Pengby\bin` on Windows):

```sh
curl -fsSL https://pengby.com/install-runner.sh | sh
```

```powershell
irm https://pengby.com/install-runner.ps1 | iex    # Windows PowerShell
```

Pull a model from **Pengby Hub** (pinned revisions + SHA-256 verified) or any Hugging Face repo (`hf:owner/repo`), and run it:

```sh
pengby-runner catalog                  # see all 19 curated models and how fast each fits your hardware
pengby-runner pull qwen3:4b            # picks MLX 4-bit on Apple silicon, GGUF Q4_K_M on Linux/Windows
pengby-runner run qwen3:4b "Explain lock-free ring buffers in 3 bullets."   # pulls the model first if needed
pengby-runner open                     # opens the embedded dashboard at http://127.0.0.1:11440/ui
```

From **Pengby CLI, TUI and Desktop**, local models are integrated natively with zero configuration:
- **CLI**: `pengby runner pull qwen3:4b` · `pengby run -m pengby-runner/qwen3:4b "Review this diff"`
- **TUI**: `/local-models` opens the catalog, download manager and model switcher
- **Desktop**: **Settings → Local models** installs models in one click and adds them to the model picker

### Use with any OpenAI, Anthropic, or Ollama client

By default `pengby-runner` listens on `127.0.0.1:11440` and requires the bearer token stored at `~/.local/share/pengby/runner/token`, or `%LOCALAPPDATA%\pengby\runner\token` on Windows (pass `--no-auth` for local-only unauthenticated tools):

```python
from pathlib import Path
from openai import OpenAI

# On Windows: Path.home() / "AppData/Local/pengby/runner/token"
token = (Path.home() / ".local/share/pengby/runner/token").read_text().strip()
client = OpenAI(base_url="http://127.0.0.1:11440/v1", api_key=token)

reply = client.chat.completions.create(
    model="qwen3:4b",
    messages=[{"role": "user", "content": "Hello"}],
)
print(reply.choices[0].message.content)
```

Anthropic Messages API (`/v1/messages`), Ollama API (`/api/chat`, `/api/generate`, `/api/tags`, `/api/show`, `/api/pull`, `/api/embed`), llama-server compatible `/health`, `/props`, `/slots`, and Prometheus `/metrics` are all served from the same port.

GGUF models can also see. Import one together with its vision projector, and all of these APIs accept images as base64 data (addresses are never fetched):

```sh
pengby-runner import ./model-Q4_K_M.gguf --name my-model:27b --mmproj ./mmproj-F16.gguf
```

A projector in the same folder is found by itself if you import the whole folder.

## Embedded Dashboard

One binary ships a full dark and light web dashboard at `/ui` — Models & Hub with live fit ratings, interactive Playground with thinking & tool inspection, Activity & Benchmarks with cache hit rates, Cluster pairing, Cache controls, and API snippets.

<table>
<tr>
<td width="50%"><img alt="Pengby Model Runner Playground" src=".github/assets/ui-playground-dark.png"></td>
<td width="50%"><img alt="Pengby Model Runner Activity and Benchmarks" src=".github/assets/ui-activity-dark.png"></td>
</tr>
</table>

<a id="benchmarks"></a>
## Verified Benchmarks

Every number below was measured on real hardware against real model weights (512-token unique prompts, 128 output tokens, greedy decode, median of repeated runs).

### Apple Silicon — MacBook Pro M5 Max (128 GB Unified Memory)

| Model | Engine & Quant | Prompt (tok/s) | Decode (tok/s) | TTFT (ms) | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| `qwen3:0.6b` | **MLX 4-bit** | 9,154 | **234.4** | **55** | 0.34 GB RAM, 363 ms load |
| `llama3.2:3b` | **MLX 4-bit** | 700 | **125.6** | 728 | 1.81 GB RAM, 476 ms load |
| `qwen3:4b` | **MLX 4-bit** | 504 | **101.3** | 1,024 | 2.26 GB RAM (up to **105.9 tok/s** quiet) |
| `qwen3:4b` | **GGML Metal Q4_K_M** | **1,676** | 56.2 | 372 | — |
| `qwen3:4b` | Ollama 0.40.6 Q4_K_M | 1,588 | 60.1 | 349 | MLX is **1.69× faster decode** on same Mac |
| `gemma4:e4b` | **GGML Metal Q4_K_M** | **1,870** | 46.9 | 302 | Up to **72.1 tok/s** on idle GPU |
| `qwen3:8b` | **MLX 4-bit** | 287 | **54.0** | 1,794 | 4.61 GB RAM, 570 ms load |

*Measured on an actively used Mac (background load avg 37–55); idle GPU speeds are higher (`qwen3:4b` MLX 105.9 tok/s, `gemma4:e4b` GGML 72.1 tok/s).*

### Tiered RAM + SSD Prefix KV Cache (M5 Max, 1,760-Token Coding Prompt, 1,744 Cached)

| Engine (`qwen3:4b`) | Cold TTFT | Warm RAM Hit | SSD Hit After Full Restart | Speedup |
| --- | ---: | ---: | ---: | ---: |
| **MLX 4-bit** | 2,923 ms | **100 ms** | **255 ms** | **29× RAM / 11× SSD** |
| **GGML Metal Q4_K_M** | 1,362 ms | **55 ms** | **223 ms** | **25× RAM / 6× SSD** |

### Linux NVIDIA GPU — RunPod RTX 4090 (24 GB VRAM, CUDA 12.4)

| Workload (`512 in / 128 out`) | 1× Conc (tok/s) | 4× Conc (tok/s) | 8× Conc (tok/s) | 1× TTFT | Peak VRAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Pengby GGML `gpt-oss:20b` Q4_K_M** | **244** | — | — | **45 ms** | — |
| **Pengby GGML `qwen3:4b` Q4_K_M** | **225** | **694** | **862** | **35 ms** | 12.8 GB |
| **Pengby GGML `gemma4:e4b` Q4_K_M** | **160** | **478** | **591** | **44 ms** | 16.9 GB |
| **Pengby GGML `qwen3:8b` Q4_K_M** | **151** | **477** | 592 | 53 ms | 15.3 GB |
| **Pengby GGML `qwen3:14b` Q4_K_M** | **89** | — | — | 83 ms | — |
| vLLM 0.36 `Qwen3-8B` 4-bit AWQ | 152.1 | 503.1 | 816.6 | 63 ms | 21.8 GB |
| **Pengby Rack → vLLM `Qwen3-8B` BF16** | **59.2** | **212.6** | **387.4** | **70.6 ms** | 21.9 GB |
| Bare vLLM 0.36 `Qwen3-8B` BF16 | 59.2 | 210.9 | 383.4 | 71.7 ms | 21.9 GB |

*All 5 models passed 3/3 correctness and 100% tool calling with zero sampling overrides (including Gemma 4 nested & streamed tool calls). Prefix KV cache cut 2,947-token TTFT from **191 ms → 15.8 ms (12×)** and 8,982-token TTFT from **891 ms → 26 ms (34×)**.*

### Multi-GPU Production Node — 2× NVIDIA RTX 3090 (48 GB VRAM) vs `llama-server`

Head-to-head on `node00` serving the exact same 16.5 GB `qwen3.8:27b` (`Q4_K_M`) GGUF across both RTX 3090s (2 slots, 131,072 total context, `q8` KV cache, identical 610-token prompts):

| Metric | `llama-server` (baseline) | **Pengby Model Runner (`ggml` CUDA)** | Delta |
| --- | ---: | ---: | ---: |
| **1× TTFT** | 1,383 ms | **511 ms** | **2.7× faster** |
| **1× Prefill** | 441 tok/s | **1,193 tok/s** | **2.7× faster** |
| **1× Decode** | 40.6 tok/s | 39.4 tok/s | Within 2.9% |
| **2× Concurrent Aggregate** | 43.1 tok/s (2,089 ms max TTFT) | **45.8 tok/s (1,465 ms max TTFT)** | **+6.2% / 30% lower TTFT** |
| **VRAM Split (GPU 0 + GPU 1)** | 11.7 + 11.4 GiB *(incl. mmproj)* | **10.9 + 11.4 GiB** | Balanced across both GPUs |

<a id="models"></a>
## 19 Curated Models — Verified End-to-End

All 19 models in the Pengby Hub catalog are verified end-to-end with **zero caller sampling overrides** (3/3 correct answers, clean EOS stopping, 3/3 tool calling on tool-capable models, and reasoning extraction on thinking models):

| Tier | Models | Default Engine (Apple Silicon / Linux) |
| --- | --- | --- |
| **Fast** | `qwen3:0.6b`, `smollm3:3b`, `llama3.2:3b`, `phi4-mini:3.8b`, `qwen3:4b`, `gemma3:4b` | Native MLX where supported · GGML everywhere |
| **Balanced** | `qwen3:8b`, `gemma4:e4b`, `ministral3:8b`, `llama3.1:8b`, `qwen2.5-coder:7b`, `deepseek-r1:7b`, `gemma3:12b`, `qwen3:14b` | Native MLX + GGML (auto `q8` KV on ≥32K ctx) |
| **Strong** | `gpt-oss:20b`, `qwen3-moe:30b`, `qwen3:32b`, `llama3.3:70b` | Native MLX (up to 70B in 39.7 GB RAM) + GGML |
| **Embeddings** | `nomic-embed:v1.5` | GGML `Q8_0` (220 MB RAM, 7 ms latency) |

<a id="cluster"></a>
## Multi-Mac & Hybrid Clusters

Pair any combination of Macs and Linux GPU servers on your LAN with a one-time 6-digit PIN:

```sh
# On machine A
pengby-runner cluster on
pengby-runner cluster pair             # prints a 6-digit PIN (valid 2 minutes)

# On machine B
pengby-runner cluster on
pengby-runner cluster pair mac-studio.local --pin 482917
```

- **Zero-trust LAN pairing**: Unbiased SPAKE2 over Ed25519 bound to both peers' TLS 1.3 leaf certificate SHA-256 fingerprints, then pinned-cert mTLS with session resumption disabled.
- **Smart replica routing**: Gossip tracks loaded models, free VRAM/unified memory, and queue depth across the cluster so each request goes to the fastest node.
- **Verified P2P sync**: `pengby-runner send qwen3:32b --to gpu-box` streams verified weights directly over mTLS.
- **Distributed split**: `pengby-runner cluster placement llama3.3:70b split-pipeline` spreads models larger than one machine across nodes. GGUF models run on any mix of macOS, Linux and Windows, MLX models natively on two or more Macs. Each Mac gets layers in proportion to its free memory, and one that lacks the model receives only its own layers.
- **Verified live on a 3-Mac cluster**: tested with one single binary across an M5 Max (`mlx-c 0.7.0`), a Mac Studio M2 Max (`mlx-c 0.8.0`), and an M1 Max (no Homebrew `mlx-c`, clean Metal fallback) — **bit-for-bit greedy parity** on 2-Mac native MLX pipeline split (`qwen3:4b`, 681 MB auto-streamed layers `24..36`, 82.6 ms warm TTFT / 32.3 tok/s, 2.15 s local fast-path load after P2P sync), 3-Mac mixed-capability GGML RPC split, and clean `peer_lost` SSE recovery when a peer drops mid-stream.
- **Fastest link first**: two Macs joined by a Thunderbolt cable talk over it, and go back to the network when it is unplugged.
- **Cloud bridge**: `pengby-runner cloud join wss://...` tunnels selected local models into Pengby Cloud securely over an outbound WebSocket.

<a id="rack-mode"></a>
## GPU Server Rack Mode

For high-concurrency production racks, run `pengby-runner` with multi-GPU GGML or front vLLM / SGLang directly:

```sh
# Multi-GPU GGML with 16 concurrent slots and Q8 KV cache
pengby-runner serve --engine ggml --slots 16 --ctx-size 32768 --kv-precision q8

# Load a model before the first request: /health answers 503 until it is ready, /healthz always 200
pengby-runner serve --preload qwen3:32b --keep-alive forever

# Or manage / proxy a vLLM or SGLang worker behind the same API and dashboard
pengby-runner serve --engine vllm --vllm-url http://127.0.0.1:8000
```

<a id="security"></a>
## Security Model

- **Loopback-only by default** (`127.0.0.1:11440`) with a 256-bit random bearer token checked in constant time. Only your account can read its file (`0600`; on Windows, the permissions of your own `%LOCALAPPDATA%`).
- **Browser CSRF & DNS-rebinding defense**: `/ui` issues one-time tickets exchanged for `HttpOnly; SameSite=Strict` session cookies, validates `Host`, `Origin`, and `x-pengby-ui`, and ships a strict CSP (`default-src 'self'`).
- **Zero untrusted model code**: Only pure data files (`safetensors`, `gguf`, JSON tokenizers/configs) are read — never Python pickles or `trust_remote_code`. Every catalog download is SHA-256 verified before atomic promotion.

## Build from Source

Requires Rust 1.94+ (`rust-toolchain.toml`). On Apple silicon Macs, the runner looks for `libmlxc.dylib` when it starts, so building does not need it: get it with `brew install mlx-c`, put it next to the binary, or name its folder in `MLX_C_LIB_DIR`. Without it, GGUF models still run on Metal. On Linux NVIDIA servers, build with `--features cuda` (or `--features vulkan`). llama.cpp is compiled along the way, which takes a C++ compiler, CMake and libclang: `build-essential cmake libclang-dev` on Ubuntu, Visual Studio Build Tools, CMake and LLVM on Windows.

```sh
# Apple Silicon (native MLX + GGML Metal)
cargo build --release --bin pengby-runner

# Linux NVIDIA CUDA (portable static CUDA binary)
cargo build --release --bin pengby-runner --features cuda

# Run the full test suite (473 unit & integration tests on Apple silicon)
cargo test --workspace
```

## Workspace Layout

```text
crates/
  runner-protocol/    OpenAI, Anthropic, Ollama, management & cluster wire types
  runner-hardware/    Apple Silicon, CUDA, Vulkan, cgroup v1/v2 & Thunderbolt/PCIe detection
  runner-store/       Curated catalog, Pengby Hub & HF client, atomic SHA-256 downloads
  runner-cache/       Tiered RAM + SSD/NVMe prefix KV cache with radix prefix matching
  runner-mlx/         Native Rust + libmlxc Metal transformer engine (zero Python)
  runner-engine/      Unified EngineManager, GGML continuous batching, Rack proxy, defaults & parsers
  runner-cluster/     SPAKE2 + TLS 1.3 pinned-cert mTLS, mDNS, gossip, P2P sync, split & Cloud tunnel
  runner-server/      Axum HTTP server, auth/CSRF, multi-API translation, Prometheus & embedded /ui
  pengby-runner/      Single CLI & daemon binary
```

## The Pengby Family

| Repository | What it is |
| --- | --- |
| **[pengby](https://github.com/pengby-ai/pengby)** | Pengby Agent: open-source AI agent across CLI, TUI, Desktop, Chrome, server and SDKs. Apache 2.0. |
| **[pengby-runner](https://github.com/pengby-ai/pengby-runner)** | This repository: Pengby Model Runner for Apple silicon, Linux GPUs, server racks and clusters. Apache 2.0. |
| **[pengby-router](https://github.com/pengby-ai/pengby-router)** | Pengby Router: stateless OpenAI-compatible multi-provider gateway in Rust. MIT. |

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
