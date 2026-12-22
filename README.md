# Muse Glimmer 1.5 30B NVFP4 on one DGX Spark / GX10 with TensorFold

Serve the official **Muse Glimmer 1.5 NVFP4** open-weight checkpoint
(`meta-models/Muse-Glimmer-1.5-30B-NVFP4`) on a single NVIDIA DGX Spark / GX10
(GB10, SM12.1, 128 GB unified memory) with the dedicated TensorFold Muse Glimmer
CUDA server: upstream TensorFold at the pinned commit plus the vendored
[MiaAI-Lab GB10 patch](zig/patches-upstream/README.md) (Apache-2.0), which adds
the native `muse_glimmer_nvfp4` CUDA family with NVFP4 TMA kernels, FP8 E4M3
paged KV, and a working W4A16_NVFP4 DFlash-2 drafter.

This repository is an all-in-one recipe: Docker build, Hugging Face download, model
configuration, start/stop/status scripts, an OpenAI-compatible API, offline bundling, and
validation. Model weights are downloaded at runtime and are never stored in Git.

> **Compatibility note.** The model card notes that native Muse Glimmer 1.5 support is
> still landing in upstream engines. This recipe instead uses TensorFold at the pinned
> commit below plus the vendored MiaAI-Lab GB10 patch — a community integration, not an
> official Meta or NVIDIA support statement. The patch registers the native
> `muse_glimmer_nvfp4` family as the `muse_glimmer` family, **replacing the stock BF16
> family**, so this recipe serves the NVFP4 checkpoint only. The checkpoint has no built-in
> MTP head; the W4A16_NVFP4 DFlash-2 assistant drafter
> (`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`) works with the patched engine and
> is the default (`DRAFTS=dflash2`). Muse Glimmer 1.5 is a multimodal model (text, image,
> and video input); this recipe serves the text API by default.

## Contents

- [Requirements](#requirements)
- [Quick start](#quick-start)
- [Uninstall](#uninstall)
- [Configuration](#configuration)
- [Memory fit check](#memory-fit-check)
- [Start arguments](#start-arguments)
- [API access](#api-access)
- [Offline workflow](#offline-workflow)
- [Benchmarking](#benchmarking)
- [Measured results](#measured-results)
- [Validation](#validation)
- [Troubleshooting](#troubleshooting)
- [Versioning](#versioning)
- [Licenses](#licenses)

## Requirements

- One DGX Spark / GX10 with GB10 / SM12.1 and 128 GB unified memory.
- Linux on aarch64, Docker, and the NVIDIA Container Toolkit / runtime.
- An NVIDIA driver supported by the pinned TensorFold release (R580 or newer).
- ~20 GB free disk for the checkpoint and drafter (~18 GiB), plus space for the Docker image.
- Network access to Hugging Face and the pinned build dependencies on the first run.

## Quick start

```bash
# Optional: print the exact command without building, downloading, or starting.
DRY_RUN=1 ./start.sh

# First run: build the image, download the checkpoint, start, and smoke-test.
./start.sh

# Later operations.
./status.sh
./start.sh restart
./stop.sh
```

- The API listens on `0.0.0.0:18300` and is reachable at `http://<spark-address>:18300/v1`
  **when an API key is supplied**. The local health check uses `http://127.0.0.1:18300`.
- The first build is slow because it compiles the SM12.1 CUDA kernels.
- The checkpoint is approximately **17.4 GB** on disk (16.2 GiB NVFP4 target),
  plus **1.9 GB** for the DFlash-2 drafter.

## Uninstall

`./uninstall.sh` removes the resources this recipe owns: the container, the Docker image, the
downloaded model weights, and the state/log directories. It only touches resources created by
this recipe — **other Hugging Face models in the same cache are never removed**.

```bash
./uninstall.sh --dry-run   # preview what would be removed (removes nothing)
./uninstall.sh              # asks for confirmation before deleting
./uninstall.sh --yes        # skip the confirmation prompt
```

Options: `--keep-weights` keeps the ~18 GiB download (model plus drafter) for a later
reinstall; `--keep-image` keeps the Docker image. The CUDA kernel cache and any offline
bundle files/directories are left in place; the script prints their locations for optional
manual cleanup.

## Configuration

Edit **`model-config.env`** to change the model and serving settings. It is gitignored
because it can hold an API key. A tracked template lives at `model-config.env.example`.

```bash
cp model-config.env.example model-config.env
# edit model-config.env, then:
./start.sh restart
```

**Precedence** (highest to lowest):

1. Environment variables, e.g. `PORT=19000 ./start.sh`.
2. `model-config.env` in the repository (or `.env` as a legacy fallback).
3. Built-in defaults in `scripts/config.sh`.

Select another file explicitly with `MODEL_CONFIG=/path/to/file ./start.sh`.

### Defaults

| Setting | Default | Notes |
|---|---|---|
| `MODEL_ID` | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` | Official Muse Glimmer 1.5 NVFP4 checkpoint (the patched engine serves this one only). |
| `MODEL_REVISION` | `10be8b0abc62ea899ac715f7d9ad29517b203604` | Pinned snapshot; empty follows cached `main`. |
| `DRAFTS` | `dflash2` | `dflash2` W4A16_NVFP4 DFlash-2 drafter (default — works with the patch) · `0` plain decode. No built-in MTP head. |
| `DRAFTER_ID` | `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` | Only used with `DRAFTS=dflash2`. |
| `DRAFTER_REVISION` | `29586efd3008f8df8f0c6fd573ec283e3cd85e43` | Pinned DFlash-2 assistant snapshot. |
| `HOST` | `0.0.0.0` | Non-loopback bind requires an API key; use `127.0.0.1` for local-only. |
| `PORT` | `18300` | HTTP API port. |
| `SERVED_NAME` | `muse-glimmer-1.5-30b` | Model id advertised by the API. |
| `CONTEXT` | `1048576` | Prompt+reply window, 1–1048576; lower to save memory. |
| `PARALLEL` | `1` | Concurrent streams, 1–8; the engine admits what fits — roughly eight 1M-context streams on a 128 GB Spark (see [Memory fit check](#memory-fit-check)). |
| `PROMPT_CACHE_GIB` | `16` | Prompt-cache budget in GiB. |
| `MAX_TOKENS` | `32768` | Default completion limit; requests may override. |
| `TEMPERATURE` | `1.0` | Default sampling temperature; `0` is greedy. |
| `TOP_P` | `1.0` | Default nucleus sampling. |
| `TOP_K` | `0` | Default top-k; `0` disables it. |
| `TENSORFOLD_API_KEY` | empty | Empty generates a key on first real start. |
| `API_KEY_FILE` | `$HOME/.local/state/muse-glimmer-tf/api_key` | Generated key file, mode `600`. |
| `AUTO_GENERATE_API_KEY` | `1` | `1` generates a key for non-loopback binds. |
| `TENSORFOLD_MEMORY_RESERVE_GIB` | `8` | Memory reserve passed to TensorFold. |
| `HF_HUB_OFFLINE` | `0` | `1` forces offline and blocks repair. |
| `HF_TOKEN` | unset | Optional; a warning is shown if absent. |
| `WAIT_TIMEOUT` | `1800` | Health-check timeout (seconds). |
| `STOP_TIMEOUT` | `30` | Graceful stop timeout (seconds). |
| `FOREGROUND` | `0` | `1` follows logs and exits with the server. |
| `DRY_RUN` | `0` | `1` prints the Docker command only. |
| `PREPARE` | `auto` | `0` skips preparation; otherwise runs it. |
| `MEM_CHECK` | `1` | `1` runs the host memory preflight. |
| `MEM_NEED_GIB` | `45` | Estimated host memory needed by the preflight. |
| `HF_CACHE` | `$HOME/.cache/huggingface` | HF cache mounted read-only into the container. |
| `KERNEL_CACHE` | `$HOME/.cache/tensorfold-muse-glimmer` | CUDA kernel cache mounted at `/cache`. |
| `STATE_DIR` | `$HOME/.local/state/muse-glimmer-tf` | Locks, generated key, runtime state. |
| `LOG_DIR` | `$HOME/.cache/tensorfold-muse-glimmer/logs` | Archived container logs. |
| `CONTAINER_NAME` | `muse-glimmer-tf` | Docker container name. |
| `IMAGE` | `tensorfold-muse-glimmer:main-7436b45-sm121` | Docker image name; leave unchanged. |
| `TF_REF` / `TF_SM` | `7436b454…` / `121` | Pinned TensorFold commit (plus the vendored patch) and CUDA arch. |
| `BASE_IMAGE` | `nvcr.io/nvidia/pytorch:26.07-py3` | NVIDIA base image for the build. |

The full window plus one stream is the requested default. If the Spark runs out of memory,
lower `CONTEXT`, `PROMPT_CACHE_GIB`, or both. `MEM_CHECK=0` does not make an unfitting
configuration safe — see [Memory fit check](#memory-fit-check).

## Memory fit check

`scripts/check_memory.py` sweeps context window against concurrency (x1–x4 by default) and marks
each configuration with a green check (fits) or a red cross (does not fit), then recommends the
largest context that fits at the lowest concurrency. Because the KV cache scales with
context × parallel, the report shows how the largest usable context shrinks as concurrency rises.
It also sweeps the prompt-cache budget (8 GiB and 32 GiB around the 16 GiB default) at a fixed
context/concurrency, since the KV cache and prompt cache compete for the same memory. The
recommendation always stays on the default cache budget.
The estimate mirrors the engine's CUDA stream admission: streams fit in the free memory left
after the weights, the OS/driver share, the memory reserve, the prompt-cache budget, the
drafter, forward scratch, and startup costs. The KV part reflects the patched family's FP8
E4M3 paged KV: the 13 full-attention layers live in 512-row pages (3.45 MiB per page), while
the 39 sliding-window layers live in a fixed 12-page ring per stream (124.3 MiB). On a 128 GB
Spark the driver reads about 116 GiB free, so at the 1M default context roughly **eight
concurrent streams** fit — higher `PARALLEL` values are refused by the engine with "CUDA
memory fits fewer Muse-Glimmer streams than asked". Lower `CONTEXT` (or `PROMPT_CACHE_GIB`)
for more streams; the fit check shows the tradeoff.

```bash
python3 scripts/check_memory.py                 # interactive; offers to write model-config.env
python3 scripts/check_memory.py --no-prompt     # report only
python3 scripts/check_memory.py --target-gb 100 # check a different capacity
python3 scripts/check_memory.py --json          # machine-readable output
```

When a configuration is recommended, the script offers to write it to `model-config.env`
(`CONTEXT`, `PARALLEL`, `PROMPT_CACHE_GIB`, `DRAFTS`). If that file already exists, the script
reads it and asks per setting — "Replace `CONTEXT=<existing>` with `CONTEXT=<recommended>`?" —
updating only the settings you accept and preserving comments and every other line. Use
`--write` to apply the four settings to an existing file without asking, or `--config-path` to
choose a different file.

`./start.sh` runs this check automatically the first time you start without a `model-config.env`
(interactive terminals only; skipped for `DRY_RUN=1` and non-interactive starts).

## Start arguments

Extra arguments are forwarded to `tensorfold-native serve` after the defaults, so later
values win:

```bash
./start.sh restart --context 262144
./start.sh restart --parallel 2 --prompt-cache-gib 8
DRAFTS=0 ./start.sh restart                 # disable speculative drafting
DRAFTS=dflash2 ./start.sh restart           # W4A16_NVFP4 DFlash-2 drafter (default)
FOREGROUND=1 ./start.sh                     # follow logs in the foreground
DRY_RUN=1 ./start.sh --context 65536        # print the Docker command only
```

## API access

For the default `HOST=0.0.0.0` a key is mandatory. If `TENSORFOLD_API_KEY` is empty, the
first real `./start.sh` generates a random key (Python `secrets`) and stores it in
`API_KEY_FILE` with mode `600`; the script never prints it. You can instead set a strong key
directly in `model-config.env` or the environment.

Clients send the key as a bearer token:

```bash
curl -s http://127.0.0.1:18300/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'Authorization: Bearer <your-api-key>' \
  -d '{
    "model": "muse-glimmer-1.5-30b",
    "messages": [{"role": "user", "content": "Write a Python fibonacci function."}],
    "max_tokens": 512,
    "temperature": 1.0,
    "top_p": 1.0
  }'
```

For an OpenAI client use `base_url=http://<spark-address>:18300/v1`, model id
`muse-glimmer-1.5-30b`, and the same bearer key. For local-only access set `HOST=127.0.0.1`
in `model-config.env` and restart.

### Docker preparation separately

```bash
scripts/prepare.sh                 # build image and download weights
scripts/prepare.sh --image-only    # build only
scripts/prepare.sh --download-only # download only
scripts/prepare.sh --rebuild       # force an image rebuild
scripts/prepare.sh --cache-dir /path/to/cache   # use a non-default HF cache
```

The Dockerfile uses `nvcr.io/nvidia/pytorch:26.07-py3` and builds `tensorfold-native`
from TensorFold commit `7436b454110b83aca95f830a3383b5ad81c149c8` **plus the vendored
MiaAI-Lab GB10 patch series** (`zig/patches-upstream/`, applied with `git apply` after
checkout) with Zig 0.17.0 and `nvcc` for SM12.1 (`-Dgpu=spark`, the one-server product
build for a GB10). The grammar library and notices come from the SHA-256-verified official
TensorFold v1.4.7 linux-aarch64 release. The image contains no model weights.

If no Hugging Face token is configured, `prepare.sh` warns before downloading. For faster
or less rate-limited downloads:

```bash
export HF_TOKEN=hf_your_token
# or: hf auth login
```

## Offline workflow

Use this when the target Spark has no internet access. Two steps: build one compressed
bundle on an online machine, then apply it on the offline device. The bundle contains only
the required HF `blobs`, `snapshots`, and `refs`, plus `image.tar` and `bundle.json`, using
gzip level 9 and excluding unnecessary cache metadata.

### Step 1 — Build the bundle (online machine)

```bash
scripts/prepare-offline.sh --output /path/muse-glimmer-1.5-offline.tar.gz
```

- The HF cache defaults to `./.offline-cache` in the invocation directory (not your home
  directory). Override with `--cache-dir /path/to/cache` (alias `--model-cache`).
- By default it downloads/repairs weights and builds a missing compatible image when Docker
  is available (on Linux; on macOS via Docker Desktop).
- To reuse an existing image archive instead:

  ```bash
  scripts/prepare-offline.sh \
    --image-archive /path/existing-image.tar \
    --output /path/muse-glimmer-1.5-offline.tar.gz
  ```

- `--skip-prepare` skips downloads/builds when the cache is already complete.

### Step 2 — Apply the bundle (offline device)

```bash
scripts/use-offline.sh --bundle /path/muse-glimmer-1.5-offline.tar.gz

# Or only unpack, validate, and load the image:
scripts/use-offline.sh --bundle /path/muse-glimmer-1.5-offline.tar.gz --prepare-only
```

The script safely extracts the bundle, validates every indexed shard, loads `image.tar` only
when needed, verifies image labels, and starts with `HF_HUB_OFFLINE=1 PREPARE=0`. It never
downloads weights, builds the engine, or contacts a registry. Extraction defaults to
`./.offline-bundle` in the invocation directory; reuse it for the same bundle or pass a new
`--work-dir`. The offline device needs Docker with the NVIDIA runtime and enough disk for
the extracted weights and image.

### Platform notes

- **The CUDA image is built automatically** when Docker is available. On Linux this is
  expected to work; on macOS it uses Docker Desktop. Docker Desktop caps its build VM at a
  few GiB, and the CUDA compile can run out of memory there, so `prepare.sh` serializes the
  build on macOS (`-j1`). If it still fails, raise the Docker Desktop memory limit
  (Settings → Resources), or build the image on Linux (e.g. on the Spark) and pass it with
  `--image-archive`, or supply a compatible local image.
- The shell wrappers run in Bash on macOS/Linux and in Git Bash or WSL on Windows. For
  native Windows, use Python 3 and call `scripts/offline_bundle.py create` directly; Docker
  Desktop is needed for `docker save`, or provide `--image-archive`.
- If neither the `hf` CLI nor Python `huggingface_hub` is installed, `prepare.sh` falls back
  to `scripts/hf_download.py`, which uses only the Python standard library for public
  repositories, supports resumable `.part` downloads, and writes the HF cache layout. For
  gated/private repositories install `hf` or `huggingface_hub` and set a token.
- **Progress:** downloads and bundling show an in-place bar (percentage, speed, ETA) on a
  terminal, or periodic lines when redirected to a log. Pass `--quiet` to
  `scripts/hf_download.py` or `scripts/offline_bundle.py create` to suppress it. Ctrl+C is
  safe; rerun to resume from `.part` files.

## Benchmarking

Run on the target Spark after starting the server; no arguments are required:

```bash
python3 tools/benchmark.py
```

Defaults: **prose and Python** decode workloads at concurrency **1, 2, 3, 4**, then prefill
at **4K, 8K, 16K, 32K, 64K, 128K**. Decode uses **3 repetitions** (median); prefill uses
**1 repetition**. Sampling is temperature **1**, thinking **on**, **top_k 20**. Headings
identify backend, DFlash-2 drafting state, and workload:

```text
Decode (Muse Glimmer 1.5 30B · tensorfold DFlash-2 on, Prose · temp 1 · thinking on · top_k 20)
Decode (Muse Glimmer 1.5 30B · tensorfold DFlash-2 on, Python · temp 1 · thinking on · top_k 20)
```

- `--drafts on|off|both` selects TensorFold DFlash-2 modes (the server must run with
  `--drafter` for `on`; the default server runs with `DRAFTS=dflash2`).
- `--workloads prose python` selects decode workloads (default both). The Python workload is
  a substantial TTL-cache implementation task with tests, typing, persistence, concurrency,
  and enough detail to generate a long completion.
- Prefill runs once per engine/drafting configuration, never once per decode workload.
- Default prefill contexts never exceed 128K; larger values require explicit `--contexts`,
  e.g. `--contexts 262144`.

### Parallel preflight check

Before benchmarking, the script reads the effective `--parallel` from the `muse-glimmer-tf`
container (falling back to `PARALLEL` in `model-config.env`/`MODEL_CONFIG`). By default it
requires that value to equal the **largest requested concurrency**. For the ×1–×4 report, set
`PARALLEL=4` and restart first — at the 1M default context the engine fits roughly eight
streams, so ×4 is fine at the full window. Lower levels are valid subsets.

```bash
python3 tools/benchmark.py --concurrency 1 2 3 4   # fail clearly if unsuitable
python3 tools/benchmark.py --allow-larger-parallel  # permit a larger pool
python3 tools/benchmark.py --skip-parallel-check    # skip for a remote server
```

### Optional vLLM comparison

Provide working vLLM endpoints to add a baseline to the same Markdown report. Use separate
endpoints because vLLM drafting is configured server-side, not via the TensorFold request
field:

```bash
python3 tools/benchmark.py \
  --url http://127.0.0.1:18300 \
  --model muse-glimmer-1.5-30b \
  --api-key '<tensorfold-api-key>' \
  --vllm-url 'http://<vllm-drafting-on-address>:8000' \
  --vllm-no-drafts-url 'http://<vllm-drafting-off-address>:8000' \
  --vllm-model muse-glimmer-1.5-30b \
  --runs 3
```

`--vllm-url` must be a working vLLM server **with DFlash-2 drafting enabled**;
`--vllm-no-drafts-url` **with drafting disabled**. Use `--vllm-api-key` if required. The
script does not start or verify vLLM; both endpoints must already run the same model with
comparable settings. No vLLM installation is verified in this development environment.

Output is Markdown with columns **Concurrency, Aggregate tok/s, Per-stream tok/s, TTFT** for
decode and **Context, Prefill tok/s, TTFT, Prompt tokens** for prefill. Decode results appear
in separate Prose and Python tables per engine/drafting configuration. Paste new tables under
[Measured results](#measured-results).

Useful options:

```bash
python3 tools/benchmark.py                                        # defaults
python3 tools/benchmark.py --skip-prefill --concurrency 1 2 4     # quick decode-only
python3 tools/benchmark.py --workloads python --skip-prefill      # Python-only decode
python3 tools/benchmark.py --skip-decode --contexts 4096 8192 16384 --prefill-runs 1
python3 tools/benchmark.py --skip-decode --contexts 262144        # explicit large context
python3 tools/benchmark.py --label 'My model' --top-k 20 --no-thinking
```

`--container` changes the container inspected for the preflight check. `--runs N` sets decode
repetitions (default 3, median). `--prefill-runs N` sets prefill repetitions (default 1,
median). `--timeout` sets the per-request timeout. The full default prefill sweep is slow on a
1M-context model; start with a smaller `--contexts` list. If the API key was auto-generated,
pass it with `--api-key` or export `TENSORFOLD_API_KEY` first.

## Measured results

No benchmark tables yet for this recipe's configuration. Start the server on the target
Spark and run `python3 tools/benchmark.py`; paste the Markdown report here. The tooling,
measurement notes, and report format are documented under
[Benchmarking](#benchmarking). For published reference numbers on the same
NVFP4 + DFlash-2 configuration (measured by MiaAI-Lab on a DGX Spark), see their
[repository](https://github.com/MiaAI-Lab/Muse-Glimmer-1.5-DGX-Spark).

## Validation

Offline checks need no Docker, GPU, or model downloads:

```bash
python3 -m unittest discover -s tests -v
```

Against a running server (add `--api-key <your-api-key>` when required):

```bash
python3 tools/smoke.py --url http://127.0.0.1:18300
python3 tools/check.py --url http://127.0.0.1:18300 \
  --model muse-glimmer-1.5-30b --drafted
```

`tools/check.py --drafted` compares greedy output with drafting enabled against
`draft: false`. It is a functional check, not a benchmark or a guarantee of bit-exact output
for every sampling configuration.

**Validation status:** the offline test suite and dry-run checks pass in the development
environment. This development environment has no Docker or NVIDIA GPU, so no build,
download, or serving run is claimed here.

## Troubleshooting

```bash
docker logs -f muse-glimmer-tf
./status.sh
./stop.sh
```

- **Build or download fails:** check network access, the pinned revisions, and free disk.
- **Interrupted download:** run `scripts/prepare.sh` again. It validates every indexed shard,
  resumes missing files, and forces a fresh download only if normal repair is insufficient.
  If `HF_HUB_OFFLINE=1`, set it to `0` first so repair can reach the network.
- **Server exits during loading:** inspect the last 40 log lines and available memory.
- **Port already in use:** choose another `PORT` or stop the other service.
- **API authentication fails:** check `TENSORFOLD_API_KEY` and the generated `API_KEY_FILE`.
- **DFlash-2 drafting fails:** the patched engine serves the NVFP4 checkpoint with a
  working W4A16_NVFP4 drafter. If a drafted request still fails, check that the image was
  built from the pinned `TF_REF` **with the patch applied** (the build log prints
  `applying …patch`), and that `DRAFTER_ID`/`DRAFTER_REVISION` match the NVFP4 assistant.
  Fall back to `DRAFTS=0` for plain decode if needed.

## Versioning

This recipe follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html). Notable changes
are recorded in [`CHANGELOG.md`](CHANGELOG.md) using the
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) format, and each release is tagged
`vX.Y.Z` in git.

## Licenses

The recipe code is provided under the MIT license in `LICENSE`. TensorFold is Apache-2.0; its
license, notices, and third-party notices are copied into the image. The vendored
[MiaAI-Lab GB10 patch](zig/patches-upstream/README.md) is **Apache-2.0** (Copyright 2026
MiaAI-Lab; license text in `zig/patches-upstream/LICENSE`), applied as-is. The NVIDIA base
image and its software remain under NVIDIA's terms.

The official NVFP4 model and the optional W4A16_NVFP4 DFlash-2 drafter are **Apache-2.0**
(the model repositories also ship a usage policy). Review the license before use. See
`NOTICE` and `CREDITS.md` for source links.
