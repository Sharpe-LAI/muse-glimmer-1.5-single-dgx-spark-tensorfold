# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

### Changed

### Fixed

## [1.1.0] - 2026-12-22

### Changed

- **Switched to the NVFP4 checkpoint and adopted the MiaAI-Lab GB10 patch.**
  The recipe now serves `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (16.2 GiB)
  with its W4A16_NVFP4 DFlash-2 assistant drafter (1.7 GiB) on TensorFold
  `7436b454` plus the vendored
  `zig/patches-upstream/0001-muse-glimmer-1.5-nvfp4-dflash2-gb10.patch`
  (Apache-2.0, Copyright 2026 MiaAI-Lab, from
  https://github.com/MiaAI-Lab/Muse-Glimmer-1.5-DGX-Spark, applied as-is; see
  `zig/patches-upstream/README.md` and `NOTICE`). The patch registers the
  native `muse_glimmer_nvfp4` CUDA family as the `muse_glimmer` family, so
  this recipe now serves the NVFP4 checkpoint only — the stock BF16 family is
  replaced in the engine registry.
- `DRAFTS` defaults to `dflash2` again: DFlash-2 speculative decoding works
  with the patched engine (the stock BF16 path's cuBLASLt drafter failure does
  not apply to it).
- Memory fit check rebuilt for the NVFP4 + FP8 E4M3 paged KV model (3.45 MiB
  pages over the 13 full-attention layers + fixed 12-page sliding-window
  rings): ~7.0 GiB per stream at 1M context instead of 13.1 GiB; roughly eight
  1M-context streams fit on a 128 GB Spark.
- `MEM_NEED_GIB` default lowered to 45 for the smaller checkpoint.
- Image tag is now `tensorfold-muse-glimmer:main-7436b45-sm121`; `./start.sh`
  rebuilds it. The Dockerfile applies the vendored patch series after checkout.

## [1.0.3] - 2026-12-22

### Changed

- `DRAFTS` now defaults to `0` (plain decode). DFlash-2 drafting is broken on
  the pinned TensorFold engine: the drafter's GEMM shapes fail
  `cublasLtMatmulAlgoGetHeuristic` with `CUBLAS_STATUS_INTERNAL_ERROR` on
  GB10/SM12.1, so every drafted request ends with `CublasFailed` (verified on a
  DGX Spark: `DRAFTS=0` serves chats; `DRAFTS=dflash2` fails every request).
  Re-enable with `DRAFTS=dflash2` once a TensorFold update fixes it. The
  drafter weights are no longer downloaded by default.

## [1.0.2] - 2026-12-21

### Changed

- Rebuilt the memory fit check's estimate to mirror the engine's CUDA stream
  admission: streams fit in the free memory left after the weights, the OS/driver
  share, the memory reserve, the prompt-cache budget, the drafter, forward
  scratch, and startup costs. Calibrated against a Spark whose driver reads
  ~116 GiB free: at the 1M default context about two concurrent streams fit,
  matching the engine's refusal of higher `--parallel` values ("CUDA memory
  fits fewer Muse-Glimmer streams than asked").
- README: the parallel preflight guidance now notes that a ×4 benchmark run
  needs `CONTEXT` at 512K or less (the 1M default fits about two streams); the
  `PARALLEL` default note points at the memory fit check.

## [1.0.1] - 2026-12-21

### Fixed

- Bumped the pinned TensorFold commit to
  `ecdbff1842b6fd1237cd0e6583046819b8b02c03`, which adds CUDA DFlash-2 drafter
  support for Muse Glimmer 1.5. The previous pin (`dcb30798…`) refused
  `--drafter` with "Muse-Glimmer-1.5-30B on CUDA has no external drafter yet",
  so the default `DRAFTS=dflash2` configuration could not start. The new pin
  also carries later Muse Glimmer CUDA fixes (kept-context position offsets,
  prefill performance). The image tag changes to
  `tensorfold-muse-glimmer:main-ecdbff1-sm121`; `./start.sh` rebuilds it.

## [1.0.0] - 2026-12-21

Initial release of the Muse Glimmer 1.5 30B single-DGX-Spark TensorFold recipe, scaffolded
from the shared single-Spark TensorFold template.

### Added

- Muse Glimmer 1.5 30B single-Spark TensorFold recipe: Docker image plus start/stop/status
  scripts running a dedicated TensorFold CUDA server on one GB10/SM12.1 device.
- Editable `model-config.env` with serving defaults.
- Decode and prefill benchmark report generator and memory fit check.
- Offline model and image preparation workflow with compressed bundles.
- Safe uninstall script that removes only recipe-owned resources.
