# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

### Changed

### Fixed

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
