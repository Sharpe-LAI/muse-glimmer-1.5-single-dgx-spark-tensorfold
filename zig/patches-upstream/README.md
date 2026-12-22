# Upstream patches

Patch series applied to the pinned TensorFold checkout at build time
(`git apply --check && git apply`, see the `Dockerfile`).

## 0001-muse-glimmer-1.5-nvfp4-dflash2-gb10.patch

- **Source:** https://github.com/MiaAI-Lab/Muse-Glimmer-1.5-DGX-Spark
  (taken from commit `85b03b3de0be1b654b8d3e230f13cfd498602576`)
- **Copyright:** 2026 MiaAI-Lab and its contributors.
- **License:** Apache License 2.0 — see `LICENSE` in this directory.
- **Applied to:** `ashhart/TensorFold` @
  `7436b454110b83aca95f830a3383b5ad81c149c8` (the `TF_REF` pin in
  `scripts/config.sh`). The patch applies cleanly to that commit; it was
  developed and tested against it by MiaAI-Lab.
- **Modifications by this repository:** none — applied as-is.
- **What it does:** adds the native `muse_glimmer_nvfp4` CUDA family
  (NVFP4 W4A16 TMA kernels, per-32-element dynamic FP8 E4M3 paged KV with
  split sliding-window rings, the W4A16_NVFP4 DFlash-2 drafter, and the native
  vision tower) and registers it as the `muse_glimmer` CUDA family in the
  engine registry, **replacing the stock BF16 family**. With this patch the
  engine serves the NVFP4 checkpoint only. Code quoted as diff context remains
  under TensorFold's authors' license (Apache-2.0).

## Rebaselining note

The patch does not apply cleanly to newer TensorFold commits: as of
`ecdbff1842b6` (2026-12-21) a 3-way merge conflicts in
`zig/src/families/dflash/drafter.zig` (the batched-draft round: upstream's
`round_capacity` refactor vs. the patch's tree-sampling caps) and
`zig/src/server/tool_specs.zig` (upstream's `tool_choice` namespace check vs.
the patch's `keep_on_none` prompt-cache warming). Both conflicts are small and
resolvable, but the result would be untested; prefer the pinned commit above
until upstream merges equivalent functionality.