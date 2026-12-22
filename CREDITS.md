# Credits

- **Meta Superintelligence Labs:** official Muse Glimmer 1.5 open weights (Apache-2.0),
  the NVFP4 checkpoint and W4A16_NVFP4 DFlash-2 assistant drafter, and model documentation.
- **Ash Hart and TensorFold contributors:** the dedicated Zig/CUDA inference engine,
  the `tensorfold-native` server build, and the engine the patch builds on.
- **MiaAI-Lab:** the native `muse_glimmer_nvfp4` CUDA family, W4A16_NVFP4 DFlash-2
  drafter, FP8 E4M3 paged KV, and GB10 (SM12.1) optimization patch vendored in
  `zig/patches-upstream/` (Apache-2.0,
  https://github.com/MiaAI-Lab/Muse-Glimmer-1.5-DGX-Spark).
- **Sharpe-LAI:** the Mistral 5 Nano single-DGX-Spark TensorFold recipe
  (https://github.com/Sharpe-LAI/mistral-5-nano-single-dgx-spark-tensorfold) was the
  template this repository was scaffolded from: lifecycle patterns, offline workflow,
  memory fit check, and test suite.
- **AlexanderYW:** earlier single-DGX-Spark TensorFold recipes provided additional
  lifecycle and configuration patterns.

This repository is an independent all-in-one implementation. It does not include model
weights or third-party source trees in Git. Refer to `NOTICE` for license and source
links, and to the upstream projects for their complete notices.
