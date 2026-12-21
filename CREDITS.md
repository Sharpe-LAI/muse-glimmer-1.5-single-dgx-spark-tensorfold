# Credits

- **Meta Superintelligence Labs:** official Muse Glimmer 1.5 open weights (Apache-2.0),
  the DFlash-2 assistant drafter, and model documentation.
- **Ash Hart and TensorFold contributors:** the dedicated Zig/CUDA inference engine,
  the `muse_glimmer` CUDA family, and the `tensorfold-native` server build.
- **Sharpe-LAI:** the Mistral 5 Nano single-DGX-Spark TensorFold recipe
  (https://github.com/Sharpe-LAI/mistral-5-nano-single-dgx-spark-tensorfold) was the
  template this repository was scaffolded from: lifecycle patterns, offline workflow,
  memory fit check, and test suite.
- **AlexanderYW and MiaAI-Lab:** earlier single-DGX-Spark TensorFold recipes provided
  additional lifecycle and configuration patterns.

This repository is an independent all-in-one implementation. It does not include model
weights or third-party source trees in Git. Refer to `NOTICE` for license and source
links, and to the upstream projects for their complete notices.
