# Shale sm_75 vision bundle design (2026-12-14)

## Intent

Extend the existing Ubuntu 24.04 / CUDA 13 / sm_75 offline bundle so the Qwen4 API server can accept images through DeepSeek Harness. Keep the user's existing IQ3_S model and local mmproj outside the Actions artifact. Allow the user to choose GPU or CPU image encoding at launch.

## Goals and limits

- Build and package Shale's `strata-vision` helper with CUDA 13.0 `sm_75` support and the AVX host floor used by the E5 runtime.
- The helper must retain its CPU image encoder path; a launch setting selects `off`, `cpu`, or `gpu` without rebuilding.
- Extend the API launcher to accept a local Qwen4 `mmproj` path, set the server's `vision` configuration, and keep the API bound to localhost by default.
- Keep the user's model shards and mmproj out of the artifact. The launcher reads `MODEL_PATH` and `MMPROJ_PATH`; model data remains beside the user-supplied files.
- Validate CUDA and CPU reader linkage, reader help, generated server config for all three modes, and the offline package checks. GitHub's runner has no NVIDIA GPU, so actual image inference must be verified on the user's sm_75 host.

## Approaches

1. **CUDA-capable reader with runtime CPU/GPU selection (selected).** Build one `strata-vision` with `STRATA_VISION_CUDA=ON`. The helper has both the CPU path and the CUDA path; the launcher chooses `VISION_MODE=cpu` or `gpu`, and `off` omits vision config. This keeps one dependency-checked binary and gives the user both choices.
2. **CPU-only reader.** Smaller and simpler to run, but image encoding would stay on the E5 CPU and be much slower; it would not use the available RTX 2080 Ti for vision.
3. **Two separate CUDA and CPU binaries.** More artifacts and configuration surface without adding capability: the CUDA-capable helper already supports CPU execution when the GPU option is not passed.

The user specified that the mmproj is already available locally and should not be bundled. The user also asked for CPU/GPU selection, so approach 1 is the intended implementation.

## Implementation calls

- Compile from `terminal/tools/vision` with `STRATA_VISION_CUDA=ON`, `CMAKE_CUDA_ARCHITECTURES=75-real`, `STRATA_ISA_FLOOR=avx`, and `STRATA_PORTABLE=OFF` (the older-CPU floor and portable AVX2 floor are mutually exclusive).
- Package `engine/strata-vision` next to `engine/strata-poly`, include its recursive CUDA/runtime library dependencies, and keep the NVIDIA driver supplied by the host.
- API launch environment: `VISION_MODE=off|cpu|gpu`; `MMPROJ_PATH` names the local Qwen4 projector. Default remains `off`, so text-only behavior is unchanged unless the user opts in.
- In CPU mode omit `--gpu` from the vision reader config; in GPU mode set it. The API config's `vision` object includes the helper path, mmproj path, primary model shard, and a safe token limit.
- Do not include mmproj or model weights in the artifact. Document that image input needs both the local mmproj and the existing IQ3_S model files.

## Recovery point

- Repository: `zhou51320/shale`, clean at `b1e014568815932b100f2052f68fea35f958aa2b` before this design amendment.
- Text-only bundle remains available from Actions run `49187518476`.

## Approval

Awaiting user approval before implementation.
