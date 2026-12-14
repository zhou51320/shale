# Shale sm_75 vision bundle implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extend the existing Ubuntu 24.04 / CUDA 13 / sm_75 offline artifact with image input through a bundled CUDA-capable `strata-vision`, while allowing CPU or GPU encoding at launch and using the user's local mmproj.

**Architecture:** Build `terminal/tools/vision` for CUDA sm_75 with the same AVX host floor as the engine. Package its helper and dependencies. A small standard-library Python config writer will add the vision reader configuration only when `VISION_MODE=cpu|gpu`; the mmproj remains a local runtime path.

**Tech Stack:** GitHub Actions, CMake/Ninja, CUDA 13, C++17, POSIX shell, Python 3.12 standard library, unittest, actionlint.

**Spec:** [2026-12-14-shale-sm75-vision-bundle-design.md](../specs/2026-12-14-shale-sm75-vision-bundle-design.md)

## Global Constraints

- Build target: Ubuntu 24.04 x86_64, CUDA 13.0, `sm_75`, E5-compatible AVX host floor.
- Target host supplies NVIDIA driver 580.65 or newer; never bundle `libcuda.so.1`.
- Keep IQ3_S weights, PLE/ngram shard, and mmproj outside the artifact.
- `VISION_MODE=off|cpu|gpu`; default `off`; CPU omits `--gpu`, GPU enables it.
- The local mmproj is required only when vision mode is CPU or GPU.
- Keep the server bound to `127.0.0.1` by default and pass offline mode to the API server.

## Review Focus

- Invalid `VISION_MODE`: config writer must fail with supported values and must not write a config.
- CPU mode: helper and mmproj are configured, GPU flag is false, CPU token limit is used.
- GPU mode: helper and mmproj are configured, GPU flag is true, GPU token limit is used.
- Vision off: no vision config is written and a missing mmproj is accepted.
- Missing reader or mmproj in an enabled mode: fail before server startup with a direct path error.

---

### Task 1: Build and package the vision reader

**Files:**
- Modify: `.github/workflows/shale-sm75-offline.yml`
- Test: actionlint and the workflow's own offline assembly checks

**Interfaces:**
- Consumes: approved vision design, existing `tools/collect_offline_libs.py`, current `strata-poly` build.
- Produces: `engine/strata-vision` and its recursive non-driver CUDA dependencies in the artifact.

- [ ] **Step 1: Add the CUDA vision build** with `cmake -S terminal/tools/vision -B build-vision-sm75 -G Ninja -DSTRATA_VISION_CUDA=ON -DSTRATA_PORTABLE=OFF -DSTRATA_ISA_FLOOR=avx -DCMAKE_CUDA_ARCHITECTURES=75-real -DCMAKE_BUILD_TYPE=Release`, then build target `strata-vision`.
- [ ] **Step 2: Stage and inspect the reader** at `$out/engine/strata-vision`; add it to recursive ELF dependency collection and verify `--version` / usage exits on the staged runtime.
- [ ] **Step 3: Run actionlint and the existing workflow-local smoke checks.** Expected: valid workflow and no missing non-driver dependencies.

### Task 2: Configure local vision mode for the API server

**Files:**
- Create: `tools/configure_qwen4_server.py`
- Modify: `tools/run_qwen4_server.sh`
- Test: `tools/test_qwen4_server_config.py`

**Interfaces:**
- Config writer CLI: `python configure_qwen4_server.py --bundle-root ROOT --model MODEL --vocab VOCAB --tokenizer TOKENIZER --vision-mode off|cpu|gpu [--mmproj PATH] [--host HOST] [--port PORT]`.
- Produces: `ROOT/model-data/serve-config.json`; enabled vision config has `exe=ROOT/engine/strata-vision`, local `mmproj`, primary model path, `gpu` boolean, and mode-appropriate `max_tokens`.

- [ ] **Step 1: Write config tests** covering off without mmproj, CPU mode, GPU mode, missing mmproj, missing reader, and invalid mode.
- [ ] **Step 2: Run the tests and verify they fail** before adding the config writer.
- [ ] **Step 3: Implement the config writer** with Python's standard library only; atomically write config after all validation succeeds.
- [ ] **Step 4: Update the server launcher** to accept `VISION_MODE` (default `off`) and `MMPROJ_PATH`, call the writer, and run `serve.server --offline`. Reject enabled vision if the helper or mmproj is missing.
- [ ] **Step 5: Run the config tests and `sh -n tools/run_qwen4_server.sh`.** Expected: all mode cases pass and shell syntax is valid.

### Task 3: Publish the usable visual bundle

**Files:**
- Modify: `.github/workflows/shale-sm75-offline.yml`
- Modify: workflow-generated `README.txt`
- Modify: `tools/test_qwen4_server_config.py` only if needed to exercise the staged paths

**Interfaces:**
- Consumes: `strata-vision` and config writer from Tasks 1 and 2.
- Produces: an artifact with CPU/GPU-selectable vision, a local mmproj example, checksum manifest, and exact launch commands.

- [ ] **Step 1: Stage the config writer, its test, and a copy of the source reader** into the offline bundle.
- [ ] **Step 2: Test the staged config writer** against bundle-local engine paths in `off`, `cpu`, and `gpu` modes without needing a GPU or mmproj tensors.
- [ ] **Step 3: Document launch modes** with `VISION_MODE=gpu MMPROJ_PATH=/local/mmproj-BF16.gguf`, CPU mode, and text-only off mode; state that mmproj and model files remain local.
- [ ] **Step 4: Run actionlint, Python compile/unit checks, shell syntax checks, and `git diff --check`.** Expected: all pass before commit.
- [ ] **Step 5: Commit and push** the vision bundle changes, then verify the Actions run uploads the refreshed artifact.

## Execution Choice

Use Native implementation in this session. The files share one workflow and one launcher contract; a single sequential implementation keeps the staged config, dependency closure, and docs aligned.

