# 2026-12-13 Shale Ubuntu CUDA 13 sm_75 offline bundle design

## Intent

Add a GitHub Actions workflow to zhou51320/shale that builds a relocatable Ubuntu 24.04 x86_64 runtime for a single Turing sm_75 GPU. The owner already has the Qwen4-35B-A3B GSQ-RCO IQ3_S model locally, so the artifact must not download or contain model weights. It must include the engine, offline Python/runtime dependencies, CUDA 13 user-space libraries, API/CLI launchers, and a local preparation script that builds the matching 131,072-row EN+ZH draft vocabulary from the user's own GGUF tokenizer.

## Goals and limits

- Trigger on pushes that affect the workflow or packaging inputs, with workflow_dispatch available for manual rebuilds.
- Build Shale's actual `strata-poly` target with CUDA 13.0 and `sm_75`; do not copy Strata's obsolete source paths or engine target.
- Include relocatable runtime and Python dependencies, with an Ubuntu 24.04 / glibc 2.39 host baseline and NVIDIA driver supplied by the target host (CUDA 13 driver minimum 580.65).
- Include a helper that extracts tokenizer metadata from the user's IQ3_S shard using `terminal/tools/strata_tokenizer.py`, then invokes `tools/build_draft_vocab.py --k 131072 --mode cjk-hybrid`. It must not read model tensors into RAM or require network access; it must check the output has 131,072 int32 entries and record SHA-256.
- Include a single-card 2080 Ti example profile with Q8_0 KV, 128K resident KV, 512K max context, 131K draft vocabulary, and Turing GDN / INT8 prefill environment switches described by the supplied report. State clearly that power limit and throughput depend on the physical card; the report's 250 W non-A results are not a promise of 320 W performance.
- Validate archive integrity, ELF dependencies, Python imports, engine help, vocabulary preparation against a small synthetic GGUF fixture if available, and an offline smoke test in a clean Ubuntu 24.04 container without CUDA Toolkit or network.

This workflow does not include the GGUF weights, PLE/ngram shard, optional vision files, NVIDIA kernel driver, or claim real GPU inference validation on GitHub's runner. The user supplies the full local model layout (including its second PLE/ngram shard) and runs the bundled vocabulary preparation script against the IQ3_S first shard on the target or another compatible Ubuntu 24.04 machine before launching the model.

## Approaches

1. **Generate the draft vocabulary from the local IQ3_S GGUF.** Bundle a helper that extracts the exact tokenizer from the user's own model and builds the 131K EN+ZH selection offline. This matches the user's local quantization and avoids relying on a different tokenizer source. Recommended and selected by the user's latest direction.
2. **Generate it in GitHub Actions from a pinned public tokenizer.** This can make the artifact immediately contain a vocabulary, but the workflow cannot read the user's local GGUF and would introduce a tokenizer provenance/matching assumption.
3. **Ship only the generic vocabulary builder.** This is smaller but leaves tokenizer extraction, arguments, and correct mounting to manual setup, so it does not meet the requested offline handoff quality.

## Implementation calls

- Follow Shale's current README build recipe: `STRATA_ENABLE_CUDA=ON`, `STRATA_GEOMETRY=flash_next`, `CMAKE_CUDA_ARCHITECTURES=75-real`, target `strata-poly`.
- Use `STRATA_ISA_FLOOR=avx` for the host CPU baseline so the older E5 host does not inherit AVX2 assumptions from GitHub's runner.
- Build with `nvidia/cuda:13.0.0-devel-ubuntu24.04`; bundle required CUDA user-space libraries and a relocatable CPython runtime. Keep the host NVIDIA driver out of the archive.
- Use reproducible source identifiers, dependency checks, SHA-256 manifest, split archives only if the Actions artifact limit requires them, and clear unpack / prepare-vocab / run instructions.
- Do not alter Shale kernel behavior or enable unverified performance flags globally; put the article's optional sm_75 prefill switches in the supplied runtime profile.

## Current repository and recovery point

- Repository: `zhou51320/shale`, clean at `db36253f1a85a4ce1aa465af29e0756d015518ae` before this design file.
- Reference workflow: `/home/zwh/tools/Strata/.github/workflows/qwen4-main-sm75-full.yml`; it omits model weights and Python interpreter and does not perform an offline dependency smoke test.
- Supplied hardware report: `diaoduidewo-code/dual-2080ti22g-strata/shale-sm75.md`; its single-card runs use a non-A 250 W 2080 Ti and report the 131K vocabulary path.

## Approval

This design awaits the user's approval before workflow or helper implementation begins.

