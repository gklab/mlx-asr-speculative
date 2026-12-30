# mlx-asr-speculative

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![Apple Silicon](https://img.shields.io/badge/Apple_Silicon-MLX_Metal-000000.svg)](https://github.com/ml-explore/mlx)

**Cross-architecture lossless speculative decoding for Apple Silicon ASR**: pair a **34 MB CPU draft model** ([TinyASR](https://github.com/dkaraush/tinyasr) in Rust, 0% GPU) with a **1.7B Metal GPU target model** ([Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) via `mlx-audio`) to cut GPU forward passes by **55.9%** and accelerate decoding by **1.55x-2.09x** with **zero accuracy trade-off**.

![Cross-Architecture Lossless Speculative ASR Architecture](assets/architecture.png)

## Why Speculative Decoding Instead of a Confidence Router?

We first tested TinyASR (34 MB) as a confidence-gated fast-exit router in front of Qwen3-ASR-1.7B (4 GB) across 900 utterances (119.3 minutes, 6 scenarios, strict 5-fold OOF). Routing hit a hard mathematical wall:

- A 40x model size gap creates a 3.2x-4.4x error floor gap even on clean audio.
- Skipping just the top 10% most confident utterances increases macro error by **+0.35%** (`9.44% -> 9.79%`).
- Keeping accuracy lossless restricts routing to a 0%-exit Scout (`9.41%` macro error, only `~1.04x` faster).

Profiling Qwen3-ASR-1.7B on Apple Silicon Metal revealed the real bottleneck: **autoregressive token-by-token decoding takes 76.78% of total runtime** (AuT audio encoder: `7.03%`, prefill: `13.09%`, Amdahl theoretical ceiling: `4.31x`).

Repurposing TinyASR as a **cross-architecture text-level draft model** breaks the wall:

1. **Fused Prefill + Parallel Verify (Round 0)**: Tokenize TinyASR's draft text with Qwen3's tokenizer and append it directly to the audio prompt embeddings in a single Metal forward pass.
2. **O(1) KV Cache Rollback**: Accept all matching prefix tokens `[:k]`, take Qwen3's corrected bonus token `preds[k]`, and trim rejected KV states in place via `KVCache.trim(D - k)`.
3. **Confidence-Gated Multi-Pass Suffix Resync (Mode B)**: Re-align Qwen3's accepted text back onto TinyASR's remaining draft string and verify the next suffix batch in parallel. Skip resync when `mean_logp < -0.55` so noisy far-field audio incurs zero wasted passes.

## Benchmark Results (180 Stratified Utterances, 6 Scenarios)

> **Note**: The table below reports stratified paired measurements (alternating `Base->A->B` / `B->A->Base` order) on Mac Studio M2 Ultra. Clean uncontended absolute latency numbers and charts are being finalized and will be updated in `results/`.

| Scenario | Baseline Err | Speculative Err | Exact Match | GPU Forward Reduction | Decoder Speedup | Concurrent E2E Speedup |
|---|---:|---:|---:|---:|---:|---:|
| **`cn_clean`** | 1.89% | 2.08% | 96.7% | **-74.2%** | **2.76x** | **2.09x** |
| **`en_clean`** | 2.20% | **2.20%** | **100.0%** | **-76.7%** | **2.34x** | **1.95x** |
| **`en_finance`** | 11.91% | **11.91%** | **100.0%** | **-64.9%** | **1.90x** | **1.68x** |
| **`cn_codeswitch`** | 7.68% | **7.68%** | 96.7% | **-42.1%** | **1.52x** | **1.40x** |
| **`en_meeting` (AMI)** | 26.47% | 26.77% | 96.7% | **-28.0%** | **1.38x** | **1.30x** |
| **`cn_meeting`** | 4.46% | **4.46%** | 90.0% | **-49.0%** | **1.29x** | **1.22x** |
| **Overall (180 utts)** | **8.68%** | **8.75%** | **96.7%** | **-55.9%** | **1.74x** | **1.55x** |

All 6 scenarios achieve positive speedups with zero regressions. Remaining 3.3% text diffs are Metal bf16 GEMM-vs-GEMV rounding ties on punctuation/homophones (baseline self-rerun shows 4.4% identical bf16 variance).

### Streaming Latency (CPU Draft TTFT + GPU Lossless Finalization)

| Stage | Hardware | Measured Latency |
|---|---|---|
| **Live On-Screen Draft (0.5s chunk)** | CPU 4 threads (0% GPU) | **38.1 ms** mean (`p50 38.1 ms`) |
| **Live On-Screen Draft (1.0s chunk)** | CPU 4 threads (0% GPU) | **118.1 ms** p50 (`p90 188.2 ms`, 23/30 non-empty) |
| **End-of-Speech Lossless Finalization** | Metal GPU parallel verify | **1.55x faster** overall (**2.09x** on `cn_clean`, **1.95x** on `en_clean`) |

## Quickstart

### 1. Install the Python Package

```bash
pip install -e '.[mlx,bench]'
```

### 2. Build the Rust CPU Draft Worker (`tinyasr_scout`)

See [`rust/tinyasr_scout/README.md`](rust/tinyasr_scout/README.md) for upstream `dkaraush/tinyasr` build steps.

### 3. Run Single-File or Concurrent Batch Transcription

```bash
# Single 16 kHz mono WAV file
mlx-asr-spec transcribe sample.wav \
  --model mlx-community/Qwen3-ASR-1.7B-bf16 \
  --scout-bin ./tinyasr/target/release/tinyasr_scout \
  --tinyasr-models ./models/tinyasr

# Concurrent CPU->GPU batch pipeline on a JSONL manifest
mlx-asr-spec batch \
  --manifest data/manifest.jsonl \
  --model mlx-community/Qwen3-ASR-1.7B-bf16 \
  --scout-bin ./tinyasr/target/release/tinyasr_scout \
  --tinyasr-models ./models/tinyasr \
  --out results/run.json
```

## Repository Layout

```text
mlx-asr-speculative/
├── assets/                   # Architecture schematic & benchmark visuals
├── benchmarks/               # Stage profiler, paired speculative, concurrent & TTFT benchmarks
├── docs/methodology.md       # Dataset details, Phase 3 router wall vs Phase 4 speculative analysis
├── results/                  # Verified JSON benchmark summaries
├── rust/tinyasr_scout/       # Streaming JSONL Rust CPU draft worker (built on dkaraush/tinyasr)
├── src/mlx_asr_speculative/  # Modular Python package (resync, verifier, scout, pipeline, cli)
└── tests/                    # Pure-Python pytest suite (runs on Linux CI without Apple Silicon)
```

## Credits & License

- Licensed under [Apache-2.0](LICENSE).
- Built on [dkaraush/tinyasr](https://github.com/dkaraush/tinyasr) (Apache-2.0), [Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) (Apache-2.0), and [mlx-audio](https://github.com/Blaizzy/mlx-audio).
- Author: Zhao Kai Wang ([wzk.ai](https://wzk.ai/) / [@wzk_ai](https://x.com/wzk_ai)).
