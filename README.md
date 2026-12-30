# mlx-asr-speculative

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![Apple Silicon](https://img.shields.io/badge/Apple_Silicon-MLX_Metal-000000.svg)](https://github.com/ml-explore/mlx)

**Cross-architecture lossless speculative decoding for Apple Silicon ASR**: pair a **34 MB CPU draft model** ([TinyASR](https://github.com/dkaraush/tinyasr) in Rust, 0% GPU) with a **1.7B Metal GPU target model** ([Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) via `mlx-audio`). On a 100% uncontended Mac Studio M2 Ultra across **900 utterances (119.3 min)**, the concurrent CPU->GPU pipeline cuts end-to-end wall time from **255.94 s to 170.79 s** (**1.50x real speedup**, **41.93x realtime**, up to **2.02x** on clean speech) while keeping macro error strictly lossless (**9.42% vs 9.44%**).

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

## Benchmark Results (100% Uncontended Mac Studio M2 Ultra)

![Lossless Speculative ASR Benchmark Results](assets/benchmark_results.png)

### 1. Full 900-Utterance Concurrent CPU->GPU Pipeline (119.35 min audio)

Direct apples-to-apples comparison against uncontended standalone `Qwen3-ASR-1.7B-bf16` (`255.94 s`, `27.98x RT`, `9.44%` macro error). Full raw metrics are archived in [`results/phase4_concurrent_900_clean_perf.json`](results/phase4_concurrent_900_clean_perf.json).

- **Real E2E Wall-Clock Time**: `255.94 s -> 170.79 s` (**-85.15 s / -33.3%**, **1.50x** real speedup, **41.93x RT**)
- **Macro Error Rate (6 scenarios)**: `9.44% -> 9.42%` (**-0.02%**, strictly lossless; `95.67%` exact match vs standalone, matching bf16 self-rerun jitter of `95.56%`)
- **GPU Forward Efficiency**: **10,685** total forward passes (`11.87`/utt, **2.23 tokens/fwd**, **58.95%** draft token acceptance)
- **Async Pipeline Overlap**: CPU worker took `109.67 s` on 4 threads (0% GPU) and overlapped 99.9% behind Metal GPU, leaving only **0.12 s** total queue wait across 900 clips (`0.07%` of wall time)

| Scenario (150 utts) | Metric | Standalone Err | Mode B Err | Standalone GPU Time | Mode B GPU Time | Speedup | Draft Acceptance | Mode B p50 / p90 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `en_clean` | WER | 1.52% | **1.50%** | 54.76 s | **27.17 s** | **2.02x** | 76.92% | 128.3 / 366.6 |
| `cn_clean` | CER | 1.87% | **1.91%** | 29.97 s | **15.36 s** | **1.95x** | 82.64% | 83.2 / 178.8 |
| `en_finance` | WER | 12.90% | **12.84%** | 48.02 s | **30.85 s** | **1.56x** | 59.08% | 170.9 / 394.7 |
| `cn_meeting` | CER | 4.77% | **4.77%** | 43.10 s | **31.05 s** | **1.39x** | 52.30% | 188.1 / 368.9 |
| `en_meeting` (AMI) | WER | 26.54% | **26.41%** | 42.10 s | **33.68 s** | **1.25x** | 35.82% | 230.7 / 339.0 |
| `cn_codeswitch` | MER | 9.04% | **9.10%** | 38.00 s | **30.87 s** | **1.23x** | 49.44% | 197.2 / 338.4 |
| **Overall (900 utts)** | **Macro** | **9.44%** | **9.42%** | **255.94 s** | **170.79 s (E2E)** | **1.50x** | **58.95%** | **156.4 / 341.7** |

### 2. Streaming Latency & Uncontended 180-Utterance Finalization

Paired alternating-order benchmark (`Base->A->B` / `B->A->Base`, 6 scenarios x 30 utts, 24.2 min audio, archived in [`results/phase4_spec_180_clean.json`](results/phase4_spec_180_clean.json)):

- **Live On-Screen Draft (CPU 4 threads, 0% GPU)**: `38.1 ms` mean on 0.5 s chunks; **`118.1 ms` p50** (`188.2 ms` p90) on 1.0 s chunks.
- **End-of-Speech Lossless Finalization (Metal GPU)**: overall mean latency drops from `283.94 ms -> 183.82 ms` (**1.55x** faster, `43.9x RT`, **-55.92%** GPU forward passes, **96.67%** exact match vs same-run baseline).

| Scenario (30 utts) | Base Finalization Mean (p50 / p90 ms) | Mode B Finalization Mean (p50 / p90 ms) | GPU Fwd Reduction | Decoder Speedup | Concurrent E2E Speedup |
|---|---:|---:|---:|---:|---:|
| `en_clean` | 367.7 (339.7 / 547.2) | **171.6** (**122.3** / 348.3) | **-76.7%** | **2.41x** | **2.14x** |
| `cn_clean` | 184.7 (186.5 / 230.5) | **102.4** (**78.6** / 188.0) | **-74.2%** | **2.07x** | **1.80x** |
| `en_finance` | 320.0 (300.5 / 471.2) | **184.6** (**142.8** / 318.8) | **-64.9%** | **1.87x** | **1.73x** |
| `cn_meeting` | 294.5 (261.7 / 402.9) | **212.7** (**196.3** / 354.8) | **-49.0%** | **1.45x** | **1.39x** |
| `cn_codeswitch` | 243.9 (235.1 / 313.5) | **184.5** (**185.9** / 311.4) | **-42.1%** | **1.37x** | **1.32x** |
| `en_meeting` (AMI) | 292.9 (276.0 / 365.2) | **247.1** (**248.7** / 350.1) | **-28.0%** | **1.21x** | **1.19x** |
| **Overall (180 utts)** | **283.9 (260.9 / 405.3)** | **183.8 (160.1 / 335.6)** | **-55.9%** | **1.64x** | **1.55x** |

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
├── assets/                   # Architecture schematic & uncontended benchmark visuals
├── benchmarks/               # Stage profiler, paired speculative, concurrent & TTFT benchmarks
├── docs/methodology.md       # Dataset details, Phase 3 router wall vs Phase 4 speculative analysis
├── results/                  # Verified uncontended JSON benchmark summaries
├── rust/tinyasr_scout/       # Streaming JSONL Rust CPU draft worker (built on dkaraush/tinyasr)
├── src/mlx_asr_speculative/  # Modular Python package (resync, verifier, scout, pipeline, cli)
└── tests/                    # Pure-Python pytest suite (runs on Linux CI without Apple Silicon)
```

## Credits & License

- Licensed under [Apache-2.0](LICENSE).
- Built on [dkaraush/tinyasr](https://github.com/dkaraush/tinyasr) (Apache-2.0), [Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) (Apache-2.0), and [mlx-audio](https://github.com/Blaizzy/mlx-audio).
- Author: Zhao Kai Wang ([wzk.ai](https://wzk.ai/) / [@wzk_ai](https://x.com/wzk_ai)).
