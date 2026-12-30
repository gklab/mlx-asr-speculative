# Benchmark Methodology & Engineering Findings

## 1. Evaluation Corpus (6 Scenarios, 900 Utterances, 119.3 Minutes)

All utterances are >= 5.0 seconds long, 16 kHz mono PCM16 WAV, evaluated strictly offline with zero scenario labels exposed at inference time:

| Scenario | Domain | Metric | Utterances (Full / Stratified) |
|---|---|---|---:|
| `en_clean` | Clean English speech (LibriSpeech test-clean) | WER | 150 / 30 |
| `en_finance` | English earnings calls & financial terminology | WER | 150 / 30 |
| `en_meeting` | Far-field multi-speaker meetings (AMI) | WER | 150 / 30 |
| `cn_clean` | Clean Mandarin speech (AISHELL / WenetSpeech) | CER | 150 / 30 |
| `cn_meeting` | Mandarin meeting speech | CER | 150 / 30 |
| `cn_codeswitch` | Mandarin-English code-switching | MER | 150 / 30 |

Text normalization uses lowercase + punctuation stripping for English WER, OpenCC Traditional-to-Simplified character tokenization for Chinese CER, and character-CJK + word-English tokenization for Code-Switch MER.

## 2. Why Confidence Routing Hits a Mathematical Wall (Phase 3)

A common intuition is to run a tiny CPU ASR model (34 MB TinyASR) as a fast-exit router in front of a large GPU ASR model (4 GB Qwen3-ASR-1.7B). Across 900 utterances with strict 5-fold out-of-fold calibration:

- **40x model size gap creates a 3.2x-4.4x error floor gap**: even on clean audio, TinyASR error rate (EN 4.93%, CN 8.31%) is far higher than Qwen3-ASR-1.7B (EN 1.52%, CN 1.87%).
- **Skipping even the top 10% most confident utterances costs +0.35% macro error** (`9.44% -> 9.79%`), because TinyASR `mean_logp` distributions for 0-error vs 1-error sentences overlap heavily (median `-0.308` vs `-0.340`).
- **Oracle ceiling**: even with an impossible omniscient oracle picking the better transcript per utterance, macro error only drops from `9.44%` to `8.60%`.
- **Result**: Routing can only trade accuracy for speed (e.g., 40% GPU route gives ~2.4x speedup at +2.32% error), or act as a 0%-exit Scout (`9.41%` macro error, ~1.04x speedup).

## 3. Why Cross-Architecture Lossless Speculative Decoding Breaks the Wall (Phase 4)

Profiling Qwen3-ASR-1.7B on Apple Silicon Metal (M2 Ultra, 60 stratified utterances) revealed that **autoregressive decoding accounts for 76.78% of total latency**, while the AuT audio encoder takes only **7.03%** and prefill takes **13.09%** (Amdahl theoretical ceiling: **4.31x**).

Because TinyASR runs on CPU threads with 0% Metal GPU usage and shares 85%+ text overlap with Qwen3-ASR on clean/domain speech, we repurpose TinyASR as a **cross-architecture text-level draft model**:

1. **Fused Prefill + Parallel Verify (Round 0)**: Tokenize `language <lang><asr_text><draft>` with the Qwen3 tokenizer, embed, and concatenate directly onto the audio prompt embeddings. One forward pass prefills the audio context and verifies the entire draft prefix simultaneously.
2. **O(1) KV Cache Rollback**: Accept the longest matching prefix of length `k`, emit Qwen3's corrected bonus token `preds[k]`, and call `KVCache.trim(D - k)` in place.
3. **Confidence-Gated Multi-Pass Suffix Resync (Mode B)**: After a mismatch, re-align Qwen3's accepted text back onto TinyASR's remaining draft string using a local longest-suffix anchor window, then verify the next batch in parallel. Gate resync with `mean_logp >= -0.55` so noisy far-field audio never wastes extra passes.
4. **Lossless Equivalence**: Greedy argmax verification is mathematically equivalent to baseline Qwen3-ASR-1.7B. In practice, 96.67% of utterances (174/180, and 100% on `en_clean` and `en_finance`) match character-for-character; the remaining 3.33% are Metal bf16 GEMM-vs-GEMV tie-breaks on punctuation/homophones (comparable to baseline self-rerun variance of 4.44%).
