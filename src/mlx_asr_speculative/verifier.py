"""MLX Qwen3-ASR-1.7B lossless speculative verifier on Apple Silicon Metal.

Implements:
  - Fused Prefill + Parallel Verify (Round 0): concatenates audio prompt
    embeddings with tokenized TinyASR draft embeddings in a single forward pass.
  - O(1) KVCache.trim(D - k): drops rejected draft suffix KV states in place.
  - Confidence-gated multi-pass suffix re-alignment (Mode B): after a mismatch
    and Qwen3 bonus token correction, re-aligns remaining draft text and
    continues verifying in parallel batches.

Greedy argmax verification guarantees mathematical equivalence to baseline
autoregressive Qwen3-ASR-1.7B decoding (up to Metal bf16 GEMM vs GEMV tie
rounding on occasional punctuation/homophone boundary tokens).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import numpy as np

from .resync import (
    SpeculativeConfig,
    extract_asr_body,
    find_resync_suffix,
    should_allow_resync,
)


@dataclass
class AudioEncoding:
    """Cached audio frontend outputs shared across decoding modes."""

    inputs_embeds: Any
    prompt_len: int
    pre_ms: float
    enc_ms: float
    emb_ms: float

    @property
    def front_ms(self) -> float:
        return self.pre_ms + self.enc_ms + self.emb_ms


@dataclass
class SpeculativeResult:
    """Output and telemetry from a baseline or speculative decode call."""

    tokens: list[int]
    text: str
    decode_ms: float
    fwd_passes: int
    accepted_draft_tokens: int
    verify_rounds: int
    front_ms: float = 0.0

    @property
    def total_ms(self) -> float:
        return self.front_ms + self.decode_ms

    @property
    def accepted_pct(self) -> float:
        if not self.tokens:
            return 0.0
        return 100.0 * self.accepted_draft_tokens / len(self.tokens)


def trim_kv_cache(cache: list[Any], n: int) -> None:
    """Trim the last n positions from every layer MLX KV cache in O(1)."""
    if n > 0:
        for layer_cache in cache:
            layer_cache.trim(n)


class Qwen3SpeculativeVerifier:
    """Lossless speculative decoder wrapping an mlx-audio Qwen3-ASR model."""

    def __init__(self, model: Any, config: SpeculativeConfig | None = None) -> None:
        self.model = model
        self.tokenizer = model._tokenizer
        self.eos_ids: set[int] = set(model._eos_token_ids())
        self.config = config or SpeculativeConfig()

    @classmethod
    def from_pretrained(
        cls,
        model_path_or_repo: str,
        config: SpeculativeConfig | None = None,
    ) -> Qwen3SpeculativeVerifier:
        from mlx_audio.stt.utils import load_model

        model = load_model(model_path_or_repo)
        return cls(model=model, config=config)

    def encode_audio(self, audio: np.ndarray) -> AudioEncoding:
        """Run Mel preprocessing, AuT audio encoder, and embedding merge once."""
        t0 = time.perf_counter()
        input_features, feature_attention_mask, num_audio_tokens = self.model._preprocess_audio(
            audio
        )
        input_ids = self.model._build_prompt(num_audio_tokens, language=None, system_prompt=None)
        mx.eval(input_features, feature_attention_mask, input_ids)
        pre_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        audio_features = self.model.get_audio_features(input_features, feature_attention_mask)
        mx.eval(audio_features)
        enc_ms = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        inputs_embeds = self.model._build_inputs_embeds(input_ids, audio_features)
        mx.eval(inputs_embeds)
        emb_ms = (time.perf_counter() - t2) * 1000.0

        return AudioEncoding(
            inputs_embeds=inputs_embeds,
            prompt_len=int(input_ids.shape[1]),
            pre_ms=pre_ms,
            enc_ms=enc_ms,
            emb_ms=emb_ms,
        )

    def decode_baseline(
        self,
        encoding: AudioEncoding,
        max_tokens: int | None = None,
    ) -> SpeculativeResult:
        """Standard token-by-token greedy autoregressive Qwen3-ASR decoding."""
        limit = max_tokens or self.config.max_tokens
        t0 = time.perf_counter()
        cache = self.model.make_cache()
        logits = self.model._forward_with_embeds(encoding.inputs_embeds, cache=cache)
        next_tok = mx.argmax(logits[:, -1, :], axis=-1)
        mx.eval(next_tok)
        fwd_passes = 1

        gen_tokens: list[int] = []
        tok_id = int(next_tok.item())
        while tok_id not in self.eos_ids and len(gen_tokens) < limit:
            gen_tokens.append(tok_id)
            logits = self.model(mx.array([[tok_id]]), cache=cache)
            next_tok = mx.argmax(logits[:, -1, :], axis=-1)
            mx.eval(next_tok)
            fwd_passes += 1
            tok_id = int(next_tok.item())

        decode_ms = (time.perf_counter() - t0) * 1000.0
        raw_text = self.tokenizer.decode(gen_tokens, skip_special_tokens=True)
        _, clean_text = self.model.extract_language(raw_text)
        return SpeculativeResult(
            tokens=gen_tokens,
            text=clean_text.strip(),
            decode_ms=decode_ms,
            fwd_passes=fwd_passes,
            accepted_draft_tokens=0,
            verify_rounds=0,
            front_ms=encoding.front_ms,
        )

    def decode_speculative(
        self,
        encoding: AudioEncoding,
        draft_lang: str,
        draft_text: str,
        tiny_mean_logp: float = 0.0,
        config: SpeculativeConfig | None = None,
    ) -> SpeculativeResult:
        """Lossless speculative decoding using a TinyASR text draft."""
        cfg = config or self.config
        t0 = time.perf_counter()
        cache = self.model.make_cache()

        full_draft_str = f"language {draft_lang}<asr_text>{draft_text}"
        draft_ids = self.tokenizer.encode(full_draft_str, add_special_tokens=False)
        if len(draft_ids) > cfg.round0_cap:
            draft_ids = draft_ids[: cfg.round0_cap]

        gen_tokens: list[int] = []
        accepted_draft_tokens = 0
        fwd_passes = 0
        verify_rounds = 0

        # Round 0: Fused Prefill + Parallel Verify
        if draft_ids:
            draft_arr = mx.array([draft_ids])
            draft_embeds = self.model.model.embed_tokens(draft_arr)
            fused_embeds = mx.concatenate([encoding.inputs_embeds, draft_embeds], axis=1)
            logits = self.model._forward_with_embeds(fused_embeds, cache=cache)
            p_len = encoding.prompt_len
            pred_ids = mx.argmax(logits[0, p_len - 1 : p_len + len(draft_ids), :], axis=-1)
            mx.eval(pred_ids)
            preds = pred_ids.tolist()
            fwd_passes += 1
            verify_rounds += 1

            d_len = len(draft_ids)
            k = 0
            while k < d_len and preds[k] == draft_ids[k]:
                k += 1

            gen_tokens.extend(draft_ids[:k])
            accepted_draft_tokens += k
            trim_kv_cache(cache, d_len - k)
            tok_id = int(preds[k])
        else:
            logits = self.model._forward_with_embeds(encoding.inputs_embeds, cache=cache)
            next_tok = mx.argmax(logits[:, -1, :], axis=-1)
            mx.eval(next_tok)
            fwd_passes += 1
            tok_id = int(next_tok.item())

        # Rounds 1..N: Confidence-gated multi-pass suffix re-alignment
        allow_resync = should_allow_resync(cfg.multi_pass, tiny_mean_logp, cfg.resync_min_mean_logp)
        if (
            allow_resync
            and tok_id not in self.eos_ids
            and len(gen_tokens) < cfg.max_tokens
            and draft_text
        ):
            raw_so_far = self.tokenizer.decode(gen_tokens, skip_special_tokens=False)
            has_tag, body_before_bonus = extract_asr_body(raw_so_far)
            cursor_hint = len(body_before_bonus) if has_tag else 0

            consecutive_zero = 0
            while (
                tok_id not in self.eos_ids
                and len(gen_tokens) < cfg.max_tokens
                and verify_rounds < cfg.max_verify_rounds
                and consecutive_zero < cfg.max_consecutive_zero
            ):
                gen_tokens.append(tok_id)
                bonus_str = self.tokenizer.decode([tok_id], skip_special_tokens=False)

                raw_now = self.tokenizer.decode(gen_tokens, skip_special_tokens=False)
                has_tag, acc_body = extract_asr_body(raw_now)

                if not has_tag:
                    logits = self.model(mx.array([[tok_id]]), cache=cache)
                    next_tok = mx.argmax(logits[:, -1, :], axis=-1)
                    mx.eval(next_tok)
                    fwd_passes += 1
                    tok_id = int(next_tok.item())
                    continue

                rem_draft, new_cursor = find_resync_suffix(
                    acc_body, draft_text, cursor_hint, bonus_str
                )
                if not rem_draft or len(rem_draft.strip()) < 2:
                    logits = self.model(mx.array([[tok_id]]), cache=cache)
                    next_tok = mx.argmax(logits[:, -1, :], axis=-1)
                    mx.eval(next_tok)
                    fwd_passes += 1
                    tok_id = int(next_tok.item())
                    break

                rem_ids = self.tokenizer.encode(rem_draft, add_special_tokens=False)
                if not rem_ids:
                    logits = self.model(mx.array([[tok_id]]), cache=cache)
                    next_tok = mx.argmax(logits[:, -1, :], axis=-1)
                    mx.eval(next_tok)
                    fwd_passes += 1
                    tok_id = int(next_tok.item())
                    break

                rem_cap = min(len(rem_ids), cfg.resync_cap, cfg.max_tokens - len(gen_tokens))
                rem_ids = rem_ids[:rem_cap]

                batch_ids = [tok_id] + rem_ids
                logits = self.model(mx.array([batch_ids]), cache=cache)
                pred_ids = mx.argmax(logits[0, :, :], axis=-1)
                mx.eval(pred_ids)
                preds = pred_ids.tolist()
                fwd_passes += 1
                verify_rounds += 1

                d_len = len(rem_ids)
                k = 0
                while k < d_len and preds[k] == rem_ids[k]:
                    k += 1

                if k > 0:
                    gen_tokens.extend(rem_ids[:k])
                    accepted_draft_tokens += k
                    consecutive_zero = 0
                    matched_str = self.tokenizer.decode(rem_ids[:k], skip_special_tokens=False)
                    cursor_hint = new_cursor + len(matched_str)
                else:
                    consecutive_zero += 1
                    cursor_hint = new_cursor

                trim_kv_cache(cache, d_len - k)
                tok_id = int(preds[k])
                if tok_id in self.eos_ids:
                    break

        # Autoregressive tail fallback until EOS
        while tok_id not in self.eos_ids and len(gen_tokens) < cfg.max_tokens:
            gen_tokens.append(tok_id)
            logits = self.model(mx.array([[tok_id]]), cache=cache)
            next_tok = mx.argmax(logits[:, -1, :], axis=-1)
            mx.eval(next_tok)
            fwd_passes += 1
            tok_id = int(next_tok.item())

        decode_ms = (time.perf_counter() - t0) * 1000.0
        raw_text = self.tokenizer.decode(gen_tokens, skip_special_tokens=True)
        _, clean_text = self.model.extract_language(raw_text)
        return SpeculativeResult(
            tokens=gen_tokens,
            text=clean_text.strip(),
            decode_ms=decode_ms,
            fwd_passes=fwd_passes,
            accepted_draft_tokens=accepted_draft_tokens,
            verify_rounds=verify_rounds,
            front_ms=encoding.front_ms,
        )
