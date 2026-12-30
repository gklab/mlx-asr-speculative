#!/usr/bin/env python3
"""Profile Qwen3-ASR-1.7B stage latency split on Apple Silicon Metal.

Measures:
  1. Mel preprocessing + prompt construction
  2. AuT Audio Encoder forward pass
  3. Audio + text embedding merge
  4. Decoder Prefill
  5. Decoder Autoregressive token-by-token loop
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import mlx.core as mx
import soundfile as sf
from mlx_audio.stt.utils import load_model


def select_stratified(records: list[dict], per_scenario: int = 10) -> list[dict]:
    by_sc: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_sc[r["scenario"]].append(r)
    selected: list[dict] = []
    for sc in sorted(by_sc.keys()):
        items = sorted(by_sc[sc], key=lambda x: x["duration_sec"])
        n = len(items)
        idxs = [int(round(i * (n - 1) / max(per_scenario - 1, 1))) for i in range(per_scenario)]
        selected.extend(items[idx] for idx in idxs)
    return selected


def main() -> None:
    ap = argparse.ArgumentParser(description="Profile Qwen3-ASR stage breakdown.")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--per-scenario", type=int, default=10)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    model = load_model(args.model)
    eos_ids = set(model._eos_token_ids())
    records = [
        json.loads(line)
        for line in args.manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    sample = select_stratified(records, per_scenario=args.per_scenario)

    w_audio, _ = sf.read(sample[0]["audio_path"], dtype="float32")
    _ = model.generate(w_audio, max_tokens=128, temperature=0.0, verbose=False)
    mx.eval()

    rows: list[dict] = []
    for rec in sample:
        t0 = time.perf_counter()
        audio, sr = sf.read(rec["audio_path"], dtype="float32")
        audio_sec = len(audio) / float(sr)
        input_features, feature_attention_mask, num_audio_tokens = model._preprocess_audio(audio)
        input_ids = model._build_prompt(num_audio_tokens, language=None, system_prompt=None)
        mx.eval(input_features, feature_attention_mask, input_ids)
        t_pre = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        audio_features = model.get_audio_features(input_features, feature_attention_mask)
        mx.eval(audio_features)
        t_enc = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        inputs_embeds = model._build_inputs_embeds(input_ids, audio_features)
        mx.eval(inputs_embeds)
        t_emb = (time.perf_counter() - t2) * 1000.0

        t3 = time.perf_counter()
        cache = model.make_cache()
        logits = model._forward_with_embeds(inputs_embeds, cache=cache)
        next_tok = mx.argmax(logits[:, -1, :], axis=-1)
        mx.eval(next_tok)
        t_prefill = (time.perf_counter() - t3) * 1000.0

        t4 = time.perf_counter()
        gen_tokens: list[int] = []
        tok_id = int(next_tok.item())
        while tok_id not in eos_ids and len(gen_tokens) < 1024:
            gen_tokens.append(tok_id)
            logits = model(mx.array([[tok_id]]), cache=cache)
            next_tok = mx.argmax(logits[:, -1, :], axis=-1)
            mx.eval(next_tok)
            tok_id = int(next_tok.item())
        t_ar = (time.perf_counter() - t4) * 1000.0

        rows.append(
            {
                "id": rec["id"],
                "scenario": rec["scenario"],
                "audio_sec": round(audio_sec, 3),
                "gen_tokens": len(gen_tokens),
                "pre_ms": round(t_pre, 3),
                "enc_ms": round(t_enc, 3),
                "emb_ms": round(t_emb, 3),
                "prefill_ms": round(t_prefill, 3),
                "ar_ms": round(t_ar, 3),
                "total_ms": round(t_pre + t_enc + t_emb + t_prefill + t_ar, 3),
            }
        )

    tot = sum(r["total_ms"] for r in rows)
    ar_tot = sum(r["ar_ms"] for r in rows)
    summary = {
        "n": len(rows),
        "total_audio_sec": round(sum(r["audio_sec"] for r in rows), 2),
        "pct": {
            "pre": round(100.0 * sum(r["pre_ms"] for r in rows) / tot, 2),
            "enc": round(100.0 * sum(r["enc_ms"] for r in rows) / tot, 2),
            "emb": round(100.0 * sum(r["emb_ms"] for r in rows) / tot, 2),
            "prefill": round(100.0 * sum(r["prefill_ms"] for r in rows) / tot, 2),
            "ar_decode": round(100.0 * ar_tot / tot, 2),
        },
        "amdahl_max_speedup_if_ar_zero": round(tot / max(tot - ar_tot, 1e-6), 2),
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["pct"], indent=2))


if __name__ == "__main__":
    main()
