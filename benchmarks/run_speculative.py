#!/usr/bin/env python3
"""Apples-to-apples benchmark: Baseline vs Mode A (single-pass) vs Mode B (multi-pass resync).

Uses alternating per-utterance mode order (even: base->A->B, odd: B->A->base)
so any thermal or background load drift cancels out completely.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import mlx.core as mx
import soundfile as sf

from benchmarks.metrics import compute_error_ops, tokenize_for_scenario
from mlx_asr_speculative.resync import SpeculativeConfig, map_tiny_language
from mlx_asr_speculative.verifier import Qwen3SpeculativeVerifier


def select_records(records: list[dict], limit: int) -> list[dict]:
    if limit <= 0 or limit >= len(records):
        return records
    by_sc: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_sc[r["scenario"]].append(r)
    per_sc = max(1, limit // len(by_sc))
    selected: list[dict] = []
    for sc in sorted(by_sc.keys()):
        items = sorted(by_sc[sc], key=lambda x: x["duration_sec"])
        n = len(items)
        idxs = [int(round(i * (n - 1) / max(per_sc - 1, 1))) for i in range(per_sc)]
        selected.extend(items[idx] for idx in idxs)
    return selected


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark lossless speculative ASR.")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--drafts", type=Path, required=True, help="TinyASR JSONL drafts file")
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--limit", type=int, default=180, help="Stratified subset size (0 = all)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    verifier = Qwen3SpeculativeVerifier.from_pretrained(args.model)
    records = [
        json.loads(line)
        for line in args.manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    drafts_map = {
        r["id"]: r
        for r in (
            json.loads(line)
            for line in args.drafts.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    sample = select_records(records, args.limit)

    cfg_a = SpeculativeConfig(multi_pass=False)
    cfg_b = SpeculativeConfig(multi_pass=True)

    rows: list[dict] = []
    t0 = time.perf_counter()
    for idx, rec in enumerate(sample):
        audio, _ = sf.read(rec["audio_path"], dtype="float32")
        enc = verifier.encode_audio(audio)
        tiny = drafts_map[rec["id"]]
        lang = map_tiny_language(tiny.get("selected_pack"), tiny.get("lid_top1"))
        draft_text = tiny.get("hyp_text", "")
        mean_logp = float(tiny.get("mean_logp", 0.0))

        order = (
            ["baseline", "mode_a", "mode_b"] if idx % 2 == 0 else ["mode_b", "mode_a", "baseline"]
        )
        res_map = {}
        for m in order:
            if m == "baseline":
                res_map[m] = verifier.decode_baseline(enc)
            elif m == "mode_a":
                res_map[m] = verifier.decode_speculative(enc, lang, draft_text, mean_logp, cfg_a)
            else:
                res_map[m] = verifier.decode_speculative(enc, lang, draft_text, mean_logp, cfg_b)

        ref_toks = tokenize_for_scenario(rec["scenario"], rec["ref_text"])
        row = {
            "id": rec["id"],
            "scenario": rec["scenario"],
            "audio_sec": rec["duration_sec"],
            "front_ms": round(enc.front_ms, 2),
            "tiny_ms": round(
                float(tiny.get("wall_ms", 0.0)) + float(tiny.get("lid_wall_ms", 0.0)), 2
            ),
        }
        base_text = res_map["baseline"].text
        for m in ("baseline", "mode_a", "mode_b"):
            r = res_map[m]
            ops, nref = compute_error_ops(ref_toks, tokenize_for_scenario(rec["scenario"], r.text))
            row[m] = {
                "text": r.text,
                "ops": ops,
                "nref": nref,
                "decode_ms": round(r.decode_ms, 2),
                "total_ms": round(r.total_ms, 2),
                "fwd_passes": r.fwd_passes,
                "gen_tokens": len(r.tokens),
                "accepted_draft_tokens": r.accepted_draft_tokens,
                "exact_match": r.text == base_text,
            }
        rows.append(row)
        if (idx + 1) % 25 == 0:
            mx.clear_cache()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "n_utts": len(rows),
        "wall_sec": round(time.perf_counter() - t0, 2),
        "rows": rows,
    }
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
