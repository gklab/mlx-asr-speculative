#!/usr/bin/env python3
"""Run end-to-end concurrent CPU (TinyASR) -> Metal GPU (Qwen3-ASR) benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mlx_asr_speculative.pipeline import ConcurrentSpeculativePipeline
from mlx_asr_speculative.resync import SpeculativeConfig
from mlx_asr_speculative.scout import TinyASRScout
from mlx_asr_speculative.verifier import Qwen3SpeculativeVerifier


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark concurrent CPU->GPU pipeline.")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--scout-bin", type=Path, required=True)
    ap.add_argument("--tinyasr-models", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    cfg = SpeculativeConfig(multi_pass=True)
    scout = TinyASRScout(args.scout_bin, args.tinyasr_models, threads=args.threads)
    verifier = Qwen3SpeculativeVerifier.from_pretrained(args.model, config=cfg)
    pipeline = ConcurrentSpeculativePipeline(scout=scout, verifier=verifier, config=cfg)

    rows, stats = pipeline.run_manifest(args.manifest)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps({"stats": stats.__dict__, "results": rows}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(stats.__dict__, indent=2))


if __name__ == "__main__":
    main()
