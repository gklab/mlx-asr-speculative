#!/usr/bin/env python3
"""Measure TinyASR CPU streaming chunk TTFT (0.5s / 1.0s / 1.5s / 2.0s prefixes)."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from mlx_asr_speculative.scout import TinyASRScout


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark TinyASR CPU streaming TTFT.")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--scout-bin", type=Path, required=True)
    ap.add_argument("--tinyasr-models", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=30)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    records = [
        json.loads(line)
        for line in args.manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ][: args.limit]
    scout = TinyASRScout(args.scout_bin, args.tinyasr_models, threads=args.threads)
    results: dict[str, dict] = {}

    for sec in (0.5, 1.0, 1.5, 2.0):
        with tempfile.TemporaryDirectory() as tmpdir:
            chunk_paths: list[Path] = []
            for idx, rec in enumerate(records):
                audio, sr = sf.read(rec["audio_path"], dtype="float32")
                chunk = audio[: int(sr * sec)]
                out_wav = Path(tmpdir) / f"c_{idx:03d}.wav"
                sf.write(out_wav, chunk, sr, subtype="PCM_16")
                chunk_paths.append(out_wav)
            drafts = scout.draft_files(chunk_paths)
            tot = np.array([d.wall_ms + d.lid_wall_ms for d in drafts], dtype=np.float64)
            results[str(sec)] = {
                "n": len(drafts),
                "non_empty": sum(1 for d in drafts if d.hyp_text.strip()),
                "total_mean_ms": round(float(np.mean(tot)), 2),
                "total_p50_ms": round(float(np.percentile(tot, 50)), 2),
                "total_p90_ms": round(float(np.percentile(tot, 90)), 2),
            }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
