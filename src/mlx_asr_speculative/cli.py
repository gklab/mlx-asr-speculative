"""Command-line interface for mlx-asr-speculative."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .pipeline import ConcurrentSpeculativePipeline
from .resync import SpeculativeConfig
from .scout import TinyASRScout


def _cmd_transcribe(args: argparse.Namespace) -> int:
    from .verifier import Qwen3SpeculativeVerifier

    cfg = SpeculativeConfig(
        multi_pass=not args.single_pass,
        resync_min_mean_logp=args.resync_min_logp,
        max_verify_rounds=args.max_verify_rounds,
    )
    verifier = Qwen3SpeculativeVerifier.from_pretrained(args.model, config=cfg)

    if args.scout_bin and args.tinyasr_models:
        scout = TinyASRScout(
            binary_path=args.scout_bin,
            models_dir=args.tinyasr_models,
            threads=args.threads,
        )
        draft = scout.draft_files([args.audio])[0]
        draft_lang = draft.qwen_language
        draft_text = draft.hyp_text
        mean_logp = draft.mean_logp
    else:
        draft_lang = args.language
        draft_text = args.draft_text or ""
        mean_logp = 0.0

    import soundfile as sf

    audio, _ = sf.read(args.audio, dtype="float32")
    encoding = verifier.encode_audio(audio)
    result = verifier.decode_speculative(
        encoding=encoding,
        draft_lang=draft_lang,
        draft_text=draft_text,
        tiny_mean_logp=mean_logp,
        config=cfg,
    )

    payload = {
        "audio": str(args.audio),
        "language": draft_lang,
        "draft_text": draft_text,
        "text": result.text,
        "front_ms": round(result.front_ms, 2),
        "decode_ms": round(result.decode_ms, 2),
        "total_ms": round(result.total_ms, 2),
        "fwd_passes": result.fwd_passes,
        "gen_tokens": len(result.tokens),
        "accepted_draft_tokens": result.accepted_draft_tokens,
        "accepted_pct": round(result.accepted_pct, 2),
        "verify_rounds": result.verify_rounds,
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def _cmd_batch(args: argparse.Namespace) -> int:
    from .verifier import Qwen3SpeculativeVerifier

    cfg = SpeculativeConfig(
        multi_pass=not args.single_pass,
        resync_min_mean_logp=args.resync_min_logp,
        max_verify_rounds=args.max_verify_rounds,
    )
    scout = TinyASRScout(
        binary_path=args.scout_bin,
        models_dir=args.tinyasr_models,
        threads=args.threads,
    )
    verifier = Qwen3SpeculativeVerifier.from_pretrained(args.model, config=cfg)
    pipeline = ConcurrentSpeculativePipeline(scout=scout, verifier=verifier, config=cfg)
    rows, stats = pipeline.run_manifest(args.manifest)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps({"stats": stats.__dict__, "results": rows}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    print(json.dumps(stats.__dict__, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mlx-asr-spec",
        description="Cross-architecture lossless speculative ASR on Apple Silicon (MLX).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_tr = sub.add_parser("transcribe", help="Transcribe a single 16kHz WAV file.")
    p_tr.add_argument("audio", type=Path, help="Path to 16kHz mono PCM16 WAV file")
    p_tr.add_argument("--model", required=True, help="Local path or HF repo for Qwen3-ASR-1.7B MLX")
    p_tr.add_argument("--scout-bin", type=Path, default=None, help="Path to tinyasr_scout binary")
    p_tr.add_argument(
        "--tinyasr-models", type=Path, default=None, help="Directory with TinyASR models"
    )
    p_tr.add_argument("--threads", type=int, default=4, help="CPU threads for TinyASR")
    p_tr.add_argument("--draft-text", type=str, default="", help="Optional precomputed draft text")
    p_tr.add_argument("--language", type=str, default="English", help="Language header if no scout")
    p_tr.add_argument("--single-pass", action="store_true", help="Use Mode A (Round 0 only)")
    p_tr.add_argument("--resync-min-logp", type=float, default=-0.55)
    p_tr.add_argument("--max-verify-rounds", type=int, default=10)
    p_tr.set_defaults(func=_cmd_transcribe)

    p_ba = sub.add_parser("batch", help="Run concurrent CPU->GPU pipeline on a JSONL manifest.")
    p_ba.add_argument("--manifest", type=Path, required=True, help="Input JSONL manifest")
    p_ba.add_argument("--model", required=True, help="Local path or HF repo for Qwen3-ASR-1.7B MLX")
    p_ba.add_argument("--scout-bin", type=Path, required=True, help="Path to tinyasr_scout binary")
    p_ba.add_argument(
        "--tinyasr-models", type=Path, required=True, help="Directory with TinyASR models"
    )
    p_ba.add_argument("--threads", type=int, default=4)
    p_ba.add_argument("--single-pass", action="store_true")
    p_ba.add_argument("--resync-min-logp", type=float, default=-0.55)
    p_ba.add_argument("--max-verify-rounds", type=int, default=10)
    p_ba.add_argument("--out", type=Path, default=None, help="Optional output JSON path")
    p_ba.set_defaults(func=_cmd_batch)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
