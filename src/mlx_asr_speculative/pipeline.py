"""Concurrent CPU (TinyASR) -> Metal GPU (Qwen3-ASR) producer-consumer pipeline.

Because TinyASR runs purely on CPU threads with 0% Metal GPU usage, CPU
drafting overlaps almost completely behind GPU verification, leaving negligible
queue wait time on Apple Silicon.
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .resync import SpeculativeConfig
from .scout import DraftRecord, TinyASRScout


@dataclass
class PipelineStats:
    """End-to-end timing summary for a concurrent CPU->GPU run."""

    n_utts: int
    total_audio_sec: float
    e2e_wall_sec: float
    queue_wait_sec: float
    total_gpu_ms: float
    total_cpu_ms: float
    total_fwd_passes: int
    total_gen_tokens: int
    total_accepted_tokens: int

    @property
    def x_realtime(self) -> float:
        return self.total_audio_sec / max(self.e2e_wall_sec, 1e-6)

    @property
    def accepted_pct(self) -> float:
        return 100.0 * self.total_accepted_tokens / max(self.total_gen_tokens, 1)


class ConcurrentSpeculativePipeline:
    """Overlaps Rust TinyASR CPU drafting with MLX Qwen3-ASR Metal verification."""

    def __init__(
        self,
        scout: TinyASRScout,
        verifier: Any,
        config: SpeculativeConfig | None = None,
        queue_maxsize: int = 32,
        audio_loader: Callable[[str], Any] | None = None,
    ) -> None:
        self.scout = scout
        self.verifier = verifier
        self.config = config or SpeculativeConfig()
        self.queue_maxsize = queue_maxsize
        self.audio_loader = audio_loader

    def _load_audio(self, path: str):
        if self.audio_loader is not None:
            return self.audio_loader(path)
        import soundfile as sf

        audio, _ = sf.read(path, dtype="float32")
        return audio

    def run_manifest(
        self,
        manifest_path: str | Path,
        clear_cache_every: int = 25,
    ) -> tuple[list[dict[str, Any]], PipelineStats]:
        """Run concurrent CPU drafting + Metal GPU lossless verification."""
        work_q: queue.Queue[DraftRecord | BaseException | None] = queue.Queue(
            maxsize=self.queue_maxsize
        )

        def producer() -> None:
            try:
                for draft in self.scout.stream_manifest(manifest_path):
                    work_q.put(draft)
            except BaseException as exc:  # pragma: no cover
                work_q.put(exc)
            finally:
                work_q.put(None)

        t_start = time.perf_counter()
        prod_thread = threading.Thread(target=producer, daemon=True)
        prod_thread.start()

        outputs: list[dict[str, Any]] = []
        queue_wait_sec = 0.0
        total_audio_sec = 0.0
        total_gpu_ms = 0.0
        total_cpu_ms = 0.0
        total_fwd = 0
        total_tokens = 0
        total_accepted = 0

        idx = 0
        while True:
            t_wait0 = time.perf_counter()
            item = work_q.get()
            queue_wait_sec += time.perf_counter() - t_wait0

            if item is None:
                break
            if isinstance(item, BaseException):
                raise item

            audio = self._load_audio(item.audio_path)
            encoding = self.verifier.encode_audio(audio)
            res = self.verifier.decode_speculative(
                encoding=encoding,
                draft_lang=item.qwen_language,
                draft_text=item.hyp_text,
                tiny_mean_logp=item.mean_logp,
                config=self.config,
            )

            total_audio_sec += item.audio_sec
            total_gpu_ms += res.total_ms
            total_cpu_ms += item.wall_ms + item.lid_wall_ms
            total_fwd += res.fwd_passes
            total_tokens += len(res.tokens)
            total_accepted += res.accepted_draft_tokens

            outputs.append(
                {
                    "id": item.id,
                    "scenario": item.scenario,
                    "language": item.qwen_language,
                    "draft_text": item.hyp_text,
                    "text": res.text,
                    "audio_sec": round(item.audio_sec, 3),
                    "cpu_ms": round(item.wall_ms + item.lid_wall_ms, 2),
                    "gpu_ms": round(res.total_ms, 2),
                    "fwd_passes": res.fwd_passes,
                    "accepted_draft_tokens": res.accepted_draft_tokens,
                    "gen_tokens": len(res.tokens),
                }
            )

            idx += 1
            if clear_cache_every > 0 and idx % clear_cache_every == 0:
                try:
                    import mlx.core as mx

                    mx.clear_cache()
                except Exception:
                    pass

        prod_thread.join()
        e2e_wall_sec = time.perf_counter() - t_start

        stats = PipelineStats(
            n_utts=len(outputs),
            total_audio_sec=round(total_audio_sec, 3),
            e2e_wall_sec=round(e2e_wall_sec, 3),
            queue_wait_sec=round(queue_wait_sec, 3),
            total_gpu_ms=round(total_gpu_ms, 2),
            total_cpu_ms=round(total_cpu_ms, 2),
            total_fwd_passes=total_fwd,
            total_gen_tokens=total_tokens,
            total_accepted_tokens=total_accepted,
        )
        return outputs, stats
