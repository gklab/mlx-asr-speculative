"""Python subprocess wrapper for the Rust tinyasr_scout CPU draft worker."""

from __future__ import annotations

import json
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from .resync import map_tiny_language


@dataclass
class DraftRecord:
    """Single utterance draft produced by TinyASR on CPU."""

    id: str
    scenario: str
    audio_path: str
    selected_pack: str
    hyp_text: str
    wall_ms: float
    lid_wall_ms: float
    audio_sec: float
    mean_logp: float
    min_logp: float = 0.0
    p10_logp: float = 0.0
    token_count: int = 0
    lid_top1: str = "en"
    lid_top1_prob: float = 1.0
    lid_entropy: float = 0.0

    @property
    def qwen_language(self) -> str:
        return map_tiny_language(self.selected_pack, self.lid_top1)

    @classmethod
    def from_dict(cls, row: dict) -> DraftRecord:
        return cls(
            id=str(row.get("id", "")),
            scenario=str(row.get("scenario", "default")),
            audio_path=str(row.get("audio_path", "")),
            selected_pack=str(row.get("selected_pack", "en")),
            hyp_text=str(row.get("hyp_text", "")),
            wall_ms=float(row.get("wall_ms", 0.0)),
            lid_wall_ms=float(row.get("lid_wall_ms", 0.0)),
            audio_sec=float(row.get("audio_sec", 0.0)),
            mean_logp=float(row.get("mean_logp", 0.0)),
            min_logp=float(row.get("min_logp", 0.0)),
            p10_logp=float(row.get("p10_logp", 0.0)),
            token_count=int(row.get("token_count", 0)),
            lid_top1=str(row.get("lid_top1", "en")),
            lid_top1_prob=float(row.get("lid_top1_prob", 1.0)),
            lid_entropy=float(row.get("lid_entropy", 0.0)),
        )


class TinyASRScout:
    """Streams CPU draft transcripts from the tinyasr_scout Rust binary."""

    def __init__(
        self,
        binary_path: str | Path,
        models_dir: str | Path,
        threads: int = 4,
    ) -> None:
        self.binary_path = Path(binary_path)
        self.models_dir = Path(models_dir)
        self.threads = threads
        self.load_ms: float = 0.0
        self.cpu_loop_ms: float = 0.0
        self.cpu_peak_rss_mb: float = 0.0

    def stream_manifest(self, manifest_path: str | Path) -> Iterator[DraftRecord]:
        """Spawn tinyasr_scout, wait for ready handshake, and yield drafts."""
        cmd = [
            str(self.binary_path),
            "--manifest",
            str(manifest_path),
            "--models-dir",
            str(self.models_dir),
            "--threads",
            str(self.threads),
        ]
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        assert proc.stdin is not None and proc.stdout is not None
        try:
            ready_line = proc.stdout.readline()
            if not ready_line:
                err = proc.stderr.read() if proc.stderr else ""
                raise RuntimeError(f"tinyasr_scout exited before ready handshake: {err}")
            ready_msg = json.loads(ready_line)
            self.load_ms = float(ready_msg.get("load_ms", 0.0))

            proc.stdin.write("GO\n")
            proc.stdin.flush()

            for line in proc.stdout:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if row.get("done"):
                    self.cpu_loop_ms = float(row.get("cpu_loop_ms", 0.0))
                    self.cpu_peak_rss_mb = float(row.get("cpu_peak_rss_mb", 0.0))
                    break
                yield DraftRecord.from_dict(row)
        finally:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()
            ret = proc.wait()
            if ret != 0:
                err = proc.stderr.read() if proc.stderr else ""
                raise RuntimeError(f"tinyasr_scout exited with code {ret}: {err}")

    def draft_files(self, audio_paths: list[str | Path]) -> list[DraftRecord]:
        """Convenience helper to draft a list of WAV files via a temporary manifest."""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".jsonl", encoding="utf-8", delete=True
        ) as tmp:
            for idx, p in enumerate(audio_paths):
                rec = {
                    "id": f"utt_{idx:05d}",
                    "scenario": "default",
                    "audio_path": str(Path(p).resolve()),
                }
                tmp.write(json.dumps(rec, ensure_ascii=False) + "\n")
            tmp.flush()
            return list(self.stream_manifest(tmp.name))
