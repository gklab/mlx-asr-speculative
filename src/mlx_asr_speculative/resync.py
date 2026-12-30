"""Pure-Python text-level suffix re-alignment and confidence gating.

TinyASR (34 MB, CPU) and Qwen3-ASR-1.7B (4 GB, Metal GPU) use completely
different architectures and tokenizers. After a parallel verification pass
diverges at token k and Qwen3 emits its corrected bonus token, this module
re-aligns the accepted Qwen3 text back onto the remaining TinyASR draft so
subsequent tokens can be verified in parallel again.
"""

from __future__ import annotations

from dataclasses import dataclass

ASR_TEXT_TAG = "<asr_text>"
PUNCTUATION_CHARS = ",.;:!?，。；：！？"


@dataclass(frozen=True)
class SpeculativeConfig:
    """Configuration for cross-architecture lossless speculative decoding."""

    multi_pass: bool = True
    resync_min_mean_logp: float = -0.55
    max_verify_rounds: int = 10
    max_consecutive_zero: int = 2
    round0_cap: int = 192
    resync_cap: int = 48
    max_tokens: int = 1024


def map_tiny_language(selected_pack: str | None, lid_top1: str | None = None) -> str:
    """Map TinyASR language pack / tinylid code to Qwen3-ASR language header."""
    pack = (selected_pack or lid_top1 or "en").strip().lower()
    if pack.startswith("zh") or pack.startswith("cn"):
        return "Chinese"
    return "English"


def extract_asr_body(full_decoded: str) -> tuple[bool, str]:
    """Split Qwen3-ASR raw decoded output at the <asr_text> marker.

    Returns (has_tag, body). When <asr_text> has not been emitted yet,
    returns (False, full_decoded).
    """
    idx = full_decoded.find(ASR_TEXT_TAG)
    if idx != -1:
        return True, full_decoded[idx + len(ASR_TEXT_TAG) :]
    return False, full_decoded


def should_allow_resync(
    multi_pass: bool,
    mean_logp: float,
    threshold: float = -0.55,
) -> bool:
    """Gate multi-pass suffix resync by TinyASR confidence.

    Round 0 fused Prefill+Verify always runs (virtually free because it rides
    on the mandatory prefill pass). On very noisy far-field audio where
    TinyASR mean_logp falls below threshold, we skip additional resync rounds
    to avoid wasting verification passes on low-overlap drafts.
    """
    return multi_pass and (mean_logp >= threshold)


def _is_cjk(ch: str) -> bool:
    return "\u4e00" <= ch <= "\u9fff"


def find_resync_suffix(
    acc_body: str,
    draft_text: str,
    cursor_hint: int,
    bonus_str: str,
) -> tuple[str, int]:
    """Locate the remaining unverified suffix of draft_text after a mismatch.

    Args:
        acc_body: Accepted Qwen3 transcript body after <asr_text>, including
            the newly emitted corrected bonus_str.
        draft_text: Full TinyASR draft transcript string.
        cursor_hint: Estimated character offset in draft_text just before
            the mismatch occurred.
        bonus_str: Decoded string for the single corrected token emitted by
            Qwen3-ASR at the divergence point.

    Returns:
        (remaining_draft_suffix, new_cursor_offset)
    """
    n = len(draft_text)
    if not draft_text or cursor_hint >= n:
        return "", n

    cursor_hint = max(0, cursor_hint)
    win_start = max(0, cursor_hint - 12)
    win_end = min(n, cursor_hint + 36)
    window = draft_text[win_start:win_end]

    is_cjk_ctx = any(_is_cjk(ch) for ch in acc_body[-6:]) if acc_body else False
    min_anchor = 2 if is_cjk_ctx else 4
    max_anchor = min(len(acc_body), 6 if is_cjk_ctx else 16)

    # 1. Longest-suffix anchor match inside local window around cursor_hint
    if max_anchor >= min_anchor:
        for anchor_len in range(max_anchor, min_anchor - 1, -1):
            anchor = acc_body[-anchor_len:]
            pos = window.find(anchor)
            if pos != -1:
                new_pos = win_start + pos + anchor_len
                return draft_text[new_pos:], new_pos

        if not is_cjk_ctx:
            win_low = window.lower()
            for anchor_len in range(max_anchor, min_anchor - 1, -1):
                anchor = acc_body[-anchor_len:].lower()
                pos = win_low.find(anchor)
                if pos != -1:
                    new_pos = win_start + pos + anchor_len
                    return draft_text[new_pos:], new_pos

    # 2. Pure punctuation divergence: skip matching punctuation at cursor
    bs = bonus_str.strip()
    if bs and all((not ch.isalnum()) and (not _is_cjk(ch)) for ch in bs):
        pos = cursor_hint
        while pos < n and draft_text[pos] in PUNCTUATION_CHARS:
            pos += 1
        return draft_text[pos:], pos

    # 3. Fallback advance: one CJK span or one English word past cursor_hint
    pos = cursor_hint
    if is_cjk_ctx or (pos < n and _is_cjk(draft_text[pos])):
        step = max(1, len(bs))
        new_pos = min(n, pos + step)
        return draft_text[new_pos:], new_pos

    if bonus_str.startswith(" ") and pos < n and draft_text[pos] == " ":
        pos += 1
    while pos < n and (draft_text[pos].isalnum() or draft_text[pos] == "'"):
        pos += 1
    return draft_text[pos:], pos
