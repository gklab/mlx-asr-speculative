"""ASR evaluation metrics: EN WER, CN CER, and Code-Switch MER."""

from __future__ import annotations

import re

try:
    from opencc import OpenCC as _OpenCC

    _CC = _OpenCC("t2s")
except ImportError:
    _CC = None

try:
    import jiwer as _jiwer
except ImportError:
    _jiwer = None


def _to_simplified(text: str) -> str:
    if _CC is not None:
        return _CC.convert(text)
    return text


def norm_en(text: str) -> str:
    """Normalize English text for WER: lowercase, keep alnum and apostrophes."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9'\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def norm_cn_chars(text: str) -> list[str]:
    """Tokenize Chinese text into simplified CJK characters and alphanumerics."""
    text = _to_simplified(text).lower()
    return [ch for ch in text if ("\u4e00" <= ch <= "\u9fff") or ch.isalnum()]


def norm_mer_tokens(text: str) -> list[str]:
    """Mixed Error Rate (MER) tokenizer: CJK per character, English per word."""
    text = _to_simplified(text).lower()
    tokens: list[str] = []
    buf: list[str] = []
    for ch in text:
        if "\u4e00" <= ch <= "\u9fff":
            if buf:
                tokens.append("".join(buf))
                buf = []
            tokens.append(ch)
        elif ("a" <= ch <= "z") or ("0" <= ch <= "9") or ch == "'":
            buf.append(ch)
        else:
            if buf:
                tokens.append("".join(buf))
                buf = []
    if buf:
        tokens.append("".join(buf))
    return tokens


def tokenize_for_scenario(scenario: str, text: str) -> list[str]:
    """Select WER / CER / MER tokenization based on scenario name."""
    if scenario.startswith("en_"):
        s = norm_en(text)
        return s.split() if s else []
    if scenario == "cn_codeswitch":
        return norm_mer_tokens(text)
    return norm_cn_chars(text)


def _levenshtein_distance(ref: list[str], hyp: list[str]) -> int:
    m, n = len(ref), len(hyp)
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        curr = [i] + [0] * n
        r_i = ref[i - 1]
        for j in range(1, n + 1):
            cost = 0 if r_i == hyp[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[n]


def compute_error_ops(ref_toks: list[str], hyp_toks: list[str]) -> tuple[int, int]:
    """Return (edit_operations, ref_token_count) for WER/CER/MER calculation."""
    if not ref_toks:
        return (len(hyp_toks), 0)
    if not hyp_toks:
        return (len(ref_toks), len(ref_toks))
    if _jiwer is not None:
        out = _jiwer.process_words(" ".join(ref_toks), " ".join(hyp_toks))
        return (out.substitutions + out.deletions + out.insertions, len(ref_toks))
    return (_levenshtein_distance(ref_toks, hyp_toks), len(ref_toks))
