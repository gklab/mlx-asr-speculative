"""Unit tests for WER / CER / MER normalization and edit distance."""

from benchmarks.metrics import (
    compute_error_ops,
    norm_cn_chars,
    norm_en,
    norm_mer_tokens,
    tokenize_for_scenario,
)


def test_norm_en():
    assert norm_en("Hello, World! Don't stop.") == "hello world don't stop"
    assert norm_en("  Q4   EBITDA:  $12M  ") == "q4 ebitda 12m"


def test_norm_cn_chars():
    assert norm_cn_chars("今天，天气很好！") == ["今", "天", "天", "气", "很", "好"]


def test_norm_mer_tokens():
    toks = norm_mer_tokens("我们在Mac Studio上跑Qwen3模型")
    assert toks == ["我", "们", "在", "mac", "studio", "上", "跑", "qwen3", "模", "型"]


def test_tokenize_for_scenario():
    assert tokenize_for_scenario("en_clean", "Hi there!") == ["hi", "there"]
    assert tokenize_for_scenario("cn_clean", "你好，世界") == ["你", "好", "世", "界"]
    assert tokenize_for_scenario("cn_codeswitch", "用MLX跑") == ["用", "mlx", "跑"]


def test_compute_error_ops():
    assert compute_error_ops(["a", "b", "c"], ["a", "b", "c"]) == (0, 3)
    assert compute_error_ops(["a", "b", "c"], ["a", "x", "c"]) == (1, 3)
    assert compute_error_ops(["a", "b"], ["a", "b", "c"]) == (1, 2)
    assert compute_error_ops(["a", "b", "c"], []) == (3, 3)
    assert compute_error_ops([], ["a", "b"]) == (2, 0)
