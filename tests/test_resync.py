"""Unit tests for pure-Python suffix re-alignment and confidence gating."""

from mlx_asr_speculative.resync import (
    SpeculativeConfig,
    extract_asr_body,
    find_resync_suffix,
    map_tiny_language,
    should_allow_resync,
)


def test_map_tiny_language():
    assert map_tiny_language("en") == "English"
    assert map_tiny_language("zh") == "Chinese"
    assert map_tiny_language("ZH_CN") == "Chinese"
    assert map_tiny_language(None, "cn") == "Chinese"
    assert map_tiny_language(None, None) == "English"


def test_extract_asr_body():
    assert extract_asr_body("language English<asr_text>hello world") == (True, "hello world")
    assert extract_asr_body("language Chinese") == (False, "language Chinese")
    assert extract_asr_body("<asr_text>") == (True, "")


def test_should_allow_resync_gate():
    assert should_allow_resync(True, -0.30) is True
    assert should_allow_resync(True, -0.55) is True
    assert should_allow_resync(True, -0.56) is False
    assert should_allow_resync(False, -0.10) is False


def test_resync_english_exact_anchor():
    draft = "we expect quarterly revenue growth to exceed twenty percent next year"
    acc_body = "We expect quarterly revenue growth"
    rem, pos = find_resync_suffix(acc_body, draft, cursor_hint=18, bonus_str=" growth")
    assert rem == " to exceed twenty percent next year"
    assert draft[:pos].endswith("growth")


def test_resync_english_case_insensitive_anchor():
    draft = "apple silicon unified memory bandwidth is huge"
    acc_body = "Apple Silicon Unified Memory"
    rem, _ = find_resync_suffix(acc_body, draft, cursor_hint=20, bonus_str=" Memory")
    assert rem == " bandwidth is huge"


def test_resync_cjk_anchor():
    draft = "今天我们在本地测试大模型推理速度非常快"
    acc_body = "今天我们在本地测试大模"
    rem, _ = find_resync_suffix(acc_body, draft, cursor_hint=9, bonus_str="模")
    assert rem == "型推理速度非常快"


def test_resync_punctuation_skip():
    draft = "hello, world again"
    acc_body = "hello;"
    rem, pos = find_resync_suffix(acc_body, draft, cursor_hint=5, bonus_str=";")
    assert rem == " world again"
    assert pos == 6


def test_resync_word_fallback_when_no_anchor():
    draft = "the quick brown fox"
    acc_body = "a fast"
    rem, pos = find_resync_suffix(acc_body, draft, cursor_hint=4, bonus_str=" fast")
    assert rem == " brown fox"
    assert pos == 9


def test_resync_empty_and_past_end():
    assert find_resync_suffix("abc", "", 0, "c") == ("", 0)
    assert find_resync_suffix("abc", "hello", 10, "c") == ("", 5)


def test_speculative_config_defaults():
    cfg = SpeculativeConfig()
    assert cfg.multi_pass is True
    assert cfg.resync_min_mean_logp == -0.55
    assert cfg.round0_cap == 192
    assert cfg.resync_cap == 48
